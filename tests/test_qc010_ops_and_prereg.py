"""QC-010 operations and isolated forward-registration checks."""

import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import ccxt
import pandas as pd
import pytest
import yaml

from quantcore.analytics.attribution import bar_price_pnl, equal_weight_daily_returns
from quantcore.analytics.metrics import configuration_hash
from quantcore.data import bingx_feed
from quantcore.ops import live_runner
from quantcore.ops.alerts import format_paper_alert
from quantcore.ops.state_db import StateDB
from quantcore.research.tier_comparison import build_paper_tier_specs, build_tier_specs, tier_configuration
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy


ROOT = Path(__file__).resolve().parents[1]
NEW_TIER = "tsmom_multispeed"
START = pd.Timestamp("2026-11-29T16:00:00Z")


@pytest.mark.parametrize("page", ["ohlcv", "funding"])
@pytest.mark.parametrize("outcome", ["success", "exhausted", "bad_request"])
def test_bingx_transient_operation_failed_retries(page, outcome, tmp_path, monkeypatch):
    feed = bingx_feed.BingXFeed(bingx_feed.ParquetStore(tmp_path))
    feed.exchange = Mock()
    feed._markets_loaded = True
    sleep = Mock()
    times = iter(range(0, 100, 2))
    monkeypatch.setattr(bingx_feed, "time", SimpleNamespace(monotonic=lambda: next(times), sleep=sleep))

    ms = int(START.timestamp() * 1000)
    symbol = "BTC/USDT:USDT"
    if page == "ohlcv":
        fetch = feed.exchange.fetch_ohlcv
        row = [ms, 100, 101, 99, 100, 1]

        def request():
            return feed.fetch_ohlcv_range(
                symbol, "4h", START.isoformat(), (START + live_runner.BAR).isoformat(),
            )["timestamp"].tolist()
        expected = [START]
    else:
        fetch = feed.exchange.fetch_funding_rate_history
        row = {"timestamp": ms, "fundingRate": 0.0002}

        def request():
            return feed._fetch_funding_page(symbol, 100, ms)
        expected = [row]

    transient = ccxt.OperationFailed('bingx {"code": 100410}')
    if outcome == "bad_request":
        error = ccxt.BadRequest("invalid request")
        fetch.side_effect = error
        with pytest.raises(ccxt.BadRequest) as exc:
            request()
        assert exc.value is error
        fetch.assert_called_once()
        sleep.assert_not_called()
    else:
        final_error = ccxt.OperationFailed('bingx {"code": 100410, "msg": "last attempt"}')
        fetch.side_effect = [transient] * 3 + [[row] if outcome == "success" else final_error]
        if outcome == "success":
            assert request() == expected
        else:
            with pytest.raises(ccxt.OperationFailed) as exc:
                request()
            assert exc.value is final_error
        assert fetch.call_count == 4
        assert sleep.call_args_list == [call(1.5), call(3.0), call(6.0)]


def test_price_pnl_splits_open_reversal_and_daily_equal_weights():
    # Long 2 over the gap from 100 to 110. Short 3 from the opening 110 to the closing 106.
    legs = bar_price_pnl(
        {"BTC": 2.0}, {"BTC": -3.0}, {"BTC": 100.0}, {"BTC": 110.0}, {"BTC": 106.0},
    )
    assert legs == (20.0, 12.0, {"BTC": 32.0})
    marks = pd.DataFrame(
        {"A": [100.0, 200.0, 200.0], "B": [100.0, 100.0, 200.0]},
        index=pd.date_range("2026-11-29", periods=3, freq="1D", tz="UTC"),
    )
    returns = equal_weight_daily_returns(marks, marks.iloc[0])
    assert returns.tolist() == [0.0, 0.5, 0.5]
    assert (1 + returns).prod() == pytest.approx(2.25)


def test_default_registrations_and_1a_forward_window(tmp_path, monkeypatch):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    for file in ("universe.yaml", *(p.name for p in live_runner.DEFAULT_REGISTRATION_PATHS)):
        shutil.copyfile(ROOT / "configs" / file, config_dir / file)
    monkeypatch.chdir(tmp_path)
    legacy_path, candidate_path = live_runner.DEFAULT_REGISTRATION_PATHS
    universe_path = config_dir / "universe.yaml"
    legacy_before = legacy_path.read_bytes()
    old_doc = yaml.safe_load(legacy_before)
    new_doc = yaml.safe_load(candidate_path.read_text(encoding="utf-8"))
    universe = yaml.safe_load(universe_path.read_text(encoding="utf-8"))
    args = (universe["top4_spot"], universe["top12_spot"], universe["top12_swap"])
    original = build_tier_specs(*args)
    combined = build_paper_tier_specs(*args)
    assert [tier_configuration(spec) for spec in combined[:-1]] == [tier_configuration(spec) for spec in original]
    historical = {spec["id"]: configuration_hash(tier_configuration(spec)) for spec in original}
    assert old_doc["tiers"] == {name: historical[name] for name in live_runner.PAPER_TIERS}
    assert new_doc["tiers"][NEW_TIER] == configuration_hash(tier_configuration(combined[-1]))
    assert live_runner._paper_plan(universe_path, candidate_path).start == START

    db_path = tmp_path / "paper.db"
    legacy_fingerprint = configuration_hash(old_doc)
    db = StateDB(db_path)
    try:
        for name in live_runner.PAPER_TIERS:
            db.verify_paper_registration(f"paper_{name}", legacy_fingerprint)
    finally:
        db.close()

    sync = Mock()
    monkeypatch.setattr(live_runner.BingXFeed, "sync_ohlcv", sync)
    monkeypatch.setattr(live_runner.ParquetStore, "load_funding", lambda *args: None)
    grid = pd.date_range(START - 362 * live_runner.BAR, START + 2 * live_runner.BAR, freq="4h")
    marks = pd.Series(range(100, 100 + len(grid)), dtype=float)
    frame = pd.DataFrame({"timestamp": grid, "open": marks, "close": marks + 0.5})
    monkeypatch.setattr(live_runner.ParquetStore, "load_ohlcv", lambda *args: frame)
    observed_windows = []
    actual_compute = MultiSpeedTSMOMStrategy.compute_targets

    def observe_compute(strategy, history, bar_ts):
        observed_windows.append({symbol: (len(bars), bars.index[-1]) for symbol, bars in history.items()})
        return actual_compute(strategy, history, bar_ts)

    monkeypatch.setattr(MultiSpeedTSMOMStrategy, "compute_targets", observe_compute)
    report_path = tmp_path / "forward.md"
    opts = dict(tier_id=NEW_TIER, universe_path=universe_path, db_path=db_path, report_path=report_path)

    # At the registered open, the first candle has yet to close.
    waiting = live_runner.run_paper_update(**opts, now_utc=START)
    assert waiting["bars_processed"] == 0
    assert waiting["waiting_for_first_complete_bar"]
    assert waiting["registered_start_utc"] == START.isoformat()
    sync.assert_not_called()
    alert = format_paper_alert(waiting)
    assert "【新候选 1A｜多速趋势永续】" in alert
    assert "等待首根完整 4H K 线" in alert
    assert "Waiting for the first complete registered bar" in report_path.read_text(encoding="utf-8")

    first = live_runner.run_paper_update(**opts, now_utc=START + live_runner.BAR)
    assert first["bars_processed"] == 1
    assert first["last_processed_close_utc"] == "2026-11-29T20:00:00+00:00"
    assert observed_windows == [dict.fromkeys(universe["top12_swap"], (362, START))]
    for request in sync.call_args_list:
        assert pd.Timestamp(request.kwargs["start_utc"]) == START - 362 * live_runner.BAR
    assert first["benchmark_btc_bh_return_pct"] == first["benchmark_top12_ew_return_pct"] == 0.0
    assert "【新候选 1A｜多速趋势永续】" in format_paper_alert(first)

    second = live_runner.run_paper_update(**opts, now_utc=START + 2 * live_runner.BAR)
    assert second["bars_processed"] == 1 and second["new_fills"]
    assert second["benchmark_btc_bh_return_pct"] > 0
    assert second["benchmark_top12_ew_return_pct"] == pytest.approx(second["benchmark_btc_bh_return_pct"])
    assert second["long_price_pnl_usd"] > 0 and second["short_price_pnl_usd"] == 0
    report = report_path.read_text(encoding="utf-8")
    assert all(text in report for text in (
        "BTC BH", "Top-12 EW", "Long price PnL", "Short price PnL", START.isoformat(),
        "hard_drawdown_permanent_halt_pct", "soft_trailing_drawdown_cooldown_pct", "review_180d_min_sharpe",
    ))
    assert legacy_path.read_bytes() == legacy_before
    db = StateDB(db_path)
    try:
        fingerprints = dict(db.conn.execute("SELECT run_id, fingerprint FROM paper_registration"))
        assert fingerprints == {
            **{f"paper_{name}": legacy_fingerprint for name in live_runner.PAPER_TIERS},
            f"paper_{NEW_TIER}": configuration_hash(new_doc),
        }
    finally:
        db.close()

    explicit = tmp_path / "explicit.yaml"
    shutil.copyfile(legacy_path, explicit)
    with pytest.raises(ValueError, match="Choose a registered tier"):
        live_runner.run_paper_update(**opts, now_utc=START, registration_path=explicit)
    registered = live_runner.run_paper_update(
        **opts, now_utc=START + 2 * live_runner.BAR, registration_path=explicit,
        extra_registration_paths=(candidate_path,),
    )
    assert registered["bars_processed"] == 0
