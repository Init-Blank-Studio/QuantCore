"""QC-033 frozen signal parity, failure isolation and real CLI wiring."""

from contextlib import closing
import json
from pathlib import Path
import shutil
from unittest.mock import Mock

import httpx
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner
import yaml

from quantcore.analytics.metrics import configuration_hash
from quantcore.data import live_oi_feed
from quantcore.data.live_oi_feed import BAR, OIBatch
from quantcore.execution.bingx_broker import BingXBroker
from quantcore.ops import cli, live_canary, live_runner
from quantcore.ops.alerts import format_paper_alert
from quantcore.ops.state_db import StateDB
from quantcore.research.tier_comparison import S2D_TIER, tier_configuration
from quantcore.research.validate_blend8515_oneshot import translated_features
from quantcore.research.wave3_oi_basis import signals
from quantcore.research.wave3_oi_physical import TracedBlend
from quantcore.strategies.tsmom_cov_oi_blend import (
    BLEND_START, BLEND_TIER, CovOIBlendStrategy, blend_code_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]
CANARY = Path("configs/live_canary_blend8515.yaml")
LABEL = "【新升级 BLEND-85-15｜协方差趋势+OI】"
WARNING = "⚠️ OI降级为纯S2-D"
LEGACY = (*live_runner.PAPER_TIERS, "tsmom_multispeed", S2D_TIER)


def market_frame(dates, *, phase=0):
    i = np.arange(len(dates))
    perp = 100 * np.exp(0.002 * i + 0.006 * np.sin(i + phase))
    basis = 0.001 + 0.001 * np.cos(i / 2)
    interest = 110 + np.sin(i)
    for position in (50, 62):
        if position < len(i):
            basis[position] = -0.02
            interest[position] = 90
    return pd.DataFrame({
        "spot": perp / (1 + basis), "close": perp, "open_interest": interest,
        "funding_rate": np.where(dates.hour % 8 == 0, 0.0001, np.nan),
    }, index=dates)


def test_targets_match_qc032_for_active_overlay_and_exclude_future_rows():
    dates = pd.date_range("2025-08-01T00:00Z", periods=77, freq=BAR)
    symbols = ("A", "B", "C", "D")
    batch = {symbol: market_frame(dates, phase=i) for i, symbol in enumerate(symbols)}
    choices = {}
    for symbol, market in batch.items():
        def candles(close):
            return pd.DataFrame({
                "timestamp": dates, "close": close.to_numpy(), "volume": 100.0,
                "quote_volume": 1000.0, "taker_buy_volume": 50.0,
            })

        oi = pd.DataFrame({
            "timestamp": dates, "open_interest": market["open_interest"].to_numpy(),
            "open_interest_quote": 1.0, "long_short_ratio": 1.0,
        })
        funding = market["funding_rate"].dropna().rename_axis("timestamp").reset_index()
        choices[symbol] = signals(translated_features(
            candles(market["spot"]), candles(market["close"]), funding, oi,
            start=dates[0], end=dates[-1],
        ))
        assert choices[symbol].at[dates[50], "S3-B2"] == 1
    strategy = CovOIBlendStrategy()
    strategy.prepare(symbols, OIBatch(batch), anchor=dates[50])
    reference = TracedBlend(choices)
    core = strategy.core
    warmup = pd.date_range(end=dates[0] - BAR, periods=370, freq=BAR)
    history = {symbol: pd.concat([market_frame(warmup, phase=i)[["close"]] / 3, batch[symbol][["close"]]])
               for i, symbol in enumerate(symbols)}
    expected_by_bar = {}
    for bar in dates[[50, 56, 62, 68]]:
        expected = expected_by_bar[bar] = reference.compute_targets(history, bar)
        weights = strategy.compute_targets(history, bar)
        assert weights == pytest.approx(expected, abs=1e-12, rel=0)
        assert weights != core.compute_targets(history, bar)
    assert any(core.compute_targets(history, dates[50]).values())
    cutoff = dates[56]
    truncated = {symbol: frame.loc[:cutoff] for symbol, frame in batch.items()}
    strategy.prepare(symbols, OIBatch(truncated), anchor=dates[50])
    assert strategy.compute_targets(history, cutoff) == pytest.approx(
        expected_by_bar[cutoff], abs=1e-12, rel=0,
    )


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    for path in (*live_runner.DEFAULT_REGISTRATION_PATHS, Path("configs/universe.yaml"), CANARY):
        shutil.copyfile(ROOT / path, tmp_path / path)
    monkeypatch.chdir(tmp_path)
    dates = pd.date_range(BLEND_START - 390 * BAR, BLEND_START + 13 * BAR, freq=BAR)
    price = 100 * np.exp(np.arange(len(dates)) / 500 + np.sin(np.arange(len(dates))) / 150)
    candles = pd.DataFrame({"timestamp": dates, "open": price, "high": price, "low": price,
                            "close": price, "volume": 1000.0})
    monkeypatch.setattr(live_runner.BingXFeed, "sync_ohlcv", Mock())
    monkeypatch.setattr(live_runner.BingXFeed, "sync_recent_funding", Mock())
    monkeypatch.setattr(live_runner.ParquetStore, "load_ohlcv", lambda *_: candles)
    monkeypatch.setattr(live_runner.ParquetStore, "load_funding", lambda *_: None)
    fetch = Mock(side_effect=AssertionError("OI should not be fetched"))
    monkeypatch.setattr(live_runner, "fetch_live_oi", fetch)
    monkeypatch.setattr(live_canary, "fetch_live_oi", fetch)
    send = Mock(side_effect=AssertionError("Telegram must remain off"))
    monkeypatch.setattr(cli, "send_telegram_message", send)
    return candles, fetch, send


@pytest.mark.parametrize("failure", ["timeout", "one_missing_symbol"])
def test_all_six_paper_tiers_and_exact_s2d_failover(workspace, tmp_path, monkeypatch, failure):
    candles, fetch, send = workspace
    now = BLEND_START - BAR
    opts = {"db_path": tmp_path / "paper.db", "data_path": tmp_path / "market",
            "report_path": tmp_path / "paper.md"}
    monkeypatch.setattr(cli, "run_paper_update", lambda tier_id: live_runner.run_paper_update(
        tier_id, **opts, now_utc=now,
    ))
    command = ["paper-step", "--tier", "all", "--no-notify"]
    runner = CliRunner()
    waiting = runner.invoke(cli.app, command)
    assert waiting.exit_code == 0, waiting.exception
    before = json.loads(waiting.output)["tiers"]
    assert tuple(before) == (*LEGACY, BLEND_TIER, live_runner.RMT_TIER)
    assert before[BLEND_TIER]["waiting_for_first_complete_bar"]
    assert before[BLEND_TIER]["bars_processed"] == 0
    fetch.assert_not_called()

    now = BLEND_START + BAR - pd.Timedelta(seconds=1)
    still_waiting = runner.invoke(cli.app, command)
    assert still_waiting.exit_code == 0, still_waiting.exception
    assert json.loads(still_waiting.output)["tiers"][BLEND_TIER]["bars_processed"] == 0
    fetch.assert_not_called()

    def batch(symbols, latest, data_path):
        dates = pd.date_range(end=latest, periods=60, freq=BAR)
        return OIBatch({symbol: market_frame(dates) for symbol in symbols[:-1]})

    fetch.side_effect = batch if failure == "one_missing_symbol" else None
    if failure == "timeout":
        fetch.return_value = OIBatch(error="Binance OI/basis/funding unavailable (ReadTimeout)")
    now = BLEND_START + BAR
    advanced = runner.invoke(cli.app, command)
    assert advanced.exit_code == 0, advanced.exception
    accounts = json.loads(advanced.output)["tiers"]
    blend = accounts[BLEND_TIER]
    assert blend["bars_processed"] == 1 and blend["new_fills"] == []
    assert blend["last_processed_close_utc"] == now.isoformat()
    assert blend["oi_fallback_active"] is True and blend["oi_fallback_reason"]
    assert all(accounts[name]["bars_processed"] > 0 and "oi_fallback_active" not in accounts[name]
               for name in LEGACY)
    plans = live_runner._paper_plan(Path("configs/universe.yaml"), Path("configs/paper_preregistration_blend8515.yaml"))
    spec = plans.specs[BLEND_TIER]
    history = {symbol: candles.set_index("timestamp") for symbol in spec["symbols"]}
    pure = spec["strategy"].core.compute_targets(history, BLEND_START)
    assert any(pure.values())
    with closing(StateDB(opts["db_path"])) as db:
        state = db.load_engine_state(f"paper_{BLEND_TIER}")
        assert state["pending_targets"] == pure
        assert db.paper_bar_range(f"paper_{BLEND_TIER}") == (BLEND_START.isoformat(), BLEND_START.isoformat())
    alert = format_paper_alert({"tiers": accounts})
    assert LABEL in alert and alert.count(WARNING) == 1
    assert blend["oi_fallback_reason"] in opts["report_path"].read_text(encoding="utf-8")
    fetch.assert_called_once()
    send.assert_not_called()


def test_explicit_canary_config_real_cli_dry_preflight(workspace, tmp_path, monkeypatch):
    _, fetch, send = workspace
    paper_path = tmp_path / "paper.db"
    config, spec = live_canary._load_plan(CANARY, Path("configs/universe.yaml"), paper_path)
    assert config.dry_run and config.strategy_code_sha256 == blend_code_fingerprint()
    assert config.strategy_fingerprint == configuration_hash(tier_configuration(spec))
    assert config.db_path == Path("data/quantcore_live_blend8515.db")
    assert live_canary.CANARY_CONFIG == Path("configs/live_canary_tsmom.yaml")
    venue = Mock()
    venue.load_markets.return_value = {
        symbol: {"info": {"stepSize": 0.001}, "contractSize": 1, "limits": {"amount": {"min": 0.001}}}
        for symbol in spec["symbols"]
    }
    broker = BingXBroker(state_db=None, run_id=config.run_id, costs=spec["costs"],
                         live=False, confirm_live=False, exchange=venue)
    monkeypatch.setattr(cli, "run_live_canary_step", lambda **kwargs: live_canary.run_live_canary_step(
        **kwargs, paper_db_path=paper_path, data_path=tmp_path / "market", now_utc=BLEND_START, broker=broker,
    ))
    response = CliRunner().invoke(
        cli.app, ["live-step", "--config", str(CANARY), "--no-live", "--preflight-only"],
    )
    assert response.exit_code == 0, response.exception
    payload = json.loads(response.output)
    assert payload["dry_run"] is True and payload["new_fills"] == [] and payload["bars_processed"] == 0
    assert not paper_path.exists()
    venue.create_order.assert_not_called()
    venue.fetch_balance.assert_not_called()
    fetch.assert_not_called()
    send.assert_not_called()


def test_public_feed_bounds_timeout_retry_and_funding_cutoff(tmp_path, monkeypatch):
    dates = pd.date_range(end=BLEND_START, periods=60, freq=BAR)
    future = dates[-1] + BAR
    candles = [[int(ts.timestamp() * 1000), 0, 0, 0, 100 + i, 0,
                int((ts + BAR).timestamp() * 1000) - 1] for i, ts in enumerate(dates.append(pd.DatetimeIndex([future])))]
    seen = []
    attempts = 0

    def request(req):
        nonlocal attempts
        seen.append(req)
        path = req.url.path
        if path.endswith("openInterestHist"):
            attempts += 1
            if attempts == 1:
                raise httpx.ReadTimeout("simulated", request=req)
            return httpx.Response(200, json=[
                {"symbol": "BTCUSDT", "timestamp": row[0], "sumOpenInterest": 1000 + i}
                for i, row in enumerate(candles)
            ])
        if path.endswith("/klines"):
            return httpx.Response(200, json=candles)
        assert path.endswith("/fundingRate")
        return httpx.Response(200, json=[
            {"symbol": "BTCUSDT", "fundingTime": int(ts.timestamp() * 1000) + 1, "fundingRate": 0.0003}
            for ts in dates if ts.hour % 8 == 0
        ])

    client = httpx.Client
    monkeypatch.setattr(live_oi_feed.httpx, "Client", lambda **kw: client(
        **kw, transport=httpx.MockTransport(request),
    ))
    delays = Mock()
    monkeypatch.setattr(live_oi_feed, "sleep", delays)
    symbol = "BTC/USDT:USDT"
    batch = live_oi_feed.fetch_live_oi([symbol], BLEND_START, tmp_path)
    assert batch.error is None, batch.error
    result = batch.markets[symbol]
    assert result.index.equals(dates) and future not in result.index
    assert all(req.url.params["symbol"] == "BTCUSDT" for req in seen)
    assert all(req.url.params["period"] == "4h" and req.url.params["limit"] == "60"
               for req in seen if req.url.path.endswith("openInterestHist"))
    assert result.iloc[-1]["open_interest"] == 1059
    features, available = live_oi_feed.market_features(result)
    assert available.iloc[-1] and features["funding_24h"].iloc[-1] == pytest.approx(0.0003)
    delays.assert_called_once_with(0.25)
    assert (tmp_path / "derivatives_live/latest.json").is_file()
    assert set(p.name for p in tmp_path.iterdir()) == {"derivatives_live"}

    def offline(req):
        raise httpx.ConnectError("simulated", request=req)

    monkeypatch.setattr(live_oi_feed.httpx, "Client", lambda **kw: client(
        **kw, transport=httpx.MockTransport(offline),
    ))
    failed = live_oi_feed.fetch_live_oi([symbol], BLEND_START, tmp_path)
    assert failed.markets == {} and "ConnectError" in failed.error


def test_outage_restart_waits_for_the_frozen_slow_refresh(tmp_path):
    dates = pd.date_range(end=BLEND_START + 12 * BAR, periods=60, freq=BAR)
    symbol = "BTC/USDT:USDT"
    batch = OIBatch({symbol: market_frame(dates)})
    account = "paper_test"
    outage = BLEND_START + 3 * BAR
    original = CovOIBlendStrategy()
    original.prepare_forward([symbol], OIBatch(error="Offline"), tmp_path, account)
    assert original.check_forward(outage, tmp_path, account)["oi_fallback_active"]
    restarted = CovOIBlendStrategy()
    restarted.prepare_forward([symbol], batch, tmp_path, account)
    waiting = restarted.check_forward(outage + BAR, tmp_path, account)
    assert waiting["oi_fallback_active"] and "scheduled refresh" in waiting["oi_fallback_reason"]
    assert restarted.check_forward(dates[-1], tmp_path, account) == {
        "oi_fallback_active": False, "oi_fallback_reason": None,
    }
