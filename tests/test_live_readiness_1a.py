from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from quantcore.data.store import ParquetStore
from quantcore.research import live_readiness_1a as audit
from quantcore.research import validate_1a
from quantcore.strategies.base import BaseStrategy

CONFIG = Path(__file__).resolve().parents[1] / "configs"
UNIVERSE = CONFIG / "universe.yaml"
FREEZE = CONFIG / "research_freeze.yaml"


def test_qc012_rejects_changed_frozen_strategy(monkeypatch):
    build = validate_1a.build_paper_tier_specs

    def changed(*args):
        specs = build(*args)
        candidate = next(s for s in specs if s["id"] == audit.CANDIDATE)
        candidate["strategy"].lookbacks = (12, 36, 72, 168, 359)
        return specs

    monkeypatch.setattr(validate_1a, "build_paper_tier_specs", changed)
    with pytest.raises(ValueError, match="fingerprint"):
        audit._registered_config(UNIVERSE, FREEZE)


def test_g2_rejects_out_of_sample_rows_and_parquet_filters_at_source(tmp_path):
    frame = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-05-31T20:00:00Z", "2025-06-08T00:00:00Z"]),
        "funding_rate": [0.0001, 0.9],
    })
    with pytest.raises(ValueError, match="outside"):
        audit._g2_inputs({}, {audit.BTC: frame})
    with pytest.raises(ValueError, match="outside"):
        audit._g2_inputs({audit.BTC: frame}, {})
    path = tmp_path / "shared.parquet"
    frame.to_parquet(path)
    filtered = audit._read_parquet(path, audit.IS_WARMUP, audit.IS_END)
    assert filtered["funding_rate"].tolist() == [0.0001]
    audit._g2_inputs({}, {audit.BTC: filtered})


def test_wick_uses_post_trade_long_low_short_high_and_exact_threshold():
    positions = {"long": 1, "short": -1}
    candles = {"long": (100, 70, 105), "short": (100, 90, 130)}
    row = audit.worst_wick(64, positions, candles, 100)
    assert row == {
        "worst_intraday_equity_usd": 4, "worst_intraday_dd_pct": 96, "gross_notional_usd": 200,
        "min_margin_ratio": 0.02, "liquidation": True,
    }
    assert not audit.worst_wick(65, positions, candles, 100)["liquidation"]
    assert audit.worst_wick(64, positions, {"long": candles["long"]}, 100) is None


def test_real_step_and_minimums_apply_after_rounding():
    hours = {"step_size": 0.1, "min_amt": 0.2, "min_cost_usd": 5, "eff_min_notional_usd": 10}
    assert audit.quantize_order(0.39, 100, hours, 20) == (0.3, None)
    assert audit.quantize_order(0.3, 100, hours, 20) == (0.3, None)
    assert audit.quantize_order(0.19, 100, hours, 20) == (0, "strategy_min_notional")
    assert audit.quantize_order(0.25, 90, hours, 20) == (0, "strategy_min_after_rounding")
    assert audit.quantize_order(0.1, 100, hours, 0) == (0, "venue_min_or_step")
    assert audit._l2_impact([[101, 3]], 100, 100, "buy") == pytest.approx(100)
    assert audit._l2_impact([[101, 0.5]], 100, 100, "buy") is None


def test_lagged_order_fills_exactly_one_bar_after_the_normal_open(tmp_path):
    class Buy(BaseStrategy):
        def compute_targets(self, history, bar_ts):
            return {audit.BTC: 0.3}

    spec, _ = audit._registered_config(UNIVERSE, FREEZE)
    stamps = pd.date_range("2023-07-01", periods=12, freq="4h", tz="UTC")
    frame = pd.DataFrame({
        "timestamp": stamps, "open": 100.0, "close": 100.0,
        "high": 101.0, "low": 99.0, "volume": 1000.0,
    })
    args = ({audit.BTC: frame}, {}, spec, spec["costs"], stamps[0], stamps[-1], tmp_path)
    baseline, _ = audit._run(*args, strategy=Buy())
    delayed, _ = audit._run(*args, strategy=Buy(), engine_type=audit.DelayedEngine)
    assert baseline.ledger.fills[0].timestamp == stamps[1]
    assert delayed.ledger.fills[0].timestamp == stamps[2]


def test_compact_local_end_to_end_replays_without_creating_network_clients(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "HIST_START", pd.Timestamp("2021-10-01", tz="UTC"))
    monkeypatch.setattr(audit, "HIST_TRADE", pd.Timestamp("2021-12-15", tz="UTC"))
    monkeypatch.setattr(audit, "HIST_END", pd.Timestamp("2022-01-20T23:59:59Z"))
    monkeypatch.setattr(audit, "HIST_WINDOWS", {
        "Full": (audit.HIST_TRADE, audit.HIST_END),
        "2021 Bull": (audit.HIST_TRADE, pd.Timestamp("2021-12-31T23:59:59Z")),
        "2022 Nuclear Bear": (pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2022-01-10T23:59:59Z")),
        "2023 H1 Chop": (pd.Timestamp("2022-01-11", tz="UTC"), audit.HIST_END),
    })
    monkeypatch.setattr(audit, "IS_START", pd.Timestamp("2023-03-22", tz="UTC"))
    monkeypatch.setattr(audit, "IS_END", pd.Timestamp("2023-04-01T23:59:59Z"))
    monkeypatch.setattr(audit, "FULL_END", pd.Timestamp("2023-04-05T23:59:59Z"))
    monkeypatch.setattr(audit.ccxt, "bingx", lambda *a, **k: pytest.fail("Unexpected BingX client"))
    monkeypatch.setattr(audit.ccxt, "binanceusdm", lambda *a, **k: pytest.fail("Unexpected Binance client"))

    spec, historical = audit._registered_config(UNIVERSE, FREEZE)
    top = spec["symbols"]
    data_dir = tmp_path / "data"
    report_dir = tmp_path / "reports"
    for store, venue, symbols, first, last in (
        (ParquetStore(data_dir / "binance_hist"), "binance", historical, audit.HIST_START, audit.HIST_END),
        (ParquetStore(data_dir), "bingx", top, audit.IS_WARMUP, audit.FULL_END),
    ):
        ticks = pd.date_range(first, last, freq="4h")
        t = np.arange(len(ticks), dtype=float)
        funding = pd.DataFrame({"timestamp": ticks[ticks.hour % 8 == 0], "funding_rate": 0.0001})
        for i, symbol in enumerate(symbols):
            sign = -1 if i % 2 else 1
            price = (100 + i) * np.exp(sign * 0.001 * t + 0.02 * np.sin(t / 7 + i))
            candles = pd.DataFrame({
                "timestamp": ticks, "open": price, "close": price,
                "high": price * 1.02, "low": price * 0.98, "volume": 1e5,
            })
            store.save_ohlcv(venue, symbol, "4h", candles)
            store.save_funding(venue, symbol, funding)

    snapshot = {"captured_at_utc": "2026-11-29T13:45:00Z", "symbols": {
        symbol: {"step_size": 0.0001, "min_amt": 0.0001, "min_cost_usd": 5, "eff_min_notional_usd": 5,
                 "mid": 100, "bids_base": [[99.95, 1e4]], "asks_base": [[100.05, 1e4]]}
        for symbol in top
    }}
    audit._json_file(report_dir / audit.MICROSTRUCTURE_FILE, snapshot)
    report = audit.run_live_readiness_1a(
        data_dir=data_dir, report_dir=report_dir, universe_path=UNIVERSE, freeze_path=FREEZE,
    )
    assert set(report["scorecard"]) == {"G1", "G2", "G3", "G4"}
    assert report["scorecard"]["G4"]["status"] == "ADVISORY"
    assert len(report["G2"]["grid"]) == 27
    assert {round(row["lookbacks"][-1]) for row in report["G2"]["grid"]} == {270, 360, 450}
    assert report["G1"]["cases"]["taker_1x"]["Full"]["observed_held_settlements"] > 0
    assert report["G3"]["simulated_liquidation_count"] == 0
    assert 0 < len(report["G3"]["worst_wicks"]) <= 5
    for name in ("Top-12", "Top-6"):
        cases = report["G4"]["universes"][name]["capital_cases"]
        assert set(cases) == {"200", "500", "1000"}
        assert cases["1000"]["bingx_l2"]["realized_slippage_bps"] == pytest.approx(5)
        assert cases["1000"]["frozen_slippage"]["realized_slippage_bps"] == pytest.approx(2.5)
    text = (report_dir / "live_readiness_1a.md").read_text(encoding="utf-8")
    assert all(label in text for label in ("G1–G4", "Top-12 / Top-6", "净收益", "机械底线"))
    assert (report_dir / "live_readiness_1a.json").is_file()


def test_public_bingx_probe_normalizes_contract_steps_and_records_l2_depth(monkeypatch):
    import ccxt

    exchange = Mock(precisionMode=ccxt.TICK_SIZE)
    exchange.load_markets.return_value = {audit.BTC: {
        "linear": True, "contractSize": 0.1, "info": {"stepSize": "0.1"},
        "precision": {"amount": 0.1}, "limits": {"amount": {"min": 0.2}, "cost": {"min": 5}},
    }}
    exchange.fetch_tickers.return_value = {audit.BTC: {"last": 100}}
    exchange.fetch_order_book.return_value = {"bids": [[99, 100]], "asks": [[101, 100]], "timestamp": 1000}
    factory = Mock(return_value=exchange)
    monkeypatch.setattr(audit.ccxt, "bingx", factory)
    data = audit.probe_bingx_microstructure((audit.BTC,))["symbols"][audit.BTC]
    assert data["step_size"] == 0.01
    assert data["min_amt"] == 0.02
    assert data["eff_min_notional_usd"] == 5
    assert data["l2_impact_bps"]["300"]["sell"]["slippage_bps"] == pytest.approx(100)
    exchange.fetch_order_book.assert_called_once_with(audit.BTC, limit=20)
    assert "apiKey" not in factory.call_args.args[0]


def test_public_binance_download_retries_and_uses_isolated_namespace(tmp_path, monkeypatch):
    import ccxt

    start = pd.Timestamp("2020-02-15", tz="UTC")
    start_ms = start.value // 1_000_000
    monkeypatch.setattr(audit, "HIST_START", start)
    monkeypatch.setattr(audit, "HIST_END", start + pd.Timedelta(hours=7, minutes=59))
    monkeypatch.setattr(audit.time, "sleep", lambda _: None)
    exchange = Mock()
    exchange.fetch_ohlcv.side_effect = [ccxt.RequestTimeout("test"), [
        [start_ms, 100, 102, 98, 101, 1000], [start_ms + 14_400_000, 101, 102, 98, 101, 1000],
    ]]
    exchange.fetch_funding_rate_history.return_value = [{"timestamp": start_ms + 1, "fundingRate": 0.001}]
    factory = Mock(return_value=exchange)
    monkeypatch.setattr(audit.ccxt, "binanceusdm", factory)
    root = tmp_path / "binance_hist"
    audit.download_binance_history((audit.BTC,), root)
    cached = ParquetStore(root)
    assert len(cached.load_ohlcv("binance", audit.BTC, "4h")) == 2
    assert cached.load_funding("binance", audit.BTC)["timestamp"].tolist() == [start]
    assert exchange.fetch_ohlcv.call_count == 2
    assert [p.name for p in tmp_path.iterdir()] == ["binance_hist"]
    assert "apiKey" not in factory.call_args.args[0]


def test_cli_routes_both_explicit_network_switches(monkeypatch):
    from typer.testing import CliRunner

    from quantcore.ops import cli

    calls = []

    def simulate(**kwargs):
        calls.append(kwargs)
        return {"scorecard": {"G1": {"status": "PASS"}}}

    monkeypatch.setattr(cli, "run_live_readiness_1a", simulate)
    runner = CliRunner()
    for args in ([], ["--download-history", "--probe-bingx-live"]):
        run = runner.invoke(cli.app, ["live-readiness-1a", *args])
        assert run.exit_code == 0, run.output
    assert calls == [
        {"download_history": False, "probe_bingx_live": False},
        {"download_history": True, "probe_bingx_live": True},
    ]
