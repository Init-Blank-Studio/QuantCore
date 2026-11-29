import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderIntent, OrderSide, VenueCostConfig
from quantcore.data.store import ParquetStore
from quantcore.research import small_capital_1a as qc
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
UNIVERSE = CONFIGS / "universe.yaml"
FREEZE = CONFIGS / "research_freeze.yaml"


def test_bingx_guard_rejects_future_rows_before_replay(tmp_path):
    frame = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-05-31T20:00:00Z", "2025-06-08T00:00:00Z"]),
        "funding_rate": [0.0001, 0.8],
    })
    for prices, funding in (({qc.BTC: frame}, {}), ({}, {qc.BTC: frame})):
        with pytest.raises(ValueError, match="outside"):
            qc.guard_bingx_sample(prices, funding)

    file = tmp_path / "shared.parquet"
    frame.to_parquet(file)
    from quantcore.research.live_readiness_1a import _read_parquet

    filtered = _read_parquet(file, qc.IS_WARMUP, qc.IS_END)
    assert filtered["funding_rate"].tolist() == [0.0001]
    qc.guard_bingx_sample({}, {qc.BTC: filtered})


def _rules(step, effective):
    return {
        "step_size": step, "min_amt": step, "min_cost_usd": effective, "eff_min_notional_usd": effective,
        "mid": 100, "bids_base": [[99.95, 1000.0]], "asks_base": [[100.05, 1000.0]],
    }


def test_dynamic_symbol_minimum_allows_eight_dollar_sol_and_btc_and_blocks_eth():
    sol, eth = "SOL/USDT:USDT", "ETH/USDT:USDT"
    rules = {sol: _rules(0.01, 4), qc.BTC: _rules(0.00001, 6.45), eth: _rules(0.001, 16.54)}
    dynamic = qc.SmallCapitalBroker(VenueCostConfig(), rules, dynamic=True, use_l2=False)
    baseline = qc.SmallCapitalBroker(VenueCostConfig(), rules, dynamic=False, use_l2=False)
    ledger = PortfolioLedger(250)
    timestamp = pd.Timestamp("2025-05-29T08:00:00Z").to_pydatetime()
    for symbol, price, qty in ((sol, 100, 0.08), (qc.BTC, 80_000, 0.0001), (eth, 2000, 0.006)):
        order = OrderIntent(client_order_id=symbol, timestamp=timestamp, symbol=symbol,
                            side=OrderSide.BUY, qty=qty, decision_price=price)
        assert baseline.submit_order(order, ledger, execution_price=price) is None
        fill = dynamic.submit_order(order, ledger, execution_price=price)
        assert (fill is not None) == (symbol != eth)
        if fill is not None:
            assert fill.qty == qty
    assert qc.symbol_min_usd(rules[sol]) == 7
    assert qc.symbol_min_usd(rules[qc.BTC]) == pytest.approx(7.095)
    assert qc.symbol_min_usd(rules[eth]) == pytest.approx(18.194)
    assert [row["reason"] for row in dynamic.attempts] == [None, None, "strategy_min_notional"]


@pytest.mark.parametrize("k", [4, 6])
def test_top_k_keeps_strongest_signed_weights_and_frozen_history(k, monkeypatch):
    wrapper = qc.TopKSlotStrategy(k)
    actual = {"A": -0.4, "B": 0.3, "C": -0.25, "D": 0.2, "E": -0.1, "F": 0.05,
              "G": 0.05, "H": 0.01, "I": -0.02, "J": 0.0, "K": 0.0, "L": 0.0}
    history = dict.fromkeys(actual, object())
    stamp = pd.Timestamp("2025-05-30", tz="UTC")

    def full_signal(frames, timestamp):
        assert frames is history and timestamp == stamp and len(frames) == 12
        return actual

    monkeypatch.setattr(wrapper.base, "compute_targets", full_signal)
    result = wrapper.compute_targets(history, stamp)
    assert set(result) == set(actual)
    assert {s for s, w in result.items() if w} == set("ABCD" if k == 4 else "ABCDEF")
    assert sum(abs(w) for w in result.values()) <= 1.2
    assert max(abs(w) for w in result.values()) <= 0.35
    assert all(result[s] / actual[s] == pytest.approx(result["A"] / actual["A"])
               for s, weight in result.items() if weight)
    assert wrapper.backtest_history_bars == MultiSpeedTSMOMStrategy.backtest_history_bars == 362


def _prices(stamps, idx):
    t = np.arange(len(stamps), dtype=float)
    sign = -1 if idx % 2 else 1
    price = (100 + idx) * np.exp(sign * 0.001 * t + 0.02 * np.sin(t / 7 + idx))
    return pd.DataFrame({"timestamp": stamps, "open": price, "close": price,
                         "high": price * 1.02, "low": price * 0.98, "volume": 100_000.0})


def test_top_k_backtest_prefix_ignores_future_prices(tmp_path):
    spec, _ = qc._registered_config(UNIVERSE, FREEZE)
    stamps = pd.date_range("2023-01-01", periods=390, tz="UTC", freq="4h")
    symbols = spec["symbols"]
    panel = {symbol: _prices(stamps, i) for i, symbol in enumerate(symbols)}
    future = stamps[378]
    modified = {symbol: frame.copy() for symbol, frame in panel.items()}
    for frame in modified.values():
        frame.loc[frame["timestamp"] >= future, ["open", "high", "low", "close"]] *= 2
    outputs = [
        qc._run(data, {}, spec, spec["costs"], stamps[362], stamps[-1], tmp_path,
                strategy=qc.TopKSlotStrategy(4))[0]
        for data in (panel, modified)
    ]
    left, right = [result.snapshots.loc[lambda f: f["timestamp"] < future] for result in outputs]
    pd.testing.assert_frame_equal(left, right, check_exact=True)
    assert any(fill.timestamp < future for fill in outputs[0].ledger.fills)


def test_recommendation_uses_fixed_conditions_then_lexicographic_priority():
    sample, history = {}, {}
    for mode in qc.MODES:
        sample[mode.name] = {
            capital: {"taker_2x": {"sharpe": 1.0}, "maker_reference_gain_bps_annual": 4.0,
                      "bingx_l2": {"sharpe": 0.5, "venue_or_step_rejections": 2,
                                   "tracking_error_pct_annual": 2.0}}
            for capital in ("200", "250", "300")
        }
        history[mode.name] = {"Full": {"sharpe": 0.1}, "2022 Nuclear Bear": {"short_price_pnl_usd": 1}}
    baseline, _, b, c = [mode.name for mode in qc.MODES]
    sample[baseline]["250"]["taker_2x"]["sharpe"] = 0
    sample[b]["250"]["bingx_l2"].update(venue_or_step_rejections=0, tracking_error_pct_annual=9)
    sample[c]["250"]["bingx_l2"].update(sharpe=8, tracking_error_pct_annual=0.1)
    assert qc.rank_modes(sample, history)["recommended_mode"] == b
    history[b]["2022 Nuclear Bear"]["short_price_pnl_usd"] = 0
    assert qc.rank_modes(sample, history)["recommended_mode"] == c


def test_offline_end_to_end_with_two_cached_venues(tmp_path, monkeypatch):
    import ccxt

    monkeypatch.setattr(ccxt, "bingx", lambda *a, **k: pytest.fail("BingX network client was created"))
    monkeypatch.setattr(ccxt, "binanceusdm", lambda *a, **k: pytest.fail("Binance network client was created"))
    monkeypatch.setattr(qc, "IS_START", pd.Timestamp("2023-03-03", tz="UTC"))
    monkeypatch.setattr(qc, "IS_END", pd.Timestamp("2023-03-13T23:59:59Z"))
    monkeypatch.setattr(qc, "HIST_START", pd.Timestamp("2021-10-01", tz="UTC"))
    monkeypatch.setattr(qc, "HIST_TRADE", pd.Timestamp("2021-12-15", tz="UTC"))
    monkeypatch.setattr(qc, "HIST_END", pd.Timestamp("2022-01-13T23:59:59Z"))
    monkeypatch.setattr(qc, "HIST_WINDOWS", {
        "Full": (qc.HIST_TRADE, qc.HIST_END),
        "2022 Nuclear Bear": (pd.Timestamp("2022-01-01", tz="UTC"), qc.HIST_END),
    })
    spec, historical_symbols = qc._registered_config(UNIVERSE, FREEZE)
    originals = {path: path.read_bytes() for path in CONFIGS.glob("paper_preregistration*.yaml")}
    data, reports = tmp_path / "data", tmp_path / "reports"
    for store, venue, symbols, first, end in (
        (ParquetStore(data), "bingx", spec["symbols"], qc.IS_WARMUP, qc.IS_END),
        (ParquetStore(data / "binance_hist"), "binance", historical_symbols, qc.HIST_START, qc.HIST_END),
    ):
        ticks = pd.date_range(first, end, freq="4h")
        funding = pd.DataFrame({"timestamp": ticks[ticks.hour % 8 == 0], "funding_rate": 0.0001})
        for i, symbol in enumerate(symbols):
            store.save_ohlcv(venue, symbol, "4h", _prices(ticks, i))
            store.save_funding(venue, symbol, funding)
    qc._json_file(reports / qc.MICROSTRUCTURE_FILE, {
        "captured_at_utc": "2026-11-29T14:00Z",
        "symbols": {symbol: _rules(0.0001, 2) for symbol in spec["symbols"]},
    })
    report = qc.run_small_capital_1a(
        universe_path=UNIVERSE, freeze_path=FREEZE, data_dir=data, report_dir=reports,
    )
    assert all(path.read_bytes() == initial for path, initial in originals.items())
    assert report["fingerprint"] == qc.FINGERPRINT
    assert set(report["bingx_is"]["modes"]) == {mode.name for mode in qc.MODES}
    for capacities in report["bingx_is"]["modes"].values():
        assert set(capacities) == {"200", "250", "300"}
        for cases in capacities.values():
            assert set(cases) == {*qc.COST_CASES, "maker_reference_gain_bps_annual"}
            assert cases["bingx_l2"]["tracking_error_pct_annual"] >= 0
            assert cases["maker_reference_gain_bps_annual"] == pytest.approx(
                100 * (cases["maker_reference"]["cagr_pct"] - cases["bingx_l2"]["cagr_pct"])
            )
    assert set(report["binance_historical"]["modes"]) == {mode.name for mode in qc.MODES}
    for windows in report["binance_historical"]["modes"].values():
        assert set(windows) == {"Full", "2022 Nuclear Bear"}
    assert report["binance_historical"]["symbols_without_bingx_rules"]
    body = (reports / "small_capital_1a.md").read_text(encoding="utf-8")
    assert all(section in body for section in ("BingX 样本内", "Binance 历史体制", "Maker 年化参考增益", "固定排序"))
    assert json.loads((reports / "small_capital_1a.json").read_text(encoding="utf-8")) == report


def test_top_k_gross_cap_binds_independently_of_single_asset_cap(monkeypatch):
    wrapped = qc.TopKSlotStrategy(6)
    raw = {str(i): 0.3 for i in range(12)}
    monkeypatch.setattr(wrapped.base, "compute_targets", lambda history, ts: raw)
    weights = wrapped.compute_targets({}, pd.Timestamp("2025-05-30", tz="UTC"))
    assert sum(abs(weight) for weight in weights.values()) <= 1.2
    assert sum(abs(weight) for weight in weights.values()) == pytest.approx(1.2)
    assert max(weights.values()) < 0.35


def test_cli_calls_only_the_offline_entrypoint(monkeypatch):
    from typer.testing import CliRunner

    from quantcore.ops import cli

    monkeypatch.setattr(cli, "run_small_capital_1a", lambda: {
        "recommendation": {"recommended_mode": "mode_b_top6_slots"},
    })
    result = CliRunner().invoke(cli.app, ["small-capital-1a"])
    assert result.exit_code == 0, result.output
    assert "mode_b_top6_slots" in result.output
