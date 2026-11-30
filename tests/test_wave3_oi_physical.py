"""QC-031 local fixtures for physical amounts, margin, OI probes and fallback."""

import json
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderSide, RiskConfig, VenueCostConfig
from quantcore.data.derivatives_feed import PublicClient
from quantcore.research import wave3_oi_physical as qc

BTC, ETH = "BTC/USDT:USDT", "ETH/USDT:USDT"
RULE = {"step_size": 0.02, "min_amt": 0.02, "min_cost_usd": 2.0, "taker_fee": 0.0005}


def test_current_contract_rules_and_historical_dynamic_mode_a():
    rows = [{"symbol": "BTC-USDT", "quantityPrecision": "3", "tradeMinQuantity": "0.001",
             "tradeMinUSDT": "2", "takerFeeRate": "0.0005", "apiStateOpen": True, "apiStateClose": "true"}]
    parsed = qc.contract_rules(rows, [BTC])
    assert parsed[BTC] == {"step_size": 0.001, "min_amt": 0.001, "min_cost_usd": 2, "taker_fee": 0.0005}
    assert qc.symbol_min_usd(qc.dynamic_rules(parsed[BTC], 80_000)) == 88
    assert qc.symbol_min_usd(qc.dynamic_rules(parsed[BTC], 5_000)) == 7
    broker = qc.PhysicalBroker(VenueCostConfig(), {BTC: RULE})
    assert broker._prepare_order(SimpleNamespace(qty=0.069, symbol=BTC), 100)[1] == "strategy_min_notional"
    assert broker._prepare_order(SimpleNamespace(qty=0.079, symbol=BTC), 100)[1] == "strategy_min_after_rounding"
    assert broker._prepare_order(SimpleNamespace(qty=0.089, symbol=BTC), 100) == (0.08, None)


def test_same_bar_wick_marks_both_directions_and_reconstructs_unrealized_pnl():
    stamp = qc.FULL_START
    ledger = PortfolioLedger(200)
    for symbol, side in ((BTC, OrderSide.BUY), (ETH, OrderSide.SELL)):
        ledger.apply_fill(client_order_id=symbol, venue_order_id=symbol, timestamp=stamp, symbol=symbol,
                          side=side, qty=1, decision_price=100, fill_price=100, fee_usd=0)
    ledger.mark_to_market(stamp, {BTC: 100, ETH: 100}, halted=False)
    candles = {BTC: {stamp: (100, 40, 105)}, ETH: {stamp: (100, 95, 260)}}
    case = SimpleNamespace(ledger=ledger)
    audit = qc.wick_audit(case, candles, 200)
    assert audit["simulated_liquidation_count"] == 1
    assert audit["worst_unrealized_pnl_usd"] == -220
    assert audit["worst_change_from_open_usd"] == -220
    assert audit["min_margin_ratio"] == pytest.approx(-20 / 300)
    assert audit["worst_intraday_dd_pct"] == pytest.approx(110)
    assert qc.wick_audit(case, {BTC: candles[BTC], ETH: {}}, 200)["missing_position_bars"] == 1


def test_overlay_diagnostic_compares_isolated_change_to_real_merged_intent():
    t = qc.FULL_START
    candles = {BTC: {t + qc.BAR: (100, 95, 105)}}
    snaps = [SimpleNamespace(timestamp=t, equity_usd=300),
             SimpleNamespace(timestamp=t + qc.BAR, equity_usd=300)]
    attempts = [{"timestamp": t + qc.BAR, "symbol": BTC, "reason": None}]
    result = qc.overlay_diagnostic([(t, BTC, 0.02)], snaps, candles, {BTC: RULE}, attempts)
    assert result["isolated_changes_below_7_usd"] == result["isolated_changes_blocked"] == 1
    assert result["merged_intent_accepted"] == 1


def test_outage_clears_cached_overlay_and_restores_exact_fast_weights():
    t = qc.FULL_START
    slots = [t + i * qc.BAR for i in (0, 6, 12, 18, 24)]
    health = dict(zip(slots, (True, True, False, True, True), strict=True))
    model = qc.TracedBlend({}, availability=health)
    model.fast = SimpleNamespace(compute_targets=lambda *args: {BTC: 0.20, ETH: -0.10})
    model.slow = SimpleNamespace(rebalance_every_n_bars=12, compute_targets=lambda *args: {BTC: -0.20})
    first, cached, outage, waiting, restored = [model.compute_targets({}, ts) for ts in slots]
    assert first[BTC] == pytest.approx(0.14)
    assert first == cached == restored
    assert outage == waiting == {BTC: 0.20, ETH: -0.10}


def test_public_probe_uses_seven_day_grid_and_never_exports_quotes():
    now = pd.Timestamp("2026-11-30T16:27:00Z")
    grid = qc.session_window(now)
    assert len(grid) == 42
    routes = []

    def fixture(request):
        routes.append(request.url.path)
        assert request.method == "GET"
        assert not request.headers.get("X-BX-APIKEY")
        if request.url.path.endswith("openInterestHist") and request.url.host == "fapi.binance.com":
            rows = [{"symbol": "BTCUSDT", "timestamp": ts.value // 1_000_000, "sumOpenInterest": 91882758 + i}
                    for i, ts in enumerate(grid)]
            assert request.url.params["limit"] == "42"
            return httpx.Response(200, json=rows)
        code = 100400 if request.url.path.endswith("Hist") else 0
        return httpx.Response(200, json={"code": code, "data": {"symbol": "BTC-USDT",
                              "openInterest": "999927371717", "time": now.value // 1_000_000}})

    with httpx.Client(transport=httpx.MockTransport(fixture)) as client:
        result = qc.capability(PublicClient(client, pace=0), [BTC], now)
    assert routes.count(qc.BINGX_OI) == 2
    assert result["binance_complete_count"] == result["bingx_snapshot_count"] == 1
    assert result["symbols"][BTC]["cross_venue_growth_pearson"] is None
    assert result["bingx_history_complete_count"] == 0
    assert "999927371717" not in json.dumps(result) and "91882758" not in json.dumps(result)


def test_aligned_growth_uses_only_valid_matching_grid_points():
    grid = qc.session_window(pd.Timestamp("2026-11-30T16:00:00Z"))[:5]
    rows = [{"symbol": "BTCUSDT", "timestamp": t.value // 1_000_000, "value": v}
            for t, v in zip(grid, [100, 102, 110, 105, 121])]
    left = qc.parse_oi_history(rows, grid, "BTCUSDT", time_field="timestamp", value_field="value")
    right = (left * 2).copy()
    right.iloc[2] = np.nan
    n, corr = qc.paired_growth_correlation(left, right)
    assert n == 2 and corr == pytest.approx(1.0)


def test_gate_rejects_missing_margin_data_and_can_gate_on_capital():
    safe = {"simulated_liquidation_count": 0, "missing_position_bars": 0, "audited_position_bars": 5}
    base = {"return_pct": 5, "sharpe": 1, "max_drawdown_pct": 12, "wick": safe}
    good = {**base, "return_pct": 7, "sharpe": 1.2, "max_drawdown_pct": 9}
    row = lambda m: {tier: {qc.BASE: base, qc.BLEND: m} for tier in ("taker_1x", "taker_2x")}
    cases = {"300": row(base), "500": row(good)}
    assert qc.grade(cases, {"binance_complete_count": 12}, 12)["verdict"] == "CAPITAL_GATED"
    assert qc.grade(cases, {"binance_complete_count": 11}, 12)["verdict"] == "FAIL"
    cases["500"] = row({**good, "wick": {**safe, "missing_position_bars": 1}})
    audit = qc.grade(cases, {"binance_complete_count": 12}, 12)
    assert audit["verdict"] == "FAIL" and audit["execution_passing_capitals_usd"] == [500]


def test_replay_uses_local_frames_and_refuses_frozen_oos(tmp_path):
    index = pd.date_range("2021-10-01", periods=595, freq="4h", tz="UTC")
    t = np.arange(len(index))
    symbols = (BTC, ETH)
    frames = {k: {} for k in ("spot", "perp", "funding", "oi")}
    for i, symbol in enumerate(symbols):
        price = 100 * np.exp(0.001 * t + (i + 1) * 0.003 * np.sin(t / 4))
        bar = pd.DataFrame({"timestamp": index, "open": price, "high": price * 1.01, "low": price * 0.99,
                            "close": price, "volume": 100., "quote_volume": 100 * price, "taker_buy_volume": 50.})
        frames["perp"][symbol] = bar
        frames["spot"][symbol] = bar.assign(close=price * (1 + 0.01 * np.sin(t / 10)))
        frames["funding"][symbol] = pd.DataFrame({"timestamp": index[::2], "funding_rate": 0.0001})
        frames["oi"][symbol] = pd.DataFrame({"timestamp": index, "open_interest": 100 + np.sin(t),
                                             "open_interest_quote": 1e5, "long_short_ratio": 1.})
    spec = {"id": "test031", "symbols": symbols, "costs": VenueCostConfig(),
            "risk": RiskConfig(allow_short=True)}
    rules = dict.fromkeys(symbols, RULE)
    start = pd.Timestamp("2022-01-01T00:00:00Z")
    result, trials = qc.replay_grid(frames, spec, rules, start, index[-1], tmp_path, (300,))
    assert len(trials) == 4
    for tier in result["300"].values():
        for row in tier.values():
            assert row["attempts"] == row["fill_count"] + sum(row["skip_reasons"].values())
            assert row["wick"]["simulated_liquidation_count"] == 0
    with pytest.raises(ValueError, match="frozen full-history"):
        qc.replay_grid(frames, spec, rules, start, qc.LAST_BAR + qc.BAR, tmp_path, (300,))
