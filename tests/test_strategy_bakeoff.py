"""Mechanical causal and governance checks for QC-009."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.data import binance_funding_proxy
from quantcore.data.store import ParquetStore
from quantcore.engine.runner import PortfolioEngine
from quantcore.execution.simulated import SimulatedBroker
from quantcore.research import strategy_bakeoff
from quantcore.research.strategy_bakeoff import (
    FAMILY, IS_CUTOFF, IS_START, MAIN_FAMILY, S3_START,
    _risk_parity_returns, _select_legs, load_in_sample_panel, run_strategy_bakeoff,
)
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.funding_carry_spot_perp import LegCosts, SpotPerpCarryModel
from quantcore.strategies.funding_carry_xsec import BTC_SWAP, FundingCarryCrossSectionStrategy, SettledFunding
from quantcore.strategies.residual_momentum_btc import BTCResidualMomentumStrategy


SYMBOLS = (BTC_SWAP, *(f"{name}/USDT:USDT" for name in ("ETH", "SOL", "BNB", "XRP", "ADA", "LINK")))


def _ohlcv(index: pd.DatetimeIndex, prices: np.ndarray) -> pd.DataFrame:
    opens = np.r_[prices[0], prices[:-1]]
    return pd.DataFrame({
        "timestamp": index, "open": opens, "high": np.maximum(opens, prices),
        "low": np.minimum(opens, prices), "close": prices, "volume": 1.0,
    })


def _panel(start: str, end: str) -> dict[str, pd.DataFrame]:
    index = pd.date_range(start, end, freq="4h", tz="UTC")
    rng = np.random.default_rng(129)
    market = rng.normal(0.0001, 0.009, size=len(index))
    return {
        symbol: _ohlcv(
            index, 100 * np.exp(np.cumsum(
                market * (1.0 + i * 0.05)
                + (rng.normal(i * 0.00005, 0.004, size=len(index)) if i else 0.0)
            )),
        )
        for i, symbol in enumerate(SYMBOLS)
    }


def _funding(start: str, end: str) -> dict[str, pd.DataFrame]:
    dates = pd.date_range(start, end, freq="8h", tz="UTC")
    return {
        symbol: pd.DataFrame({"timestamp": dates, "funding_rate": -0.0001 + i * 0.00006})
        for i, symbol in enumerate(SYMBOLS)
    }


class _FixedStrategy(BaseStrategy):
    def compute_targets(self, history, bar_ts):
        return {BTC_SWAP: 0.20}


def test_funding_settles_held_quantity_at_open_before_new_orders(tmp_path):
    engine = PortfolioEngine(
        run_id="funding_clock", strategy=_FixedStrategy(), workspace_root=tmp_path,
        risk_config=RiskConfig(rebalance_deadband_weight=0, min_order_notional_usd=0),
        broker=SimulatedBroker(VenueCostConfig(taker_fee=0, slippage_bps=0)),
        is_swap=True,
    )
    engine.pending_targets = {BTC_SWAP: 0.20}

    def step(hour, opening, closing):
        engine.step_bar(
            bar_ts=pd.Timestamp(f"2024-01-01T{hour:02}:00:00Z"),
            open_prices={BTC_SWAP: opening}, close_prices={BTC_SWAP: closing},
            causal_history={}, funding_rates={BTC_SWAP: 0.001}, estimated_funding_symbols={BTC_SWAP},
        )

    step(8, 100, 100)
    assert engine.ledger.position_qty(BTC_SWAP) > 0
    assert engine.ledger.total_funding_usd == 0.0
    assert engine.funding_fallback == {}
    step(12, 100, 100)
    assert engine.ledger.total_funding_usd == 0.0
    carried_qty = engine.ledger.position_qty(BTC_SWAP)
    engine.pending_targets = {BTC_SWAP: 0.0}
    step(16, 110, 130)
    assert engine.ledger.position_qty(BTC_SWAP) == 0.0
    assert engine.ledger.total_funding_usd == -(carried_qty * 110 * 0.001)
    assert engine.funding_fallback[BTC_SWAP]["cashflow_usd"] == engine.ledger.total_funding_usd


def test_sample_guard_rejects_future_ohlcv_and_funding():
    future = pd.DatetimeIndex(["2025-06-08T00:00:00Z"])
    guarded = _panel("2025-05-30", "2025-05-31")
    poisoned = {**guarded, BTC_SWAP: _ohlcv(future, np.array([100.0]))}
    future_rate = {BTC_SWAP: pd.DataFrame({"timestamp": future, "funding_rate": 0.01})}
    with pytest.raises(ValueError, match="cutoff"):
        load_in_sample_panel(ohlcv=poisoned)
    with pytest.raises(ValueError, match="cutoff"):
        load_in_sample_panel(ohlcv=guarded, proxy_funding=future_rate)
    with pytest.raises(ValueError, match="cutoff"):
        load_in_sample_panel(ohlcv=guarded, bingx_funding=future_rate)


def test_local_cache_predicate_cuts_shared_parquet_before_validation(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/universe.yaml").write_text(f'top12_swap: ["{BTC_SWAP}"]\n', encoding="utf-8")
    store = ParquetStore(tmp_path / "data")
    dates = pd.DatetimeIndex(["2025-05-31T16:00:00Z", "2025-06-08T00:00:00Z"])
    store.save_ohlcv("bingx", BTC_SWAP, "4h", _ohlcv(dates, np.array([100.0, 110.0])))
    rates = pd.DataFrame({"timestamp": dates, "funding_rate": [0.0001, 0.9]})
    store.save_funding("bingx", BTC_SWAP, rates)
    store.save_funding("binance_proxy", BTC_SWAP, rates)
    panel = load_in_sample_panel(tmp_path)
    assert panel.ohlcv[BTC_SWAP]["timestamp"].tolist() == [dates[0]]
    assert panel.bingx_funding[BTC_SWAP]["timestamp"].tolist() == [dates[0]]
    assert panel.proxy_funding[BTC_SWAP]["timestamp"].tolist() == [dates[0]]


def test_binance_download_caps_pages_and_keeps_independent_cache(tmp_path, monkeypatch):
    june = pd.Timestamp("2023-06-01T00:00:00Z").value // 1_000_000
    cutoff = IS_CUTOFF.value // 1_000_000
    calls = []

    class PublicExchange:
        def fetch_funding_rate_history(self, symbol, *, since, limit, params):
            calls.append((symbol, since, limit, params["endTime"]))
            if since == june:
                return [{"timestamp": june + 1, "fundingRate": 0.0002}]
            return [
                {"timestamp": june + 8 * 3_600_000, "fundingRate": 0.0003},
                {"timestamp": cutoff + 1, "fundingRate": 999},
            ]

    monkeypatch.setattr(binance_funding_proxy.ccxt, "binance", lambda config: PublicExchange())
    assert binance_funding_proxy.download_binance_funding_proxy([BTC_SWAP], data_root=tmp_path) == {BTC_SWAP: 2}
    assert [call[1] for call in calls] == [june, june + 2]
    assert all(call[3] == cutoff for call in calls)
    store = ParquetStore(tmp_path)
    assert not store.funding_path("bingx", BTC_SWAP).exists()
    clean = binance_funding_proxy.load_binance_funding_proxy(store, BTC_SWAP)
    assert clean["timestamp"].iloc[0] == pd.Timestamp("2023-06-01T00:00:00Z")
    assert clean["funding_rate"].tolist() == [0.0002, 0.0003]


def test_residual_beta_and_signal_are_bitwise_invariant_to_future_prices():
    prices = _panel("2024-01-01", "2024-04-01")
    t = pd.Timestamp("2024-03-15T00:00:00Z")
    tampered = {symbol: frame.copy() for symbol, frame in prices.items()}
    for i, frame in enumerate(tampered.values(), start=1):
        future = frame["timestamp"] >= t
        frame.loc[future, ["open", "high", "low", "close"]] *= 3 * i
    expected = BTCResidualMomentumStrategy(prices).signals_at_open(t)
    actual = BTCResidualMomentumStrategy(tampered).signals_at_open(t)
    assert len(expected) == len(SYMBOLS) - 1
    assert actual.keys() == expected.keys()
    assert np.asarray(list(actual.values())).tobytes() == np.asarray(list(expected.values())).tobytes()

    returns = pd.DataFrame({
        s: frame.set_index("timestamp")["close"].pct_change(fill_method=None)
        for s, frame in prices.items()
    })
    estimation = returns.loc[returns.index < t].tail(180)
    for symbol, (beta, _, _) in expected.items():
        assert beta == pytest.approx(estimation[symbol].cov(estimation[BTC_SWAP]) / estimation[BTC_SWAP].var())


def test_funding_carry_signal_excludes_current_and_future_settlements():
    t = pd.Timestamp("2024-03-15T08:00:00Z")
    funding = _funding("2024-03-13", "2024-03-17")
    history = {symbol: frame.loc[frame["timestamp"] < t] for symbol, frame in _panel("2024-02-01", "2024-03-17").items()}
    tampered = {symbol: frame.copy() for symbol, frame in funding.items()}
    for i, frame in enumerate(tampered.values(), start=1):
        frame.loc[frame["timestamp"] >= t, "funding_rate"] = 100 * i
    first = FundingCarryCrossSectionStrategy(SettledFunding(funding))
    second = FundingCarryCrossSectionStrategy(SettledFunding(tampered))
    expected = first.targets_at_open(history, t)
    actual = second.targets_at_open(history, t)
    assert any(weight > 0 for weight in expected.values())
    assert any(weight < 0 for weight in expected.values())
    assert actual.keys() == expected.keys()
    assert np.asarray(list(actual.values())).tobytes() == np.asarray(list(expected.values())).tobytes()
    assert first.compute_targets(history, t - pd.Timedelta(hours=4)) == expected


def test_paired_carry_cancels_price_pnl_and_charges_both_round_trip_legs():
    symbol = BTC_SWAP
    timestamps = pd.date_range("2024-01-01T08:00:00Z", periods=3, freq="4h")
    frame = _ohlcv(timestamps, np.array([100.0, 200.0, 300.0]))
    rates = pd.date_range("2023-12-31T08:00:00Z", "2024-01-01T16:00:00Z", freq="8h")
    settled = SettledFunding({symbol: pd.DataFrame({"timestamp": rates, "funding_rate": 0.001})})
    model = SpotPerpCarryModel(settled)
    spot, perp = LegCosts(10, 5), LegCosts(5, 2.5)
    result = model.run(
        {symbol: frame}, start=timestamps[0], end=timestamps[-1], initial_equity=1000,
        spot_cost=spot, perp_cost=perp,
    )
    assert result["funding_usd"].tolist() == [0.0, 0.0, 1.0]
    assert result["fills"].tolist() == [2, 0, 2]
    assert (result["net_exposure"] == 0.0).all()
    costs = (
        spot.execution_cost(5, 100) + perp.execution_cost(-5, 100)
        + spot.execution_cost(-5, 300) + perp.execution_cost(5, 300)
    )
    assert result["equity_usd"].iloc[-1] == pytest.approx(1001 - costs)


def test_split_selection_and_risk_parity_weights_do_not_see_evaluation_day():
    index = pd.date_range(IS_START, IS_CUTOFF.floor("D"), freq="D")
    rng = np.random.default_rng(10)
    returns = pd.DataFrame(
        rng.normal(0.002, 0.003, (len(index), len(FAMILY))), index=index, columns=list(FAMILY),
    )
    changed = returns.copy()
    changed.loc[S3_START:] *= -200
    legs, criteria = _select_legs(returns, returns * 0.9)
    assert len(legs) in (2, 3)
    assert len({FAMILY[name] for name in legs}) == len(legs)
    assert _select_legs(changed, changed * 0.9) == (legs, criteria)
    assert "funding_carry_spot_perp" not in criteria["eligibility"]
    gated, gated_criteria = _select_legs(returns, returns * 0.9, training_carry_net=0.0)
    assert "funding_carry_xsec" not in gated
    assert not gated_criteria["eligibility"]["funding_carry_xsec"]["eligible"]
    _, weights = _risk_parity_returns(returns, legs)
    _, new_weights = _risk_parity_returns(changed, legs)
    assert weights.loc[S3_START].sum() == pytest.approx(1.0)
    pd.testing.assert_series_equal(weights.loc[S3_START], new_weights.loc[S3_START], check_exact=True)


def test_bakeoff_end_to_end_with_synthetic_panel(tmp_path, monkeypatch):
    registry = tmp_path / "experiments/trials.jsonl"
    registry.parent.mkdir()
    historical = ["a" * 64, "b" * 64, "a" * 64]
    registry.write_text("".join(json.dumps({"config_hash": key}) + "\n" for key in historical), encoding="utf-8")
    calls = []
    actual_dsr = strategy_bakeoff.deflated_sharpe_ratio

    def observe_dsr(returns, sharpes, count):
        calls.append((len(returns), sharpes, count))
        return actual_dsr(returns, sharpes, count)

    monkeypatch.setattr(strategy_bakeoff, "deflated_sharpe_ratio", observe_dsr)
    report = run_strategy_bakeoff(
        tmp_path, ohlcv=_panel("2023-05-01", "2025-05-31 20:00"),
        proxy_funding=_funding("2023-06-01", "2025-05-31 16:00"),
    )
    assert report["data"]["warmup_fills"] == 0
    assert report["data"]["bingx_funding"]["observed_slots"] == 0
    assert report["data"]["bingx_funding"]["fallback_pct"] == 100.0
    assert len(report["tier3a_attribution"]) == 4
    assert all(row["costs"]["taker_1x"]["IS"]["fills"] > 0 for row in report["tier3a_attribution"][:2])
    candidates = {row["strategy"]: row for row in report["family_subsamples"]}
    assert set(candidates) == set(MAIN_FAMILY)
    assert candidates["tsmom_multispeed"]["costs"]["taker_1x"]["IS"]["fills"] > 0
    paired = report["paired_carry_mechanism"]
    assert paired["strategy"] == "funding_carry_spot_perp"
    assert paired["costs"]["taker_1x"]["IS"]["fills"] > 0
    assert paired["costs"]["taker_1x"]["IS"]["price_pnl_usd"] == pytest.approx(0.0, abs=1e-8)

    eligible = {}
    for row in [*report["tier3a_attribution"], *report["family_subsamples"]]:
        assert set(row["costs"]) == {"taker_1x", "taker_2x", "maker_reference"}
        full = row["costs"]["taker_1x"]["IS"]
        if full["fills"]:
            eligible[row["strategy"]] = full["sharpe"]
        else:
            assert full["dsr"] is None
        for case in row["costs"].values():
            for part in ("IS", "S1", "S2", "S3"):
                result = case[part]
                assert result["days"] > 0
                assert result["price_pnl_usd"] + result["funding_usd"] - result["execution_cost_usd"] == pytest.approx(
                    result["net_pnl_usd"], abs=1e-9,
                )
                assert result["long_price_pnl_usd"] + result["short_price_pnl_usd"] == pytest.approx(
                    result["price_pnl_usd"], abs=1e-8,
                )
                assert 0 <= result["long_position_bar_pct"] <= 100
                assert 0 <= result["short_position_bar_pct"] <= 100

    assert set(report["dsr_pool"]) == set(eligible)
    assert "tier3a_meanrev" not in report["dsr_pool"]
    assert report["n_current_comparable_strategies"] == len(eligible)
    assert report["cumulative_n_trials"] == len(eligible) + 2
    assert all(count == report["cumulative_n_trials"] for _, _, count in calls)
    assert calls and all(
        sorted(sharpes) == sorted(eligible.values()) for days, sharpes, _ in calls if days > 300
    )

    carry = candidates["funding_carry_xsec"]
    carry_is = carry["costs"]["taker_1x"]["IS"]
    assert carry["carry_net_after_cost_usd"] == carry_is["funding_usd"] - carry_is["execution_cost_usd"]
    assert carry["carry_mechanism_valid"] == (carry["carry_net_after_cost_usd"] > 0)
    assert carry["passes"] == (carry["performance_passes"] and carry["carry_mechanism_valid"])

    assert set(report["benchmarks"]) == {"benchmark_btc_bh", "benchmark_top12_ew"}
    for benchmark in report["benchmarks"].values():
        assert set(benchmark) == {"IS", "S1", "S2", "S3"}
        assert all(row["days"] and row["sharpe"] is not None for row in benchmark.values())
    proxy = report["tsmom_multispeed_binance_funding"]
    assert proxy["held_settlements"]["observed_held_settlements"] > 0
    assert proxy["bingx"]["funding_usd"] != proxy["binance_proxy"]["funding_usd"]

    checks = report["robustness_checks"]
    loo = checks["leave_one_out"]
    assert {row["excluded_symbol"] for row in loo} == set(SYMBOLS)
    assert loo[0] == checks["largest_price_contributor_excluded"]
    contributions = [row["baseline_symbol_price_pnl_usd"] for row in loo]
    assert contributions == sorted(contributions, reverse=True)
    assert sum(contributions) == pytest.approx(carry_is["price_pnl_usd"], abs=1e-8)
    trimmed = checks["without_best_10_days"]
    assert set(trimmed) == {"tsmom_multispeed", "funding_carry_xsec"}
    assert all(len(row["excluded_utc_days"]) == 10 for row in trimmed.values())
    assert [row["rebalance_every_n_bars"] for row in checks["rebalance_cadence"]] == [6, 12, 24]
    assert checks["rebalance_cadence"][1]["net_return_pct"] == carry_is["return_pct"]

    assert len(report["turnover_sensitivity"]) == 27
    assert all({"cost_pct_of_gross_pnl", "execution_cost_usd", "net_return_pct"} <= row.keys()
               for row in report["turnover_sensitivity"])
    assert set(report["daily_return_correlation"]) == set(MAIN_FAMILY)
    combo = report["split_is_risk_parity"]
    assert set(combo["training"]["eligibility"]) == set(MAIN_FAMILY)
    assert set(combo["selected_legs"]) <= set(MAIN_FAMILY)
    assert set(combo["S3"]) == {"taker_1x", "taker_2x", "maker_reference"}
    for case in combo["S3"].values():
        assert set(case["average_weights"]) == set(MAIN_FAMILY)
        if not combo["selected_legs"]:
            assert case["combined"] is None
            assert case["unallocated_days"] == carry["costs"]["taker_1x"]["S3"]["days"]
            assert sum(case["average_weights"].values()) == 0.0
    entries = [json.loads(line) for line in registry.read_text(encoding="utf-8").splitlines()][len(historical):]
    assert len(entries) == len({entry["config_hash"] for entry in entries}) == report["n_strategy_trials"]
    assert all(entry["metadata"]["split"] == "is_bakeoff" for entry in entries)
    assert {entry["metadata"]["tier_id"] for entry in entries} == set(eligible)
    md = (tmp_path / "reports/strategy_bakeoff.md").read_text(encoding="utf-8")
    assert all(f"## {idx}." in md for idx in range(1, 8))
    assert all(text in md for text in ("累计去重试验总数", "未分配天数", "平均权重", "多头价格盈亏", "2B 零基差"))
    assert json.loads((tmp_path / "reports/strategy_bakeoff.json").read_text(encoding="utf-8")) == report
