"""QC-020 tests use synthetic bars, local Parquet fixtures and mock venue rules."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.research import strategy2_bakeoff as common
from quantcore.research import study_s2e_combo as study
from quantcore.strategies.base import BaseStrategy

SYMBOL = "BTC/USDT:USDT"
TIMES = pd.date_range("2023-08-01", periods=12, freq="4h", tz="UTC")


def candle_frame(times, close):
    close = np.asarray(close)
    return pd.DataFrame({
        "timestamp": times, "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": 100.0,
    })


class FixedTargets(BaseStrategy):
    rebalance_every_n_bars = 6

    def __init__(self, weight):
        self.weight = weight
        self.decisions = []

    def compute_targets(self, history, bar_ts):
        self.decisions.append(bar_ts)
        return {SYMBOL: self.weight}


def config():
    return {
        "id": "qc020_fixture",
        "risk": RiskConfig(allow_short=True, min_order_notional_usd=0, max_net_exposure=1.2),
        "costs": VenueCostConfig(funding_rate_8h_default=0.0),
    }


def test_slow_leg_target_is_cached_for_four_fast_updates():
    fast, slow = FixedTargets(0.20), FixedTargets(-0.30)
    allocator = study.NettingPortfolioAllocator(fast, slow)
    ticks = [TIMES[0] + i * study.BAR for i in (0, 6, 12, 18, 24, 30, 36, 42, 48)]
    for i, ts in enumerate(ticks):
        slow.weight = -0.30 if i < 4 else 0.30 if i < 8 else 0
        combined = allocator.compute_targets({}, ts)
        assert combined[SYMBOL] == pytest.approx(0.0 if i < 4 else 0.24 if i < 8 else 0.12)
    assert fast.decisions == ticks
    assert slow.decisions == ticks[::4]


def test_opposing_legs_reduce_real_filled_turnover(tmp_path):
    fast, slow = FixedTargets(0.20), FixedTargets(-0.30)
    prices = {SYMBOL: candle_frame(TIMES, np.linspace(100, 102, len(TIMES)))}
    era = replace(study.ERA_A, warmup=TIMES[0], start=TIMES[0], end=TIMES[-1])
    spec = config()
    allocator = study.NettingPortfolioAllocator(fast, slow)
    run = study.replay(prices, {}, spec, allocator, spec["costs"], era, tmp_path)
    left = study.replay(prices, {}, spec, FixedTargets(0.20), spec["costs"], era, tmp_path, capital=600)
    right = study.replay(prices, {}, spec, FixedTargets(-0.30), spec["costs"], era, tmp_path, capital=400)
    combined = study.stats(run, era.start, era.end)
    separate = study.independent_stats(left, right, era.start, era.end)
    pretrade = study.cancellations(allocator, era.start, era.end)
    assert combined["ann_turnover_x"] == 0 < separate["ann_turnover_x"]
    assert combined["execution_cost_usd"] == 0 < separate["execution_cost_usd"]
    assert pretrade["target_turnover_cancelled_pct"] == pytest.approx(100)


def test_delay_shifts_the_first_execution_by_exactly_four_hours(tmp_path):
    prices = {SYMBOL: candle_frame(TIMES, np.linspace(100, 102, len(TIMES)))}
    era = replace(study.ERA_A, warmup=TIMES[0], start=TIMES[0], end=TIMES[-1])
    spec = config()
    normal = study.replay(prices, {}, spec, FixedTargets(0.20), spec["costs"], era, tmp_path)
    delayed = study.replay(prices, {}, spec, FixedTargets(0.20), spec["costs"], era, tmp_path, delay=True)
    assert delayed.fills.index[0] - normal.fills.index[0] == study.BAR


def test_wick_audit_counts_joint_adverse_prices_as_breach():
    t = TIMES[0]
    universe = {
        "long": {t: (100, 40, 110)},
        "short": {t: (100, 90, 200)},
    }
    account = SimpleNamespace(
        initial=160, equity=pd.Series([160.0], index=[t]),
        snapshots=[SimpleNamespace(timestamp=t, positions={"long": 1, "short": -1},
                                   cash_usd=160, equity_usd=160)],
    )
    audit = study.audit_wicks(account, universe, t, t)
    assert audit["simulated_liquidation_count"] == 1
    assert audit["min_margin_ratio"] == 0
    assert audit["worst_intraday_dd_pct"] == 100
    assert audit["audited_position_bars"] == 1
    universe["short"].clear()
    incomplete = study.audit_wicks(account, universe, t, t)
    assert incomplete["missing_position_bars"] == 1
    assert incomplete["min_margin_ratio"] is None


def test_parquet_pushdown_and_guard(tmp_path, monkeypatch):
    cutoff = study.ERA_A.end
    stamps = [cutoff - pd.Timedelta(seconds=1), cutoff, cutoff + pd.Timedelta(seconds=1)]
    path = tmp_path / "cutoff.parquet"
    pd.DataFrame({"timestamp": stamps}).to_parquet(path)
    assert common._bounded_cache(path, study.ERA_A)["timestamp"].tolist() == stamps[:2]
    with pytest.raises(ValueError, match="request exceeds the hard cutoff"):
        common._bounded_cache(path, replace(study.ERA_A, end=stamps[-1]))
    read = common.pq.read_table

    def unfiltered(path_arg, *, filters):
        assert ("timestamp", "<=", cutoff.to_pydatetime()) in filters
        return read(path_arg)

    monkeypatch.setattr(common.pq, "read_table", unfiltered)
    with pytest.raises(ValueError, match="observation exceeds the hard cutoff"):
        common._bounded_cache(path, study.ERA_A)


def test_synthetic_study_runs_grid_both_eras_and_l2(tmp_path):
    dates = pd.date_range("2023-01-01", periods=460, freq="4h", tz="UTC")
    start, end = dates[370], dates[-1]
    symbols = tuple(f"{i}/USDT:USDT" for i in range(8))
    venues = {"A": study.ERA_A, "B": study.ERA_B}
    eras = {key: replace(era, warmup=dates[0], start=start, end=end) for key, era in venues.items()}
    windows = {key: {"Full": (start, end)} for key in eras}

    def load(era, current):
        stamp = np.arange(len(dates))
        return ({
            symbol: candle_frame(dates, 100 * np.exp((i - 3.5) * 0.0004 * stamp + 0.004 * np.sin(stamp / 3)))
            for i, symbol in enumerate(current)
        }, {symbol: pd.DataFrame({"timestamp": dates[::2], "funding_rate": 0.0}) for symbol in current}, {})

    rule = {"step_size": 0.001, "min_amt": 0.001, "min_cost_usd": 1.0, "eff_min_notional_usd": 1.0,
            "mid": 100, "asks_base": [[100.01, 100]], "bids_base": [[99.99, 100]]}
    rules = dict.fromkeys(symbols[:-1], rule)
    report = study.study(config(), eras, dict.fromkeys(eras, symbols), windows, load, rules, tmp_path,
                         points=(study.BASE_POINT, (36, (84, 180), 0.06)), l2_capitals=(300,))
    assert set(report["s2e"]) == {"A", "B"}
    for era in eras:
        assert len(report["s2e"][era]["grid"]) == 2
        assert len(report["s2e"][era]["leave_one_out"]) == 8
        assert "delay_4h" in report["s2e"][era]["base"]["taker_2x"]
        assert set(report["accounts"][era]["mode_a_l2_300"]) == set(study.MODELS)
        assert report["datasets"][era]["symbols_without_bingx_l2_rules"] == [symbols[-1]]
        assert report["accounts"][era]["mode_a_l2_300"]["solo_1a"]["l2"]["filled_without_snapshot"][symbols[-1]] > 0
        for model in ("combo_1a_s2e_60_40", "combo_s2d_s2e_60_40"):
            real = report["accounts"][era]["taker_1x"][model]
            assert "wick" in real["single_account"]["Full"]
            assert "target_turnover_cancelled_pct" in real["independent_accounts"]["Full"]
            assert set(real["independent_accounts"]["Full"]["wick"]) >= {"fast", "slow", "min_margin_ratio"}
    assert "独立账户本体" in study.render(report)
