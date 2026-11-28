"""Mechanical proof of zero lookahead bias: mutating future bars (> t) changes nothing at <= t."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.engine.runner import PortfolioEngine
from quantcore.execution.simulated import SimulatedBroker
from quantcore.strategies.cross_momentum import CrossSectionalMomentumStrategy
from quantcore.strategies.mean_reversion import PortfolioAllocator, RegimeMeanReversionStrategy
from quantcore.strategies.trend_vol_target import TrendVolTargetStrategy


def _make_synthetic_ohlcv(n: int = 320, seed: int = 7, drift: float = 0.0005) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    rets = rng.normal(drift, 0.015, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = 100.0
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.004, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.004, size=n)))
    vol = rng.uniform(1000.0, 5000.0, size=n)
    return pd.DataFrame(
        {"timestamp": ts, "open": open_, "high": high, "low": low, "close": close, "volume": vol}
    )


def _make_strategy() -> PortfolioAllocator:
    return PortfolioAllocator(
        [
            (TrendVolTargetStrategy(lookbacks=(12, 24, 48), vol_lookback=24, allow_short=True), 0.45),
            (CrossSectionalMomentumStrategy(fast_lookback=18, slow_lookback=48, top_k=2, bottom_k=1, allow_short=True), 0.40),
            (RegimeMeanReversionStrategy(regime_ema_bars=60, z_lookback=18, entry_z=1.5, allow_short=True), 0.15),
        ]
    )


def test_mutating_future_bars_produces_bit_identical_prefix() -> None:
    base_data = {
        "BTC/USDT:USDT": _make_synthetic_ohlcv(320, seed=11, drift=0.0008),
        "ETH/USDT:USDT": _make_synthetic_ohlcv(320, seed=22, drift=0.0003),
        "SOL/USDT:USDT": _make_synthetic_ohlcv(320, seed=33, drift=-0.0002),
    }

    # Wildly corrupt ALL bars strictly after index 220 (10x spikes and 90% crashes)
    split_idx = 220
    mutated_data = {}
    for sym, df in base_data.items():
        m = df.copy()
        m.loc[split_idx + 1 :, ["open", "high", "low", "close"]] *= 9.5
        mutated_data[sym] = m

    split_ts = base_data["BTC/USDT:USDT"]["timestamp"].iloc[split_idx]
    risk = RiskConfig(allow_short=True, max_gross_exposure=1.5, min_order_notional_usd=10.0)
    costs = VenueCostConfig()

    eng_a = PortfolioEngine(
        run_id="lookahead_a",
        strategy=_make_strategy(),
        risk_config=risk,
        broker=SimulatedBroker(costs),
        is_swap=True,
    )
    eng_b = PortfolioEngine(
        run_id="lookahead_b",
        strategy=_make_strategy(),
        risk_config=risk,
        broker=SimulatedBroker(costs),
        is_swap=True,
    )

    res_a = eng_a.run_backtest(base_data, warmup_bars=100)
    res_b = eng_b.run_backtest(mutated_data, warmup_bars=100)

    pref_a = res_a.snapshots[res_a.snapshots["timestamp"] <= split_ts].reset_index(drop=True)
    pref_b = res_b.snapshots[res_b.snapshots["timestamp"] <= split_ts].reset_index(drop=True)

    assert len(pref_a) == len(pref_b) > 50
    np.testing.assert_allclose(pref_a["equity_usd"], pref_b["equity_usd"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(pref_a["cash_usd"], pref_b["cash_usd"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(pref_a["net_exposure"], pref_b["net_exposure"], rtol=0.0, atol=1e-12)
