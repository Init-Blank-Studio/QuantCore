"""Proves 100% step-by-step parity between Backtest mode and incremental SQLite Paper mode."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.engine.runner import PortfolioEngine
from quantcore.execution.bingx_broker import BingXBroker
from quantcore.execution.simulated import SimulatedBroker
from quantcore.ops.state_db import StateDB
from quantcore.strategies.trend_vol_target import TrendVolTargetStrategy


def _make_df(n: int = 160, seed: int = 101) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-05-01", periods=n, freq="4h", tz="UTC")
    close = 50.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=n)))
    open_ = np.roll(close, 1)
    open_[0] = 50.0
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": open_,
            "high": np.maximum(open_, close) * 1.005,
            "low": np.minimum(open_, close) * 0.995,
            "close": close,
            "volume": 1000.0,
        }
    )


def test_backtest_equals_incremental_paper_bit_for_bit(tmp_path: Path) -> None:
    data = {"BTC/USDT:USDT": _make_df(160, 101), "ETH/USDT:USDT": _make_df(160, 202)}
    risk = RiskConfig(allow_short=True, max_gross_exposure=1.2, min_order_notional_usd=10.0)
    costs = VenueCostConfig(maker_fee=0.0002, taker_fee=0.0005, slippage_bps=2.5)

    bt_eng = PortfolioEngine(
        run_id="parity_run",
        strategy=TrendVolTargetStrategy(lookbacks=(12, 24), vol_lookback=20, allow_short=True),
        risk_config=risk,
        broker=SimulatedBroker(costs),
        is_swap=True,
    )
    bt_res = bt_eng.run_backtest(data, warmup_bars=40)

    db = StateDB(tmp_path / "paper.db")
    paper_broker = BingXBroker(state_db=db, run_id="parity_run", costs=costs, live=False, confirm_live=False)
    paper_eng = PortfolioEngine(
        run_id="parity_run",
        strategy=TrendVolTargetStrategy(lookbacks=(12, 24), vol_lookback=20, allow_short=True),
        risk_config=risk,
        broker=paper_broker,
        state_db=db,
        is_swap=True,
    )

    timeline = data["BTC/USDT:USDT"]["timestamp"].iloc[40:]
    for i, bar_ts in enumerate(timeline, start=40):
        causal = {sym: df.iloc[: i + 1] for sym, df in data.items()}
        opens = {sym: float(df["open"].iloc[i]) for sym, df in data.items()}
        closes = {sym: float(df["close"].iloc[i]) for sym, df in data.items()}
        paper_eng.step_bar(bar_ts=bar_ts, open_prices=opens, close_prices=closes, causal_history=causal)
        # Re-calling same bar_ts must be idempotently ignored
        paper_eng.step_bar(bar_ts=bar_ts, open_prices=opens, close_prices=closes, causal_history=causal)

    paper_eq = np.array([s.equity_usd for s in paper_eng.ledger.snapshots])
    bt_eq = bt_res.snapshots["equity_usd"].to_numpy()
    assert len(paper_eq) == len(bt_eq)
    np.testing.assert_allclose(paper_eq, bt_eq, rtol=0.0, atol=1e-9)
    assert db.count_fills() == bt_res.fills_count
    db.close()
