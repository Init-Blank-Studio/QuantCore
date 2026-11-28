"""Tests proving crash/restart persistence of RiskManager halts, cooldowns, peaks, and cadence."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.engine.runner import PortfolioEngine
from quantcore.execution.bingx_broker import BingXBroker
from quantcore.ops.state_db import StateDB
from quantcore.strategies.base import BaseStrategy


class ConstantLongStrategy(BaseStrategy):
    name = "const_long"

    def compute_targets(self, history: dict[str, pd.DataFrame], bar_ts: pd.Timestamp) -> dict[str, float]:
        return {"BTC/USDT:USDT": 1.0}


def _make_bar_df(prices: list[float]) -> pd.DataFrame:
    ts = pd.date_range("2026-06-01", periods=len(prices), freq="4h", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": [100.0] * len(prices),
        }
    )


def test_process_restart_during_active_halt_preserves_cooldown_and_blocks_trading(tmp_path: Path) -> None:
    db_path = tmp_path / "restart.db"
    risk = RiskConfig(
        initial_capital_usd=1000.0,
        max_single_asset_weight=1.0,
        max_gross_exposure=1.0,
        max_net_exposure=1.0,
        allow_short=False,
        min_order_notional_usd=10.0,
        rebalance_deadband_weight=0.01,
        max_daily_loss_pct=0.50,
        max_trailing_drawdown_pct=0.20,
        max_hard_drawdown_pct=0.45,
        cooldown_bars_after_halt=3,
    )
    costs = VenueCostConfig(taker_fee=0.0, slippage_bps=0.0)
    # Bar 0: signal generated (price 100)
    # Bar 1: buy 100% at 100
    # Bar 2: crash to 75 (-25% DD -> triggers halt & flattens at 75, cooldown=3)
    # --- SIMULATED PROCESS CRASH & FULL RESTART ---
    # Bar 3: restarted process MUST still be halted (cooldown 3 -> 2), ZERO orders!
    # Bar 4: still halted (cooldown 2 -> 1), ZERO orders!
    # Bar 5: cooldown 1 -> 0, re-arms and buys!
    prices = [100.0, 100.0, 75.0, 75.0, 75.0, 75.0]
    df = _make_bar_df(prices)

    # --- Process instance 1 (before crash) ---
    db1 = StateDB(db_path)
    broker1 = BingXBroker(state_db=db1, run_id="live_r1", costs=costs, live=False, confirm_live=False)
    eng1 = PortfolioEngine(
        run_id="live_r1",
        strategy=ConstantLongStrategy(),
        risk_config=risk,
        broker=broker1,
        state_db=db1,
        workspace_root=tmp_path,
    )
    for i in range(3):
        ts = df["timestamp"].iloc[i]
        p = prices[i]
        eng1.step_bar(
            bar_ts=ts,
            open_prices={"BTC/USDT:USDT": p},
            close_prices={"BTC/USDT:USDT": p},
            causal_history={"BTC/USDT:USDT": df.iloc[: i + 1]},
        )

    assert eng1.risk_manager.halted is True
    assert eng1.risk_manager.cooldown_remaining == 3
    assert eng1.ledger.position_qty("BTC/USDT:USDT") == 0.0
    fills_before_crash = db1.count_fills()
    bar_counter_before_crash = eng1.risk_manager.bar_counter
    db1.close()

    # --- Process instance 2 (fresh boot after crash, reading ONLY SQLite) ---
    db2 = StateDB(db_path)
    broker2 = BingXBroker(state_db=db2, run_id="live_r1", costs=costs, live=False, confirm_live=False)
    eng2 = PortfolioEngine(
        run_id="live_r1",
        strategy=ConstantLongStrategy(),
        risk_config=risk,
        broker=broker2,
        state_db=db2,
        workspace_root=tmp_path,
    )

    # Restored state must match pre-crash halt, cooldown, equity, peak, and cadence counter!
    assert eng2.risk_manager.halted is True
    assert eng2.risk_manager.cooldown_remaining == 3
    assert eng2.risk_manager.bar_counter == bar_counter_before_crash
    assert eng2.ledger.cash_usd == 750.0
    assert eng2.ledger.peak_equity_usd == 1000.0

    # Re-calling already-processed bar 2 after reboot must safely no-op (no IndexError!)
    dup_snap = eng2.step_bar(
        bar_ts=df["timestamp"].iloc[2],
        open_prices={"BTC/USDT:USDT": 75.0},
        close_prices={"BTC/USDT:USDT": 75.0},
        causal_history={"BTC/USDT:USDT": df.iloc[:3]},
    )
    assert dup_snap.halted is True
    assert db2.count_fills() == fills_before_crash

    # Bar 3 & Bar 4: MUST remain halted during cooldown (ZERO new fills!)
    for i in (3, 4):
        snap = eng2.step_bar(
            bar_ts=df["timestamp"].iloc[i],
            open_prices={"BTC/USDT:USDT": 75.0},
            close_prices={"BTC/USDT:USDT": 75.0},
            causal_history={"BTC/USDT:USDT": df.iloc[: i + 1]},
        )
        assert snap.halted is True
        assert db2.count_fills() == fills_before_crash

    # Bar 5: cooldown expires (1 -> 0) -> re-arms and resumes buying
    snap5 = eng2.step_bar(
        bar_ts=df["timestamp"].iloc[5],
        open_prices={"BTC/USDT:USDT": 75.0},
        close_prices={"BTC/USDT:USDT": 75.0},
        causal_history={"BTC/USDT:USDT": df.iloc[:6]},
    )
    assert snap5.halted is False
    assert db2.count_fills() == fills_before_crash + 1
    assert eng2.ledger.position_qty("BTC/USDT:USDT") > 0
    db2.close()
