"""Hard pre-trade risk guard tests: No-Trade Zone, min notional, drawdown halt, KILL_SWITCH."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderSide, RiskConfig
from quantcore.risk.manager import RiskManager


def test_no_trade_zone_and_min_notional_block_micro_churn(tmp_path: Path) -> None:
    cfg = RiskConfig(
        initial_capital_usd=1000.0,
        allow_short=False,
        rebalance_deadband_weight=0.05,
        min_order_notional_usd=20.0,
    )
    rm = RiskManager(cfg, workspace_root=tmp_path)
    ledger = PortfolioLedger(1000.0)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)

    # Buy 50% BTC ($500)
    ledger.apply_fill(
        client_order_id="init",
        venue_order_id="v0",
        timestamp=t0,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        qty=0.005,
        decision_price=100_000.0,
        fill_price=100_000.0,
        fee_usd=0.0,
    )
    # Drift of +3% (< 5% deadband) should emit ZERO orders
    dec = rm.evaluate(
        run_id="r1",
        timestamp=t0,
        raw_targets={"BTC/USDT": 0.53, "ETH/USDT": 0.015},  # ETH $15 < $20 min notional
        ledger=ledger,
        prices={"BTC/USDT": 100_000.0, "ETH/USDT": 3000.0},
    )
    assert dec.orders == []

    # Explicit exit to 0.0 MUST bypass deadband and emit a sell order
    dec_exit = rm.evaluate(
        run_id="r1",
        timestamp=t0,
        raw_targets={"BTC/USDT": 0.0},
        ledger=ledger,
        prices={"BTC/USDT": 100_000.0},
    )
    assert len(dec_exit.orders) == 1
    assert dec_exit.orders[0].side == OrderSide.SELL


def test_trailing_drawdown_halt_and_kill_switch_flatten(tmp_path: Path) -> None:
    cfg = RiskConfig(
        initial_capital_usd=1000.0,
        max_trailing_drawdown_pct=0.20,
        cooldown_bars_after_halt=5,
        kill_switch_file="KILL_SWITCH",
    )
    rm = RiskManager(cfg, workspace_root=tmp_path)
    ledger = PortfolioLedger(1000.0)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)

    ledger.apply_fill(
        client_order_id="init",
        venue_order_id="v0",
        timestamp=t0,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        qty=0.01,
        decision_price=100_000.0,
        fill_price=100_000.0,
        fee_usd=0.0,
    )
    # 25% drop triggers trailing DD circuit breaker and forces flatten
    dec = rm.evaluate(
        run_id="r2",
        timestamp=t0,
        raw_targets={"BTC/USDT": 0.8},
        ledger=ledger,
        prices={"BTC/USDT": 75_000.0},
    )
    assert dec.halted is True
    assert dec.approved_weights["BTC/USDT"] == 0.0
    assert len(dec.orders) == 1
    assert dec.orders[0].side == OrderSide.SELL
    assert dec.orders[0].reason == "risk_circuit_breaker"

    # Separate manager with active KILL_SWITCH immediately flattens even at profit
    (tmp_path / "KILL_SWITCH").write_text("STOP", encoding="utf-8")
    rm_ks = RiskManager(cfg, workspace_root=tmp_path)
    dec_ks = rm_ks.evaluate(
        run_id="r3",
        timestamp=t0,
        raw_targets={"BTC/USDT": 0.8},
        ledger=ledger,
        prices={"BTC/USDT": 120_000.0},
    )
    assert dec_ks.halted is True
    assert dec_ks.orders[0].reason == "kill_switch_flatten"
