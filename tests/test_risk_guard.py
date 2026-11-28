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


def test_risk_manager_rearms_cleanly_after_cooldown_and_full_rebalance_cycle(tmp_path: Path) -> None:
    cfg = RiskConfig(
        initial_capital_usd=1000.0,
        max_trailing_drawdown_pct=0.20,
        max_hard_drawdown_pct=0.40,
        cooldown_bars_after_halt=2,
        rebalance_every_n_bars=3,
        min_order_notional_usd=10.0,
    )
    rm = RiskManager(cfg, workspace_root=tmp_path)
    ledger = PortfolioLedger(1000.0)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    orig_ledger_day_eq = ledger.day_start_equity_usd

    # Trigger soft halt from $1000 -> $750 (-25% >= 20%, but < 40% hard limit)
    ledger.cash_usd = 750.0
    rm.risk_peak_equity = 1000.0
    d1 = rm.evaluate(run_id="r4", timestamp=t0, raw_targets={"BTC/USDT": 0.5}, ledger=ledger, prices={"BTC/USDT": 100.0})
    assert d1.halted is True
    assert d1.orders == []

    # Bar 2: cooldown 2 -> 1 (still halted)
    d2 = rm.evaluate(run_id="r4", timestamp=t0, raw_targets={"BTC/USDT": 0.5}, ledger=ledger, prices={"BTC/USDT": 100.0})
    assert d2.halted is True

    # Bar 3: cooldown 1 -> 0 -> re-arms cleanly WITHOUT mutating ledger.day_start_equity_usd!
    d3 = rm.evaluate(run_id="r4", timestamp=t0, raw_targets={"BTC/USDT": 0.5}, ledger=ledger, prices={"BTC/USDT": 100.0})
    assert d3.halted is False
    assert ledger.day_start_equity_usd == orig_ledger_day_eq  # Ledger stays honest!

    # Now verify a FULL rebalance_every_n_bars=3 cycle (1 trade -> 2 skipped -> 1 trade again!)
    rm_cad = RiskManager(cfg, workspace_root=tmp_path)
    ledger2 = PortfolioLedger(1000.0)
    assert rm_cad.should_compute_next_targets() is True  # bar_counter=0 => bar 1 will rebalance
    c1 = rm_cad.evaluate(run_id="cad", timestamp=t0, raw_targets={"BTC/USDT": 0.5}, ledger=ledger2, prices={"BTC/USDT": 100.0})
    assert len(c1.orders) == 1  # Bar 1 trades
    assert rm_cad.should_compute_next_targets() is False

    c2 = rm_cad.evaluate(run_id="cad", timestamp=t0, raw_targets={"BTC/USDT": 0.5}, ledger=ledger2, prices={"BTC/USDT": 100.0})
    assert c2.orders == []  # Bar 2 skipped
    assert rm_cad.should_compute_next_targets() is False

    c3 = rm_cad.evaluate(run_id="cad", timestamp=t0, raw_targets={"BTC/USDT": 0.5}, ledger=ledger2, prices={"BTC/USDT": 100.0})
    assert c3.orders == []  # Bar 3 skipped
    assert rm_cad.should_compute_next_targets() is True  # Next bar (Bar 4) WILL rebalance!

    c4 = rm_cad.evaluate(run_id="cad", timestamp=t0, raw_targets={"BTC/USDT": 0.5}, ledger=ledger2, prices={"BTC/USDT": 100.0})
    assert len(c4.orders) == 1  # Bar 4 trades again -> full cycle verified!


def test_hard_lifetime_drawdown_triggers_non_resettable_permanent_halt(tmp_path: Path) -> None:
    cfg = RiskConfig(
        initial_capital_usd=1000.0,
        max_trailing_drawdown_pct=0.20,
        max_hard_drawdown_pct=0.40,
        cooldown_bars_after_halt=1,
        min_order_notional_usd=10.0,
    )
    rm = RiskManager(cfg, workspace_root=tmp_path)
    ledger = PortfolioLedger(1000.0)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)

    # Cumulative equity falls to $580 (-42% from honest ledger.peak_equity_usd = 1000)
    ledger.cash_usd = 580.0
    rm.risk_peak_equity = 600.0  # Even if soft risk_peak was reset earlier!
    d1 = rm.evaluate(run_id="hard", timestamp=t0, raw_targets={"BTC/USDT": 0.5}, ledger=ledger, prices={"BTC/USDT": 100.0})
    assert d1.halted is True
    assert rm.permanent_halt is True
    assert "PERMANENT HARD HALT" in (d1.halt_reason or "")

    # Advancing past cooldown MUST NOT auto-re-arm a permanent halt
    for _ in range(5):
        d_next = rm.evaluate(run_id="hard", timestamp=t0, raw_targets={"BTC/USDT": 0.5}, ledger=ledger, prices={"BTC/USDT": 100.0})
        assert d_next.halted is True
        assert rm.permanent_halt is True
        assert d_next.orders == []

    # Explicit manual operator override clears permanent_halt cleanly
    rm.clear_permanent_halt(current_equity=580.0)
    assert rm.permanent_halt is False
    assert rm.halted is False


