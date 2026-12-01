"""Regression coverage for QC-043's pre-trade and stale-open guards."""

import math

import pandas as pd
import pytest

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderSide, RiskConfig, VenueCostConfig
from quantcore.engine.runner import PortfolioEngine
from quantcore.execution.simulated import SimulatedBroker
from quantcore.risk.manager import RiskManager
from quantcore.strategies.base import BaseStrategy


STAMP = pd.Timestamp("2025-01-02T00:00:00Z").to_pydatetime()


def position(ledger, symbol="A", side=OrderSide.BUY, units=2):
    ledger.apply_fill(
        client_order_id=symbol, venue_order_id=symbol, timestamp=STAMP, symbol=symbol, side=side,
        qty=units, fill_price=100, decision_price=100, fee_usd=0,
    )


@pytest.mark.parametrize("targets, symbol, raw", [
    ({"A": math.nan}, "A", "nan"),
    ({"A": math.inf}, "A", "inf"),
    ({"A": -math.inf}, "A", "-inf"),
    ({"A": .30, "B": math.nan}, "B", "nan"),
    ({"A": .30, "B": None}, "B", "None"),
    ({"A": "invalid"}, "A", "'invalid'"),
    ({"A": True}, "A", "True"),
])
def test_bad_target_freezes_entire_batch(tmp_path, caplog, targets, symbol, raw):
    ledger = PortfolioLedger(1000)
    position(ledger)
    risk = RiskManager(RiskConfig(), workspace_root=tmp_path)
    prices = {"A": 100.0, "B": 100.0}
    decision = risk.evaluate(
        run_id="qc043", timestamp=STAMP, raw_targets=targets, ledger=ledger, prices=prices,
    )
    assert decision.orders == [] and decision.approved_weights == ledger.current_weights(prices)
    assert not decision.halted and not risk.halted and not risk.permanent_halt
    assert risk.halt_reason is None and f"{symbol}={raw}" in decision.halt_reason
    assert f"{symbol}={raw}" in caplog.text
    assert ledger.position_qty("A") == 2


@pytest.mark.parametrize("stop", ["kill", "hard_drawdown", "latched_hard", "latched_soft", "soft_drawdown"])
def test_emergency_flatten_precedes_nan_validation(tmp_path, stop):
    ledger = PortfolioLedger(1000)
    position(ledger)
    position(ledger, "B", OrderSide.SELL, 3)
    risk = RiskManager(RiskConfig(), workspace_root=tmp_path)
    if stop == "kill":
        (tmp_path / risk.config.kill_switch_file).touch()
    elif stop == "hard_drawdown":
        ledger.peak_equity_usd = 2000
    elif stop == "latched_hard":
        risk.permanent_halt = True
    elif stop == "latched_soft":
        risk.halted = True
        risk.cooldown_remaining = 4
    else:
        risk.risk_peak_equity = 1500
    decision = risk.evaluate(
        run_id="qc043", timestamp=STAMP, raw_targets={"A": math.nan, "B": math.inf, "C": .3},
        ledger=ledger, prices={"A": 100.0, "B": 100.0, "C": 100.0},
    )
    assert decision.halted and all(w == 0 for w in decision.approved_weights.values())
    assert [(o.symbol, o.side, o.qty) for o in decision.orders] == [
        ("A", OrderSide.SELL, 2), ("B", OrderSide.BUY, 3),
    ]
    assert risk.permanent_halt is (stop in {"hard_drawdown", "latched_hard"})


@pytest.mark.parametrize("bad_mark", [math.nan, math.inf, -math.inf, None, "invalid", 0])
def test_invalid_held_mark_cannot_increase_risk_and_other_holding_can_close(tmp_path, bad_mark):
    ledger = PortfolioLedger(1000)
    position(ledger)
    position(ledger, "B")
    risk = RiskManager(RiskConfig(), workspace_root=tmp_path)
    args = dict(run_id="qc043", timestamp=STAMP, raw_targets={"A": .3}, ledger=ledger,
                prices={"A": 100.0, "B": bad_mark})
    result = risk.evaluate(**args)
    assert result.orders == [] and not result.halted and "position mark B" in result.halt_reason
    assert risk.risk_peak_equity is None and risk.risk_day_start_equity is None
    (tmp_path / risk.config.kill_switch_file).touch()
    result = risk.evaluate(**args)
    assert result.halted
    assert [(order.symbol, order.side, order.qty) for order in result.orders] == [("A", OrderSide.SELL, 2)]


def test_invalid_equity_does_not_mutate_baselines_or_disable_latched_flatten(tmp_path):
    ledger = PortfolioLedger(1000)
    position(ledger)
    ledger.cash_usd = math.nan
    risk = RiskManager(RiskConfig(), workspace_root=tmp_path)
    args = dict(run_id="qc043", timestamp=STAMP, raw_targets={"A": .3}, ledger=ledger, prices={"A": 100.0})
    result = risk.evaluate(**args)
    assert result.orders == [] and "non-finite equity" in result.halt_reason
    assert risk.risk_peak_equity is None and risk.risk_day_start_equity is None
    risk.permanent_halt = True
    assert [(o.side, o.qty) for o in risk.evaluate(**args).orders] == [(OrderSide.SELL, 2)]


@pytest.mark.parametrize("equity, target, weight, price", [
    (math.inf, .3, 0, 100),
    (1000, math.nan, 0, 100),
    (1000, .3, math.inf, 100),
    (1000, .3, 0, math.nan),
    (1000, .3, 0, math.inf),
    (1000, .3, 0, 1e-310),
    (1e308, 10.0, 0, 100),
])
def test_order_builder_refuses_nonfinite_arithmetic(tmp_path, equity, target, weight, price):
    risk = RiskManager(RiskConfig(), workspace_root=tmp_path)
    assert risk._build_orders(
        run_id="qc043", timestamp=STAMP, approved={"A": target}, current_weights={"A": weight},
        equity=equity, prices={"A": price}, min_notional_by_symbol=None, force_flatten=False,
        reason="test",
    ) == []


class FixedTargets(BaseStrategy):
    def compute_targets(self, history, bar_ts):
        return {"A": .30, "B": .20}


def test_default_backtest_waits_for_a_fresh_08_utc_open(tmp_path):
    stamps = pd.date_range(STAMP, periods=3, freq="4h")

    def bars(indices, opens):
        return pd.DataFrame({"timestamp": stamps[indices], "open": opens, "high": opens,
                             "low": opens, "close": opens, "volume": 1.0})

    panel = {"A": bars([0, 2], [100.0, 130.0]), "B": bars([0, 1, 2], [100.0, 101.0, 102.0])}
    engine = PortfolioEngine(
        run_id="qc043", strategy=FixedTargets(), broker=SimulatedBroker(VenueCostConfig()),
        risk_config=RiskConfig(rebalance_every_n_bars=1), workspace_root=tmp_path,
    )
    result = engine.run_backtest(panel, warmup_bars=0)
    first_a = next(fill for fill in result.ledger.fills if fill.symbol == "A")
    assert pd.Timestamp(first_a.timestamp) == stamps[2] and first_a.decision_price == 130
    assert [(fill.symbol, pd.Timestamp(fill.timestamp)) for fill in result.ledger.fills
            if pd.Timestamp(fill.timestamp) == stamps[1]] == [("B", stamps[1])]
