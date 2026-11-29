"""Research-only 4H Post-Only fill model for the frozen 1A strategy."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

from quantcore.core.types import OrderSide
from quantcore.execution.simulated import SimulatedBroker

POLICIES = (
    "taker_l2",
    "maker_touch_0bps_chase",
    "maker_passive_5bps_chase",
    "maker_hybrid_no_chase_small",
)
TAKER_FEE = 0.0005
MAKER_FEE = 0.0002
L2_BPS = 1.14


@dataclass(frozen=True)
class Candle:
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class Execution:
    kind: str
    price: float | None


def passive_price(opening, side, offset_bps, tick=None):
    price = Decimal(str(opening))
    direction = 1 if side == OrderSide.BUY else -1
    target = price * (1 - direction * Decimal(offset_bps) / 10_000)
    if tick is not None:
        quantum = Decimal(str(tick))
        rounding = ROUND_FLOOR if direction > 0 else ROUND_CEILING
        target = (target / quantum).to_integral_value(rounding=rounding) * quantum
    return float(target)


def match_order(policy, bar, side, *, must_execute=False, tick=None):
    """Resolve the order in its own bar. High/low confirm a strict trade-through."""
    direction = 1 if side == OrderSide.BUY else -1
    slip = direction * L2_BPS / 10_000
    if policy == "taker_l2":
        return Execution("taker_open", bar.open * (1 + slip))
    if policy not in POLICIES:
        raise ValueError(f"Unknown execution policy {policy}")
    offset = 5 if policy == "maker_passive_5bps_chase" else 0
    limit = passive_price(bar.open, side, offset, tick)
    crossed = bar.low < limit if direction > 0 else bar.high > limit
    if limit > 0 and crossed:
        return Execution("maker", limit)
    if policy == "maker_hybrid_no_chase_small" and not must_execute:
        return Execution("expired", None)
    return Execution("taker_chase", bar.close * (1 + slip))


class MakerSimulator(SimulatedBroker):
    """Replay broker that keeps execution-bar OHLC outside the strategy/risk input."""

    def __init__(self, costs, policy, rules):
        super().__init__(costs)
        if policy not in POLICIES:
            raise ValueError(f"Unknown execution policy {policy}")
        self.policy = policy
        self.rules = rules
        self.bars = {}
        self.counts = Counter()
        self.resolved_orders = set()
        self.maker_fills = []
        self.chase_penalties = []
        self.taker_impact_usd = 0.0
        self.shortfall_usd = 0.0

    def submit_order(self, intent, ledger, execution_price):
        # Reuse QC-013 mode_a minimum and QC-012 base-quantity rounding.
        from quantcore.research.live_readiness_1a import quantize_order
        from quantcore.research.small_capital_1a import DYNAMIC_FLOOR, symbol_min_usd

        cid = intent.client_order_id
        if cid in self.resolved_orders:
            return None
        self.resolved_orders.add(cid)
        self.counts["intents"] += 1
        bar = self.bars[(intent.timestamp, intent.symbol)]
        if bar.open != execution_price:
            raise ValueError("Execution open differs from replay candle open")
        direction = 1 if intent.side == OrderSide.BUY else -1
        current = ledger.position_qty(intent.symbol)
        reduces = current * direction < 0
        flatten = reduces and math.isclose(abs(current), intent.qty, rel_tol=1e-10)
        risk_order = intent.reason != "rebalance"
        must_execute = reduces or risk_order
        rule = self.rules.get(intent.symbol)
        if rule is None:
            # QC-013 uses the policy floor for historical symbols lacking BingX specs.
            qty = intent.qty
            rejection = "strategy_min_notional" if qty * bar.open < DYNAMIC_FLOOR and not (
                flatten or risk_order
            ) else None
        else:
            floor = 0.0 if flatten or risk_order else symbol_min_usd(rule)
            requested = intent.qty
            if flatten:
                step = rule["step_size"]
                lots = round(abs(current) / step)
                requested = float(Decimal(lots) * Decimal(str(step)))
                if not math.isclose(requested, abs(current), rel_tol=1e-10):
                    requested = intent.qty
            qty, rejection = quantize_order(requested, bar.open, rule, floor)
        if rejection:
            self.counts[rejection] += 1
            if must_execute:
                self.counts["mandatory_rejected"] += 1
            if flatten or risk_order:
                self.counts["flatten_or_risk_rejected"] += 1
            return None

        self.counts["eligible"] += 1
        execution = match_order(
            self.policy, bar, intent.side, must_execute=must_execute,
            tick=rule.get("price_tick") if rule else None,
        )
        if execution.price is None:
            self.counts["expired"] += 1
            return None
        if rule and execution.kind != "taker_open":
            venue_floor = max(rule["min_cost_usd"] or 0, rule["eff_min_notional_usd"])
            if Decimal(str(qty)) * Decimal(str(execution.price)) < Decimal(str(venue_floor)):
                # A below-minimum maker quote cannot rest. Reuse the timeout choice.
                if execution.kind == "maker" and (
                    self.policy != "maker_hybrid_no_chase_small" or must_execute
                ):
                    execution = Execution("taker_chase", bar.close * (1 + direction * L2_BPS / 10_000))
                if Decimal(str(qty)) * Decimal(str(execution.price)) < Decimal(str(venue_floor)):
                    self.counts["venue_min_at_execution"] += 1
                    if must_execute:
                        self.counts["mandatory_rejected"] += 1
                    if flatten or risk_order:
                        self.counts["flatten_or_risk_rejected"] += 1
                    return None
        price = execution.price
        self.counts[execution.kind] += 1
        if execution.kind == "maker":
            self.maker_fills.append((intent.timestamp, intent.symbol, direction, price))
        else:
            reference = bar.open if execution.kind == "taker_open" else bar.close
            self.taker_impact_usd += qty * abs(price - reference)
            if execution.kind == "taker_chase":
                self.chase_penalties.append(direction * (bar.close / bar.open - 1) * 10_000)

        self.shortfall_usd += direction * qty * (price - bar.open)
        fee = qty * price * (MAKER_FEE if execution.kind == "maker" else TAKER_FEE)
        self._seq += 1
        return ledger.apply_fill(
            client_order_id=cid, venue_order_id=f"maker_sim_{self._seq:07d}",
            timestamp=intent.timestamp, symbol=intent.symbol, side=intent.side, qty=qty,
            decision_price=intent.decision_price, fill_price=price, fee_usd=fee, reason=intent.reason,
        )
