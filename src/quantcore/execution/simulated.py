"""Deterministic SimulatedBroker used identically by Backtest and Paper modes."""

from __future__ import annotations

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import Fill, OrderIntent, OrderSide, VenueCostConfig
from quantcore.execution.base import BrokerAdapter, ReconciliationReport


class SimulatedBroker(BrokerAdapter):
    """Simulates fills at execution_price (next-bar open) with fee & slippage scaling."""

    def __init__(self, costs: VenueCostConfig) -> None:
        self.costs = costs
        self._seq = 0
        self._executed_cids: set[str] = set()

    def submit_order(
        self,
        intent: OrderIntent,
        ledger: PortfolioLedger,
        execution_price: float,
    ) -> Fill | None:
        # Idempotency guard even in simulated/paper mode
        if intent.client_order_id in self._executed_cids:
            return None
        if execution_price <= 0 or intent.qty <= 0:
            return None

        mult = self.costs.cost_multiplier
        slip_frac = (self.costs.slippage_bps / 10_000.0) * mult
        fee_rate = self.costs.taker_fee * mult

        if intent.side == OrderSide.BUY:
            fill_price = execution_price * (1.0 + slip_frac)
        else:
            fill_price = execution_price * (1.0 - slip_frac)

        notional = intent.qty * fill_price
        fee_usd = notional * fee_rate
        self._seq += 1
        venue_id = f"sim_{self._seq:07d}"

        fill = ledger.apply_fill(
            client_order_id=intent.client_order_id,
            venue_order_id=venue_id,
            timestamp=intent.timestamp,
            symbol=intent.symbol,
            side=intent.side,
            qty=intent.qty,
            decision_price=intent.decision_price,
            fill_price=fill_price,
            fee_usd=fee_usd,
            reason=intent.reason,
        )
        self._executed_cids.add(intent.client_order_id)
        return fill

    def reconcile(
        self,
        ledger: PortfolioLedger,
        prices: dict[str, float],
        tolerance_usd: float = 2.0,
    ) -> ReconciliationReport:
        eq = ledger.equity(prices)
        return ReconciliationReport(
            ok=True,
            local_equity_usd=eq,
            venue_equity_usd=eq,
            diff_usd=0.0,
            mismatched_positions={},
        )
