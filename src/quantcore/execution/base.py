"""Abstract BrokerAdapter protocol shared across Backtest, Paper, and Live modes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import Fill, OrderIntent


class ReconciliationError(RuntimeError):
    """Raised when local ledger state diverges from live exchange state."""


@dataclass(frozen=True)
class ReconciliationReport:
    ok: bool
    local_equity_usd: float
    venue_equity_usd: float
    diff_usd: float
    mismatched_positions: dict[str, tuple[float, float]]
    effective_tolerance_usd: float | None = None


class BrokerAdapter(ABC):
    """Unified execution interface."""

    @abstractmethod
    def submit_order(
        self,
        intent: OrderIntent,
        ledger: PortfolioLedger,
        execution_price: float,
    ) -> Fill | None:
        """Execute an order intent and apply fill to ledger."""

    @abstractmethod
    def reconcile(
        self,
        ledger: PortfolioLedger,
        prices: dict[str, float],
        tolerance_usd: float = 2.0,
    ) -> ReconciliationReport:
        """Verify local ledger matches venue truth."""
