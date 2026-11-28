"""Mock BingX live adapter tests: safety interlocks, crash idempotency, reconciliation, tax CSV."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderIntent, OrderSide, VenueCostConfig, make_client_order_id
from quantcore.execution.base import ReconciliationError
from quantcore.execution.bingx_broker import BingXBroker
from quantcore.ops.state_db import StateDB


class FakeBingXExchange:
    """In-memory mock CCXT BingX exchange recording every live create_order call."""

    def __init__(self, initial_usdt: float = 1000.0) -> None:
        self.usdt = initial_usdt
        self.positions: dict[str, float] = {}
        self.created_orders: list[dict[str, Any]] = []
        self.fail_after_fill = False

    def load_markets(self) -> dict:
        return {}

    def amount_to_precision(self, symbol: str, qty: float) -> str:
        return f"{qty:.4f}"

    def set_leverage(self, leverage: int, symbol: str) -> None:
        pass

    def fetch_orders(self, symbol: str, limit: int = 20) -> list[dict[str, Any]]:
        return [o for o in self.created_orders if o["symbol"] == symbol][-limit:]

    def create_order(
        self,
        symbol: str,
        type: str,
        side: str,
        amount: float,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cid = (params or {}).get("clientOrderId")
        px = 100.0
        fee = amount * px * 0.0005
        order = {
            "id": f"bx_{len(self.created_orders) + 1}",
            "clientOrderId": cid,
            "symbol": symbol,
            "side": side,
            "filled": amount,
            "average": px,
            "fee": {"cost": fee},
        }
        self.created_orders.append(order)
        signed = amount if side == "buy" else -amount
        self.positions[symbol] = self.positions.get(symbol, 0.0) + signed
        self.usdt -= fee
        if self.fail_after_fill:
            raise ConnectionError("Simulated network crash right after exchange fill!")
        return order

    def fetch_balance(self) -> dict[str, Any]:
        return {"total": {"USDT": self.usdt}}

    def fetch_positions(self) -> list[dict[str, Any]]:
        out = []
        for sym, qty in self.positions.items():
            if abs(qty) > 1e-12:
                out.append({"symbol": sym, "contracts": abs(qty), "side": "long" if qty > 0 else "short"})
        return out


def test_bingx_broker_defaults_to_dry_run_and_recovers_crash_without_duplicate_order(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "live.db")
    fake = FakeBingXExchange(initial_usdt=1000.0)
    costs = VenueCostConfig(taker_fee=0.0005, slippage_bps=0.0)
    t0 = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)

    # 1. Safety interlock: live=True without confirm_live=True MUST stay dry_run
    safe_broker = BingXBroker(state_db=db, run_id="r1", costs=costs, exchange=fake, live=True, confirm_live=False)
    assert safe_broker.dry_run is True

    # 2. Live broker with simulated crash right AFTER exchange executes order
    live_broker = BingXBroker(
        state_db=db,
        run_id="r1",
        costs=costs,
        exchange=fake,
        live=True,
        confirm_live=True,
        is_swap=True,
    )
    ledger = PortfolioLedger(1000.0)
    cid = make_client_order_id("r1", t0, "SOL/USDT:USDT", OrderSide.BUY)
    intent = OrderIntent(
        client_order_id=cid,
        timestamp=t0,
        symbol="SOL/USDT:USDT",
        side=OrderSide.BUY,
        qty=2.0,
        decision_price=100.0,
    )

    fake.fail_after_fill = True
    with pytest.raises(ConnectionError):
        live_broker.submit_order(intent, ledger, execution_price=100.0)
    assert len(fake.created_orders) == 1

    # 3. Process restarts and retries exact same bar/intent -> MUST recover existing fill, NOT send 2nd order!
    fake.fail_after_fill = False
    recovered = live_broker.submit_order(intent, ledger, execution_price=100.0)
    assert recovered is not None
    assert len(fake.created_orders) == 1  # ZERO duplicate orders!
    assert "recovered" in recovered.reason

    # 4. Submitting a 3rd time returns None immediately via local SQLite WAL
    assert live_broker.submit_order(intent, ledger, execution_price=100.0) is None
    assert len(fake.created_orders) == 1

    # 5. Reconciliation passes when matched, fails hard when diverged
    rep = live_broker.reconcile(ledger, {"SOL/USDT:USDT": 100.0}, tolerance_usd=1.0)
    assert rep.ok is True

    fake.usdt -= 50.0  # Unexplained $50 divergence on exchange
    with pytest.raises(ReconciliationError):
        live_broker.reconcile(ledger, {"SOL/USDT:USDT": 100.0}, tolerance_usd=1.0)

    # 6. German tax audit CSV export matches recorded fills
    csv_path = tmp_path / "tax.csv"
    assert db.export_german_tax_csv(csv_path) == 1
    assert "SOL/USDT:USDT" in csv_path.read_text(encoding="utf-8")
    db.close()
