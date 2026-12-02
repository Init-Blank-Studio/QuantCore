"""Mock BingX live adapter tests: safety interlocks, crash idempotency, reconciliation, tax CSV."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call
from urllib.parse import parse_qs, urlsplit

import ccxt
import pytest

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderIntent, OrderSide, VenueCostConfig, make_client_order_id
from quantcore.execution.base import ReconciliationError
from quantcore.execution.bingx_broker import AmbiguousVenueOrder, BingXBroker
from quantcore.execution.bingx_time import sync_bingx_time
from quantcore.ops.state_db import StateDB


class FakeBingXExchange:
    """In-memory mock CCXT BingX exchange recording every live create_order call."""

    def __init__(self, initial_usdt: float = 1000.0) -> None:
        self.usdt = initial_usdt
        self.positions: dict[str, float] = {}
        self.created_orders: list[dict[str, Any]] = []
        self.fail_after_fill = False

    def load_markets(self) -> dict:
        return {"SOL/USDT:USDT": {"contractSize": 1, "precision": {"amount": 0.0001},
                                 "limits": {"amount": {"min": 0.0001}, "cost": {"min": 1}}}}

    def amount_to_precision(self, symbol: str, qty: float) -> str:
        return f"{qty:.4f}"

    def set_leverage(self, leverage: int, symbol: str, params: dict) -> None:
        pass

    def fetch_open_orders(self, symbol: str) -> list[dict]:
        return []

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
            "status": "closed",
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
                out.append({"symbol": sym, "contracts": abs(qty), "side": "long" if qty > 0 else "short", "unrealizedPnl": 0})
        return out


def test_installed_ccxt_signer_uses_calibrated_timestamp(monkeypatch):
    exchange = ccxt.bingx({
        "apiKey": "synthetic-key", "secret": "synthetic-secret",
        "options": {"adjustForTimeDifference": True},
    })
    monkeypatch.setattr(exchange, "milliseconds", lambda: 1_700_000_020_000)
    monkeypatch.setattr(exchange, "fetch_time", lambda params: 1_700_000_000_000)
    sync_bingx_time(exchange)
    assert exchange.options["timeDifference"] == 20_000
    signed_request = exchange.sign("user/balance", ["swap", "v2", "private"])
    assert parse_qs(urlsplit(signed_request["url"]).query)["timestamp"] == ["1700000000000"]


@pytest.mark.parametrize("fails", [False, True])
def test_bingx_broker_syncs_before_first_private_request(monkeypatch, caplog, fails):
    exchange = Mock()
    exchange.load_time_difference.side_effect = (
        [ccxt.RequestTimeout("synthetic-secret"), 5000] if fails else [5000]
    )
    exchange.fetch_balance.return_value = {"total": {"USDT": 1000.0}}
    exchange.fetch_positions.return_value = []
    factory = Mock(return_value=exchange)
    monkeypatch.setattr(ccxt, "bingx", factory)
    kwargs = dict(state_db=Mock(), run_id="test", costs=VenueCostConfig())
    dry = BingXBroker(**kwargs)
    assert dry.reconcile(PortfolioLedger(1000), {}).ok
    exchange.load_time_difference.assert_not_called()

    live = BingXBroker(**kwargs, live=True, confirm_live=True, api_key="synthetic-key", api_secret="synthetic-secret")
    assert factory.call_args.args[0]["options"] == {
        "defaultType": "swap", "adjustForTimeDifference": True, "maxRetriesOnFailure": 0,
    }
    assert live.reconcile(PortfolioLedger(1000), {}).ok
    assert exchange.method_calls[:3] == [call.load_time_difference(), call.fetch_balance(), call.fetch_positions()]
    assert live.reconcile(PortfolioLedger(1000), {}).ok
    assert exchange.load_time_difference.call_count == (2 if fails else 1)
    assert ("RequestTimeout" in caplog.text) == fails
    assert "synthetic-secret" not in caplog.text
    exchange.create_order.assert_not_called()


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
    with pytest.raises(AmbiguousVenueOrder):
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
