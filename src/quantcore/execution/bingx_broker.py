"""BingX execution with explicit venue constraints and durable order identities."""

from __future__ import annotations

import logging
import math
import time
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from typing import Any

import ccxt

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import Fill, OrderIntent, OrderStatus, VenueCostConfig
from quantcore.execution.base import BrokerAdapter, ReconciliationError, ReconciliationReport
from quantcore.execution.bingx_time import bingx_error_summary, sync_bingx_time
from quantcore.ops.state_db import StateDB


class PendingVenueOrder(ReconciliationError):
    """A submitted intent cannot yet be accounted for as a terminal venue order."""


def _order_id(order):
    info = order.get("info") or {}
    return order.get("clientOrderId") or order.get("clientOrderID") or info.get("clientOrderID") or info.get("clientOrderId")


def _equity_from_info(info):
    if isinstance(info, dict):
        value = info.get("equity")
        if value is not None:
            return _finite(value, "venue equity")
        for key in ("balance", "data"):
            found = _equity_from_info(info.get(key))
            if found is not None:
                return found
    elif isinstance(info, list):
        for item in info:
            if isinstance(item, dict) and item.get("asset", "USDT") == "USDT":
                found = _equity_from_info(item)
                if found is not None:
                    return found
    return None


def _finite(value, label):
    amount = float(value)
    if not math.isfinite(amount):
        raise ReconciliationError(f"Invalid {label}")
    return amount


def _retry_read(call, *args, **kwargs):
    for attempt in range(3):
        try:
            return call(*args, **kwargs)
        except ccxt.OperationFailed:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


class BingXBroker(BrokerAdapter):
    """Execute in base units internally and convert to venue contracts at the boundary."""

    def __init__(
        self, *, state_db: StateDB, run_id: str, costs: VenueCostConfig, exchange: Any | None = None,
        api_key: str = "", api_secret: str = "", live: bool = False, confirm_live: bool = False,
        is_swap: bool = True, default_leverage: int = 2,
    ) -> None:
        self.state_db = state_db
        self.run_id = run_id
        self.costs = costs
        self.is_swap = is_swap
        self.default_leverage = default_leverage
        self.dry_run = not (live and confirm_live)
        if not self.dry_run and (not api_key or not api_secret) and exchange is None:
            raise ValueError("Live BingX trading requires API credentials")
        self.exchange = exchange if exchange is not None else ccxt.bingx({
            "apiKey": api_key, "secret": api_secret, "enableRateLimit": True, "timeout": 20000,
            "options": {"defaultType": "swap" if is_swap else "spot", "adjustForTimeDifference": True},
            "verbose": False,
        })
        self._markets = None
        self._time_sync_pending = exchange is None and not self.dry_run
        self._configured = set()
        self._execution_minimums = {}
        self._reduce_only_session = False
        self._venue_amounts = {}
        self._capital_envelope = None

    def _ensure_time_sync(self) -> None:
        if self._time_sync_pending:
            try:
                sync_bingx_time(self.exchange)
            except Exception as exc:
                logging.getLogger(__name__).warning("BingX time sync failed: %s", bingx_error_summary(exc))
            else:
                self._time_sync_pending = False

    def _ensure_markets(self) -> dict:
        if self._markets is None:
            loaded = self.exchange.load_markets()
            self._markets = loaded or self.exchange.markets
        return self._markets

    def _market_rules(self, symbol):
        market = self._ensure_markets()[symbol]
        limits = market.get("limits") or {}
        raw = market.get("info") or {}
        step = raw.get("stepSize") or (market.get("precision") or {}).get("amount")
        # CCXT BingX publishes a tick size; interpreting decimal places as a step would oversize orders.
        if raw.get("stepSize") is None and getattr(self.exchange, "precisionMode", ccxt.TICK_SIZE) != ccxt.TICK_SIZE:
            raise ValueError(f"Unsupported amount precision for {symbol}")
        contract_value = market.get("contractSize") if self.is_swap else 1
        min_value = (limits.get("amount") or {}).get("min")
        if step is None or contract_value is None or min_value is None:
            raise ValueError(f"Missing BingX amount constraints for {symbol}")
        contract = Decimal(str(contract_value))
        venue_step = Decimal(str(step))
        min_amount = Decimal(str(min_value))
        min_cost = Decimal(str((limits.get("cost") or {}).get("min") or 0))
        if (not all(n.is_finite() for n in (contract, venue_step, min_amount, min_cost))
                or min(contract, venue_step) <= 0 or min(min_cost, min_amount) < 0):
            raise ValueError(f"Invalid BingX contract constraints for {symbol}")
        return contract, venue_step * contract, min_amount * contract, min_cost

    def _round_amount_down(self, symbol: str, qty: float) -> float:
        _, step, _, _ = self._market_rules(symbol)
        requested = Decimal(str(qty))
        return float((requested / step).to_integral_value(rounding=ROUND_DOWN) * step) if requested > 0 else 0.0

    def _round_full_flatten(self, symbol: str, qty: float) -> float:
        _, step, _, _ = self._market_rules(symbol)
        wanted = Decimal(str(qty))
        venue_amount = self._venue_amounts.get(symbol)
        limit = min(wanted, venue_amount) if venue_amount is not None else wanted
        nearest = (limit / step).to_integral_value(rounding=ROUND_HALF_UP) * step
        # Absorb representation noise only. Never round a genuinely off-step balance up.
        epsilon = Decimal(str(4 * math.ulp(float(limit))))
        if abs(nearest - limit) <= epsilon and (
            venue_amount is None or nearest <= venue_amount
        ):
            return float(nearest)
        return float((limit / step).to_integral_value(rounding=ROUND_DOWN) * step)

    def set_capital_envelope(self, marks, max_gross_usd):
        self._capital_envelope = (dict(marks), max_gross_usd) if max_gross_usd is not None else None

    def _within_capital_envelope(self, intent, ledger, quantity):
        if self._capital_envelope is None:
            return True
        marks, limit = self._capital_envelope
        gross = sum(abs(position.qty) * marks[symbol] for symbol, position in ledger.positions.items())
        held = ledger.position_qty(intent.symbol)
        after = held + (quantity if intent.side.value == "buy" else -quantity)
        return gross + (abs(after) - abs(held)) * marks[intent.symbol] <= limit + 1e-10

    def require_reduce_only(self):
        if self.is_swap and self.exchange.fetch_position_mode().get("hedged") is not False:
            raise ReconciliationError("Emergency flatten requires verified one-way position mode")
        self._reduce_only_session = True

    def compute_dynamic_min_notionals(self, symbols, prices, floor_usd=7.0, buffer=1.10):
        output = {}
        for symbol in symbols:
            _, _, minimum, cost = self._market_rules(symbol)
            price = _finite(prices[symbol], "market price")
            if price <= 0:
                raise ValueError(f"Invalid BingX mark for {symbol}")
            output[symbol] = float(max(Decimal(str(floor_usd)),
                                       max(cost, minimum * Decimal(str(price))) * Decimal(str(buffer))))
        self._execution_minimums = output
        return output

    def quote_marks(self, symbols):
        tickers = _retry_read(self.exchange.fetch_tickers, list(symbols))
        marks = {}
        for symbol in symbols:
            ticker = tickers.get(symbol) or {}
            bid, ask = ticker.get("bid"), ticker.get("ask")
            price = (float(bid) + float(ask)) / 2 if bid and ask and float(bid) <= float(ask) else ticker.get("last")
            if price is None or _finite(price, "BingX quote") <= 0:
                raise ReconciliationError(f"Missing current BingX quote for {symbol}")
            marks[symbol] = float(price)
        return marks

    def live_account(self, prices=None):
        self._ensure_time_sync()
        balance = _retry_read(self.exchange.fetch_balance)
        totals = balance.get("total") or {}
        if self.is_swap:
            raw_positions = _retry_read(self.exchange.fetch_positions)
            positions, venue_amounts, unrealized = {}, {}, 0.0
            for row in raw_positions:
                contracts = _finite(row.get("contracts") or 0, "venue contracts")
                if not contracts:
                    continue
                symbol, side = row.get("symbol"), row.get("side")
                if not symbol or side not in ("long", "short") or symbol in positions:
                    raise ReconciliationError("Venue holds an unrecognized or hedged position")
                size = row.get("contractSize")
                if size is None:
                    size = self._market_rules(symbol)[0]
                size = _finite(size, "contract size")
                if size <= 0 or contracts < 0:
                    raise ReconciliationError("Invalid position quantity or contract size")
                venue_amounts[symbol] = Decimal(str(contracts)) * Decimal(str(size))
                positions[symbol] = float(venue_amounts[symbol]) * (1 if side == "long" else -1)
                unrealized += _finite(row.get("unrealizedPnl") or 0, "unrealized PnL")
            equity = _equity_from_info(balance.get("info"))
            if equity is None:
                if totals.get("USDT") is None:
                    raise ReconciliationError("Venue supplied neither equity nor a USDT balance")
                equity = _finite(totals["USDT"], "USDT balance") + unrealized
            self._venue_amounts = venue_amounts
            return equity, positions

        positions = {}
        equity = _finite(totals.get("USDT") or 0, "USDT balance")
        for symbol, price in (prices or {}).items():
            quantity = _finite(totals.get(symbol.split("/")[0]) or 0, "spot position")
            if quantity:
                positions[symbol] = quantity
                equity += quantity * price
        return equity, positions

    def _set_or_verify(self, setter, getter, field, expected):
        if getter().get(field) == expected:
            return
        try:
            setter()
        except ccxt.ExchangeError as exc:
            if "already" not in str(exc).casefold() and "no need" not in str(exc).casefold():
                raise
        if getter().get(field) != expected:
            raise ReconciliationError(f"BingX did not confirm the requested {field}")

    def preflight_live_account(
        self, symbols, *, max_capital_usd=350.0, min_capital_usd=150.0,
        require_withdrawals_disabled=True, require_flat=False, configure_modes=True, cold=True,
        prices=None, floor_usd=7.0, buffer=1.10,
    ):
        if self.dry_run:
            return {"ok": True, "dry_run": True, "dynamic_min_notionals": {}}
        from quantcore.ops.live_runner import _key_permissions

        sync_bingx_time(self.exchange)
        self._time_sync_pending = False
        self._ensure_markets()
        permissions = _key_permissions(self.exchange)
        if require_withdrawals_disabled and (
            not isinstance(permissions, dict) or permissions.get("enableWithdrawals") is not False
        ):
            raise PermissionError("BingX withdrawals must be explicitly verified as disabled")
        equity, positions = self.live_account(prices)
        if cold and not min_capital_usd <= equity <= max_capital_usd:
            raise ValueError("BingX equity is outside the Canary capital fuse")
        if require_flat and positions:
            raise ReconciliationError("Cold start refused: venue has unmanaged positions")
        capital_floor_breached = equity < min_capital_usd
        if (unexpected := positions.keys() - set(symbols)) and configure_modes and not capital_floor_breached:
            raise ReconciliationError(f"Venue holds positions outside the Canary universe: {sorted(unexpected)}")

        if self.is_swap:
            if configure_modes and not capital_floor_breached:
                self._reduce_only_session = False
                self._set_or_verify(
                    lambda: self.exchange.set_position_mode(False), self.exchange.fetch_position_mode, "hedged", False,
                )
                for symbol in symbols:
                    self._set_or_verify(
                        lambda: self.exchange.set_margin_mode("cross", symbol),
                        lambda: self.exchange.fetch_margin_mode(symbol), "marginMode", "cross",
                    )
                    self.exchange.set_leverage(self.default_leverage, symbol, {"side": "BOTH"})
                    self._configured.add(symbol)
            else:
                self.require_reduce_only()

        minimums = {}
        if configure_modes and not capital_floor_breached:
            marks = prices if prices is not None else self.quote_marks(symbols)
            minimums = self.compute_dynamic_min_notionals(symbols, marks, floor_usd, buffer)
        return {
            "ok": True, "dry_run": False, "venue_equity_usd": equity, "venue_positions": positions,
            "key_permissions": permissions,
            "dynamic_min_notionals": minimums, "capital_cap_active": equity > max_capital_usd,
            "capital_floor_breached": capital_floor_breached,
        }

    def _lookup_order(self, intent):
        # If any required listing fails, do not interpret it as the absence of an order.
        opened = _retry_read(self.exchange.fetch_open_orders, intent.symbol)
        closed = _retry_read(self.exchange.fetch_orders, intent.symbol, limit=20)
        matches = [row for row in (*closed, *opened) if _order_id(row) == intent.client_order_id]
        if len({row.get("id") for row in matches}) > 1:
            raise PendingVenueOrder("Multiple venue order IDs match the same client order ID")
        if matches:
            return matches[0]
        if getattr(self.exchange, "has", {}).get("fetchOrder"):
            try:
                exact = _retry_read(
                    self.exchange.fetch_order, None, intent.symbol, {"clientOrderId": intent.client_order_id},
                )
            except ccxt.OrderNotFound:
                return None
            if _order_id(exact) == intent.client_order_id:
                return exact
        return None

    def _accept_venue_order(self, order, intent, ledger, execution_price, *, recovered=False):
        status = str(order.get("status") or "").lower()
        if status not in {"closed", "canceled", "rejected", "expired", "filled"}:
            raise PendingVenueOrder("BingX order is not confirmed terminal; no new order was retried")
        if order.get("filled") is None:
            raise PendingVenueOrder("BingX did not provide the confirmed filled quantity")
        contract = self._market_rules(intent.symbol)[0] if self.is_swap else 1
        amount = _finite(order["filled"], "confirmed fill quantity") * float(contract)
        if (amount < 0 or amount > intent.qty + 1e-10 or order.get("symbol", intent.symbol) != intent.symbol
                or order.get("side", intent.side.value) != intent.side.value
                or _order_id(order) not in (None, intent.client_order_id)):
            raise PendingVenueOrder("BingX returned a fill that conflicts with the submitted intent")
        if not amount:
            terminal = OrderStatus.REJECTED if status == "rejected" else OrderStatus.CANCELED
            self.state_db.update_order_status(intent.client_order_id, terminal)
            return None
        price = _finite(order.get("average") or order.get("price") or 0, "confirmed fill price")
        if price <= 0 or not order.get("id"):
            raise PendingVenueOrder("BingX did not provide the confirmed fill price or order ID")
        fee_info = order.get("fee") or {}
        fee = fee_info.get("cost")
        if fee is not None and fee_info.get("currency") not in (None, "USDT"):
            raise PendingVenueOrder("BingX fill fee is not denominated in USDT")
        if fee is None:
            fee = amount * price * self.costs.taker_fee
        fill = ledger.apply_fill(
            client_order_id=intent.client_order_id, venue_order_id=str(order["id"]),
            timestamp=intent.timestamp, symbol=intent.symbol, side=intent.side, qty=amount,
            decision_price=intent.decision_price, fill_price=price, fee_usd=_finite(fee, "fill fee"),
            reason=intent.reason + ("_recovered" if recovered else ""),
        )
        self.state_db.record_fill(fill)
        return fill

    def recover_pending(self, intent, ledger):
        """Resolve a durable pending intent by reads only; never resend an ambiguous order."""
        if self.dry_run:
            raise PendingVenueOrder("Unfinished dry-run order requires local review")
        self._ensure_time_sync()
        found = self._lookup_order(intent)
        if found is None:
            raise PendingVenueOrder("Pending order not found at BingX; resolve the client ID before continuing")
        return self._accept_venue_order(found, intent, ledger, intent.decision_price, recovered=True)

    def _claim_order(self, intent):
        if not self.state_db.record_order_intent(self.run_id, intent, OrderStatus.PENDING):
            raise PendingVenueOrder("Client order ID was claimed concurrently")

    def submit_order(self, intent: OrderIntent, ledger: PortfolioLedger, execution_price: float) -> Fill | None:
        existing = self.state_db.get_order_status(intent.client_order_id)
        if existing is not None:
            if existing == OrderStatus.PENDING.value:
                return self.recover_pending(intent, ledger)
            return None
        if self.dry_run:
            self._claim_order(intent)
            slip = self.costs.slippage_bps / 10_000 * self.costs.cost_multiplier
            price = execution_price * (1 + slip if intent.side.value == "buy" else 1 - slip)
            fill = ledger.apply_fill(
                client_order_id=intent.client_order_id, venue_order_id=f"dry_{intent.client_order_id}",
                timestamp=intent.timestamp, symbol=intent.symbol, side=intent.side, qty=intent.qty,
                decision_price=intent.decision_price, fill_price=price,
                fee_usd=intent.qty * price * self.costs.taker_fee * self.costs.cost_multiplier,
                reason=intent.reason,
            )
            self.state_db.record_fill(fill)
            return fill

        self._ensure_time_sync()
        contract, _, min_amount, min_cost = self._market_rules(intent.symbol)
        held = ledger.position_qty(intent.symbol)
        opposite = held * (1 if intent.side.value == "buy" else -1) < 0
        flatten = "flatten" in intent.reason or intent.reason in {"hard_drawdown_permanent_halt", "risk_circuit_breaker"}
        reducing = flatten or (opposite and intent.qty <= abs(held) + 1e-12)
        wanted = min(intent.qty, abs(held)) if reducing and opposite else 0.0 if reducing else intent.qty
        if flatten and wanted and wanted == abs(held):
            quantity = self._round_full_flatten(intent.symbol, wanted)
        else:
            quantity = self._round_amount_down(intent.symbol, wanted)
        amount = Decimal(str(quantity))
        price = Decimal(str(execution_price))
        policy_floor = Decimal(str(self._execution_minimums.get(intent.symbol, 0)))
        rejected = price <= 0 or not quantity or (
            not reducing and (amount < min_amount or amount * price < max(min_cost, policy_floor)
                              or not self._within_capital_envelope(intent, ledger, quantity))
        )
        if rejected:
            self.state_db.record_order_intent(self.run_id, intent, OrderStatus.REJECTED)
            return None
        if self._reduce_only_session and not reducing:
            raise PermissionError("Emergency session cannot increase a position")
        if self.is_swap and intent.symbol not in self._configured and not self._reduce_only_session:
            self.exchange.set_leverage(self.default_leverage, intent.symbol, {"side": "BOTH"})
            self._configured.add(intent.symbol)
        params = {"clientOrderId": intent.client_order_id}
        if self.is_swap:
            params["positionSide"] = "BOTH"
            if reducing:
                params["reduceOnly"] = True
        self._claim_order(intent)
        order = self.exchange.create_order(
            symbol=intent.symbol, type="market", side=intent.side.value, amount=float(amount / contract), params=params,
        )
        if str(order.get("status") or "").lower() not in {"closed", "canceled", "rejected", "expired", "filled"}:
            found = self._lookup_order(intent)
            if found is None:
                raise PendingVenueOrder("BingX order was submitted without a confirmed fill; resolve before continuing")
            order = found
        return self._accept_venue_order(order, intent, ledger, execution_price)

    def reconcile(self, ledger: PortfolioLedger, prices: dict[str, float], tolerance_usd: float = 2.0,
                  tolerance_pct: float = 0.015, *,
                  venue_account=None, cash_rebase_above=None):
        if not all(math.isfinite(value) and value >= 0 for value in (tolerance_usd, tolerance_pct)):
            raise ValueError("Reconciliation tolerances must be finite and nonnegative")
        local = ledger.equity(prices)
        tolerance = max(tolerance_usd, tolerance_pct * max(local, 1.0))
        if self.dry_run:
            return ReconciliationReport(True, local, local, 0.0, {}, effective_tolerance_usd=tolerance)
        venue, positions = self.live_account(prices) if venue_account is None else venue_account
        mismatched = {}
        for symbol in sorted(positions.keys() | ledger.positions.keys()):
            expected, actual = ledger.position_qty(symbol), positions.get(symbol, 0.0)
            if not math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-10):
                mismatched[symbol] = (expected, actual)
        diff = abs(local - venue)
        if (not mismatched and diff > tolerance and cash_rebase_above is not None
                and venue > max(cash_rebase_above, local)):
            # A positive equity difference above the fuse can be a top-up. Never rebase positions.
            ledger.cash_usd += venue - local
            local, diff = venue, 0.0
        if mismatched or diff > tolerance:
            raise ReconciliationError(
                f"BingX reconciliation failed: equity difference {diff:.2f} USD / "
                f"effective tolerance {tolerance:.2f} USD; positions={mismatched}"
            )
        return ReconciliationReport(True, local, venue, diff, {}, effective_tolerance_usd=tolerance)
