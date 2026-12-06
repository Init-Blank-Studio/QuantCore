"""BingX execution with explicit venue constraints and durable order identities."""

from __future__ import annotations

import logging
import math
import time
from datetime import timedelta
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from types import SimpleNamespace
from typing import Any

import ccxt

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import Fill, OrderIntent, OrderStatus, VenueCostConfig
from quantcore.execution.base import BrokerAdapter, ReconciliationError, ReconciliationReport
from quantcore.execution.bingx_time import bingx_error_summary, sync_bingx_time
from quantcore.ops.state_db import StateDB


_CCXT_BINGX = ccxt.bingx
_MAX_BAR_CLOCK_SKEW_MS = 60_000
_TERMINAL_ORDER_STATUSES = {"closed", "canceled", "rejected", "expired", "filled"}


class CanaryClockError(ReconciliationError):
    """The host cannot establish a closed bar using BingX server time."""


class ReconciliationMismatchError(ReconciliationError):
    """Observed venue holdings or equity disagree with the local ledger."""


class PendingVenueOrder(ReconciliationError):
    """A submitted intent cannot yet be accounted for as a terminal venue order."""


class AmbiguousVenueOrder(PendingVenueOrder):
    """The order request failed after submission may have reached BingX."""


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
    try:
        amount = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ReconciliationError(f"Invalid {label}") from exc
    if not math.isfinite(amount):
        raise ReconciliationError(f"Invalid {label}")
    return amount


def _retry_read(call, *args, **kwargs):
    for attempt in range(3):
        try:
            return call(*args, **kwargs)
        except (ccxt.OperationFailed, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def _preflight_key_permissions(exchange):
    from quantcore.ops.live_runner import _key_permissions

    query = getattr(exchange, "account_v1_private_get_account_apipermissions", None)
    data = {}

    def capture_permissions():
        nonlocal data
        raw = query()
        if isinstance(raw, dict):
            data = raw["data"] if isinstance(raw.get("data"), dict) else raw
        return raw

    # The shared normalizer drops non-boolean fields and legacy mixed-form metadata.
    # Validate that evidence without a second request or a change to the read-only CLI.
    source = exchange if query is None else SimpleNamespace(
        account_v1_private_get_account_apipermissions=capture_permissions,
        account_v1_private_get_account_apirestrictions=getattr(
            exchange, "account_v1_private_get_account_apirestrictions", None,
        ),
    )
    permissions = _key_permissions(source)
    normalized = permissions if isinstance(permissions, dict) else {}
    invalid_ip = any("ipRestrict" in evidence and evidence["ipRestrict"] is not True
                     for evidence in (data, normalized))
    requires_ip = "permissions" in data or "permissions" in normalized or isinstance(exchange, _CCXT_BINGX)
    if invalid_ip or (requires_ip and normalized.get("ipRestrict") is not True):
        raise PermissionError("BingX API key must have IP restriction enabled")
    return permissions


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
            "options": {"defaultType": "swap" if is_swap else "spot", "adjustForTimeDifference": True,
                        "maxRetriesOnFailure": 0},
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
            loaded = _retry_read(self.exchange.load_markets)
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
        if self.is_swap and _retry_read(self.exchange.fetch_position_mode).get("hedged") is not False:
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
        symbols = list(symbols)
        if not symbols:
            return {}
        tickers = _retry_read(self.exchange.fetch_tickers, symbols)
        if not isinstance(tickers, dict):
            raise ReconciliationError("Invalid BingX quotes response")
        marks = {}
        for symbol in symbols:
            ticker = tickers.get(symbol)
            if not isinstance(ticker, dict):
                raise ReconciliationError(f"Missing current BingX quote for {symbol}")
            bid, ask = ticker.get("bid"), ticker.get("ask")
            bid = _finite(bid, "BingX bid") if bid is not None else None
            ask = _finite(ask, "BingX ask") if ask is not None else None
            if bid is not None and ask is not None:
                if not 0 < bid <= ask:
                    raise ReconciliationError(f"Invalid BingX bid/ask for {symbol}")
                price = bid + (ask - bid) / 2
            else:
                price = _finite(ticker.get("last"), "BingX last price")
            if price <= 0:
                raise ReconciliationError(f"Missing current BingX quote for {symbol}")
            marks[symbol] = price
        return marks

    def _swap_positions(self):
        if not isinstance(self.exchange, _CCXT_BINGX):
            return _retry_read(self.exchange.fetch_positions)
        self._ensure_markets()
        # CCXT normalizes a missing data envelope to []. Verify it before parsing.
        response = _retry_read(self.exchange.swap_v2_private_get_user_positions)
        rows = response.get("data") if isinstance(response, dict) and str(response.get("code")) == "0" else None
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ReconciliationError("Invalid BingX positions response")
        for row in rows:
            if _finite(row.get("positionAmt"), "venue contracts") != 0:
                if _finite(row.get("markPrice"), "venue position mark") <= 0:
                    raise ReconciliationError("Invalid venue position mark")
        return self.exchange.parse_positions(rows)

    def open_orders(self, symbol=None):
        if not self.is_swap or not isinstance(self.exchange, _CCXT_BINGX):
            args = () if symbol is None else (symbol,)
            rows = _retry_read(self.exchange.fetch_open_orders, *args)
        else:
            self._ensure_markets()
            params = {} if symbol is None else {"symbol": self._markets[symbol]["id"]}
            response = _retry_read(self.exchange.swapV2PrivateGetTradeOpenOrders, params)
            data = response.get("data") if isinstance(response, dict) and str(response.get("code")) == "0" else None
            rows = data.get("orders") if isinstance(data, dict) else None
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                raise ReconciliationError("Invalid BingX open orders response")
            rows = self.exchange.parse_orders(rows)
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ReconciliationError("Invalid BingX open orders response")
        return rows

    def live_account(self, prices=None):
        self._ensure_time_sync()
        balance = _retry_read(self.exchange.fetch_balance)
        if not isinstance(balance, dict):
            raise ReconciliationError("Invalid BingX balance response")
        totals = balance.get("total")
        if totals is None:
            totals = {}
        if not isinstance(totals, dict):
            raise ReconciliationError("Invalid BingX balance totals")
        if self.is_swap:
            raw_positions = self._swap_positions()
            if not isinstance(raw_positions, list) or not all(isinstance(row, dict) for row in raw_positions):
                raise ReconciliationError("Invalid BingX positions response")
            equity = _equity_from_info(balance.get("info"))
            positions, venue_amounts, unrealized = {}, {}, 0.0
            for row in raw_positions:
                contracts = _finite(row.get("contracts"), "venue contracts")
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
                quantity = _finite(venue_amounts[symbol], "venue position size")
                positions[symbol] = quantity if side == "long" else -quantity
                pnl = row.get("unrealizedPnl")
                if equity is None or pnl is not None:
                    unrealized += _finite(pnl, "unrealized PnL")
            if equity is None:
                if totals.get("USDT") is None:
                    raise ReconciliationError("Venue supplied neither equity nor a USDT balance")
                equity = _finite(_finite(totals["USDT"], "USDT balance") + unrealized, "venue equity")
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
        if _retry_read(getter).get(field) == expected:
            return
        try:
            setter()
        except ccxt.ExchangeError as exc:
            if "already" not in str(exc).casefold() and "no need" not in str(exc).casefold():
                raise
        if _retry_read(getter).get(field) != expected:
            raise ReconciliationError(f"BingX did not confirm the requested {field}")

    def preflight_live_account(
        self, symbols, *, max_capital_usd=350.0, min_capital_usd=150.0,
        require_withdrawals_disabled=True, require_flat=False, configure_modes=True, cold=True,
        prices=None, floor_usd=7.0, buffer=1.10, local_now=None, bar_close=None,
    ):
        if self.dry_run:
            return {"ok": True, "dry_run": True, "dynamic_min_notionals": {}}
        try:
            offset = _retry_read(sync_bingx_time, self.exchange)
        except ValueError as exc:
            raise CanaryClockError("BingX did not return a valid server time offset") from exc
        self._time_sync_pending = False
        if bar_close is not None and (
            abs(offset) > _MAX_BAR_CLOCK_SKEW_MS or local_now - timedelta(milliseconds=offset) < bar_close
        ):
            raise CanaryClockError("BingX clock skew or selected 4H bar still open at the venue")
        self._ensure_markets()
        permissions = _retry_read(_preflight_key_permissions, self.exchange)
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
        opened = self.open_orders(intent.symbol)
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

    def _reported_fill_qty(self, order):
        if not self.is_swap or not isinstance(self.exchange, _CCXT_BINGX):
            return order.get("filled")
        # CCXT infers filled=origQty on closed orders when executedQty is missing.
        raw = order.get("info")
        if not isinstance(raw, dict):
            return None
        for field in ("newOrderResponse", "orderOpenResponse"):
            if isinstance(raw.get(field), dict):
                raw = raw[field]
                break
        return raw.get("executedQty")

    def _accept_venue_order(self, order, intent, ledger, *, recovered=False):
        status = str(order.get("status") or "").lower()
        if status not in _TERMINAL_ORDER_STATUSES:
            raise PendingVenueOrder("BingX order is not confirmed terminal; no new order was retried")
        executed = self._reported_fill_qty(order)
        if executed is None:
            raise PendingVenueOrder("BingX did not provide the confirmed filled quantity")
        contract = self._market_rules(intent.symbol)[0] if self.is_swap else 1
        amount = _finite(executed, "confirmed fill quantity") * float(contract)
        if (amount < 0 or amount > intent.qty + 1e-10 or order.get("symbol", intent.symbol) != intent.symbol
                or order.get("side", intent.side.value) != intent.side.value
                or _order_id(order) not in (None, intent.client_order_id)):
            raise PendingVenueOrder("BingX returned a fill that conflicts with the submitted intent")
        if not amount:
            if status in {"closed", "filled"}:
                raise PendingVenueOrder("BingX reported a filled order with zero confirmed quantity")
            terminal = OrderStatus.REJECTED if status == "rejected" else OrderStatus.CANCELED
            self.state_db.update_order_status(intent.client_order_id, terminal)
            return None
        price = _finite(order.get("average"), "confirmed average fill price")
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
        persisted = self.state_db.conn.execute(
            "SELECT qty FROM orders WHERE client_order_id = ? AND run_id = ?",
            (intent.client_order_id, self.run_id),
        ).fetchone()
        if persisted is None:
            raise PendingVenueOrder("Missing locally persisted order quantity")
        return self._accept_venue_order(found, intent.model_copy(update={"qty": persisted[0]}), ledger, recovered=True)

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
        submitted = intent.model_copy(update={"qty": quantity})
        self._claim_order(submitted)
        try:
            order = self.exchange.create_order(
                symbol=intent.symbol, type="market", side=intent.side.value, amount=float(amount / contract),
                params=params,
            )
        except (ccxt.OperationFailed, TimeoutError, ConnectionError) as exc:
            raise AmbiguousVenueOrder("BingX order outcome unknown; the stored client ID requires recovery") from exc
        if (not isinstance(order, dict) or str(order.get("status") or "").lower() not in _TERMINAL_ORDER_STATUSES
                or self._reported_fill_qty(order) is None):
            found = self._lookup_order(intent)
            if found is None:
                raise PendingVenueOrder("BingX order was submitted without a confirmed fill; resolve before continuing")
            order = found
        return self._accept_venue_order(order, submitted, ledger)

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
        _finite(local, "local equity")
        _finite(venue, "venue equity")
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
            raise ReconciliationMismatchError(
                f"BingX reconciliation failed: equity difference {diff:.2f} USD / "
                f"effective tolerance {tolerance:.2f} USD; positions={mismatched}"
            )
        return ReconciliationReport(True, local, venue, diff, {}, effective_tolerance_usd=tolerance)
