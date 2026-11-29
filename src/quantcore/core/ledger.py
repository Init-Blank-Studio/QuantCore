"""Unified exact accounting ledger for Spot and Linear USDT Perpetual Swaps."""

from __future__ import annotations

from datetime import datetime

from quantcore.core.types import Fill, OrderSide, PortfolioSnapshot, Position


class PortfolioLedger:
    """Exact multi-asset ledger with unified linear USDT mark-to-market accounting.

    Accounting identity (holds for both Spot long-only and Linear USDT Perpetual long/short):
        equity_usd = cash_usd + sum(pos.qty * mark_price[sym])
    """

    def __init__(self, initial_cash_usd: float) -> None:
        if initial_cash_usd <= 0:
            raise ValueError("initial_cash_usd must be positive")
        self.initial_cash_usd = float(initial_cash_usd)
        self.cash_usd = float(initial_cash_usd)
        self.positions: dict[str, Position] = {}
        self.fills: list[Fill] = []
        self.snapshots: list[PortfolioSnapshot] = []
        self.total_fees_usd: float = 0.0
        self.total_funding_usd: float = 0.0
        self.funding_observed_settlements: int = 0
        self.funding_estimated_settlements: int = 0
        self.total_turnover_usd: float = 0.0
        self.peak_equity_usd: float = float(initial_cash_usd)
        self.day_start_utc: str | None = None
        self.day_start_equity_usd: float = float(initial_cash_usd)

    def position_qty(self, symbol: str) -> float:
        pos = self.positions.get(symbol)
        return pos.qty if pos else 0.0

    def equity(self, prices: dict[str, float]) -> float:
        pos_val = 0.0
        for sym, pos in self.positions.items():
            if abs(pos.qty) < 1e-12:
                continue
            px = prices.get(sym)
            if px is None or px <= 0:
                raise KeyError(f"Missing positive mark price for open position {sym}")
            pos_val += pos.qty * px
        return self.cash_usd + pos_val

    def current_weights(self, prices: dict[str, float]) -> dict[str, float]:
        eq = self.equity(prices)
        if eq <= 1e-9:
            return {}
        out: dict[str, float] = {}
        for sym, pos in self.positions.items():
            if abs(pos.qty) < 1e-12:
                continue
            out[sym] = (pos.qty * prices[sym]) / eq
        return out

    def apply_fill(
        self,
        *,
        client_order_id: str,
        venue_order_id: str,
        timestamp: datetime,
        symbol: str,
        side: OrderSide,
        qty: float,
        decision_price: float,
        fill_price: float,
        fee_usd: float,
        reason: str = "rebalance",
    ) -> Fill:
        """Apply an executed fill, updating cash, avg entry price, and realized PnL."""
        if qty <= 0 or fill_price <= 0 or decision_price <= 0 or fee_usd < 0:
            raise ValueError("Invalid fill parameters")

        signed_qty = qty if side == OrderSide.BUY else -qty
        notional = qty * fill_price

        # Linear USDT cash update: buying spends cash, selling receives cash
        self.cash_usd -= signed_qty * fill_price
        self.cash_usd -= fee_usd
        self.total_fees_usd += fee_usd
        self.total_turnover_usd += notional

        pos = self.positions.get(symbol) or Position(symbol=symbol, qty=0.0, avg_entry_price=0.0)
        old_qty = pos.qty
        old_avg = pos.avg_entry_price
        new_qty = old_qty + signed_qty
        realized_pnl = 0.0

        if abs(old_qty) < 1e-12:
            # Opening fresh position
            new_avg = fill_price
        elif (old_qty > 0 and signed_qty > 0) or (old_qty < 0 and signed_qty < 0):
            # Increasing existing position
            new_avg = ((abs(old_qty) * old_avg) + (qty * fill_price)) / abs(new_qty)
        else:
            # Reducing, closing, or flipping position
            closed_qty = min(abs(old_qty), qty)
            if old_qty > 0:
                realized_pnl = closed_qty * (fill_price - old_avg)
            else:
                realized_pnl = closed_qty * (old_avg - fill_price)

            if abs(new_qty) < 1e-12:
                new_qty = 0.0
                new_avg = 0.0
            elif (old_qty > 0 and new_qty > 0) or (old_qty < 0 and new_qty < 0):
                new_avg = old_avg
            else:
                # Flipped across zero
                new_avg = fill_price

        if abs(new_qty) < 1e-12:
            self.positions.pop(symbol, None)
        else:
            self.positions[symbol] = Position(symbol=symbol, qty=new_qty, avg_entry_price=new_avg)

        # Implementation shortfall in bps (positive = adverse slippage + fee cost)
        if side == OrderSide.BUY:
            price_slip_bps = ((fill_price - decision_price) / decision_price) * 10_000.0
        else:
            price_slip_bps = ((decision_price - fill_price) / decision_price) * 10_000.0
        fee_bps = (fee_usd / (qty * decision_price)) * 10_000.0
        shortfall_bps = price_slip_bps + fee_bps

        fill = Fill(
            client_order_id=client_order_id,
            venue_order_id=venue_order_id,
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            qty=qty,
            decision_price=decision_price,
            fill_price=fill_price,
            fee_usd=fee_usd,
            realized_pnl_usd=realized_pnl - fee_usd,
            implementation_shortfall_bps=shortfall_bps,
            reason=reason,
        )
        self.fills.append(fill)
        return fill

    def apply_funding(
        self, prices: dict[str, float], funding_rates: dict[str, float], *,
        estimated_symbols: set[str] | None = None,
    ) -> float:
        """Apply periodic funding cashflow for open perpetual swap positions.

        Convention: positive funding_rate => longs pay shorts (cash -= qty * mark * rate).
        """
        total_cf = 0.0
        estimated = estimated_symbols or set()
        for sym, pos in self.positions.items():
            px = prices.get(sym)
            if abs(pos.qty) < 1e-12 or sym not in funding_rates or px is None or px <= 0:
                continue
            if sym in estimated:
                self.funding_estimated_settlements += 1
            else:
                self.funding_observed_settlements += 1
            cf = -(pos.qty * px * funding_rates[sym])
            self.cash_usd += cf
            total_cf += cf
        self.total_funding_usd += total_cf
        return total_cf

    def mark_to_market(self, timestamp: datetime, prices: dict[str, float], halted: bool) -> PortfolioSnapshot:
        """Record a mark-to-market portfolio snapshot and update peak/daily baselines."""
        eq = self.equity(prices)
        if eq > self.peak_equity_usd:
            self.peak_equity_usd = eq
        dd = max(0.0, (self.peak_equity_usd - eq) / self.peak_equity_usd) if self.peak_equity_usd > 0 else 0.0

        day_str = timestamp.strftime("%Y-%m-%d")
        if self.day_start_utc != day_str:
            self.day_start_utc = day_str
            self.day_start_equity_usd = eq

        weights = self.current_weights(prices)
        gross = sum(abs(w) for w in weights.values())
        net = sum(weights.values())
        pos_map = {sym: pos.qty for sym, pos in self.positions.items() if abs(pos.qty) >= 1e-12}

        snap = PortfolioSnapshot(
            timestamp=timestamp,
            equity_usd=eq,
            cash_usd=self.cash_usd,
            gross_exposure=gross,
            net_exposure=net,
            drawdown_pct=dd,
            halted=halted,
            positions=pos_map,
            weights=weights,
        )
        self.snapshots.append(snap)
        return snap

    def daily_loss_pct(self, current_equity: float) -> float:
        if self.day_start_equity_usd <= 0:
            return 0.0
        return max(0.0, (self.day_start_equity_usd - current_equity) / self.day_start_equity_usd)

    def to_state_dict(self) -> dict:
        """Serialize ledger state for crash-safe persistence."""
        return {
            "initial_cash_usd": self.initial_cash_usd,
            "cash_usd": self.cash_usd,
            "positions": {
                sym: {"qty": p.qty, "avg_entry_price": p.avg_entry_price}
                for sym, p in self.positions.items()
                if abs(p.qty) >= 1e-12
            },
            "total_fees_usd": self.total_fees_usd,
            "total_funding_usd": self.total_funding_usd,
            "funding_observed_settlements": self.funding_observed_settlements,
            "funding_estimated_settlements": self.funding_estimated_settlements,
            "total_turnover_usd": self.total_turnover_usd,
            "peak_equity_usd": self.peak_equity_usd,
            "day_start_utc": self.day_start_utc,
            "day_start_equity_usd": self.day_start_equity_usd,
        }

    def load_state_dict(self, data: dict) -> None:
        """Restore ledger state from persisted snapshot."""
        self.initial_cash_usd = float(data["initial_cash_usd"])
        self.cash_usd = float(data["cash_usd"])
        self.positions = {
            str(sym): Position(symbol=str(sym), qty=float(v["qty"]), avg_entry_price=float(v["avg_entry_price"]))
            for sym, v in (data.get("positions") or {}).items()
            if abs(float(v["qty"])) >= 1e-12
        }
        self.total_fees_usd = float(data.get("total_fees_usd", 0.0))
        self.total_funding_usd = float(data.get("total_funding_usd", 0.0))
        self.funding_observed_settlements = int(data.get("funding_observed_settlements", 0))
        self.funding_estimated_settlements = int(data.get("funding_estimated_settlements", 0))
        self.total_turnover_usd = float(data.get("total_turnover_usd", 0.0))
        self.peak_equity_usd = float(data.get("peak_equity_usd", self.initial_cash_usd))
        self.day_start_utc = data.get("day_start_utc")
        self.day_start_equity_usd = float(data.get("day_start_equity_usd", self.initial_cash_usd))
