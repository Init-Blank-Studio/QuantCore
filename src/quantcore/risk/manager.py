"""Independent pre-trade hard risk guard, circuit breakers, and No-Trade Zone.

Design invariants:
  - Soft circuit breakers (trailing DD from risk_peak_equity & daily UTC loss from
    risk_day_start_equity) flatten positions and enter cooldown, then re-arm cleanly
    without mutating PortfolioLedger's honest reporting fields.
  - Hard lifetime drawdown ceiling (`max_hard_drawdown_pct` measured strictly against
    `ledger.peak_equity_usd`) triggers a non-resettable `permanent_halt` requiring
    explicit manual operator intervention.
  - All risk state is serializable (`to_state_dict` / `load_state_dict`) for SQLite
    persistence across process restarts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderIntent, OrderSide, RiskConfig, make_client_order_id


@dataclass(frozen=True)
class RiskDecision:
    approved_weights: dict[str, float]
    orders: list[OrderIntent]
    halted: bool
    halt_reason: str | None


class RiskManager:
    """Enforces exposure limits, No-Trade Zone, min notional, soft/hard halts, and KILL_SWITCH."""

    def __init__(self, config: RiskConfig, workspace_root: Path = Path(".")) -> None:
        self.config = config
        self.workspace_root = workspace_root
        self.halted: bool = False
        self.permanent_halt: bool = False
        self.halt_reason: str | None = None
        self.cooldown_remaining: int = 0
        self.risk_peak_equity: float | None = None
        self.risk_day_start_utc: str | None = None
        self.risk_day_start_equity: float | None = None
        self.bar_counter: int = 0

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize complete risk state for crash-safe persistence."""
        return {
            "halted": self.halted,
            "permanent_halt": self.permanent_halt,
            "halt_reason": self.halt_reason,
            "cooldown_remaining": self.cooldown_remaining,
            "risk_peak_equity": self.risk_peak_equity,
            "risk_day_start_utc": self.risk_day_start_utc,
            "risk_day_start_equity": self.risk_day_start_equity,
            "bar_counter": self.bar_counter,
        }

    def load_state_dict(self, data: dict[str, Any]) -> None:
        """Restore persisted risk state on startup (preserving halts, cooldowns, peaks, cadence)."""
        self.halted = bool(data.get("halted", False))
        self.permanent_halt = bool(data.get("permanent_halt", False))
        self.halt_reason = data.get("halt_reason")
        self.cooldown_remaining = int(data.get("cooldown_remaining", 0))
        rp = data.get("risk_peak_equity")
        self.risk_peak_equity = float(rp) if rp is not None else None
        self.risk_day_start_utc = data.get("risk_day_start_utc")
        rde = data.get("risk_day_start_equity")
        self.risk_day_start_equity = float(rde) if rde is not None else None
        self.bar_counter = int(data.get("bar_counter", 0))

    def clear_permanent_halt(self, current_equity: float) -> None:
        """Explicit manual operator override to clear a hard cumulative drawdown halt."""
        self.permanent_halt = False
        self.halted = False
        self.halt_reason = None
        self.cooldown_remaining = 0
        self.risk_peak_equity = float(current_equity)
        self.risk_day_start_equity = float(current_equity)

    def is_rebalance_bar(self) -> bool:
        """Return True if the current bar_counter aligns with the configured rebalance cadence."""
        n = self.config.rebalance_every_n_bars
        if n <= 1:
            return True
        return ((self.bar_counter - 1) % n) == 0

    def should_compute_next_targets(self) -> bool:
        """Return True at bar t close if bar t+1 will execute a scheduled rebalance."""
        n = self.config.rebalance_every_n_bars
        if n <= 1:
            return True
        return (self.bar_counter % n) == 0

    def kill_switch_active(self) -> bool:
        return (self.workspace_root / self.config.kill_switch_file).exists()

    def _update_risk_daily_baseline(self, timestamp: datetime, equity: float) -> float:
        """Maintain risk-local UTC daily equity baseline without mutating PortfolioLedger."""
        day_str = timestamp.strftime("%Y-%m-%d")
        if self.risk_day_start_utc != day_str or self.risk_day_start_equity is None:
            self.risk_day_start_utc = day_str
            self.risk_day_start_equity = equity
        if self.risk_day_start_equity <= 0:
            return 0.0
        return max(0.0, (self.risk_day_start_equity - equity) / self.risk_day_start_equity)

    def evaluate(
        self,
        *,
        run_id: str,
        timestamp: datetime,
        raw_targets: dict[str, float],
        ledger: PortfolioLedger,
        prices: dict[str, float],
        min_notional_by_symbol: dict[str, float] | None = None,
    ) -> RiskDecision:
        """Sanitize strategy target weights into safe, cost-aware executable order intents."""
        eq = ledger.equity(prices)
        current_weights = ledger.current_weights(prices)
        all_symbols = sorted(set(raw_targets.keys()) | set(current_weights.keys()))

        # Advance unified bar cadence counter consistently on every evaluated bar
        self.bar_counter += 1

        # 1. Check manual KILL_SWITCH file
        if self.kill_switch_active():
            self.halted = True
            self.halt_reason = "KILL_SWITCH file active"
            approved = {s: 0.0 for s in all_symbols}
            orders = self._build_orders(
                run_id=run_id,
                timestamp=timestamp,
                approved=approved,
                current_weights=current_weights,
                equity=eq,
                prices=prices,
                min_notional_by_symbol=min_notional_by_symbol,
                force_flatten=True,
                reason="kill_switch_flatten",
            )
            return RiskDecision(approved, orders, True, self.halt_reason)

        # 2. Non-resettable HARD lifetime drawdown ceiling (against honest ledger.peak_equity_usd)
        lifetime_peak = max(ledger.peak_equity_usd, eq)
        hard_dd = max(0.0, (lifetime_peak - eq) / lifetime_peak) if lifetime_peak > 0 else 0.0
        if self.permanent_halt or hard_dd >= self.config.max_hard_drawdown_pct:
            self.permanent_halt = True
            self.halted = True
            self.halt_reason = (
                f"PERMANENT HARD HALT: cumulative DD {hard_dd:.2%} >= {self.config.max_hard_drawdown_pct:.2%} "
                "(manual reset required)"
            )
            approved = {s: 0.0 for s in all_symbols}
            orders = self._build_orders(
                run_id=run_id,
                timestamp=timestamp,
                approved=approved,
                current_weights=current_weights,
                equity=eq,
                prices=prices,
                min_notional_by_symbol=min_notional_by_symbol,
                force_flatten=True,
                reason="hard_drawdown_permanent_halt",
            )
            return RiskDecision(approved, orders, True, self.halt_reason)

        # 3. Soft circuit breakers (isolated from ledger reporting fields)
        if self.risk_peak_equity is None:
            self.risk_peak_equity = max(ledger.peak_equity_usd, eq)
        elif eq > self.risk_peak_equity:
            self.risk_peak_equity = eq
        soft_dd = max(0.0, (self.risk_peak_equity - eq) / self.risk_peak_equity) if self.risk_peak_equity > 0 else 0.0
        daily_loss = self._update_risk_daily_baseline(timestamp, eq)

        if self.halted:
            if self.cooldown_remaining > 0:
                self.cooldown_remaining -= 1
            if self.cooldown_remaining == 0:
                # Re-arm cleanly after cooldown by resetting ONLY risk-internal baselines
                self.halted = False
                self.halt_reason = None
                self.risk_peak_equity = eq
                self.risk_day_start_equity = eq
                soft_dd = 0.0
                daily_loss = 0.0

        if not self.halted:
            if soft_dd >= self.config.max_trailing_drawdown_pct:
                self.halted = True
                self.halt_reason = f"Trailing drawdown {soft_dd:.2%} >= {self.config.max_trailing_drawdown_pct:.2%}"
                self.cooldown_remaining = self.config.cooldown_bars_after_halt
            elif daily_loss >= self.config.max_daily_loss_pct:
                self.halted = True
                self.halt_reason = f"Daily loss {daily_loss:.2%} >= {self.config.max_daily_loss_pct:.2%}"
                self.cooldown_remaining = max(1, self.config.cooldown_bars_after_halt // 3)

        if self.halted:
            approved = {s: 0.0 for s in all_symbols}
            orders = self._build_orders(
                run_id=run_id,
                timestamp=timestamp,
                approved=approved,
                current_weights=current_weights,
                equity=eq,
                prices=prices,
                min_notional_by_symbol=min_notional_by_symbol,
                force_flatten=True,
                reason="risk_circuit_breaker",
            )
            return RiskDecision(approved, orders, True, self.halt_reason)

        # 4. Rebalance cadence gate (emergency flattens above always execute immediately)
        if not self.is_rebalance_bar():
            return RiskDecision(current_weights, [], False, None)

        # 5. Clamp per-asset weights and enforce allow_short
        approved = {}
        for s in all_symbols:
            w = float(raw_targets.get(s, 0.0))
            if not self.config.allow_short and w < 0.0:
                w = 0.0
            w = max(-self.config.max_single_asset_weight, min(self.config.max_single_asset_weight, w))
            approved[s] = w

        # 6. Enforce gross & net exposure caps proportionally
        gross = sum(abs(w) for w in approved.values())
        if gross > self.config.max_gross_exposure and gross > 1e-12:
            scale = self.config.max_gross_exposure / gross
            approved = {s: w * scale for s, w in approved.items()}

        net = sum(approved.values())
        if abs(net) > self.config.max_net_exposure and abs(net) > 1e-12:
            scale = self.config.max_net_exposure / abs(net)
            approved = {s: w * scale for s, w in approved.items()}

        orders = self._build_orders(
            run_id=run_id,
            timestamp=timestamp,
            approved=approved,
            current_weights=current_weights,
            equity=eq,
            prices=prices,
            min_notional_by_symbol=min_notional_by_symbol,
            force_flatten=False,
            reason="rebalance",
        )
        return RiskDecision(approved, orders, False, None)

    def _build_orders(
        self,
        *,
        run_id: str,
        timestamp: datetime,
        approved: dict[str, float],
        current_weights: dict[str, float],
        equity: float,
        prices: dict[str, float],
        min_notional_by_symbol: dict[str, float] | None,
        force_flatten: bool,
        reason: str,
    ) -> list[OrderIntent]:
        if equity <= 1e-6:
            return []

        orders: list[OrderIntent] = []
        deltas: list[tuple[str, float, float]] = []
        for sym, target_w in approved.items():
            px = prices.get(sym)
            if px is None or px <= 0:
                continue
            cur_w = current_weights.get(sym, 0.0)
            dw = target_w - cur_w

            # No-Trade Zone (Deadband): skip tiny weight drift unless explicitly flattening to 0
            is_exit = abs(target_w) < 1e-9 and abs(cur_w) > 1e-9
            if not force_flatten and not is_exit and abs(dw) < self.config.rebalance_deadband_weight:
                continue

            delta_usd = dw * equity
            min_notional = self.config.min_order_notional_usd
            if min_notional_by_symbol and sym in min_notional_by_symbol:
                min_notional = max(min_notional, float(min_notional_by_symbol[sym]))

            if abs(delta_usd) < min_notional:
                if not (is_exit and abs(delta_usd) >= 1.0):
                    continue
            deltas.append((sym, delta_usd, px))

        # Sells first, buys second
        deltas.sort(key=lambda item: item[1])
        for sym, delta_usd, px in deltas:
            side = OrderSide.BUY if delta_usd > 0 else OrderSide.SELL
            qty = abs(delta_usd) / px
            if qty <= 1e-12:
                continue
            cid = make_client_order_id(run_id, timestamp, sym, side)
            orders.append(
                OrderIntent(
                    client_order_id=cid,
                    timestamp=timestamp,
                    symbol=sym,
                    side=side,
                    qty=qty,
                    decision_price=px,
                    reason=reason,
                )
            )
        return orders
