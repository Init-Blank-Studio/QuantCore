"""Independent pre-trade hard risk guard, circuit breakers, and No-Trade Zone."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderIntent, OrderSide, RiskConfig, make_client_order_id


@dataclass(frozen=True)
class RiskDecision:
    approved_weights: dict[str, float]
    orders: list[OrderIntent]
    halted: bool
    halt_reason: str | None


class RiskManager:
    """Enforces exposure limits, No-Trade Zone, min notional, drawdown halts, and KILL_SWITCH."""

    def __init__(self, config: RiskConfig, workspace_root: Path = Path(".")) -> None:
        self.config = config
        self.workspace_root = workspace_root
        self.halted: bool = False
        self.halt_reason: str | None = None
        self.cooldown_remaining: int = 0
        self.risk_peak_equity: float | None = None
        self._bar_counter: int = 0

    def kill_switch_active(self) -> bool:
        return (self.workspace_root / self.config.kill_switch_file).exists()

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

        # 2. Check trailing drawdown & daily loss circuit breakers (evaluated on EVERY bar)
        if self.risk_peak_equity is None or eq > self.risk_peak_equity:
            self.risk_peak_equity = eq
        dd = max(0.0, (self.risk_peak_equity - eq) / self.risk_peak_equity) if self.risk_peak_equity > 0 else 0.0
        daily_loss = ledger.daily_loss_pct(eq)

        if self.halted:
            if self.cooldown_remaining > 0:
                self.cooldown_remaining -= 1
            if self.cooldown_remaining == 0:
                # Re-arm cleanly after cooldown by resetting risk baselines (ledger.peak stays honest)
                self.halted = False
                self.halt_reason = None
                self.risk_peak_equity = eq
                ledger.day_start_equity_usd = eq
                dd = 0.0
                daily_loss = 0.0

        if not self.halted:
            if dd >= self.config.max_trailing_drawdown_pct:
                self.halted = True
                self.halt_reason = f"Trailing drawdown {dd:.2%} >= {self.config.max_trailing_drawdown_pct:.2%}"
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

        # 2.5 Rebalance cadence gate (emergency flattens above always execute immediately)
        self._bar_counter += 1
        if self.config.rebalance_every_n_bars > 1 and ((self._bar_counter - 1) % self.config.rebalance_every_n_bars != 0):
            return RiskDecision(current_weights, [], False, None)

        # 3. Clamp per-asset weights and enforce allow_short
        approved: dict[str, float] = {}
        for s in all_symbols:
            w = float(raw_targets.get(s, 0.0))
            if not self.config.allow_short and w < 0.0:
                w = 0.0
            w = max(-self.config.max_single_asset_weight, min(self.config.max_single_asset_weight, w))
            approved[s] = w

        # 4. Enforce gross & net exposure caps proportionally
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
        # Process sells/reductions before buys so spot cash is freed first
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

            # Allow closing an existing residual position even if below min_notional only if > $1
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
