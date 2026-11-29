"""Single unified step engine (Backtest / Paper / Live share 100% identical logic)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import PortfolioSnapshot, RiskConfig, VenueCostConfig
from quantcore.execution.base import BrokerAdapter
from quantcore.execution.simulated import SimulatedBroker
from quantcore.ops.state_db import StateDB
from quantcore.risk.manager import RiskManager
from quantcore.strategies.base import BaseStrategy


class _ArrayCol:
    """Zero-copy read-only column view compatible with Series.to_numpy()."""

    __slots__ = ("_arr",)

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def to_numpy(self, dtype: type | str | np.dtype = float) -> np.ndarray:
        return self._arr if self._arr.dtype == dtype else self._arr.astype(dtype)


class _CausalSlice:
    """Zero-copy strictly causal bar window (<= bar_ts) eliminating DataFrame slice overhead."""

    __slots__ = ("_cols", "_n")

    def __init__(self, cols: dict[str, np.ndarray]) -> None:
        self._cols = cols
        self._n = len(cols["close"])

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, key: str) -> _ArrayCol:
        return _ArrayCol(self._cols[key])


@dataclass
class EngineResult:
    run_id: str
    ledger: PortfolioLedger
    snapshots: pd.DataFrame
    fills_count: int
    final_equity_usd: float


class PortfolioEngine:
    """Strictly causal bar-by-bar portfolio engine.

    Order of operations on every bar t:
      1. Settle periodic funding on positions carried into bar t, using bar t OPEN prices.
      2. Execute pending target weights (decided at bar t-1 close) using bar t OPEN prices.
      3. Mark-to-market ledger at bar t CLOSE prices.
      4. Slice strictly causal history (<= bar t) and compute new target weights for bar t+1.
    """

    def __init__(
        self,
        *,
        run_id: str,
        strategy: BaseStrategy,
        risk_config: RiskConfig,
        broker: BrokerAdapter,
        state_db: StateDB | None = None,
        workspace_root: Path = Path("."),
        min_notional_by_symbol: dict[str, float] | None = None,
        is_swap: bool = False,
        default_funding_rate_8h: float = 0.0001,
    ) -> None:
        self.run_id = run_id
        self.strategy = strategy
        self.risk_manager = RiskManager(risk_config, workspace_root=workspace_root)
        self.broker = broker
        self.state_db = state_db
        self.min_notional_by_symbol = min_notional_by_symbol or {}
        self.is_swap = is_swap
        self.default_funding_rate_8h = default_funding_rate_8h
        self.ledger = PortfolioLedger(risk_config.initial_capital_usd)
        self.pending_targets: dict[str, float] = {}
        self.funding_fallback: dict[str, dict[str, float]] = {}

        # Restore persisted ledger, risk state (halts/cooldowns/peaks/cadence), and pending targets on boot
        if self.state_db is not None:
            saved = self.state_db.load_engine_state(self.run_id)
            if saved is not None:
                self.ledger.load_state_dict(saved["ledger"])
                self.risk_manager.load_state_dict(saved["risk"])
                self.pending_targets = saved["pending_targets"]

    def step_bar(
        self,
        *,
        bar_ts: pd.Timestamp,
        open_prices: dict[str, float],
        close_prices: dict[str, float],
        causal_history: dict[str, pd.DataFrame],
        funding_rates: dict[str, float] | None = None,
        reconcile_live: bool = False,
        persist_paper_fills: bool = False,
        estimated_funding_symbols: set[str] | None = None,
        unavailable_opens: set[str] | None = None,
        min_notional_by_symbol: dict[str, float] | None = None,
    ) -> PortfolioSnapshot:
        """Execute one complete bar step identically across backtest, paper, and live."""
        py_ts: datetime = bar_ts.to_pydatetime()
        if py_ts.tzinfo is None:
            py_ts = py_ts.replace(tzinfo=timezone.utc)
        else:
            py_ts = py_ts.astimezone(timezone.utc)

        if self.state_db is not None and self.state_db.is_bar_processed(self.run_id, py_ts):
            # Idempotent skip if restarting on an already-processed bar (safe even when snapshots is empty after reboot)
            if self.ledger.snapshots:
                return self.ledger.snapshots[-1]
            eq = self.ledger.equity(close_prices)
            dd = max(0.0, (self.ledger.peak_equity_usd - eq) / self.ledger.peak_equity_usd) if self.ledger.peak_equity_usd > 0 else 0.0
            weights = self.ledger.current_weights(close_prices)
            return PortfolioSnapshot(
                timestamp=py_ts,
                equity_usd=eq,
                cash_usd=self.ledger.cash_usd,
                gross_exposure=sum(abs(w) for w in weights.values()),
                net_exposure=sum(weights.values()),
                drawdown_pct=dd,
                halted=self.risk_manager.halted,
                positions={s: p.qty for s, p in self.ledger.positions.items() if abs(p.qty) >= 1e-12},
                weights=weights,
            )

        order_prices = (
            {sym: px for sym, px in open_prices.items() if sym not in unavailable_opens}
            if unavailable_opens else open_prices
        )
        active = bool(
            self.pending_targets or self.ledger.positions or self.risk_manager.halted or self.risk_manager.permanent_halt
        )
        on_settlement = (
            py_ts.hour % 8 == 0 and py_ts.minute == py_ts.second == py_ts.microsecond == bar_ts.nanosecond == 0
        )
        # 1. Settle funding before any open execution can change the eligible quantities.
        estimated_cashflows = {}
        cash_before = self.ledger.cash_usd
        funding_before = self.ledger.total_funding_usd
        observed_before = self.ledger.funding_observed_settlements
        estimated_before = self.ledger.funding_estimated_settlements
        if self.is_swap and on_settlement:
            rates = funding_rates if funding_rates is not None else {
                sym: self.default_funding_rate_8h for sym in order_prices
            }
            estimated = set(rates) if funding_rates is None else (estimated_funding_symbols or set())
            for sym in sorted(estimated):
                qty = self.ledger.position_qty(sym)
                px = order_prices.get(sym, 0.0)
                if abs(qty) > 1e-12 and px > 0 and sym in rates:
                    estimated_cashflows[sym] = -(qty * px * rates[sym])
            self.ledger.apply_funding(order_prices, rates, estimated_symbols=estimated)
        if active and reconcile_live:
            try:
                self.broker.reconcile(self.ledger, open_prices)
            except Exception:
                # Reconciliation is read-only. A retry of this bar must settle only once.
                self.ledger.cash_usd = cash_before
                self.ledger.total_funding_usd = funding_before
                self.ledger.funding_observed_settlements = observed_before
                self.ledger.funding_estimated_settlements = estimated_before
                raise
        for sym, cashflow in estimated_cashflows.items():
            stats = self.funding_fallback.setdefault(sym, {"periods": 0, "cashflow_usd": 0.0, "absolute_usd": 0.0})
            stats["periods"] += 1
            stats["cashflow_usd"] += cashflow
            stats["absolute_usd"] += abs(cashflow)

        paper_executions = []
        # 2. Execute pending orders or evaluate active risk guards at bar t OPEN
        if active:
            decision = self.risk_manager.evaluate(
                run_id=self.run_id,
                timestamp=py_ts,
                raw_targets=self.pending_targets,
                ledger=self.ledger,
                prices=open_prices,
                min_notional_by_symbol=(self.min_notional_by_symbol if min_notional_by_symbol is None
                                        else min_notional_by_symbol),
            )
            for intent in decision.orders:
                px = order_prices.get(intent.symbol)
                if px is not None and px > 0:
                    fill = self.broker.submit_order(intent, self.ledger, execution_price=px)
                    if persist_paper_fills and fill is not None:
                        paper_executions.append((intent, fill))

        # 3. Mark-to-market at bar t CLOSE
        snap = self.ledger.mark_to_market(py_ts, close_prices, halted=self.risk_manager.halted)

        # 4. Compute new target weights using strictly causal history (<= bar t) for bar t+1 OPEN
        if self.risk_manager.should_compute_next_targets():
            self.pending_targets = self.strategy.compute_targets(causal_history, bar_ts)

        # 5. Atomically persist snapshot, watermark, and full engine/risk state in ONE SQLite transaction
        if self.state_db is not None:
            now_utc = datetime.now(timezone.utc)
            self.state_db.commit_bar_atomic(
                run_id=self.run_id,
                bar_ts=py_ts,
                processed_utc=now_utc,
                snap=snap,
                ledger_state=self.ledger.to_state_dict(),
                risk_state=self.risk_manager.to_state_dict(),
                pending_targets=self.pending_targets,
                paper_executions=paper_executions,
            )

        return snap

    def run_backtest(
        self,
        data: dict[str, pd.DataFrame],
        *,
        start_utc: str | None = None,
        end_utc: str | None = None,
        funding_data: dict[str, pd.DataFrame] | None = None,
        warmup_bars: int = 180,
        fresh_opens_only: bool = False,
    ) -> EngineResult:
        """Run a strictly causal multi-asset backtest over synchronized timestamps."""
        if not data:
            raise ValueError("Backtest data dictionary is empty")

        # Build master sorted UTC timeline across all symbols
        clean_dfs: dict[str, pd.DataFrame] = {}
        all_ts_sets: list[pd.DatetimeIndex] = []
        for sym, df in sorted(data.items()):
            d = df.copy()
            d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
            d = d.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
            clean_dfs[sym] = d
            all_ts_sets.append(pd.DatetimeIndex(d["timestamp"]))

        timeline = all_ts_sets[0]
        for idx in all_ts_sets[1:]:
            timeline = timeline.union(idx)
        timeline = timeline.sort_values()

        if start_utc is not None:
            start_ts = pd.to_datetime(start_utc, utc=True)
        else:
            start_ts = timeline[min(warmup_bars, max(0, len(timeline) - 1))]
        end_ts = pd.to_datetime(end_utc, utc=True) if end_utc is not None else timeline[-1]

        # Precompute index maps for fast O(1) strictly-causal slicing (<= bar_ts)
        ts_arrays: dict[str, np.ndarray] = {
            sym: d["timestamp"].to_numpy(dtype="datetime64[ns]") for sym, d in clean_dfs.items()
        }
        open_arrays: dict[str, np.ndarray] = {sym: d["open"].to_numpy(dtype=float) for sym, d in clean_dfs.items()}
        high_arrays: dict[str, np.ndarray] = {sym: d["high"].to_numpy(dtype=float) for sym, d in clean_dfs.items()}
        low_arrays: dict[str, np.ndarray] = {sym: d["low"].to_numpy(dtype=float) for sym, d in clean_dfs.items()}
        close_arrays: dict[str, np.ndarray] = {sym: d["close"].to_numpy(dtype=float) for sym, d in clean_dfs.items()}
        vol_arrays: dict[str, np.ndarray] = {sym: d["volume"].to_numpy(dtype=float) for sym, d in clean_dfs.items()}

        # Optional funding lookup dict: (sym, pd.Timestamp) -> rate
        funding_lookup: dict[str, dict[pd.Timestamp, float]] = {}
        if funding_data:
            for sym, fdf in funding_data.items():
                if fdf is not None and not fdf.empty:
                    funding_lookup[sym] = dict(
                        zip(pd.to_datetime(fdf["timestamp"], utc=True), fdf["funding_rate"].astype(float))
                    )

        eval_timeline = timeline[(timeline >= start_ts) & (timeline <= end_ts)]
        history_bars = self.strategy.backtest_history_bars
        for bar_ts in eval_timeline:
            bar_ns = np.datetime64(bar_ts.tz_convert("UTC").tz_localize(None), "ns")
            open_prices: dict[str, float] = {}
            close_prices: dict[str, float] = {}
            causal_history: dict[str, Any] = {}
            unavailable_opens = set()

            for sym in clean_dfs:
                arr = ts_arrays[sym]
                # searchsorted(right) returns count of rows strictly <= bar_ns
                pos = int(np.searchsorted(arr, bar_ns, side="right"))
                if pos == 0:
                    continue
                # Provide strictly causal zero-copy slice (rows win_start..pos-1, all <= bar_ts)
                win_start = max(0, pos - history_bars)
                causal_history[sym] = _CausalSlice(
                    {
                        "timestamp": arr[win_start:pos],
                        "open": open_arrays[sym][win_start:pos],
                        "high": high_arrays[sym][win_start:pos],
                        "low": low_arrays[sym][win_start:pos],
                        "close": close_arrays[sym][win_start:pos],
                        "volume": vol_arrays[sym][win_start:pos],
                    }
                )
                open_prices[sym] = float(open_arrays[sym][pos - 1])
                close_prices[sym] = float(close_arrays[sym][pos - 1])
                if fresh_opens_only and arr[pos - 1] != bar_ns:
                    open_prices[sym] = close_prices[sym]
                    unavailable_opens.add(sym)

            if not close_prices:
                continue

            f_rates: dict[str, float] | None = None
            missing_funding = set()
            if self.is_swap:
                f_rates = {}
                for sym in close_prices:
                    sym_map = funding_lookup.get(sym)
                    if sym_map and bar_ts in sym_map:
                        f_rates[sym] = sym_map[bar_ts]
                    else:
                        f_rates[sym] = self.default_funding_rate_8h
                        missing_funding.add(sym)

            self.step_bar(
                bar_ts=bar_ts,
                open_prices=open_prices,
                close_prices=close_prices,
                causal_history=causal_history,
                funding_rates=f_rates,
                reconcile_live=False,
                estimated_funding_symbols=missing_funding,
                unavailable_opens=unavailable_opens,
            )

        snap_rows = [
            {
                "timestamp": s.timestamp,
                "equity_usd": s.equity_usd,
                "cash_usd": s.cash_usd,
                "gross_exposure": s.gross_exposure,
                "net_exposure": s.net_exposure,
                "drawdown_pct": s.drawdown_pct,
                "halted": s.halted,
            }
            for s in self.ledger.snapshots
        ]
        snap_df = pd.DataFrame(snap_rows)
        final_eq = float(snap_df["equity_usd"].iloc[-1]) if not snap_df.empty else self.ledger.initial_cash_usd
        return EngineResult(
            run_id=self.run_id,
            ledger=self.ledger,
            snapshots=snap_df,
            fills_count=len(self.ledger.fills),
            final_equity_usd=final_eq,
        )
