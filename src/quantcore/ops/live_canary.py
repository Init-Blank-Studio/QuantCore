"""Independent live Canary orchestration. Private requests require both explicit locks."""

from __future__ import annotations

import json
import math
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderIntent, OrderSide, OrderStatus, Position, make_client_order_id
from quantcore.data.bingx_feed import BingXFeed
from quantcore.data.store import ParquetStore
from quantcore.engine.runner import PortfolioEngine
from quantcore.execution.base import ReconciliationError, ReconciliationReport
from quantcore.execution.bingx_broker import BingXBroker, PendingVenueOrder
from quantcore.ops.live_runner import _EMPTY_SNAPSHOT_DELTAS, _snapshot_deltas
from quantcore.ops.state_db import StateDB
from quantcore.risk.manager import RiskManager
from quantcore.data.live_oi_feed import fetch_live_oi
from quantcore.strategies.tsmom_cov_oi_blend import BLEND_TIER, blend_code_fingerprint
from quantcore.research.tier_comparison import S2D_TIER, build_paper_tier_specs, tier_configuration
from quantcore.research.validate_1a import FINGERPRINT
from quantcore.analytics.metrics import configuration_hash

BAR = pd.Timedelta(hours=4)
CANARY_CONFIG = Path("configs/live_canary_tsmom.yaml")
UNIVERSE = Path("configs/universe.yaml")
PAPER_DB = Path("data/quantcore_paper.db")
DATA = Path("data")
PAPER_RUN = "paper_tsmom_multispeed"
CANARY_TARGETS = {
    "tsmom_multispeed": (FINGERPRINT, "quantcore_live.db", "live_canary_report.md"),
    BLEND_TIER: ("7b1d08d8c9fce4f8f58e7c5727f0085f8506dc4beff166f11eda88dbf4296620", "quantcore_live_blend8515.db", "live_canary_blend8515_report.md"),
    S2D_TIER: ("ea1432c6ce4d22cb86de11cec5b9f1814287af03f1449554f42caf5ece4d9816", "quantcore_live_s2d.db", "live_canary_s2d_report.md"),
}
FLOOR_HALT_REASON = "Canary equity fell below min_capital_usd fuse; flattened & permanently halted"
FLOOR_PENDING_REASON = "Canary equity fell below min_capital_usd fuse; permanently halted, verifying flatten"


class CanaryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str
    tier_id: str
    strategy_fingerprint: str
    strategy_code_sha256: str | None = None
    dry_run: bool = True
    timeframe: str
    db_path: Path
    report_path: Path
    execution_mode: str
    per_symbol_min_floor_usd: float = Field(ge=7)
    venue_min_buffer: float = Field(ge=1.10)
    min_capital_usd: float = Field(ge=150)
    max_capital_usd: float = Field(le=350)
    default_leverage: int
    margin_mode: str
    position_mode: str
    require_withdrawals_disabled: bool
    reconcile_tolerance_usd: float = Field(gt=0, le=2)
    reconcile_tolerance_pct: float = Field(default=0.015, ge=0, le=1)


def _same_path(first: Path, second: Path) -> bool:
    return first == second or first.exists() and second.exists() and first.samefile(second)


def _load_plan(config_path, universe_path, paper_db_path, *, live=False):
    config = CanaryConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    if live and config.dry_run and "dry_run" in config.model_fields_set:
        raise ValueError("Canary configuration explicitly sets dry_run=true; live orders are forbidden")
    target = CANARY_TARGETS.get(config.tier_id)
    if (
        target is None or config.run_id != f"live_canary_{config.tier_id}" or config.timeframe != "4h"
        or config.execution_mode != "mode_a_per_symbol_min" or config.margin_mode != "cross"
        or config.position_mode != "one_way" or config.default_leverage != 2
        or not config.require_withdrawals_disabled or config.min_capital_usd > config.max_capital_usd
    ):
        raise ValueError("Canary configuration does not match the frozen execution contract")
    if config.tier_id == BLEND_TIER and (not config.dry_run or config.strategy_code_sha256 != blend_code_fingerprint()):
        raise ValueError("BLEND-85-15 Canary code drift or unsafe default")
    fingerprint, db_name, report_name = target
    if config.strategy_fingerprint != fingerprint:
        raise ValueError("Canary strategy fingerprint does not match the registered tier")
    live_path = config.db_path.resolve()
    if config.report_path.resolve().name != report_name:
        raise ValueError("Unexpected Canary report path for the selected tier")
    if live_path.name != db_name:
        raise ValueError(f"Canary state must use {db_name}")
    for paper_path in (paper_db_path.resolve(), PAPER_DB.resolve()):
        if _same_path(live_path, paper_path):
            raise ValueError("Canary and paper databases must be physically distinct")
    for _, other_db, _ in CANARY_TARGETS.values():
        if other_db != db_name and _same_path(live_path, (DATA / other_db).resolve()):
            raise ValueError("Canary tier databases must be physically distinct")
    universe = yaml.safe_load(universe_path.read_text(encoding="utf-8"))
    spec = next(row for row in build_paper_tier_specs(
        universe["top4_spot"], universe["top12_spot"], universe["top12_swap"],
    ) if row["id"] == config.tier_id)
    if configuration_hash(tier_configuration(spec)) != config.strategy_fingerprint:
        raise ValueError("Frozen Canary strategy fingerprint mismatch")
    return config, spec


def _live_mode(live, confirm_live):
    if live and not confirm_live:
        raise ValueError("Live Canary requires both --live and --i-confirm-live-orders")
    return bool(live and confirm_live)


def _utc_now(now_utc):
    return pd.Timestamp.now(tz="UTC") if now_utc is None else pd.to_datetime(now_utc, utc=True)


@contextmanager
def _writer_lock(db_path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with db_path.with_suffix(".canary.lock").open("a+b") as file:
        file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Canary step or emergency flatten is already running") from exc
        yield


def _broker(config, spec, db, is_live, injected):
    run_id = config.run_id if is_live else f"{config.run_id}_dry_run"
    if injected is not None:
        if injected.dry_run == is_live:
            raise ValueError("Injected broker mode does not match the explicit CLI locks")
        injected.state_db = db
        injected.run_id = run_id
        return injected
    # Operator supplies credentials through the process environment. Never open .env.
    return BingXBroker(
        state_db=db, run_id=run_id, costs=spec["costs"], live=is_live, confirm_live=is_live,
        api_key=os.environ.get("BINGX_API_KEY", "") if is_live else "",
        api_secret=os.environ.get("BINGX_API_SECRET", "") if is_live else "",
        default_leverage=config.default_leverage, is_swap=True,
    )


def _preflight(config, broker, symbols, *, cold=False, emergency=False, local_now=None, bar_close=None):
    return broker.preflight_live_account(
        symbols, min_capital_usd=config.min_capital_usd,
        max_capital_usd=config.max_capital_usd, require_withdrawals_disabled=config.require_withdrawals_disabled,
        require_flat=cold, configure_modes=not emergency, cold=cold, local_now=local_now, bar_close=bar_close,
        floor_usd=config.per_symbol_min_floor_usd, buffer=config.venue_min_buffer,
    )


class CanaryMarketDataError(ReconciliationError):
    """A complete, usable closed 4H market data window is unavailable."""


def _closed_bar(store, feed, symbols, latest, history_bars):
    earliest = latest - history_bars * BAR
    grid = pd.date_range(earliest, latest, freq=BAR)
    opens, closes, history, funding = {}, {}, {}, {}
    for symbol in symbols:
        feed.sync_ohlcv(symbol, "4h", start_utc=earliest.isoformat(), repair_from_utc=earliest)
        frame = store.load_ohlcv("bingx", symbol, "4h")
        columns = ["open", "high", "low", "close", "volume"]
        if not {"timestamp", *columns}.issubset(frame):
            raise CanaryMarketDataError(f"Missing 4H candle fields for {symbol}")
        timestamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
        rows = frame.assign(timestamp=timestamps).set_index("timestamp").loc[lambda data: data.index.isin(grid)]
        if rows.index.has_duplicates or len(rows) != len(grid):
            raise CanaryMarketDataError(f"Missing or duplicate closed 4H candle for {symbol}")
        prices = rows.reindex(grid)
        prices[columns] = prices[columns].apply(pd.to_numeric, errors="coerce")
        values = prices[columns].to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any():
            raise CanaryMarketDataError(f"Invalid closed 4H candle values for {symbol}")
        opens[symbol], closes[symbol] = float(prices.at[latest, "open"]), float(prices.at[latest, "close"])
        history[symbol] = prices
        rates = store.load_funding("bingx", symbol)
        if rates is not None:
            matched = rates.loc[pd.to_datetime(rates["timestamp"], utc=True) == latest, "funding_rate"]
            if not matched.empty:
                rate = pd.to_numeric(matched.iloc[-1], errors="coerce")
                if pd.isna(rate) or not math.isfinite(rate):
                    raise CanaryMarketDataError(f"Invalid funding rate for {symbol}")
                funding[symbol] = float(rate)
    return opens, closes, history, funding


class CanaryRiskManager(RiskManager):
    def _build_orders(self, *, force_flatten, min_notional_by_symbol, **kwargs):
        # Let the broker enforce the physical step for forced exits, including sub-dollar dust.
        return super()._build_orders(
            force_flatten=force_flatten,
            min_notional_by_symbol=None if force_flatten else min_notional_by_symbol,
            **kwargs,
        )


def _engine(config, spec, db, broker, initial):
    risk = spec["risk"].model_copy(update={"initial_capital_usd": initial, "min_order_notional_usd": 0})
    engine = PortfolioEngine(
        run_id=broker.run_id, strategy=spec["strategy"], risk_config=risk,
        broker=broker, state_db=db, is_swap=True,
        default_funding_rate_8h=spec["costs"].funding_rate_8h_default,
    )

    restored = engine.risk_manager.to_state_dict()
    engine.risk_manager = CanaryRiskManager(risk, workspace_root=engine.risk_manager.workspace_root)
    engine.risk_manager.load_state_dict(restored)
    return engine

class CanaryJournal:
    """One durable in-flight operation per Canary account; recovery never submits an order."""

    def __init__(self, db, run_id):
        self.db, self.run_id = db, run_id
        db.conn.execute(
            "CREATE TABLE IF NOT EXISTS canary_inflight (run_id TEXT PRIMARY KEY, payload TEXT NOT NULL)",
        )

    def read(self):
        row = self.db.conn.execute(
            "SELECT payload FROM canary_inflight WHERE run_id = ?", (self.run_id,),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def begin(self, payload, *, engine=None, initial_ledger=None):
        with self.db.conn:
            if engine is not None:
                self.db.save_engine_state(
                    run_id=self.run_id, updated_utc=pd.Timestamp(payload["timestamp"]).to_pydatetime(),
                    ledger_state=initial_ledger if initial_ledger is not None else engine.ledger.to_state_dict(),
                    risk_state=engine.risk_manager.to_state_dict(),
                    pending_targets=engine.pending_targets, commit=False,
                )
            self.db.conn.execute("INSERT INTO canary_inflight VALUES (?, ?)", (self.run_id, json.dumps(payload)))

    def clear(self):
        self.db.conn.execute("DELETE FROM canary_inflight WHERE run_id = ?", (self.run_id,))

    def orders(self, timestamp):
        return self.db.conn.execute(
            """SELECT client_order_id, symbol, side, qty, decision_price, status, reason FROM orders
               WHERE run_id = ? AND timestamp = ? ORDER BY rowid""", (self.run_id, timestamp.isoformat()),
        ).fetchall()

    def _apply_stored_fill(self, ledger, intent):
        row = self.db.conn.execute(
            """SELECT venue_order_id, qty, fill_price, fee_usd, reason FROM fills WHERE client_order_id = ?""",
            (intent.client_order_id,),
        ).fetchone()
        if row is None:
            raise PendingVenueOrder("Order status lacks a corresponding fill record")
        venue_id, qty, price, fee, reason = row
        ledger.apply_fill(
            client_order_id=intent.client_order_id, venue_order_id=venue_id, timestamp=intent.timestamp,
            symbol=intent.symbol, side=intent.side, qty=qty, decision_price=intent.decision_price,
            fill_price=price, fee_usd=fee, reason=reason,
        )

    def recover(self, engine, broker, marks, config) -> ReconciliationReport | None:
        payload = self.read()
        if not payload:
            return None
        timestamp = pd.Timestamp(payload["timestamp"]).to_pydatetime()
        kind = payload["kind"]
        if kind == "bar" and self.db.is_bar_processed(self.run_id, timestamp):
            with self.db.conn:
                self.clear()
            return None
        if kind == "emergency":
            engine.ledger.load_state_dict(payload["ledger"])
            engine.risk_manager.permanent_halt = True
        engine.ledger.cash_usd += payload.get("cash_adjustment", 0.0)
        if payload.get("funding"):
            engine.ledger.apply_funding(
                payload["funding_prices"], payload["funding"],
                estimated_symbols=set(payload.get("estimated_funding_symbols", payload["funding"])),
            )
        for cid, symbol, side, qty, price, status, reason in self.orders(timestamp):
            intent = OrderIntent(client_order_id=cid, symbol=symbol, side=side, qty=qty,
                                 decision_price=price, timestamp=timestamp, reason=reason)
            if status == OrderStatus.PENDING.value:
                broker.recover_pending(intent, engine.ledger)
            elif status == OrderStatus.FILLED.value:
                self._apply_stored_fill(engine.ledger, intent)
        reconciliation = _reconcile(config, broker, engine.ledger, marks)
        engine.pending_targets = {}
        engine.risk_manager.halted = True
        engine.risk_manager.halt_reason = "Canary interrupted batch recovered; no missed intents resent"
        engine.risk_manager.cooldown_remaining = engine.risk_manager.config.cooldown_bars_after_halt
        if kind == "bar":
            snap = engine.ledger.mark_to_market(timestamp, payload["closes"], halted=True)
            self.db.commit_bar_atomic(
                run_id=self.run_id, bar_ts=timestamp, processed_utc=datetime.now(timezone.utc), snap=snap,
                ledger_state=engine.ledger.to_state_dict(), risk_state=engine.risk_manager.to_state_dict(),
                pending_targets=engine.pending_targets,
            )
            with self.db.conn:
                self.clear()
        else:
            if payload.get("capital_fuse"):
                complete = not any(abs(p.qty) > 1e-12 for p in engine.ledger.positions.values())
                engine.risk_manager.halt_reason = FLOOR_HALT_REASON if complete else FLOOR_PENDING_REASON
            else:
                engine.risk_manager.halt_reason = payload.get("halt_reason") or engine.risk_manager.halt_reason
            self.persist_emergency(engine, timestamp)
        return reconciliation

    def persist_emergency(self, engine, timestamp):
        with self.db.conn:
            self.db.save_engine_state(
                run_id=self.run_id, updated_utc=timestamp, ledger_state=engine.ledger.to_state_dict(),
                risk_state=engine.risk_manager.to_state_dict(), pending_targets=engine.pending_targets,
                commit=False,
            )
            self.clear()


def _reconcile(config, broker, ledger, prices, **kwargs):
    return broker.reconcile(
        ledger, prices, tolerance_usd=config.reconcile_tolerance_usd,
        tolerance_pct=config.reconcile_tolerance_pct, **kwargs,
    )


def _guard_open_orders(broker):
    if not broker.dry_run and broker.open_orders():
        raise ReconciliationError("BingX still has open orders; resolve them before starting a Canary batch")


def _paper_gap(path, db, run_id, latest, *, paper_run=PAPER_RUN):
    if not path.is_file():
        return None
    first = db.conn.execute(
        "SELECT MIN(timestamp) FROM snapshots WHERE run_id=?", (run_id,),
    ).fetchone()[0]
    if first is None:
        return None

    def equity_at(connection, account, timestamp):
        row = connection.execute(
            "SELECT equity_usd FROM snapshots WHERE run_id=? AND timestamp=? ORDER BY id DESC LIMIT 1",
            (account, timestamp),
        ).fetchone()
        return float(row[0]) if row else None

    def shortfall(connection, account):
        return connection.execute(
            """SELECT AVG(f.implementation_shortfall_bps) FROM fills f JOIN orders o USING(client_order_id)
               WHERE o.run_id=? AND f.timestamp BETWEEN ? AND ?""", (account, first, latest.isoformat()),
        ).fetchone()[0]

    last = latest.isoformat()
    live_end, live_start = equity_at(db.conn, run_id, last), equity_at(db.conn, run_id, first)
    if live_start is None or live_start <= 0 or live_end is None:
        return None
    # Use the same first and last closed snapshots on both accounts.
    # A read-only SQLite connection can see committed snapshots still in the WAL.
    try:
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1.0)
        try:
            paper_start = equity_at(connection, paper_run, first)
            paper_end = equity_at(connection, paper_run, last)
            paper_shortfall = shortfall(connection, paper_run)
        finally:
            connection.close()
    except sqlite3.DatabaseError:
        return None
    if paper_start is None or paper_start <= 0 or paper_end is None:
        return None
    canary_return = 100 * (live_end / live_start - 1)
    paper_return = 100 * (paper_end / paper_start - 1)
    live_shortfall = shortfall(db.conn, run_id)
    return {
        "window_start_bar_utc": first, "window_end_bar_utc": last,
        "paper_return_pct": paper_return, "live_return_pct": canary_return,
        "return_gap_pp": canary_return - paper_return,
        "avg_shortfall_gap_bps": live_shortfall - paper_shortfall
        if live_shortfall is not None and paper_shortfall is not None else None,
    }


def _summary(
    config, broker, engine, prices, stamp, processed, fills, reconciliation=None,
    *, report_time=None, order_timestamp=None, **extra,
):
    equity = engine.ledger.equity(prices)
    initial = engine.ledger.initial_cash_usd
    peak = max(engine.ledger.peak_equity_usd, equity)
    drawdown = 1 - equity / peak
    db = engine.state_db
    deltas = _snapshot_deltas(db, broker.run_id, stamp, equity, drawdown) if processed else _EMPTY_SNAPSHOT_DELTAS
    skipped = []
    if db is not None:
        order_stamp = (order_timestamp if order_timestamp is not None else stamp).isoformat()
        skipped = [symbol for (symbol,) in db.conn.execute(
            """SELECT symbol FROM orders WHERE run_id = ? AND timestamp = ?
               AND status IN ('rejected', 'canceled') ORDER BY symbol, client_order_id""",
            (broker.run_id, order_stamp),
        )]
    positions = [
        {"symbol": symbol, "qty": position.qty}
        for symbol, position in sorted(
            engine.ledger.positions.items(), key=lambda row: (-abs(row[1].qty * prices.get(row[0], 0)), row[0]),
        )
        if position.qty
    ]
    return {
        "run_id": broker.run_id, "tier_id": config.tier_id, "dry_run": broker.dry_run, "timestamp_utc": stamp.isoformat(),
        "notification_utc": (report_time if report_time is not None else stamp).isoformat(),
        "bars_processed": processed, "equity_usd": equity, "total_return_pct": 100 * (equity / initial - 1),
        "drawdown_pct": drawdown,
        **deltas,
        "halted": engine.risk_manager.halted, "permanent_halt": engine.risk_manager.permanent_halt,
        "halt_reason": engine.risk_manager.halt_reason,
        "kill_switch_active": engine.risk_manager.kill_switch_active(),
        "positions": positions,
        "new_fills": [fill.model_dump(mode="json") for fill in fills],
        "skipped_orders": skipped,
        "reconciliation": asdict(reconciliation) if reconciliation is not None else None,
        **extra,
    }


def _write_report(config, summary):
    from quantcore.ops.alerts import format_live_canary_alert

    path = config.report_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        intermediate = Path(temp.name)
        temp.write("# " + format_live_canary_alert(summary, include_report_clock=True) + "\n")
    try:
        intermediate.replace(path)
    finally:
        intermediate.unlink(missing_ok=True)

def _flatten_locked(config, engine, journal, broker, marks, now, reason, *, account=None, capital_fuse=False):
    """Persist the halt and only reduce. Caller holds the shared Canary writer lock."""
    _guard_open_orders(broker)
    if account is not None:
        equity, holdings = account
        engine.ledger.positions = {
            symbol: Position(symbol=symbol, qty=qty, avg_entry_price=marks[symbol])
            for symbol, qty in holdings.items()
        }
        engine.ledger.cash_usd = equity - sum(qty * marks[symbol] for symbol, qty in holdings.items())

    engine.pending_targets = {}
    engine.risk_manager.halted = True
    engine.risk_manager.permanent_halt = True
    engine.risk_manager.halt_reason = reason
    stamp = now.floor("s").to_pydatetime()
    fills = []
    if engine.ledger.positions:
        while journal.orders(stamp):
            stamp += pd.Timedelta(seconds=1)
        journal.begin({
            "kind": "emergency", "timestamp": stamp.isoformat(), "ledger": engine.ledger.to_state_dict(),
            "closes": marks, "halt_reason": reason, "capital_fuse": capital_fuse,
        }, engine=engine)
        for symbol in sorted(engine.ledger.positions):
            for attempt in range(3):
                qty = engine.ledger.position_qty(symbol)
                if not qty:
                    break
                side = OrderSide.SELL if qty > 0 else OrderSide.BUY
                intent = OrderIntent(
                    client_order_id=make_client_order_id(f"{broker.run_id}:emergency:{attempt}", stamp, symbol, side),
                    timestamp=stamp, symbol=symbol, side=side, qty=abs(qty),
                    decision_price=marks[symbol], reason="emergency_flatten",
                )
                fill = broker.submit_order(intent, engine.ledger, marks[symbol])
                if fill is None:
                    break
                fills.append(fill)
    reconciliation = None
    if not broker.dry_run:
        reconciliation = _reconcile(config, broker, engine.ledger, marks)
    complete = not any(abs(position.qty) > 1e-12 for position in engine.ledger.positions.values())
    if capital_fuse and complete:
        engine.risk_manager.halt_reason = FLOOR_HALT_REASON
    journal.persist_emergency(engine, stamp)
    summary = _summary(
        config, broker, engine, marks, now, 0, fills, reconciliation, emergency=True, order_timestamp=stamp,
        capital_floor_triggered=capital_fuse, capital_cap_active=False, live_vs_paper_gap=None,
        flatten_complete=complete,
    )
    _write_report(config, summary)
    return summary


def _flatten_below_floor(config, engine, journal, broker, now, account, marks=None):
    broker.require_reduce_only()
    if marks is None:
        symbols = sorted(account[1])
        marks = broker.quote_marks(symbols) if symbols else {}
    return _flatten_locked(
        config, engine, journal, broker, marks, now, FLOOR_PENDING_REASON,
        account=account, capital_fuse=True,
    )


def _execute_closed_bar(engine, broker, latest, opens, closes, history, observed, minimums,
                        *, cap_usd=None, prepare_signal=False):
    original_risk = engine.risk_manager.config
    current_equity = engine.ledger.equity(opens)
    scale = min(1.0, cap_usd / current_equity) if cap_usd is not None and current_equity > 0 else 1.0
    history = {symbol: frame.tail(engine.strategy.backtest_history_bars) for symbol, frame in history.items()}
    if prepare_signal and not (
        engine.risk_manager.halted or engine.risk_manager.permanent_halt or engine.risk_manager.kill_switch_active()
    ):
        engine.pending_targets = engine.strategy.compute_targets(history, latest)
    if scale < 1:
        engine.pending_targets = {symbol: weight * scale for symbol, weight in engine.pending_targets.items()}
        engine.risk_manager.config = original_risk.model_copy(update={
            "max_single_asset_weight": original_risk.max_single_asset_weight * scale,
            "max_gross_exposure": original_risk.max_gross_exposure * scale,
            "max_net_exposure": original_risk.max_net_exposure * scale,
        })
    broker.set_capital_envelope(opens, cap_usd * original_risk.max_gross_exposure if cap_usd is not None else None)
    try:
        engine.step_bar(
            bar_ts=latest, open_prices=opens, close_prices=closes, causal_history=history,
            funding_rates={s: observed.get(s, engine.default_funding_rate_8h) for s in opens},
            estimated_funding_symbols=set(opens) - observed.keys(), min_notional_by_symbol=minimums,
        )
    finally:
        engine.risk_manager.config = original_risk
        broker.set_capital_envelope({}, None)


def run_live_canary_step(
    *, live: bool = False, confirm_live: bool = False, preflight_only: bool = False,
    config_path: Path = CANARY_CONFIG, universe_path: Path = UNIVERSE,
    paper_db_path: Path = PAPER_DB, data_path: Path = DATA, env_path: Path = Path(".env"),
    now_utc: pd.Timestamp | None = None, broker: BingXBroker | None = None, feed: BingXFeed | None = None,
) -> dict[str, Any]:
    """Process at most the newest closed 4H bar. Credentials are process environment only."""
    is_live = _live_mode(live, confirm_live)
    config, spec = _load_plan(config_path, universe_path, paper_db_path, live=is_live)
    now = _utc_now(now_utc)
    latest = now.floor("4h") - BAR
    with _writer_lock(config.db_path.resolve()):
        db = StateDB(config.db_path)
        try:
            broker = _broker(config, spec, db, is_live, broker)
            symbols = spec["symbols"]
            saved = db.load_engine_state(broker.run_id)
            checked = _preflight(
                config, broker, symbols, cold=saved is None, local_now=now, bar_close=latest + BAR,
            )
            if preflight_only:
                return {**checked, "timestamp_utc": now.isoformat(), "bars_processed": 0, "new_fills": []}
            initial = (saved["ledger"]["initial_cash_usd"] if saved is not None
                       else checked.get("venue_equity_usd", 250.0))
            engine = _engine(config, spec, db, broker, initial)
            journal = CanaryJournal(db, broker.run_id)
            if payload := journal.read():
                resume_symbols = set(symbols) | engine.ledger.positions.keys() | checked.get("venue_positions", {}).keys()
                resume_marks = broker.quote_marks(sorted(resume_symbols)) if is_live else payload["closes"]
                if recovery := journal.recover(engine, broker, resume_marks, config):
                    if is_live:
                        account = broker.live_account(resume_marks)
                        if account[0] < config.min_capital_usd and account[1]:
                            return _flatten_below_floor(config, engine, journal, broker, now, account, resume_marks)
                    summary = _summary(
                        config, broker, engine, resume_marks, latest, 0, engine.ledger.fills, recovery,
                        report_time=now, recovered_interrupted_batch=True, live_vs_paper_gap=None,
                        order_timestamp=pd.Timestamp(payload["timestamp"]),
                        capital_floor_triggered=bool(payload.get("capital_fuse")),
                    )
                    _write_report(config, summary)
                    return summary

            if is_live and checked["capital_floor_breached"]:
                account = broker.live_account()
                return _flatten_below_floor(config, engine, journal, broker, now, account)
            _guard_open_orders(broker)
            store = ParquetStore(data_path)
            feed = feed if feed is not None else BingXFeed(store=store)
            opens, closes, history, observed = _closed_bar(store, feed, symbols, latest, spec["strategy"].backtest_history_bars)
            first, previous = db.paper_bar_range(broker.run_id)
            oi_status = {}
            if config.tier_id == BLEND_TIER and (previous is None or pd.Timestamp(previous) < latest):
                strategy = engine.strategy
                batch = fetch_live_oi(symbols, latest, data_path)
                strategy.prepare_forward(
                    symbols, batch, data_path, broker.run_id,
                    anchor=pd.Timestamp(first) if first else latest,
                )
                oi_status = strategy.check_forward(latest, data_path, broker.run_id)
            account = None
            if is_live:
                # Orders use current marks. Signal inputs end at the newest closed candle.
                opens = closes = broker.quote_marks(symbols)
                account = broker.live_account(opens)
                if account[0] < config.min_capital_usd:
                    return _flatten_below_floor(config, engine, journal, broker, now, account, opens)
            cold_ledger = engine.ledger.to_state_dict() if saved is None else None
            cash_before = engine.ledger.cash_usd
            if is_live:
                reconciliation = _reconcile(
                    config, broker, engine.ledger, opens,
                    venue_account=account, cash_rebase_above=config.max_capital_usd,
                )
            else:
                reconciliation = _reconcile(config, broker, engine.ledger, opens)
            cash_adjustment = engine.ledger.cash_usd - cash_before
            cap_active = is_live and reconciliation.venue_equity_usd > config.max_capital_usd
            processed = 0
            if previous is None or pd.Timestamp(previous) < latest:
                minimums = broker.compute_dynamic_min_notionals(
                    symbols, opens, config.per_symbol_min_floor_usd, config.venue_min_buffer,
                )
                rates = {symbol: observed.get(symbol, engine.default_funding_rate_8h) for symbol in opens}
                journal.begin({
                    "kind": "bar", "timestamp": latest.isoformat(), "closes": closes,
                    "funding_prices": opens, "funding": rates if latest == latest.floor("8h") else {},
                    "cash_adjustment": cash_adjustment,
                    "estimated_funding_symbols": sorted(set(opens) - observed.keys()),
                }, engine=engine if cold_ledger is not None else None, initial_ledger=cold_ledger)
                _execute_closed_bar(
                    engine, broker, latest, opens, closes, history, observed, minimums,
                    cap_usd=config.max_capital_usd if cap_active else None, prepare_signal=is_live and saved is not None,
                )
                with db.conn:
                    journal.clear()
                processed = 1

            summary = _summary(
                config, broker, engine, closes, latest, processed, engine.ledger.fills, reconciliation,
                report_time=now, live_vs_paper_gap=None, capital_cap_active=cap_active, capital_cash_adjustment_usd=cash_adjustment,
                signal_execution_mode="immediate_post_close" if is_live else "paper_next_open",
                sizing_equity_cap_usd=config.max_capital_usd if cap_active else None,
                **oi_status,
            )
            if is_live:
                summary["live_vs_paper_gap"] = _paper_gap(
                    paper_db_path, db, broker.run_id, latest, paper_run=f"paper_{config.tier_id}",
                )
            _write_report(config, summary)
            return summary
        finally:
            db.close()


def emergency_flatten_canary(
    *, live: bool = False, confirm_live: bool = False, config_path: Path = CANARY_CONFIG,
    universe_path: Path = UNIVERSE, paper_db_path: Path = PAPER_DB, data_path: Path = DATA,
    env_path: Path = Path(".env"), now_utc: pd.Timestamp | None = None, broker: BingXBroker | None = None,
) -> dict[str, Any]:
    """Reduce current positions only, using the same process lock as the live step."""
    is_live = _live_mode(live, confirm_live)
    config, spec = _load_plan(config_path, universe_path, paper_db_path, live=is_live)
    now = _utc_now(now_utc)
    with _writer_lock(config.db_path.resolve()):
        db = StateDB(config.db_path)
        try:
            broker = _broker(config, spec, db, is_live, broker)
            checked = _preflight(config, broker, spec["symbols"], emergency=True)
            saved = db.load_engine_state(broker.run_id)
            initial = (saved["ledger"]["initial_cash_usd"] if saved is not None
                       else max(checked.get("venue_equity_usd", 250.0), 1.0))
            engine = _engine(config, spec, db, broker, initial)
            journal = CanaryJournal(db, broker.run_id)
            if is_live:
                payload = journal.read() or {}
                all_symbols = (set(payload.get("closes", {})) | checked["venue_positions"].keys()
                               | engine.ledger.positions.keys())
                marks = broker.quote_marks(sorted(all_symbols)) if all_symbols else {}
            else:
                store = ParquetStore(data_path)
                marks = {
                    symbol: float(store.load_ohlcv("bingx", symbol, "4h").iloc[-1]["close"])
                    for symbol in engine.ledger.positions
                }
            journal.recover(engine, broker, marks, config)
            account = broker.live_account(marks) if is_live else None
            return _flatten_locked(
                config, engine, journal, broker, marks, now, "Canary emergency flatten; manual reset required",
                account=account,
            )
        finally:
            db.close()
