"""Independent live Canary orchestration. Private requests require both explicit locks."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderIntent, OrderSide, OrderStatus, Position, make_client_order_id
from quantcore.data.bingx_feed import BingXFeed
from quantcore.data.store import ParquetStore
from quantcore.engine.runner import PortfolioEngine
from quantcore.execution.base import ReconciliationError
from quantcore.execution.bingx_broker import BingXBroker, PendingVenueOrder
from quantcore.ops.state_db import StateDB
from quantcore.research.tier_comparison import build_paper_tier_specs, tier_configuration
from quantcore.research.validate_1a import FINGERPRINT
from quantcore.analytics.metrics import configuration_hash

BAR = pd.Timedelta(hours=4)
CANARY_CONFIG = Path("configs/live_canary_tsmom.yaml")
UNIVERSE = Path("configs/universe.yaml")
PAPER_DB = Path("data/quantcore_paper.db")
DATA = Path("data")
PAPER_RUN = "paper_tsmom_multispeed"


class CanaryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str
    tier_id: str
    strategy_fingerprint: str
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


def _load_plan(config_path, universe_path, paper_db_path):
    config = CanaryConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    if (
        config.run_id != "live_canary_tsmom_multispeed" or config.tier_id != "tsmom_multispeed"
        or config.strategy_fingerprint != FINGERPRINT or config.timeframe != "4h"
        or config.execution_mode != "mode_a_per_symbol_min" or config.margin_mode != "cross"
        or config.position_mode != "one_way" or config.default_leverage != 2
        or not config.require_withdrawals_disabled or config.min_capital_usd > config.max_capital_usd
    ):
        raise ValueError("Canary configuration does not match the frozen execution contract")
    live_path = config.db_path.resolve()
    if config.report_path.resolve().name != "live_canary_report.md":
        raise ValueError("Unexpected Canary report path")
    if live_path.name != "quantcore_live.db":
        raise ValueError("Canary state must use quantcore_live.db")
    for paper_path in (paper_db_path.resolve(), PAPER_DB.resolve()):
        if live_path == paper_path or live_path.exists() and paper_path.exists() and live_path.samefile(paper_path):
            raise ValueError("Canary and paper databases must be physically distinct")
    universe = yaml.safe_load(universe_path.read_text(encoding="utf-8"))
    spec = next(row for row in build_paper_tier_specs(
        universe["top4_spot"], universe["top12_spot"], universe["top12_swap"],
    ) if row["id"] == config.tier_id)
    if configuration_hash(tier_configuration(spec)) != FINGERPRINT:
        raise ValueError("Frozen 1A strategy fingerprint mismatch")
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


def _preflight(config, broker, symbols, *, cold=False, emergency=False, prices=None):
    return broker.preflight_live_account(
        symbols, min_capital_usd=0 if emergency else config.min_capital_usd,
        max_capital_usd=config.max_capital_usd, require_withdrawals_disabled=config.require_withdrawals_disabled,
        require_flat=cold, configure_modes=not emergency, prices=prices,
        floor_usd=config.per_symbol_min_floor_usd, buffer=config.venue_min_buffer,
    )


def _closed_bar(store, feed, symbols, latest):
    earliest = latest - 362 * BAR
    grid = pd.date_range(earliest, latest, freq=BAR)
    opens, closes, history, funding = {}, {}, {}, {}
    for symbol in symbols:
        feed.sync_ohlcv(symbol, "4h", start_utc=earliest.isoformat(), repair_from_utc=earliest)
        frame = store.load_ohlcv("bingx", symbol, "4h")
        timestamps = pd.to_datetime(frame["timestamp"], utc=True)
        prices = frame.assign(timestamp=timestamps).set_index("timestamp").reindex(grid)
        if prices[["open", "close"]].isna().any().any():
            raise ReconciliationError(f"Missing closed 4H candle or required warmup for {symbol}")
        opens[symbol], closes[symbol] = float(prices.at[latest, "open"]), float(prices.at[latest, "close"])
        history[symbol] = prices
        rates = store.load_funding("bingx", symbol)
        if rates is not None:
            matched = rates.loc[pd.to_datetime(rates["timestamp"], utc=True) == latest, "funding_rate"]
            if not matched.empty:
                funding[symbol] = float(matched.iloc[-1])
    return opens, closes, history, funding


def _engine(config, spec, db, broker, initial):
    risk = spec["risk"].model_copy(update={"initial_capital_usd": initial, "min_order_notional_usd": 0})
    return PortfolioEngine(
        run_id=broker.run_id, strategy=spec["strategy"], risk_config=risk,
        broker=broker, state_db=db, is_swap=True,
        default_funding_rate_8h=spec["costs"].funding_rate_8h_default,
    )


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

    def begin(self, payload):
        with self.db.conn:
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

    def recover(self, engine, broker, marks, tolerance):
        payload = self.read()
        if not payload:
            return False
        timestamp = pd.Timestamp(payload["timestamp"]).to_pydatetime()
        kind = payload["kind"]
        if kind == "bar" and self.db.is_bar_processed(self.run_id, timestamp):
            with self.db.conn:
                self.clear()
            return False
        if kind == "emergency":
            engine.ledger.load_state_dict(payload["ledger"])
            engine.risk_manager.permanent_halt = True
        if payload.get("funding"):
            engine.ledger.apply_funding(payload["funding_prices"], payload["funding"])
        for cid, symbol, side, qty, price, status, reason in self.orders(timestamp):
            intent = OrderIntent(client_order_id=cid, symbol=symbol, side=side, qty=qty,
                                 decision_price=price, timestamp=timestamp, reason=reason)
            if status == OrderStatus.PENDING.value:
                broker.recover_pending(intent, engine.ledger)
            elif status == OrderStatus.FILLED.value:
                self._apply_stored_fill(engine.ledger, intent)
        broker.reconcile(engine.ledger, marks, tolerance_usd=tolerance)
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
            self.persist_emergency(engine, timestamp)
        return True

    def persist_emergency(self, engine, timestamp):
        with self.db.conn:
            self.db.save_engine_state(
                run_id=self.run_id, updated_utc=timestamp, ledger_state=engine.ledger.to_state_dict(),
                risk_state=engine.risk_manager.to_state_dict(), pending_targets=engine.pending_targets,
                commit=False,
            )
            self.clear()


def _guard_open_orders(broker):
    if not broker.dry_run and broker.exchange.fetch_open_orders():
        raise ReconciliationError("BingX still has open orders; resolve them before starting a Canary batch")


def _paper_gap(path, db, run_id, latest):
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
    # Immutable read keeps the paper database and its WAL/SHM sidecars untouched.
    try:
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            paper_start = equity_at(connection, PAPER_RUN, first)
            paper_end = equity_at(connection, PAPER_RUN, last)
            paper_shortfall = shortfall(connection, PAPER_RUN)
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


def _summary(config, broker, engine, prices, stamp, processed, fills, reconciliation=None, **extra):
    equity = engine.ledger.equity(prices)
    initial = engine.ledger.initial_cash_usd
    peak = max(engine.ledger.peak_equity_usd, equity)
    return {
        "run_id": broker.run_id, "dry_run": broker.dry_run, "timestamp_utc": stamp.isoformat(),
        "bars_processed": processed, "equity_usd": equity, "total_return_pct": 100 * (equity / initial - 1),
        "drawdown_pct": 1 - equity / peak,
        "halted": engine.risk_manager.halted, "permanent_halt": engine.risk_manager.permanent_halt,
        "kill_switch_active": engine.risk_manager.kill_switch_active(),
        "positions": [{"symbol": s, "qty": p.qty} for s, p in sorted(engine.ledger.positions.items()) if p.qty],
        "new_fills": [fill.model_dump(mode="json") for fill in fills],
        "reconciliation": asdict(reconciliation) if reconciliation is not None else None,
        **extra,
    }


def _write_report(config, summary):
    from quantcore.ops.alerts import format_live_canary_alert

    path = config.report_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        intermediate = Path(temp.name)
        temp.write("# " + format_live_canary_alert(summary) + "\n")
    try:
        intermediate.replace(path)
    finally:
        intermediate.unlink(missing_ok=True)


def run_live_canary_step(
    *, live: bool = False, confirm_live: bool = False, preflight_only: bool = False,
    config_path: Path = CANARY_CONFIG, universe_path: Path = UNIVERSE,
    paper_db_path: Path = PAPER_DB, data_path: Path = DATA, env_path: Path = Path(".env"),
    now_utc: pd.Timestamp | None = None, broker: BingXBroker | None = None, feed: BingXFeed | None = None,
) -> dict[str, Any]:
    """Process at most the newest closed 4H bar. Credentials are process environment only."""
    is_live = _live_mode(live, confirm_live)
    config, spec = _load_plan(config_path, universe_path, paper_db_path)
    now = _utc_now(now_utc)
    latest = now.floor("4h") - BAR
    stamp = latest.to_pydatetime()
    with _writer_lock(config.db_path.resolve()):
        db = StateDB(config.db_path)
        try:
            broker = _broker(config, spec, db, is_live, broker)
            symbols = spec["symbols"]
            saved = db.load_engine_state(broker.run_id)
            checked = _preflight(config, broker, symbols, cold=saved is None)
            if preflight_only:
                return {**checked, "timestamp_utc": now.isoformat(), "bars_processed": 0, "new_fills": []}
            initial = checked["venue_equity_usd"] if is_live else 250.0
            engine = _engine(config, spec, db, broker, initial)
            journal = CanaryJournal(db, broker.run_id)
            if saved is None:
                db.save_engine_state(
                    run_id=broker.run_id, updated_utc=now.to_pydatetime(),
                    ledger_state=engine.ledger.to_state_dict(), risk_state=engine.risk_manager.to_state_dict(),
                    pending_targets={},
                )

            if journal.read():
                resume_symbols = set(symbols) | engine.ledger.positions.keys() | checked.get("venue_positions", {}).keys()
                resume_marks = broker.quote_marks(sorted(resume_symbols)) if is_live else journal.read()["closes"]
                if journal.recover(engine, broker, resume_marks, config.reconcile_tolerance_usd):
                    summary = _summary(config, broker, engine, resume_marks, latest, 0, engine.ledger.fills,
                                       recovered_interrupted_batch=True, live_vs_paper_gap=None)
                    _write_report(config, summary)
                    return summary

            _guard_open_orders(broker)
            store = ParquetStore(data_path)
            feed = feed if feed is not None else BingXFeed(store=store)
            opens, closes, history, observed = _closed_bar(store, feed, symbols, latest)
            if is_live:
                # Actual orders are sent now. Never price real fills at a historical OHLC open.
                opens = closes = broker.quote_marks(symbols)
            reconciliation = broker.reconcile(engine.ledger, opens, tolerance_usd=config.reconcile_tolerance_usd)
            if is_live and not config.min_capital_usd <= reconciliation.venue_equity_usd <= config.max_capital_usd:
                raise ReconciliationError("Canary venue equity crossed the capital fuse before execution")
            _, previous = db.paper_bar_range(broker.run_id)
            processed = 0
            if previous is None or pd.Timestamp(previous) < latest:
                if previous is not None and latest - pd.Timestamp(previous) > BAR:
                    prior_history = {symbol: frame.iloc[:-1].tail(362) for symbol, frame in history.items()}
                    engine.pending_targets = spec["strategy"].compute_targets(prior_history, latest - BAR)
                minimums = broker.compute_dynamic_min_notionals(
                    symbols, opens, config.per_symbol_min_floor_usd, config.venue_min_buffer,
                )
                fallback = set(opens) - observed.keys()
                rates = {symbol: observed.get(symbol, engine.default_funding_rate_8h) for symbol in opens}
                journal.begin({
                    "kind": "bar", "timestamp": latest.isoformat(), "closes": closes,
                    "funding_prices": opens, "funding": rates if latest == latest.floor("8h") else {},
                })
                engine.step_bar(
                    bar_ts=latest, open_prices=opens, close_prices=closes,
                    causal_history={symbol: frame.tail(362) for symbol, frame in history.items()},
                    funding_rates=rates, estimated_funding_symbols=fallback, min_notional_by_symbol=minimums,
                )
                with db.conn:
                    journal.clear()
                processed = 1

            summary = _summary(
                config, broker, engine, closes, latest, processed, engine.ledger.fills, reconciliation,
                live_vs_paper_gap=None,
            )
            if is_live:
                summary["live_vs_paper_gap"] = _paper_gap(
                    paper_db_path, db, broker.run_id, latest,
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
    config, spec = _load_plan(config_path, universe_path, paper_db_path)
    now = _utc_now(now_utc).floor("s")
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
                all_symbols = (set(spec["symbols"]) | checked["venue_positions"].keys()
                               | engine.ledger.positions.keys())
                marks = broker.quote_marks(sorted(all_symbols))
            else:
                store = ParquetStore(data_path)
                marks = {
                    symbol: float(store.load_ohlcv("bingx", symbol, "4h").iloc[-1]["close"])
                    for symbol in engine.ledger.positions
                }
            journal.recover(engine, broker, marks, config.reconcile_tolerance_usd)
            _guard_open_orders(broker)

            if is_live:
                equity, holdings = broker.live_account(marks)
                if equity > config.max_capital_usd:
                    raise ReconciliationError("BingX emergency account exceeds the Canary capital ceiling")
                # Emergency uses actual venue positions, including manually entered positions.
                # Starting equity is preserved; the emergency seed records current venue marks.
                engine.ledger.positions = {
                    symbol: Position(symbol=symbol, qty=qty, avg_entry_price=marks[symbol])
                    for symbol, qty in holdings.items()
                }
                engine.ledger.cash_usd = equity - sum(qty * marks[symbol] for symbol, qty in holdings.items())

            engine.pending_targets = {}
            engine.risk_manager.halted = True
            engine.risk_manager.permanent_halt = True
            engine.risk_manager.halt_reason = "Canary emergency flatten; manual reset required"
            if not engine.ledger.positions:
                journal.persist_emergency(engine, now.to_pydatetime())
                summary = _summary(config, broker, engine, marks, now, 0, (), emergency=True,
                                   live_vs_paper_gap=None, flatten_complete=True)
                _write_report(config, summary)
                return summary

            # Seconds are used in ordinary client order ID generation. Avoid colliding with a prior
            # emergency batch in the same second (e.g. an immediate retry after a partial close).
            stamp = now.to_pydatetime()
            while journal.orders(stamp):
                stamp += pd.Timedelta(seconds=1)
            journal.begin({"kind": "emergency", "timestamp": stamp.isoformat(),
                           "ledger": engine.ledger.to_state_dict(), "closes": marks})
            fills = []
            for symbol, position in sorted(engine.ledger.positions.items()):
                side = OrderSide.SELL if position.qty > 0 else OrderSide.BUY
                intent = OrderIntent(
                    client_order_id=make_client_order_id(broker.run_id + ":emergency", stamp, symbol, side),
                    timestamp=stamp, symbol=symbol, side=side, qty=abs(position.qty),
                    decision_price=marks[symbol], reason="emergency_flatten",
                )
                fill = broker.submit_order(intent, engine.ledger, marks[symbol])
                if fill is not None:
                    fills.append(fill)
            if is_live:
                broker.reconcile(engine.ledger, marks, tolerance_usd=config.reconcile_tolerance_usd)
            journal.persist_emergency(engine, stamp)
            summary = _summary(config, broker, engine, marks, now, 0, fills, emergency=True,
                               live_vs_paper_gap=None, flatten_complete=not engine.ledger.positions)
            _write_report(config, summary)
            return summary
        finally:
            db.close()
