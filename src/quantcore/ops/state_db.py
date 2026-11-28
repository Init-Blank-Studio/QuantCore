"""SQLite (WAL mode) crash-safe state persistence and German tax CSV exporter."""

from __future__ import annotations

import csv
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from quantcore.core.types import Fill, OrderIntent, OrderStatus, PortfolioSnapshot


class StateDB:
    """Crash-safe Write-Ahead-Log SQLite ledger for idempotent Paper and Live runs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS processed_bars (
                run_id TEXT NOT NULL,
                bar_ts TEXT NOT NULL,
                processed_utc TEXT NOT NULL,
                PRIMARY KEY (run_id, bar_ts)
            );

            CREATE TABLE IF NOT EXISTS orders (
                client_order_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                decision_price REAL NOT NULL,
                status TEXT NOT NULL,
                venue_order_id TEXT,
                reason TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS fills (
                client_order_id TEXT PRIMARY KEY,
                venue_order_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                decision_price REAL NOT NULL,
                fill_price REAL NOT NULL,
                fee_usd REAL NOT NULL,
                realized_pnl_usd REAL NOT NULL,
                implementation_shortfall_bps REAL NOT NULL,
                reason TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                equity_usd REAL NOT NULL,
                cash_usd REAL NOT NULL,
                gross_exposure REAL NOT NULL,
                net_exposure REAL NOT NULL,
                drawdown_pct REAL NOT NULL,
                halted INTEGER NOT NULL,
                positions_json TEXT NOT NULL,
                weights_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS engine_state (
                run_id TEXT PRIMARY KEY,
                updated_utc TEXT NOT NULL,
                ledger_json TEXT NOT NULL,
                risk_json TEXT NOT NULL,
                pending_targets_json TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def is_bar_processed(self, run_id: str, bar_ts: datetime) -> bool:
        cur = self.conn.execute(
            "SELECT 1 FROM processed_bars WHERE run_id = ? AND bar_ts = ?",
            (run_id, bar_ts.isoformat()),
        )
        return cur.fetchone() is not None

    def mark_bar_processed(self, run_id: str, bar_ts: datetime, processed_utc: datetime) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO processed_bars (run_id, bar_ts, processed_utc) VALUES (?, ?, ?)",
            (run_id, bar_ts.isoformat(), processed_utc.isoformat()),
        )
        self.conn.commit()

    def get_order_status(self, client_order_id: str) -> str | None:
        cur = self.conn.execute(
            "SELECT status FROM orders WHERE client_order_id = ?",
            (client_order_id,),
        )
        row = cur.fetchone()
        return str(row[0]) if row else None

    def record_order_intent(self, run_id: str, intent: OrderIntent, status: OrderStatus = OrderStatus.PENDING) -> bool:
        """Atomically persist order intent BEFORE sending to venue. Returns False if duplicate."""
        cur = self.conn.execute(
            """
            INSERT OR IGNORE INTO orders
            (client_order_id, run_id, timestamp, symbol, side, qty, decision_price, status, venue_order_id, reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
            """,
            (
                intent.client_order_id,
                run_id,
                intent.timestamp.isoformat(),
                intent.symbol,
                intent.side.value,
                intent.qty,
                intent.decision_price,
                status.value,
                intent.reason,
            ),
        )
        self.conn.commit()
        return cur.rowcount == 1

    def update_order_status(
        self,
        client_order_id: str,
        status: OrderStatus,
        venue_order_id: str | None = None,
    ) -> None:
        self.conn.execute(
            "UPDATE orders SET status = ?, venue_order_id = COALESCE(?, venue_order_id) WHERE client_order_id = ?",
            (status.value, venue_order_id, client_order_id),
        )
        self.conn.commit()

    def record_fill(self, fill: Fill) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO fills
            (client_order_id, venue_order_id, timestamp, symbol, side, qty, decision_price,
             fill_price, fee_usd, realized_pnl_usd, implementation_shortfall_bps, reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fill.client_order_id,
                fill.venue_order_id,
                fill.timestamp.isoformat(),
                fill.symbol,
                fill.side.value,
                fill.qty,
                fill.decision_price,
                fill.fill_price,
                fill.fee_usd,
                fill.realized_pnl_usd,
                fill.implementation_shortfall_bps,
                fill.reason,
            ),
        )
        self.update_order_status(fill.client_order_id, OrderStatus.FILLED, fill.venue_order_id)

    def record_snapshot(self, run_id: str, snap: PortfolioSnapshot) -> None:
        self.conn.execute(
            """
            INSERT INTO snapshots
            (run_id, timestamp, equity_usd, cash_usd, gross_exposure, net_exposure,
             drawdown_pct, halted, positions_json, weights_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                snap.timestamp.isoformat(),
                snap.equity_usd,
                snap.cash_usd,
                snap.gross_exposure,
                snap.net_exposure,
                snap.drawdown_pct,
                1 if snap.halted else 0,
                json.dumps(snap.positions),
                json.dumps(snap.weights),
            ),
        )
        self.conn.commit()

    def count_fills(self) -> int:
        cur = self.conn.execute("SELECT COUNT(*) FROM fills")
        return int(cur.fetchone()[0])

    def save_engine_state(
        self,
        *,
        run_id: str,
        updated_utc: datetime,
        ledger_state: dict,
        risk_state: dict,
        pending_targets: dict[str, float],
    ) -> None:
        """Atomically persist full ledger + risk + pending targets for crash-safe restarts."""
        self.conn.execute(
            """
            INSERT OR REPLACE INTO engine_state
            (run_id, updated_utc, ledger_json, risk_json, pending_targets_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                run_id,
                updated_utc.isoformat(),
                json.dumps(ledger_state),
                json.dumps(risk_state),
                json.dumps(pending_targets),
            ),
        )
        self.conn.commit()

    def commit_bar_atomic(
        self,
        *,
        run_id: str,
        bar_ts: datetime,
        processed_utc: datetime,
        snap: PortfolioSnapshot,
        ledger_state: dict,
        risk_state: dict,
        pending_targets: dict[str, float],
    ) -> None:
        """Persist snapshot, engine/risk state, and processed watermark in ONE SQLite transaction."""
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO snapshots
                (run_id, timestamp, equity_usd, cash_usd, gross_exposure, net_exposure,
                 drawdown_pct, halted, positions_json, weights_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    snap.timestamp.isoformat(),
                    snap.equity_usd,
                    snap.cash_usd,
                    snap.gross_exposure,
                    snap.net_exposure,
                    snap.drawdown_pct,
                    1 if snap.halted else 0,
                    json.dumps(snap.positions),
                    json.dumps(snap.weights),
                ),
            )
            self.conn.execute(
                """
                INSERT OR REPLACE INTO engine_state
                (run_id, updated_utc, ledger_json, risk_json, pending_targets_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    processed_utc.isoformat(),
                    json.dumps(ledger_state),
                    json.dumps(risk_state),
                    json.dumps(pending_targets),
                ),
            )
            self.conn.execute(
                "INSERT OR IGNORE INTO processed_bars (run_id, bar_ts, processed_utc) VALUES (?, ?, ?)",
                (run_id, bar_ts.isoformat(), processed_utc.isoformat()),
            )

    def load_engine_state(self, run_id: str) -> dict | None:
        """Restore persisted ledger, risk state, and pending targets on process startup."""
        cur = self.conn.execute(
            "SELECT updated_utc, ledger_json, risk_json, pending_targets_json FROM engine_state WHERE run_id = ?",
            (run_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return {
            "updated_utc": str(row[0]),
            "ledger": json.loads(row[1]),
            "risk": json.loads(row[2]),
            "pending_targets": {str(k): float(v) for k, v in json.loads(row[3]).items()},
        }

    def export_german_tax_csv(self, output_path: Path) -> int:
        """Export full fill ledger in clean UTC audit format for German tax reporting."""
        cur = self.conn.execute(
            """
            SELECT timestamp, symbol, side, qty, fill_price, (qty * fill_price) AS notional_usd,
                   fee_usd, realized_pnl_usd, implementation_shortfall_bps, venue_order_id,
                   client_order_id, reason
            FROM fills
            ORDER BY timestamp ASC
            """
        )
        rows = cur.fetchall()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        headers = [
            "timestamp_utc",
            "symbol",
            "side",
            "qty",
            "fill_price_usd",
            "notional_usd",
            "fee_usd",
            "realized_pnl_net_usd",
            "implementation_shortfall_bps",
            "venue_order_id",
            "client_order_id",
            "reason",
        ]
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)
        return len(rows)
