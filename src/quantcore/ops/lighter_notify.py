"""Read-only focused Telegram digest for the 4 core Lighter forward shadow books."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import sys

from quantcore.ops.alerts import _alert_clock, send_telegram_message
from quantcore.ops.lighter_shadow import (
    ALPHA100,
    ALPHA200,
    ALPHA300,
    CACHE_ID,
    DESK_ID,
    MARKET_ID,
    OILSR,
    START_EQUITY,
    STATE_DIR,
    TAKER,
    database,
    local_path,
    now_ms as default_now_ms,
    transaction,
)

# Only surface the 5 most informative Lighter books on Telegram.
TELEGRAM_BOOKS: tuple[tuple[str, str], ...] = (
    (ALPHA300, "👑 ALPHA_300（QUAD_EQ）"),
    (ALPHA200, "🏆 ALPHA_200（TRIO_EQ）"),
    (ALPHA100, "🥈 ALPHA_100（DUO）"),
    (OILSR, "⚡ OI_LSR_12C"),
    (TAKER, "⚡ TAKER_N40"),
)
STALE_BAR_MS = 5 * 3600 * 1000


def _move_icon(delta_usd: float | None, delta_pct: float | None) -> str:
    if delta_usd is None:
        return "⚪"
    if abs(delta_usd) > 0.005 or (delta_pct is not None and abs(delta_pct) > 0.0005):
        return "🟢" if delta_usd > 0 else "🔴"
    return "⚪"


def _book_stats(desk: sqlite3.Connection, book: str) -> dict:
    rows = desk.execute(
        "SELECT ends, equity, gross, legs FROM equity WHERE book=? ORDER BY ends",
        (book,),
    ).fetchall()
    if not rows:
        return {"bars": 0, "equity": START_EQUITY, "ret_pct": 0.0, "dd": 0.0,
                "delta_usd": None, "delta_pct": None, "gross": 0.0, "legs": 0, "last_ends": None}
    peak = START_EQUITY
    max_dd = 0.0
    for row in rows:
        eq = float(row["equity"])
        peak = max(peak, eq)
        if peak > 0:
            max_dd = max(max_dd, 1.0 - eq / peak)
    last = rows[-1]
    net = float(last["equity"])
    prev = float(rows[-2]["equity"]) if len(rows) >= 2 else START_EQUITY
    delta_usd = (net - prev) if len(rows) >= 2 else (net - START_EQUITY if len(rows) == 1 and abs(net - START_EQUITY) > 1e-6 else None)
    delta_pct = (delta_usd / prev * 100.0) if (delta_usd is not None and prev > 0) else None
    return {
        "bars": len(rows),
        "equity": net,
        "ret_pct": (net / START_EQUITY - 1.0) * 100.0,
        "dd": max_dd * 100.0,
        "delta_usd": delta_usd,
        "delta_pct": delta_pct,
        "gross": float(last["gross"]) * 100.0,
        "legs": int(last["legs"]),
        "last_ends": int(last["ends"]),
    }


def format_lighter_telegram(
    desk: sqlite3.Connection | None,
    market: sqlite3.Connection | None,
    *,
    now_ms: int | None = None,
) -> str:
    """Render a crisp Telegram card covering strictly the 4 core Lighter books."""
    ts_ms = default_now_ms() if now_ms is None else now_ms
    clock_iso = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat()
    time_line, _, _ = _alert_clock(clock_iso)
    lines = [f"🚀 Lighter 核心战报 · {time_line}"]

    warnings: list[str] = []
    if desk is None:
        lines.extend(["", "尚无账本文件"])
    else:
        with transaction(desk, write=False):
            halts: dict[str, sqlite3.Row] = {}
            if desk.execute("SELECT 1 FROM sqlite_schema WHERE name='book_halts'").fetchone():
                halts = {r["book"]: r for r in desk.execute("SELECT * FROM book_halts")}

            stats_list = [(book, label, _book_stats(desk, book)) for book, label in TELEGRAM_BOOKS]
            latest_bar = desk.execute("SELECT MAX(ends) FROM bars").fetchone()[0]
            if latest_bar is not None and ts_ms - int(latest_bar) > STALE_BAR_MS:
                warnings.append("账本柱已超过 5H 未更新")

            # Flagship ALPHA_200 card
            lead_book, lead_label, lead = stats_list[0]
            lead_icon = _move_icon(lead["delta_usd"], lead["delta_pct"]) if lead["bars"] else "⚪"
            if lead_book in halts:
                warnings.append(f"{lead_label} 触发回撤停机")
            lines.extend(["", f"{lead_icon} {lead_label}"])
            if lead["bars"] == 0:
                lines.append("   待首根 8H 开仓（00/08/16 UTC）")
            else:
                delta_str = "首根" if lead["delta_pct"] is None else f"{lead['delta_pct']:+.2f}%"
                lines.extend([
                    f"   净值：${lead['equity']:,.2f}（累计 {lead['ret_pct']:+.2f}%）",
                    f"   较上轮：{delta_str} ｜ DD {lead['dd']:.2f}%",
                    f"   持仓：{lead['legs']} 腿（敞口 {lead['gross']:.0f}%）",
                ])

            # Compact 1-line rows for remaining 4 core books
            lines.extend(["", "── 其余 4 路核心（净值｜累计｜较上轮｜DD）"])
            for book, label, st in stats_list[1:]:
                if book in halts:
                    warnings.append(f"{label} 触发回撤停机")
                icon = _move_icon(st["delta_usd"], st["delta_pct"]) if st["bars"] else "⚪"
                if st["bars"] == 0:
                    lines.append(f"{icon} {label}  待首根 8H 开仓")
                else:
                    delta_str = "首根" if st["delta_pct"] is None else f"{st['delta_pct']:+.2f}%"
                    lines.append(
                        f"{icon} {label}  ${st['equity']:,.2f} ｜ {st['ret_pct']:+.2f}% ｜ {delta_str} ｜ DD {st['dd']:.2f}%"
                    )

    # Collection health footer
    collect_part = "盘口：无采集库"
    if market is not None:
        with transaction(market, write=False):
            row = market.execute(
                "SELECT COUNT(*), COUNT(*)-COUNT(error), SUM(calls), SUM(errors) FROM frames"
            ).fetchone()
            count, ok, calls, errors = row
            if count:
                api_ok = max(0, (calls or 0) - (errors or 0)) / calls if calls else 0.0
                collect_part = f"盘口 {api_ok:.2%}（{ok}/{count}）"
            else:
                collect_part = "盘口：暂无帧"

    risk_part = "🛡️ 风控：正常" if not warnings else f"⚠️ {'；'.join(warnings)}"
    lines.extend(["", f"{risk_part} ｜ {collect_part}"])
    return "\n".join(lines)


def _open_ro(path: Path, ident: int) -> sqlite3.Connection:
    """Open SQLite strictly read-only, supporting ReadOnlyPaths mounts without -shm files."""
    resolved = local_path(path).resolve()
    try:
        return database(path, ident, "", read_only=True)
    except sqlite3.OperationalError:
        wal = Path(f"{resolved}-wal")
        if wal.exists() and wal.stat().st_size > 0:
            raise
        conn = sqlite3.connect(f"{resolved.as_uri()}?mode=ro&immutable=1", uri=True, timeout=2)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        actual = conn.execute("PRAGMA application_id").fetchone()[0]
        if actual != ident:
            conn.close()
            raise sqlite3.DatabaseError(f"Unexpected application_id for {path.name}: {actual}")
        return conn


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=STATE_DIR)
    parser.add_argument("--dry-run", action="store_true", help="Print card without sending Telegram message.")
    args = parser.parse_args(argv)

    desk_path = args.state_dir / "lighter_desk.sqlite"
    market_path = args.state_dir / "lighter_market.sqlite"
    with ExitStack() as stack:
        desk = (
            stack.enter_context(closing(_open_ro(desk_path, DESK_ID)))
            if local_path(desk_path).exists() else None
        )
        market = (
            stack.enter_context(closing(_open_ro(market_path, MARKET_ID)))
            if local_path(market_path).exists() else None
        )
        text = format_lighter_telegram(desk, market)

    if args.dry_run:
        print(text)
        return 0
    result = send_telegram_message(text, env_path=None)
    if not result.get("sent"):
        print(f"Lighter notify failed: {result}", file=sys.stderr)
        return 1
    print(f"Lighter notify sent (status={result.get('status_code')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
