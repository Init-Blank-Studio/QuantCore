"""Tests for the focused read-only Lighter Telegram digest and its systemd units."""

from contextlib import closing
from pathlib import Path
import sqlite3

from quantcore.ops import lighter_notify as ln
from quantcore.ops import lighter_shadow as ls


def _make_desk(tmp_path: Path) -> sqlite3.Connection:
    db = ls.database(tmp_path / "lighter_desk.sqlite", ls.DESK_ID, ls.DESK_SCHEMA)
    t1 = 1_797_600_000_000
    t2 = t1 + ls.BAR
    db.execute("INSERT INTO bars VALUES (?)", (t1,))
    db.execute("INSERT INTO bars VALUES (?)", (t2,))
    # Active core books with bars; ALPHA_200 deliberately at 0 bars
    db.execute("INSERT INTO equity VALUES (?,?,?,?,?,?,?,?)", (ls.ALPHA100, t1, 1000.0, 1005.0, 1.9, 6, 0.1, 0))
    db.execute("INSERT INTO equity VALUES (?,?,?,?,?,?,?,?)", (ls.ALPHA100, t2, 1000.0, 1015.05, 2.0, 6, 0.2, 0))
    db.execute("INSERT INTO equity VALUES (?,?,?,?,?,?,?,?)", (ls.OILSR, t1, 1000.0, 1012.0, 0.9, 6, 0.05, 0))
    db.execute("INSERT INTO equity VALUES (?,?,?,?,?,?,?,?)", (ls.OILSR, t2, 1000.0, 1015.37, 0.9, 6, 0.1, 0))
    db.execute("INSERT INTO equity VALUES (?,?,?,?,?,?,?,?)", (ls.TAKER, t1, 1000.0, 1008.0, 1.0, 16, 0.2, 0))
    db.execute("INSERT INTO equity VALUES (?,?,?,?,?,?,?,?)", (ls.TAKER, t2, 1000.0, 1007.25, 1.0, 16, 0.3, 0))
    # Retired + S2D rows must NEVER appear in the Telegram digest
    for book in (*ls.RETIRED_BOOKS, ls.S2D):
        db.execute("INSERT INTO equity VALUES (?,?,?,?,?,?,?,?)", (book, t2, 1000.0, 950.0, 0.5, 2, 0.0, 0))
    db.commit()
    return db


def _make_market(tmp_path: Path) -> sqlite3.Connection:
    db = ls.database(tmp_path / "lighter_market.sqlite", ls.MARKET_ID, ls.MARKET_SCHEMA)
    db.execute("INSERT INTO frames VALUES (?,?,?,?,?,?)", (1_797_600_000_000, 1_797_600_001_000, 14, 0, 120.0, None))
    db.execute("INSERT INTO frames VALUES (?,?,?,?,?,?)", (1_797_600_900_000, 1_797_600_901_000, 14, 1, 150.0, "timeout"))
    db.commit()
    return db


def test_format_lighter_telegram_shows_only_4_core_books_and_handles_zero_bars(tmp_path):
    with closing(_make_desk(tmp_path)) as desk, closing(_make_market(tmp_path)) as market:
        now = 1_797_600_000_000 + ls.BAR + 120_000
        card = ln.format_lighter_telegram(desk, market, now_ms=now)

    assert "🚀 Lighter 核心战报" in card
    assert "ALPHA_300（QUAD_EQ）" in card
    assert "其余 4 路核心" in card
    assert "ALPHA_200（TRIO_EQ）" in card
    assert "待首根 8H 开仓（00/08/16 UTC）" in card
    assert "ALPHA_100（DUO）" in card and "$1,015.05" in card and "+1.00%" in card
    assert "OI_LSR_12C" in card and "$1,015.37" in card
    assert "TAKER_N40" in card and "$1,007.25" in card
    assert "风控：正常" in card
    assert "盘口 96.43%（1/2）" in card
    # Strict exclusion of retired books & S2D
    for forbidden in ("FUND_SQUEEZE", "N40_DB45", "FCT_8H_HYST", "FAST_CS_3D", "SUPER_5_NET", "LIGHTER_S2D", "$950.00"):
        assert forbidden not in card


def test_format_lighter_telegram_flags_halt_and_staleness(tmp_path):
    with closing(_make_desk(tmp_path)) as desk, closing(_make_market(tmp_path)) as market:
        t2 = 1_797_600_000_000 + ls.BAR
        desk.execute("INSERT INTO book_halts VALUES (?,?,?,?,?)", (ls.OILSR, ls.STOPPED, t2, 1020.0, 600.0))
        desk.execute("INSERT INTO equity VALUES (?,?,?,?,?,?,?,?)", (ls.ALPHA300, t2, 1000.0, 1033.2, 2.33, 24, 0.5, 0))
        desk.commit()
        stale_now = t2 + 6 * 3600 * 1000
        card = ln.format_lighter_telegram(desk, market, now_ms=stale_now)

    assert "$1,033.20（累计 +3.32%）" in card
    assert "持仓：24 腿（敞口 233%）" in card
    assert "账本柱已超过 5H 未更新" in card
    assert "触发回撤停机" in card


def test_lighter_notify_systemd_units_are_hardened_and_read_only():
    units = Path(ln.__file__).resolve().parents[3] / "deploy/systemd"
    service = (units / "quantcore-lighter-notify.service").read_text(encoding="utf-8")
    timer = (units / "quantcore-lighter-notify.timer").read_text(encoding="utf-8")

    assert "OnCalendar=*-*-* 00,04,08,12,16,20:05:00 UTC" in timer
    assert "Persistent=false" in timer
    assert "Unit=quantcore-lighter-notify.service" in timer
    assert "EnvironmentFile=/etc/quantcore/paper.env" in service
    assert "canary.env" not in service.replace("-/etc/quantcore/canary.env", "")
    assert "ReadWritePaths=" not in service
    assert "ReadOnlyPaths=/opt/quantcore/data/lighter_shadow" in service
    assert "quantcore.ops.lighter_notify --state-dir /opt/quantcore/data/lighter_shadow" in service
    for flag in ("User=quantcore", "ProtectSystem=strict", "NoNewPrivileges=true", "CapabilityBoundingSet="):
        assert flag in service.splitlines()
