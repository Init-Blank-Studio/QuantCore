"""QC-049 tests with production-schema but temporary SQLite ledgers."""

from contextlib import closing
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import runpy
import sqlite3
import sys

import pytest

from quantcore.core.types import Fill, OrderIntent, OrderSide, OrderStatus, PortfolioSnapshot
from quantcore.ops.state_db import StateDB


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "deploy/execution_slippage_audit.py"
SPEC = importlib.util.spec_from_file_location("execution_slippage_audit", SCRIPT)
assert SPEC and SPEC.loader
tool = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
try:
    SPEC.loader.exec_module(tool)
finally:
    sys.path.remove(str(SCRIPT.parent))

STRATEGY = "tsmom_cov_vol_target"
PAPER = "paper_" + STRATEGY
CANARY = "live_canary_" + STRATEGY
DRY = CANARY + "_dry_run"
START = datetime(2026, 12, 1, tzinfo=timezone.utc)


def stamp(bar):
    return START + bar * tool.BAR


def fill(db, run_id, bar, label, *, symbol="BTC/USDT:USDT", side=OrderSide.BUY, decision=100,
         price=100, qty=1, fee=0, intent_qty=None, fill_order=True, reason="rebalance"):
    ts = stamp(bar)
    intent = OrderIntent(
        client_order_id=label, timestamp=ts, symbol=symbol, side=side,
        qty=qty if intent_qty is None else intent_qty, decision_price=decision, reason=reason,
    )
    db.record_order_intent(run_id, intent, OrderStatus.PENDING if fill_order else OrderStatus.REJECTED)
    if fill_order:
        sign = 1 if side == OrderSide.BUY else -1
        db.record_fill(Fill(
            client_order_id=label, venue_order_id="fixture", timestamp=ts, symbol=symbol, side=side,
            qty=qty, decision_price=decision, fill_price=price, fee_usd=fee, realized_pnl_usd=0,
            implementation_shortfall_bps=(sign * (price - decision) + fee / qty) / decision * 10_000,
            reason=reason,
        ))


def marks(db, run_id, equity):
    for bar, value in equity:
        db.record_snapshot(run_id, PortfolioSnapshot(
            timestamp=stamp(bar), equity_usd=value, cash_usd=value, gross_exposure=0,
            net_exposure=0, drawdown_pct=0, halted=False, positions={}, weights={},
        ))


@pytest.fixture
def books(tmp_path):
    with closing(StateDB(tmp_path / "paper.db")) as paper, closing(StateDB(tmp_path / "canary.db")) as canary:
        yield paper, canary


def snapshot_files(root):
    return {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}


def test_perfect_ratio_alignment_uses_shared_equity_basis_and_is_read_only(books, tmp_path, capsys):
    p, c = books
    marks(p, PAPER, [(0, 900), (1, 1000), (2, 1010)])
    marks(c, DRY, [(1, 250), (2, 252.5)])
    fill(p, PAPER, 1, "bp", qty=4, fee=.4)
    fill(c, DRY, 1, "bc", fee=.1)
    fill(p, PAPER, 2, "p", price=100.1, qty=4, fee=.2)
    fill(c, DRY, 2, "c", price=100.1, fee=.05)
    before = snapshot_files(tmp_path)
    result = tool.audit(p.db_path, c.db_path)
    assert result["EXEC_HEALTH"] == "OK"
    assert result["canary_mode"] == "dry_run" and result["pairing_clock"] == "same-bar"
    assert result["window"]["start_bar_open_utc"] == stamp(1).isoformat()
    assert result["window"]["start_equity_as_of_bar_close_utc"] == stamp(2).isoformat()
    assert len(result["paired"]) == 2
    assert result["paired"][1]["canary_vs_paper_fill_bps"] == 0
    assert result["paired"][1]["canary"]["implementation_shortfall_bps"] == pytest.approx(15)
    gap = result["tracking_gap"]
    assert gap["paper_start_index"] == gap["canary_start_index"] == 100
    assert gap["canary_end_index"] == pytest.approx(101)
    assert all(abs(gap[key]) < 1e-8 for key in
               ("return_gap_pp", "gap_usd_at_canary_capital", "fee_gap_usd", "slippage_gap_usd",
                "position_skip_and_other_residual_usd"))
    args = ["--paper-db", str(p.db_path), "--canary-db", str(c.db_path)]
    assert tool.main([*args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["EXEC_HEALTH"] == "OK"
    assert tool.main(args) == 0
    assert "手续费 USD / bps" in capsys.readouterr().out
    assert snapshot_files(tmp_path) == before


@pytest.mark.parametrize("price, ending, status, reason", [
    (100.6, 252.5, "ALERT", "extreme_canary_price_slippage"),
    (100.2, 252.5, "WARN", "mean_canary_price_slippage"),
    (100.0, 245.0, "ALERT", "canary_return_lag"),
])
def test_health_thresholds_and_exact_cost_bridge(books, price, ending, status, reason):
    p, c = books
    marks(p, PAPER, [(0, 1000), (1, 1010)])
    marks(c, DRY, [(0, 250), (1, ending)])
    fill(p, PAPER, 1, "p", price=100, qty=4, fee=.4)
    fill(c, DRY, 1, "c", price=price, fee=.2)
    result = tool.audit(p.db_path, c.db_path)
    assert result["EXEC_HEALTH"] == status and reason in result["health_reasons"]
    gap = result["tracking_gap"]
    assert gap["fee_gap_usd"] == pytest.approx(-.1)
    assert gap["slippage_gap_usd"] == pytest.approx(-(price - 100))
    assert gap["gap_usd_at_canary_capital"] == pytest.approx(ending - 252.5)
    assert gap["gap_usd_at_canary_capital"] == pytest.approx(
        gap["fee_gap_usd"] + gap["slippage_gap_usd"] + gap["position_skip_and_other_residual_usd"],
    )


def test_dust_lot_shortfall_and_opposite_side_are_not_fake_pairs(books):
    p, c = books
    marks(p, PAPER, [(0, 1000), (1, 1000)])
    marks(c, DRY, [(0, 250), (1, 250)])
    fill(p, PAPER, 1, "main-p")
    fill(c, DRY, 1, "main-c", qty=.07, intent_qty=.10)
    fill(p, PAPER, 1, "small-p", symbol="ETH/USDT:USDT", qty=.2)
    fill(c, DRY, 1, "small-c", symbol="ETH/USDT:USDT", qty=.06, fill_order=False)
    fill(p, PAPER, 1, "step-p", symbol="SOL/USDT:USDT")
    fill(c, DRY, 1, "step-c", symbol="SOL/USDT:USDT", fill_order=False, reason="step_size")
    fill(p, PAPER, 1, "wrong-p", symbol="ADA/USDT:USDT")
    fill(c, DRY, 1, "wrong-c", symbol="ADA/USDT:USDT", side=OrderSide.SELL)
    result = tool.audit(p.db_path, c.db_path)
    assert len(result["paired"]) == 1
    assert result["all_canary"]["unfilled_intent_notional_usd"] == pytest.approx(3)
    assert result["canary_unfilled_intent_summary"] == {
        "consistent_with_7_usd_floor": {"count": 1, "intent_notional_usd": 6},
        "recorded_step": {"count": 1, "intent_notional_usd": 100},
    }
    assert {row["symbol"]: row["classification"] for row in result["paper_only"]} == {
        "ETH/USDT:USDT": "consistent_with_7_usd_floor",
        "SOL/USDT:USDT": "recorded_step", "ADA/USDT:USDT": "unattributed",
    }
    assert len(result["canary_only"]) == 1
    assert result["paper_only_totals"]["notional_usd"] == 220
    assert result["paper_only_totals"]["share_pct"] == pytest.approx(100 * 220 / 320)


def test_native_live_decision_is_aligned_to_next_paper_open_and_boundary_is_labeled(books):
    p, c = books
    marks(p, PAPER, [(0, 1000), (1, 1000), (2, 1000)])
    for run in (CANARY + "_live", DRY):
        marks(c, run, [(1, 250), (2, 250)])
    fill(p, PAPER, 2, "p")
    fill(c, CANARY + "_live", 1, "live-match")
    fill(c, CANARY + "_live", 2, "live-last")
    fill(c, DRY, 2, "dry")
    result = tool.audit(p.db_path, c.db_path)
    assert result["canary_run_id"] == CANARY + "_live"
    assert result["canary_scheduled_label_shift_hours"] == 4
    assert len(result["paired"]) == 1
    pair = result["paired"][0]
    assert pair["timestamp_bar_open"] == stamp(2).isoformat()
    assert pair["canary"]["ledger_bar_open_utc"] == stamp(1).isoformat()
    assert result["canary_only"][0]["classification"] == "window_alignment_boundary"
    assert result["canary_only_totals"]["within_window_notional_usd"] == 0
    explicit = tool.audit(p.db_path, c.db_path, canary_run_id=DRY)
    assert explicit["pairing_clock"] == "same-bar" and explicit["canary_mode"] == "dry_run"
    assert len(explicit["paired"]) == 1


@pytest.mark.parametrize("same_window", [True, False])
def test_no_common_fills_returns_zero_even_without_common_snapshots(books, same_window, capsys):
    p, c = books
    marks(p, PAPER, [(0, 1000), (1, 1000)])
    marks(c, DRY, [(0, 250), (1, 250)] if same_window else [(2, 250), (3, 250)])
    fill(p, PAPER, 1, "p")
    result = tool.audit(p.db_path, c.db_path)
    assert result["EXEC_HEALTH"] == "NO_OVERLAP_YET"
    assert bool(result["window"]) is same_window
    assert tool.main(["--paper-db", str(p.db_path), "--canary-db", str(c.db_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["EXEC_HEALTH"] == "NO_OVERLAP_YET"


def test_committed_wal_is_visible_and_database_sidecars_stay_byte_identical(books, tmp_path):
    p, c = books
    for db in books:
        db.conn.execute("PRAGMA wal_autocheckpoint=0")
        db.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    marks(p, PAPER, [(0, 1000), (1, 1005)])
    marks(c, DRY, [(0, 250), (1, 251.25)])
    fill(p, PAPER, 1, "p")
    fill(c, DRY, 1, "c")
    assert p.db_path.with_name("paper.db-wal").stat().st_size
    before = snapshot_files(tmp_path)
    assert tool.audit(p.db_path, c.db_path)["EXEC_HEALTH"] == "OK"
    with tool.readonly_database(p.db_path) as copy:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            copy.execute("DELETE FROM fills")
    assert snapshot_files(tmp_path) == before


def test_private_input_refused_and_version_guard_runs_before_project_import(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "version_info", (3, 9, 8, "final", 0))
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exc.value.code == 2 and "Python 3.12+" in capsys.readouterr().err
    assert tool.main(["--paper-db", str(tmp_path / ".env")]) == 2
    assert ".env" not in capsys.readouterr().err
