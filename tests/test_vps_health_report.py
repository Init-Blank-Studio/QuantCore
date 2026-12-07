"""QC-038 checks against isolated paper and Canary ledgers."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import runpy
import shutil
import sqlite3
import sys

import pytest

from quantcore.ops.state_db import StateDB


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "deploy/vps_health_report.py"
SPEC = importlib.util.spec_from_file_location("vps_health_report", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
health = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(health)
TARGET = "paper_tsmom_multispeed"
DRY = "live_canary_tsmom_multispeed_dry_run"
AS_OF = datetime(2026, 12, 4, 4, 16, tzinfo=timezone.utc)


def ledger_payload(capital, est=0):
    return json.dumps({"initial_cash_usd": capital, "funding_observed_settlements": 12,
                       "funding_estimated_settlements": est})


def write_book(conn, run_id, stamps, *, capital, estimated=0):
    if not stamps:
        return
    for i, stamp in enumerate(stamps):
        iso = stamp.isoformat()
        conn.execute("INSERT INTO processed_bars VALUES (?, ?, ?)", (run_id, iso, iso))
        conn.execute(
            """INSERT INTO snapshots
            (run_id,timestamp,equity_usd,cash_usd,gross_exposure,net_exposure,drawdown_pct,halted,positions_json,weights_json)
            VALUES (?, ?, ?, ?, 0, 0, ?, 0, '{}', '{}')""",
            (run_id, iso, capital + i, capital, .06 if i == 1 else .01),
        )
    conn.execute(
        "INSERT INTO engine_state VALUES (?, ?, ?, ?, '{}')",
        (run_id, stamps[-1].isoformat(), ledger_payload(capital, estimated),
         json.dumps({"halted": False, "permanent_halt": False})),
    )


def populate(root, *, as_of=AS_OF):
    config_dir = root / "configs"
    config_dir.mkdir()
    configs = ("universe.yaml", *health.PAPER, *(f for _, f, _ in health.CANARY.values()))
    for name in configs:
        shutil.copyfile(ROOT / "configs" / name, config_dir / name)
    _, paper_plans, canary_plans, issues = health.configuration_checks(root)
    assert not issues
    due = health.floor_4h(as_of - health.GRACE) - health.BAR
    with closing(StateDB(root / health.DEFAULT_PAPER)) as db:
        with db.conn:
            for tier, plan in paper_plans.items():
                run_id = f"paper_{tier}"
                db.conn.execute("INSERT INTO paper_registration VALUES (?, ?)", (run_id, plan.fingerprint))
                start = plan.start.to_pydatetime()
                stamps = [start + n * health.BAR for n in range((due - start) // health.BAR + 1)]
                write_book(db.conn, run_id, stamps, capital=1000)
    for config in canary_plans.values():
        with closing(StateDB(root / config.db_path)) as db:
            with db.conn:
                write_book(db.conn, config.run_id + "_dry_run", [due], capital=250)
    return root / health.DEFAULT_PAPER, root / canary_plans["1A"].db_path


@pytest.fixture
def workspace(tmp_path):
    paper, canary = populate(tmp_path)
    return tmp_path, paper, canary


def snapshot_files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_ready_scores_all_six_and_formats_only_allowlisted_values(workspace, capsys, monkeypatch):
    root, paper, _ = workspace
    last = health.floor_4h(AS_OF) - health.BAR
    with closing(sqlite3.connect(paper)) as conn, conn:
        for i, run_id in enumerate((TARGET, "paper_tsmom_cov_vol_target")):
            cid = f"order-{i}"
            conn.execute(
                "INSERT INTO orders VALUES (?, ?, ?, 'BTC', 'buy', 1, 1, 'filled', 'fake-id', 'rebalance')",
                (cid, run_id, last.isoformat()),
            )
            conn.execute(
                "INSERT INTO fills VALUES (?, 'fill-id', ?, 'BTC', 'buy', 1, 1, 1, 0, 0, 0, 'rebalance')",
                (cid, last.isoformat()),
            )
    before = snapshot_files(root)
    result = health.health_report(root, as_of=AS_OF)
    assert result["GO_LIVE_READINESS"] == "READY"
    assert result["target"] == "1A"
    assert len(result["paper"]) == 6 and len(result["configurations"]) == 8
    assert all(c["ok"] and c["strategy_sha256"] for c in result["configurations"].values())
    assert all(r["status"] == "MATCH" for r in result["paper_registrations"].values())
    row = result["paper"]["tsmom_multispeed"]
    assert row["closed_fills"] == 1 and row["max_drawdown_pct"] == 6
    assert row["latest_close_utc"] == health.floor_4h(AS_OF).isoformat()
    assert row["total_return_pct"] == pytest.approx((row["bars_completed"] - 1) / 10)
    assert result["canary"]["equity_usd"] == 250
    assert result["paper"][health.BLEND_TIER]["oi_fallback_count"] is None
    monkeypatch.chdir(root)
    assert health.main(["--as-of", AS_OF.isoformat(), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["GO_LIVE_READINESS"] == "READY"
    assert "GO_LIVE_READINESS: READY" in health.render(payload)
    assert "资金费实测/估算" in health.render(payload)
    assert "数据库登记匹配 6/6" in health.render(payload)
    assert "P3（影子）" in health.render(payload)
    assert snapshot_files(root) == before


@pytest.mark.parametrize("target", ["1A", "S2-D", "BLEND-85-15"])
def test_shadow_first_registration_is_independent_of_existing_canary_gate(workspace, target):
    root, paper, _ = workspace
    run_id = f"paper_{health.RMT_TIER}"
    with closing(sqlite3.connect(paper)) as conn, conn:
        for table in ("paper_registration", "processed_bars", "snapshots", "engine_state"):
            conn.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))
    before = snapshot_files(root)
    report = health.health_report(root, target=target, as_of=AS_OF)
    assert report["GO_LIVE_READINESS"] == "READY"
    assert report["paper_registrations"][health.RMT_TIER]["status"] == "MISSING"
    assert report["paper"][health.RMT_TIER]["faults"] == []
    assert "P3（影子） | 待首次运行自动登记" in health.render(report)
    assert snapshot_files(root) == before


def test_shadow_registration_drift_is_visible_without_granting_a_canary(workspace):
    root, paper, _ = workspace
    with closing(sqlite3.connect(paper)) as conn, conn:
        conn.execute("UPDATE paper_registration SET fingerprint = 'bad' WHERE run_id = ?",
                     (f"paper_{health.RMT_TIER}",))
    report = health.health_report(root, target="S2-D", as_of=AS_OF)
    assert report["GO_LIVE_READINESS"] == "READY"
    assert report["paper_registrations"][health.RMT_TIER]["status"] == "DRIFT"
    assert f"registration_drift:{health.RMT_TIER}" in report["paper"][health.RMT_TIER]["faults"]
    with pytest.raises(ValueError, match="registered Canary"):
        health.health_report(root, target=health.RMT_TIER, as_of=AS_OF)


def test_seventeen_bars_wait_and_alternate_route_uses_its_own_dry_run(tmp_path):
    start = datetime(2026, 12, 1, tzinfo=timezone.utc)
    as_of = start + 17 * health.BAR + timedelta(minutes=16)
    populate(tmp_path, as_of=as_of)
    result = health.health_report(tmp_path, target="BLEND-85-15", as_of=as_of)
    assert result["GO_LIVE_READINESS"] == "WAIT"
    assert result["paper"][health.BLEND_TIER]["bars_completed"] == 17
    assert result["waits"] == ["insufficient_paper_bars"]
    assert result["canary"]["run_id"] == f"live_canary_{health.BLEND_TIER}_dry_run"


@pytest.mark.parametrize("kind,fault", [
    ("kill", "kill_switch_active"),
    ("funding", "estimated_funding_detected"),
    ("db_drift", "registration_drift:tsmom_cov_oi_blend"),
    ("canary_config", "config_drift:live_canary_s2d.yaml"),
    ("paper_config", "config_drift:paper_preregistration_s2d.yaml"),
    ("stale", "missing_or_stalled_candles"),
    ("gap", "missing_or_stalled_candles"),
    ("halt", "canary_risk_halted"),
    ("inflight", "canary_inflight"),
    ("report", "canary_recent_report_error"),
])
def test_faults_block_and_do_not_leak_details(workspace, kind, fault):
    root, paper, canary = workspace
    if kind == "kill":
        (root / "KILL_SWITCH").touch()
    elif kind == "canary_config":
        path = root / "configs/live_canary_s2d.yaml"
        path.write_text(path.read_text(encoding="utf-8").replace("350.0", "349.0"), encoding="utf-8")
    elif kind == "paper_config":
        path = root / "configs/paper_preregistration_s2d.yaml"
        path.write_text(path.read_text(encoding="utf-8").replace("0.30", "0.31"), encoding="utf-8")
    elif kind == "report":
        path = root / "reports/live_canary_report.md"
        path.parent.mkdir()
        path.write_text("🕒 2026-12-04 04:10 UTC\n❌ Canary 失败（sensitive detail）", encoding="utf-8")
    else:
        db = canary if kind in {"halt", "inflight"} else paper
        with closing(sqlite3.connect(db)) as conn, conn:
            if kind == "funding":
                conn.execute("UPDATE engine_state SET ledger_json=? WHERE run_id=?", (ledger_payload(1000, 1), TARGET))
            elif kind == "db_drift":
                conn.execute("UPDATE paper_registration SET fingerprint='sensitive detail' WHERE run_id=?",
                             (f"paper_{health.BLEND_TIER}",))
            elif kind in {"gap", "stale"}:
                aggregate = "min" if kind == "gap" else "max"
                value = conn.execute(f"SELECT {aggregate}(bar_ts) FROM processed_bars WHERE run_id=?", (TARGET,)).fetchone()[0]
                conn.execute("DELETE FROM processed_bars WHERE run_id=? AND bar_ts=?", (TARGET, value))
                conn.execute("DELETE FROM snapshots WHERE run_id=? AND timestamp=?", (TARGET, value))
            elif kind == "halt":
                flags = {"halted": True, "permanent_halt": True, "halt_reason": "sensitive detail"}
                conn.execute("UPDATE engine_state SET risk_json=? WHERE run_id=?", (json.dumps(flags), DRY))
            elif kind == "inflight":
                conn.execute("CREATE TABLE canary_inflight (run_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
                conn.execute("INSERT INTO canary_inflight VALUES (?, 'sensitive detail')", (DRY,))
    result = health.health_report(root, as_of=AS_OF)
    assert result["GO_LIVE_READINESS"] == "BLOCKED"
    assert fault in result["faults"]
    assert "sensitive detail" not in json.dumps(result) and "sensitive detail" not in health.render(result)


def test_paper_sqlite_wal_is_visible_with_no_source_changes(workspace):
    root, paper, _ = workspace
    with closing(sqlite3.connect(paper)) as live:
        live.execute("PRAGMA wal_autocheckpoint=0")
        live.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        with live:
            live.execute("UPDATE engine_state SET ledger_json=? WHERE run_id=?", (ledger_payload(1100, 1), TARGET))
        assert paper.with_name(paper.name + "-wal").stat().st_size > 0
        before = snapshot_files(root)
        result = health.health_report(root, as_of=AS_OF)
        assert result["paper"]["tsmom_multispeed"]["funding_estimated_settlements"] == 1
        assert result["GO_LIVE_READINESS"] == "BLOCKED"
        assert snapshot_files(root) == before
        with health.readonly_database(paper) as conn:
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                conn.execute("DELETE FROM paper_registration")
        assert snapshot_files(root) == before


def test_oi_sidecar_discloses_observation_without_inventing_a_total(workspace):
    root, paper, _ = workspace
    cache = paper.parent / "derivatives_live"
    cache.mkdir()
    last_open = health.floor_4h(AS_OF) - health.BAR
    (cache / f"paper_{health.BLEND_TIER}.outage.json").write_text(
        json.dumps({"bar_open_utc": last_open.isoformat()}), encoding="utf-8",
    )
    row = health.health_report(root, as_of=AS_OF)["paper"][health.BLEND_TIER]
    assert row["oi_fallback_ever"] is row["oi_fallback_last_completed_bar"] is True
    assert row["oi_fallback_count"] is None and row["oi_fallback_count_lower_bound"] == 1


def test_missing_canary_file_waits_and_is_not_created(workspace):
    root, _, _ = workspace
    missing = root / "data/missing-copy.db"
    report = health.health_report(root, canary_db=missing, as_of=AS_OF)
    assert report["GO_LIVE_READINESS"] == "WAIT" and "canary_database_missing" in report["waits"]
    assert not missing.exists()


def test_version_guard_and_private_path(workspace, monkeypatch, capsys):
    root, _, _ = workspace
    monkeypatch.setattr(sys, "version_info", (3, 9, 8, "final", 0))
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exc.value.code != 0
    assert "Python 3.12+" in capsys.readouterr().err
    result = health.health_report(root, db=root / ".env", as_of=AS_OF)
    assert result["GO_LIVE_READINESS"] == "BLOCKED"
    assert "paper_database_unreadable" in result["faults"] and ".env" not in json.dumps(result)


@pytest.mark.parametrize("heading,expected,failure", [
    ("🧪 Canary 演练 · 1A", "WAIT", False),
    ("❌ Canary 演练失败 · 1A", "WAIT", False),
    ("", "WAIT", False),
    ("📈📈📈 Canary 实盘 · 1A", "LIVE_ACTIVE", False),
    ("❌ Canary 实盘失败 · 1A", "BLOCKED", True),
])
def test_live_requires_live_report(workspace, heading, expected, failure):
    root, _, canary = workspace
    stamp = health.floor_4h(AS_OF - health.GRACE) - health.BAR
    with closing(sqlite3.connect(canary)) as db, db:
        write_book(db, DRY.removesuffix("_dry_run"), [stamp], capital=280)
    if heading:
        path = root / "reports/live_canary_report.md"
        path.parent.mkdir()
        path.write_text(f"# {heading}\n🕒 2026-12-04 04:10 UTC\n", encoding="utf-8")
    result = health.health_report(root, as_of=AS_OF)
    assert result["canary"]["mode"] == "live"
    assert result["GO_LIVE_READINESS"] == expected
    assert ("canary_live_report_unverified" in result["waits"]) == (expected == "WAIT")
    assert ("canary_recent_report_error" in result["faults"]) == failure
