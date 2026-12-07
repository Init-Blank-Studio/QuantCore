#!/usr/bin/env python3
"""Read-only QuantCore VPS and backup readiness scorecard."""

from __future__ import annotations

import sys

if sys.version_info < (3, 12):
    print("Python 3.12+ is required. Run: uv run --frozen --no-env-file python deploy/vps_health_report.py",
          file=sys.stderr)
    raise SystemExit(2)

sys.dont_write_bytecode = True

import argparse
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
from tempfile import TemporaryDirectory

from quantcore.analytics.metrics import configuration_hash
from quantcore.ops.live_canary import _load_plan
from quantcore.ops.live_runner import _paper_plan
from quantcore.research.tier_comparison import S2D_TIER, tier_configuration
from quantcore.strategies.tsmom_cov_oi_blend import BLEND_TIER
from quantcore.strategies.tsmom_cov_rmt import RMT_TIER
import yaml


BAR = timedelta(hours=4)
GRACE = timedelta(minutes=15)
REQUIRED_BARS = 18
DEFAULT_PAPER = Path("data/quantcore_paper.db")
PAPER = {
    "paper_preregistration.yaml": (
        "5a4a69a3a5da04c1c796539cac421d91fb6137ac55ca2809e4949541e6e91c82",
        ("tier3a_balanced_ls_swap", "tier1_conservative_top4_spot"),
    ),
    "paper_preregistration_tsmom.yaml": (
        "c11087fc32ab5ebb635814498367c5d3cbe4438927903981fdff47fa6863a51d", ("tsmom_multispeed",),
    ),
    "paper_preregistration_s2d.yaml": (
        "3363ff0faebb4e404a937e176d09d6523328f92f6ad09416aa5615ec157bc2d5", (S2D_TIER,),
    ),
    "paper_preregistration_blend8515.yaml": (
        "b732091a96c72b0060ea7ec9645ddec932720f1b1b08f622e523c32d1a200252", (BLEND_TIER,),
    ),
    "paper_preregistration_s2d_rmt.yaml": (
        "d702f2979d6ef1216a883cdbf875c2a8be3a8a3b4d2181ef43dc439f622dc8aa", (RMT_TIER,),
    ),
}
CANARY = {
    "1A": ("tsmom_multispeed", "live_canary_tsmom.yaml",
           "3079d39601fbbe80d6a5bc52a6ec41172205e5d1973afe48f88f2108ed05b95e"),
    "S2-D": (S2D_TIER, "live_canary_s2d.yaml",
             "98ddc0c516093c5c7407d20ef3302b2cce682d0a513c4c4e993861d45a315a4d"),
    "BLEND-85-15": (BLEND_TIER, "live_canary_blend8515.yaml",
                   "40bd769c3c4abd970a98775380e9b10c512a7d047c4229558315c68654b3db44"),
}
LABELS = {
    "tier3a_balanced_ls_swap": "Tier 3A",
    "tier1_conservative_top4_spot": "Tier 1",
    **{tier: label for label, (tier, _, _) in CANARY.items()},
    RMT_TIER: "P3（影子）",
}
FAULTS = (OSError, sqlite3.Error, ValueError, TypeError, KeyError, OverflowError, RuntimeError, AttributeError, StopIteration, yaml.YAMLError)
REPORT_LIMIT = 2_000_000


def clock_utc(value):
    stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(stamp, datetime) or stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("Timestamp must include a timezone")
    return stamp.astimezone(timezone.utc)


def aligned(stamp):
    return stamp.hour % 4 == 0 and not (stamp.minute or stamp.second or stamp.microsecond)


def floor_4h(stamp):
    return stamp.replace(hour=stamp.hour // 4 * 4, minute=0, second=0, microsecond=0)


def present(stamp):
    return stamp.isoformat() if stamp is not None else None


def checked_path(path):
    resolved = path.resolve()
    for candidate in (path, resolved):
        names = [part.casefold() for part in candidate.parts]
        if (any(part == ".env" or part.startswith(".env.") for part in names)
                or ("notes" in names and "claude" in names)):
            raise ValueError("Private path is outside the health report scope")
    return resolved


def read_fixed(root, path):
    checked = checked_path(path)
    if not checked.is_relative_to(root) or checked != path:
        raise ValueError("Unexpected fixed health-report path")
    with checked.open(encoding="utf-8") as handle:
        content = handle.read(REPORT_LIMIT + 1)
    if len(content) > REPORT_LIMIT:
        raise ValueError("Health input exceeds the allowed size")
    return content


def _identity(path):
    if checked_path(path) != path:
        raise ValueError("Unexpected SQLite sidecar path")
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    if not path.is_file():
        raise ValueError("Health report database input must be a regular file")
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@contextmanager
def readonly_database(path):
    """Read a stable copy of DB+WAL so SQLite cannot create or modify source sidecars."""
    path = checked_path(path)
    if path.suffix.casefold() not in {".db", ".sqlite", ".sqlite3"}:
        raise ValueError("Expected SQLite database filename")
    wal = path.with_name(path.name + "-wal")
    journal = path.with_name(path.name + "-journal")
    with TemporaryDirectory(prefix="quantcore-health-") as work:
        snapshot = Path(work) / "snapshot.db"
        copied_wal = snapshot.with_name(snapshot.name + "-wal")
        for _ in range(3):
            before = tuple(_identity(p) for p in (path, wal, journal))
            if before[0] is None:
                raise FileNotFoundError("SQLite backup is absent")
            if before[2] is not None:
                continue
            try:
                shutil.copyfile(path, snapshot)
                if before[1] is not None:
                    shutil.copyfile(wal, copied_wal)
                else:
                    copied_wal.unlink(missing_ok=True)
            except FileNotFoundError:
                continue
            if before == tuple(_identity(p) for p in (path, wal, journal)):
                break
        else:
            raise OSError("SQLite backup changed during acquisition")
        with closing(sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True, timeout=1.0)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA trusted_schema=OFF")
            yield conn


def configuration_checks(root):
    checks, paper_plans, canary_plans = {}, {}, {}
    config_dir = root / "configs"
    universe = config_dir / "universe.yaml"
    try:
        read_fixed(root, universe)
        filenames = {f.name for pattern in ("paper_preregistration*.yaml", "live_canary_*.yaml")
                     for f in config_dir.glob(pattern)}
        allowed = set(PAPER) | {filename for _, filename, _ in CANARY.values()}
        unexpected = bool(filenames - allowed)
    except FAULTS:
        return checks, paper_plans, canary_plans, ["universe_config_unreadable"]
    issues = ["unexpected_config_file"] if unexpected else []
    for filename, (expected, tiers) in PAPER.items():
        path = config_dir / filename
        check = {"expected_configuration_sha256": expected, "tiers": list(tiers), "ok": False}
        checks[filename] = check
        try:
            actual = configuration_hash(yaml.safe_load(read_fixed(root, path)))
            check["configuration_sha256"] = actual
            plan = _paper_plan(universe, path)
            check["strategy_sha256"] = {tier: configuration_hash(tier_configuration(spec))
                                       for tier, spec in plan.specs.items()}
            check["ok"] = actual == plan.fingerprint == expected and set(plan.specs) == set(tiers)
            if check["ok"]:
                paper_plans.update({tier: plan for tier in tiers})
        except FAULTS:
            pass
        if not check["ok"]:
            issues.append("config_drift:" + filename)
    for label, (tier, filename, expected) in CANARY.items():
        path = config_dir / filename
        check = {"expected_configuration_sha256": expected, "tiers": [tier], "ok": False}
        checks[filename] = check
        try:
            actual = configuration_hash(yaml.safe_load(read_fixed(root, path)))
            check["configuration_sha256"] = actual
            config, spec = _load_plan(path, universe, root / DEFAULT_PAPER)
            strategy = configuration_hash(tier_configuration(spec))
            check["strategy_sha256"] = {tier: strategy}
            check["ok"] = actual == expected and config.tier_id == tier and config.dry_run
            if check["ok"]:
                canary_plans[label] = config
        except FAULTS:
            pass
        if not check["ok"]:
            issues.append("config_drift:" + filename)
    return checks, paper_plans, canary_plans, issues


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Invalid balance or drawdown")
    return float(value)


def _mapping(raw):
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("Invalid persisted SQLite state")
    return obj


def _count(ledger, key):
    value = ledger.get(key)
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("Invalid settlement count")
    return value


def _flags(risk):
    return tuple(risk.get(k) is True for k in ("halted", "permanent_halt"))


def _book(conn, run_id):
    watermarks = [clock_utc(row[0]) for row in conn.execute(
        "SELECT bar_ts FROM processed_bars WHERE run_id = ?", (run_id,),
    )]
    if len(set(watermarks)) != len(watermarks) or any(not aligned(stamp) for stamp in watermarks):
        raise ValueError("Invalid 4H ledger timestamps")
    row = conn.execute("SELECT ledger_json, risk_json FROM engine_state WHERE run_id = ?", (run_id,)).fetchone()
    ledger, risk = (_mapping(row[0]), _mapping(row[1])) if row else ({}, {})
    snapshots = {}
    for snap in conn.execute(
        "SELECT timestamp, equity_usd, drawdown_pct, halted FROM snapshots WHERE run_id = ?", (run_id,),
    ):
        stamp = clock_utc(snap["timestamp"])
        if stamp in snapshots or not aligned(stamp) or snap["halted"] not in (0, 1):
            raise ValueError("Invalid 4H snapshot")
        snapshots[stamp] = (_number(snap["equity_usd"]), _number(snap["drawdown_pct"]), bool(snap["halted"]))
    return sorted(watermarks), ledger, risk, snapshots


def optional_text(root, path):
    try:
        return read_fixed(root, path)
    except FAULTS:
        return ""


def explicit_candle_block(report, tier, start, last, as_of):
    line = re.search(rf"(?m)^Missing candle for {re.escape(tier)} at (\S+?): ", report)
    if line is None:
        return None
    try:
        stamp = clock_utc(line[1])
    except ValueError:
        return None
    return stamp if (aligned(stamp) and start <= stamp and stamp + BAR <= as_of
                     and (last is None or stamp > last)) else None


def oilog(db, report, last, start, as_of):
    """QC-033 keeps the newest outage marker plus the current report, not a series."""
    text = optional_text(db.parent, db.parent / "derivatives_live" / f"paper_{BLEND_TIER}.outage.json")
    recent = set()
    try:
        stamp = clock_utc(_mapping(text)["bar_open_utc"])
        if aligned(stamp) and start <= stamp and stamp + BAR <= as_of:
            recent.add(stamp)
    except FAULTS:
        pass
    heading = re.search(r"(?m)^Latest complete 4H close \(UTC\) (\d{4}-\d{2}-\d{2} \d{2}:\d{2})$", report)
    section = report.split(f"## {BLEND_TIER}\n", 1)
    if heading and len(section) == 2 and "- oi_fallback_active: true" in section[1].split("\n## ", 1)[0]:
        report_bar = clock_utc(heading[1] + "+00:00") - BAR
        if report_bar == last and start <= report_bar and report_bar + BAR <= as_of:
            recent.add(report_bar)
    return {
        "oi_fallback_ever": True if recent else None, "oi_fallback_count": None,
        "oi_fallback_count_lower_bound": len(recent),
        "oi_fallback_latest_bar_open_utc": present(max(recent)) if recent else None,
        "oi_fallback_last_completed_bar": True if last in recent else None,
    }


def paper_score(conn, tier, plan, db, report, as_of):
    run_id = f"paper_{tier}"
    start = plan.start.to_pydatetime()
    stamps, ledger, risk, snapshots = _book(conn, run_id)
    latest_open = stamps[-1] if stamps else None
    latest_close = latest_open + BAR if latest_open else None
    due_close = floor_4h(as_of - GRACE)
    faults, waits = [], []
    if any(t < start or t + BAR > floor_4h(as_of) for t in stamps):
        faults.append("bar_outside_registered_window")
    if set(stamps) != set(snapshots) or (stamps and not ledger):
        faults.append("snapshot_watermark_mismatch")
    counted = [stamp for stamp in stamps if start <= stamp and stamp + BAR <= floor_4h(as_of)]
    last_counted = counted[-1] if counted else None
    gaps = ((last_counted - start) // BAR + 1 - len(counted)) if counted else 0
    due_from = (last_counted + BAR) if last_counted is not None else start
    behind = max(0, (due_close - due_from) // BAR)
    explicit = explicit_candle_block(report, tier, start, latest_open, as_of)
    if gaps or behind or explicit is not None:
        faults.append("missing_or_stalled_candles")
    if len(counted) < REQUIRED_BARS:
        waits.append("insufficient_paper_bars")
    halted, permanent = _flags(risk)
    if halted or permanent:
        faults.append("paper_risk_halted")
    if stamps and any(type(risk.get(k)) is not bool for k in ("halted", "permanent_halt")):
        faults.append("paper_risk_state_unverified")
    ob = _count(ledger, "funding_observed_settlements")
    est = _count(ledger, "funding_estimated_settlements")
    if plan.specs[tier]["is_swap"] and len(counted) >= REQUIRED_BARS and (ob is None or est is None):
        faults.append("funding_counts_unverified")
    if est:
        faults.append("estimated_funding_detected")
    equity, dd, _ = snapshots.get(last_counted, (None, None, False))
    initial = _number(ledger["initial_cash_usd"]) if equity is not None else None
    if equity is not None and (equity <= 0 or initial <= 0 or dd < 0):
        faults.append("invalid_paper_equity")
    fills = conn.execute(
        """SELECT COUNT(*) FROM fills f JOIN orders o USING(client_order_id)
        WHERE o.run_id = ? AND julianday(f.timestamp) BETWEEN julianday(?) AND julianday(?)""",
        (run_id, present(start), present(last_counted)),
    ).fetchone()[0] if last_counted is not None else 0
    max_dd = max((snapshots[t][1] for t in counted if t in snapshots), default=None)
    score = {
        "tier_id": tier, "label": LABELS[tier], "registered_start_utc": present(start),
        "bars_completed": len(counted), "latest_close_utc": present(latest_close),
        "equity_usd": equity,
        "total_return_pct": 100 * (equity / initial - 1) if equity is not None and initial > 0 else None,
        "max_drawdown_pct": 100 * max_dd if max_dd is not None else None,
        "closed_fills": fills, "funding_observed_settlements": ob, "funding_estimated_settlements": est,
        "missing_or_stalled_candles": bool(gaps or behind or explicit),
        "historical_gap_bars": gaps, "overdue_bars": behind, "explicit_candle_block_utc": present(explicit),
        "halted": halted, "permanent_halt": permanent, "faults": faults, "waits": waits,
    }
    if tier == BLEND_TIER:
        score.update(oilog(db, report, latest_open, start, as_of))
    return score


def canary_report_fault(text, previous, as_of):
    timestamp = re.search(r"(?m)^🕒 (\d{4}-\d{2}-\d{2}) \d{2}:\d{2}（德国）"
                          r" / (?:(\d{4}-\d{2}-\d{2}) )?(\d{2}:\d{2}) UTC$", text)
    if timestamp:
        stamp = clock_utc(f"{timestamp[2] or timestamp[1]} {timestamp[3]}+00:00")
    else:
        plain = re.search(r"(?m)^🕒 (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) UTC$", text)
        if plain is None:
            return False
        stamp = clock_utc(plain[1] + "+00:00")
    return (stamp <= as_of and (previous is None or stamp >= previous)
            and (any(marker in text for marker in ("❌ Canary 失败", "❌ Canary 实盘失败",
                                              "❌ Canary 演练失败", "🔎 对账：失败"))))


def canary_score(conn, config, root, as_of):
    real_id = config.run_id
    dry_id = real_id + "_dry_run"
    live = conn.execute("SELECT 1 FROM snapshots WHERE run_id = ? LIMIT 1", (real_id,)).fetchone() is not None
    run_id = real_id if live else dry_id
    stamps, _, risk, snaps = _book(conn, run_id)
    real = conn.execute("SELECT risk_json FROM engine_state WHERE run_id = ?", (real_id,)).fetchone()
    real_risk = _mapping(real[0]) if real is not None else {}
    real_halted, real_permanent = _flags(real_risk)
    last = stamps[-1] if stamps else None
    close = last + BAR if last else None
    state_halted, permanent = _flags(risk)
    equity, dd, _ = snaps.get(last, (None, None, False))
    faults, waits = [], []
    if set(stamps) != set(snaps) or (last and close > floor_4h(as_of)):
        faults.append("canary_snapshot_watermark_mismatch")
    if any((state_halted, permanent, real_halted, real_permanent)):
        faults.append("canary_risk_halted")
    if last is None and not live:
        waits.append("canary_no_dry_run")
    elif close is not None and close < floor_4h(as_of - GRACE):
        faults.append("canary_live_stale" if live else "canary_dry_run_stale")
    if not live and conn.execute("SELECT 1 FROM processed_bars WHERE run_id = ? LIMIT 1", (real_id,)).fetchone():
        faults.append("canary_snapshot_watermark_mismatch")
    flag_names = ("halted", "permanent_halt")
    if ((last and any(type(risk.get(k)) is not bool for k in flag_names))
            or (real is not None and any(type(real_risk.get(k)) is not bool for k in flag_names))):
        faults.append("canary_risk_state_unverified")
    if equity is not None and (equity <= 0 or dd < 0):
        faults.append("invalid_canary_equity")
    checked_accounts = (real_id, real_id) if live else (dry_id, real_id)
    has_journal = conn.execute(
        "SELECT 1 FROM sqlite_schema WHERE name='canary_inflight' AND type='table'",
    ).fetchone()
    if has_journal is not None and conn.execute(
        "SELECT 1 FROM canary_inflight WHERE run_id IN (?, ?) LIMIT 1", checked_accounts,
    ).fetchone():
        faults.append("canary_inflight")
    if conn.execute(
        "SELECT 1 FROM orders WHERE run_id IN (?, ?) AND lower(status) = 'pending' LIMIT 1",
        checked_accounts,
    ).fetchone():
        faults.append("canary_pending_order")
    text = optional_text(root, root / config.report_path)
    heading = next((line.removeprefix("# ").strip() for line in text.splitlines() if line.strip()), "")
    live_report = heading.startswith(("📈📈📈 Canary 实盘", "❌ Canary 实盘失败", "QuantCore Canary 实盘"))
    if live and not live_report:
        waits.append("canary_live_report_unverified")
    elif canary_report_fault(text, last, as_of):
        faults.append("canary_recent_report_error")
    return {"run_id": run_id, "mode": "live" if live else "dry_run",
            "bars_completed": len(stamps), "latest_close_utc": present(close),
            "equity_usd": equity, "drawdown_pct": 100 * dd if dd is not None else None,
            "halted": state_halted, "permanent_halt": permanent,
            "live_permanent_halt": real_permanent, "faults": faults, "waits": waits}


def health_report(root, db=DEFAULT_PAPER, canary_db=None, *, target="1A", as_of=None):
    if target not in CANARY:
        raise ValueError("Expected a candidate with a registered Canary")
    root = root.resolve()
    target_tier = CANARY[target][0]
    as_of = clock_utc(as_of if as_of is not None else datetime.now(timezone.utc))
    check, papers, canaries, faults = configuration_checks(root)
    kill = (root / "KILL_SWITCH").exists() or (root / "KILL_SWITCH").is_symlink()
    if kill:
        faults.append("kill_switch_active")
    report = {
        "as_of_utc": present(as_of), "target": target, "kill_switch_active": kill,
        "required_paper_bars": REQUIRED_BARS, "watermark_grace_minutes": int(GRACE.total_seconds() / 60),
        "configurations": check, "paper_registrations": {},
        "paper": {tier: {"tier_id": tier, "label": label, "bars_completed": None, "faults": [], "waits": []}
                  for tier, label in LABELS.items()},
        "canary": None,
    }
    # A paper-only shadow's registration is audited separately from Canary readiness.
    shadow_config_fault = "config_drift:paper_preregistration_s2d_rmt.yaml"
    if shadow_config_fault in faults:
        faults.remove(shadow_config_fault)
        report["paper"][RMT_TIER]["faults"].append(shadow_config_fault)
    waits = []
    paper_path = None
    try:
        paper_path = checked_path(root / db)
        report_text = optional_text(root, root / "reports" / "forward_paper_report.md")
        with readonly_database(paper_path) as conn:
            saved = dict(conn.execute("SELECT run_id, fingerprint FROM paper_registration"))
            for tier, plan in papers.items():
                run_id = f"paper_{tier}"
                observed = saved.get(run_id)
                state = ("MISSING" if run_id not in saved else "MATCH" if observed == plan.fingerprint else "DRIFT")
                report["paper_registrations"][tier] = {"status": state, "expected": plan.fingerprint}
                try:
                    score = paper_score(conn, tier, plan, paper_path, report_text, as_of)
                except FAULTS:
                    score = report["paper"][tier]
                    score["faults"].append("paper_ledger_unreadable")
                registration_faults = score["faults"] if tier == RMT_TIER else faults
                if state == "DRIFT":
                    registration_faults.append("registration_drift:" + tier)
                elif state == "MISSING":
                    if score["bars_completed"] or (tier == RMT_TIER and score.get("latest_close_utc")):
                        registration_faults.append("registration_missing_with_history:" + tier)
                    else:
                        score["waits"].append("paper_registration_pending")
                        if tier == RMT_TIER and score.get("explicit_candle_block_utc") is None:
                            score["missing_or_stalled_candles"] = False
                            score["overdue_bars"] = 0
                            if "missing_or_stalled_candles" in score["faults"]:
                                score["faults"].remove("missing_or_stalled_candles")
                report["paper"][tier] = score
            unknown_registrations = set(saved).difference(f"paper_{tier}" for tier in LABELS)
            if unknown_registrations:
                faults.append("unexpected_paper_registration")
    except FileNotFoundError:
        waits.append("paper_database_missing")
    except FAULTS:
        faults.append("paper_database_unreadable")
    target_score = report["paper"][target_tier]
    faults.extend(target_score["faults"])
    waits.extend(target_score["waits"])
    if target in canaries:
        config = canaries[target]
        try:
            path = checked_path(root / (canary_db if canary_db is not None else config.db_path))
            if paper_path is not None and (path == paper_path or (
                paper_path.is_file() and path.is_file() and path.samefile(paper_path)
            )):
                raise ValueError("Paper and Canary inputs must be distinct")
            with readonly_database(path) as conn:
                report["canary"] = canary_score(conn, config, root, as_of)
            faults.extend(report["canary"]["faults"])
            waits.extend(report["canary"]["waits"])
        except FileNotFoundError:
            waits.append("canary_database_missing")
        except FAULTS:
            faults.append("canary_database_unreadable")
    report["faults"], report["waits"] = list(dict.fromkeys(faults)), list(dict.fromkeys(waits))
    canary_active = report["canary"] is not None and report["canary"]["mode"] == "live"
    ready = "LIVE_ACTIVE" if canary_active else "READY"
    report["GO_LIVE_READINESS"] = "BLOCKED" if faults else "WAIT" if waits else ready
    return report


MESSAGES = {
    "kill_switch_active": "根目录急停开关已启用",
    "universe_config_unreadable": "币池配置缺失或不可读",
    "unexpected_config_file": "发现未登记的纸盘或 Canary 配置文件",
    "unexpected_paper_registration": "纸盘账本出现未知登记项",
    "paper_database_missing": "纸盘数据库尚未提供",
    "paper_database_unreadable": "纸盘数据库无法稳定只读打开",
    "paper_ledger_unreadable": "目标纸盘账本数据不完整或无法核验",
    "paper_registration_pending": "目标纸盘账本尚未登记",
    "insufficient_paper_bars": "目标纸盘未满 18 根完整 4H K 线",
    "missing_or_stalled_candles": "目标纸盘缺 K 线或水位超过宽限未更新",
    "bar_outside_registered_window": "纸盘账本包含预登记起点前或未来的记录",
    "snapshot_watermark_mismatch": "纸盘快照与已处理水位不一致",
    "paper_risk_halted": "目标纸盘风控当前处于停机",
    "paper_risk_state_unverified": "目标纸盘停机标志缺失",
    "invalid_paper_equity": "目标纸盘资金或回撤数据无效",
    "funding_counts_unverified": "目标纸盘缺少已结算资金费统计",
    "estimated_funding_detected": "目标纸盘存在估算资金费结算",
    "canary_database_missing": "目标路线的 Canary 演练数据库尚未提供",
    "canary_database_unreadable": "目标路线的 Canary 数据库无法稳定只读打开",
    "canary_no_dry_run": "目标路线尚无 Canary 演练闭合 K 线",
    "canary_dry_run_stale": "Canary 演练缺少最近一根已到期的 K 线",
    "canary_live_stale": "Canary 实盘缺少最近一根已到期的 K 线",
    "canary_risk_halted": "Canary 演练或实盘状态存在未解除停机",
    "canary_risk_state_unverified": "Canary 停机标志缺失",
    "canary_snapshot_watermark_mismatch": "Canary 快照与水位不一致",
    "canary_inflight": "Canary 有尚未清理的执行批次",
    "canary_pending_order": "Canary 有待确认订单记录",
    "canary_live_report_unverified": "实盘账本已启用，尚未找到可确认的实盘战报",
    "canary_recent_report_error": "最新 Canary 战报记录失败或对账异常",
    "invalid_canary_equity": "Canary 资金或回撤数据无效",
}
RUNTIME_FAULT_LABELS = {
    "config_drift": "配置或策略指纹校验失败",
    "registration_drift": "数据库登记指纹漂移",
    "registration_missing_with_history": "数据库已有记录但缺少登记指纹",
}


def describe(code):
    label, _, detail = code.partition(":")
    if label in RUNTIME_FAULT_LABELS:
        return f"{RUNTIME_FAULT_LABELS[label]}（{LABELS.get(detail, detail)}）"
    return MESSAGES[label]


def _cell(value, decimals=None):
    if value is None:
        return "—"
    return f"{value:.{decimals}f}" if decimals is not None else str(value)


def render(report):
    lines = [
        f"GO_LIVE_READINESS: {report['GO_LIVE_READINESS']}   候选 {report['target']}",
        f"体检时间 {report['as_of_utc']}   急停开关 {'启用' if report['kill_switch_active'] else '未启用'}",
        "",
        "| 路线 | 登记 | 4H 根数 | 最新收盘 UTC | 净值 USD | 累计% | 最大回撤% | 成交 | 资金费实测/估算 | K线缺失/停机 |",
        "|---|---|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for row in report["paper"].values():
        v = row.get
        availability = v("missing_or_stalled_candles")
        stop = v("halted") or v("permanent_halt")
        flags = f"{'缺失/停更' if availability else '齐全'}/{('停机' if stop else '正常')}"
        if availability is None:
            flags = "待核验"
        registration = report["paper_registrations"].get(row["tier_id"], {}).get("status")
        registration = {"MATCH": "匹配", "MISSING": "未登记", "DRIFT": "指纹异常"}.get(registration, "待核验")
        if row["tier_id"] == RMT_TIER and "paper_registration_pending" in row["waits"]:
            registration = "待首次运行自动登记"
        funding = f"{_cell(v('funding_observed_settlements'))}/{_cell(v('funding_estimated_settlements'))}"
        lines.append(
            f"| {row['label']} | {registration} | {_cell(v('bars_completed'))} | {_cell(v('latest_close_utc'))} | "
            f"{_cell(v('equity_usd'), 2)} | {_cell(v('total_return_pct'), 2)} | "
            f"{_cell(v('max_drawdown_pct'), 2)} | {_cell(v('closed_fills'))} | {funding} | {flags} |",
        )
    lines.append("")
    blend = report["paper"][BLEND_TIER]
    lower = blend.get("oi_fallback_count_lower_bound", 0)
    lines.append(f"BLEND OI 降级：{'已确认，至少 ' + str(lower) + ' 根' if lower else '现有记录未确认'}。"
                 "账本只保留最近事件，累计次数未知。")
    canary = report["canary"]
    if canary is not None:
        mode = "实盘" if canary["mode"] == "live" else "演练"
        lines.append(f"Canary {mode}：水位 {_cell(canary['latest_close_utc'])}，净值 "
                     f"{_cell(canary['equity_usd'], 2)} USD，回撤 {_cell(canary['drawdown_pct'], 2)}%，"
                     f"永久停机 {'有' if canary['permanent_halt'] or canary['live_permanent_halt'] else '无'}。")
    matched = sum(r["ok"] for r in report["configurations"].values())
    registered = sum(r["status"] == "MATCH" for r in report["paper_registrations"].values())
    lines.append(f"配置指纹匹配 {matched}/{len(PAPER) + len(CANARY)}，数据库登记匹配 {registered}/{len(LABELS)}。")
    lines.extend("- P3（影子）" + describe(code) for code in report["paper"][RMT_TIER]["faults"])
    lines.extend("- " + describe(code) for code in (*report["faults"], *report["waits"]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_PAPER)
    parser.add_argument("--canary-db", type=Path)
    parser.add_argument("--tier", choices=tuple(CANARY), default="1A")
    parser.add_argument("--as-of", help="Timezone-aware timestamp for a backup snapshot")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        stamp = clock_utc(args.as_of) if args.as_of else None
    except ValueError:
        parser.error("--as-of must be an ISO 8601 timestamp with timezone")
    report = health_report(Path.cwd(), args.db, args.canary_db, target=args.tier, as_of=stamp)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) if args.json else render(report))
    return {"READY": 0, "LIVE_ACTIVE": 0, "WAIT": 2, "BLOCKED": 1}[report["GO_LIVE_READINESS"]]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
