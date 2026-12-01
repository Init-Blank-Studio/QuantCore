#!/usr/bin/env python3
"""Read-only paper/Canary execution pairing and cost attribution (QC-049)."""

from __future__ import annotations

import sys

if sys.version_info < (3, 12):
    print("Python 3.12+ is required. Run: uv run --frozen --no-env-file python deploy/execution_slippage_audit.py",
          file=sys.stderr)
    raise SystemExit(2)

sys.dont_write_bytecode = True

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from itertools import zip_longest
import json
import math
from pathlib import Path
import re
import sqlite3
from statistics import fmean, median

if __package__:
    from .vps_health_report import checked_path, readonly_database
else:
    from vps_health_report import checked_path, readonly_database


TIERS = {"1A": ("tsmom_multispeed", "quantcore_live.db"),
         "S2-D": ("tsmom_cov_vol_target", "quantcore_live_s2d.db"),
         "BLEND-85-15": ("tsmom_cov_oi_blend", "quantcore_live_blend8515.db")}
BAR = timedelta(hours=4)
MEAN_WARN_BPS = 15.0
EXTREME_ALERT_BPS = 40.0
TRACKING_ALERT_PP = 1.5
MINIMUM_FLOOR_USD = 7.0


def utc(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("A ledger timestamp has no timezone")
    return stamp.astimezone(timezone.utc)


def bar_open(stamp):
    return stamp.replace(hour=stamp.hour // 4 * 4, minute=0, second=0, microsecond=0)


def number(value, *, positive=False, nonnegative=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or (positive and value <= 0) or (nonnegative and value < 0)):
        raise ValueError("Invalid execution or equity value in ledger")
    return float(value)


def available_runs(connection):
    return {row[0] for row in connection.execute(
        "SELECT run_id FROM snapshots UNION SELECT run_id FROM orders",
    )}


def snapshots(connection, run_id):
    return {utc(row["timestamp"]): number(row["equity_usd"])
            for row in connection.execute(
                "SELECT timestamp, equity_usd FROM snapshots WHERE run_id = ? ORDER BY id", (run_id,),
            )}


def read_orders(connection, run_id, first, last):
    fills, unfilled = [], []
    for row in connection.execute(
        """SELECT o.timestamp AS order_ts, o.symbol, o.side, o.status, o.reason,
                  o.qty AS intent_qty, o.decision_price AS intent_price, f.timestamp AS fill_ts,
                  f.qty AS fill_qty, f.decision_price, f.fill_price, f.fee_usd,
                  f.implementation_shortfall_bps
           FROM orders o LEFT JOIN fills f USING(client_order_id)
           WHERE o.run_id = ? ORDER BY julianday(o.timestamp), o.client_order_id""",
        (run_id,),
    ):
        stamp = utc(row["order_ts"])
        if not first <= bar_open(stamp) <= last:
            continue
        if row["side"] not in {"buy", "sell"} or not re.fullmatch(r"[A-Za-z0-9:/_.-]{1,50}", row["symbol"]):
            raise ValueError("Invalid symbol or side in ledger")
        price = number(row["intent_price"], positive=True)
        desired = number(row["intent_qty"], positive=True)
        reason = row["reason"].lower()
        status = row["status"].lower()
        emergency = stamp != bar_open(stamp) or "flatten" in reason or reason in {
            "hard_drawdown_permanent_halt", "risk_circuit_breaker",
        }
        base = {"ledger_bar_open_utc": bar_open(stamp).isoformat(), "symbol": row["symbol"],
                "side": row["side"], "intent_qty": desired, "intent_notional_usd": number(desired * price, positive=True),
                "execution_kind": "emergency_or_off_grid" if emergency else "scheduled"}
        if row["fill_ts"] is None:
            unfilled.append({**base, "status": status if status in {"pending", "rejected", "canceled", "filled"}
                             else "other", "skip_evidence": classify_skip(reason, status, base)})
            continue
        fill_bar = bar_open(utc(row["fill_ts"]))
        if fill_bar != bar_open(stamp):
            raise ValueError("Fill and its recorded decision disagree on the UTC bar")
        decision = number(row["decision_price"], positive=True)
        actual = number(row["fill_price"], positive=True)
        qty = number(row["fill_qty"], positive=True)
        fee = number(row["fee_usd"], nonnegative=True)
        direction = 1 if row["side"] == "buy" else -1
        notional = number(qty * actual, positive=True)
        slip = number(direction * qty * (actual - decision))
        fills.append({
            **base, "qty": qty, "decision_price": decision, "fill_price": actual, "fill_notional_usd": notional,
            "fee_usd": fee, "fee_bps": number(10_000 * fee / notional),
            "fee_bps_decision_basis": number(10_000 * fee / (qty * decision)),
            "slippage_usd": slip, "slippage_bps": number(10_000 * direction * (actual / decision - 1)),
            "implementation_shortfall_bps": number(row["implementation_shortfall_bps"]),
            "unfilled_intent_qty": max(0.0, desired - qty),
            "unfilled_intent_notional_usd": max(0.0, desired - qty) * price,
        })
    return fills, unfilled


def classify_skip(reason, status, intent):
    if any(token in reason for token in ("min_notional", "minimum_notional", "below_minimum", "below_min_order")):
        return "recorded_minimum"
    if any(token in reason for token in ("step_size", "quantity_step", "rounded_to_zero", "lot_rounding")):
        return "recorded_step"
    if (status == "rejected" and intent["execution_kind"] == "scheduled"
            and intent["intent_notional_usd"] < MINIMUM_FLOOR_USD):
        return "consistent_with_7_usd_floor"
    return "unattributed"


def pairing_bar(row, live_shift):
    stamp = utc(row["ledger_bar_open_utc"])
    return stamp + live_shift if row["execution_kind"] == "scheduled" else stamp


def pairing_key(row, shift):
    return pairing_bar(row, shift), row["symbol"], row["side"], row["execution_kind"]


def pair_fills(paper, live, rejected, shift, first, last):
    def group(rows, offset):
        result = defaultdict(list)
        for row in rows:
            result[pairing_key(row, offset)].append(row)
        return result

    left, right, evidence = group(paper, timedelta(0)), group(live, shift), group(rejected, shift)
    paired, paper_only, canary_only = [], [], []
    for key in sorted(left.keys() | right.keys()):
        stamp, symbol, side, kind = key
        basis = {"timestamp_bar_open": stamp.isoformat(), "symbol": symbol, "side": side,
                 "execution_kind": kind}
        for p, c in zip_longest(left[key], right[key]):
            if p is None:
                cause = "window_alignment_boundary" if not first <= stamp <= last else "no_paper_fill"
                canary_only.append({**basis, "canary": c, "classification": cause})
            elif c is None:
                counterpart = stamp - shift if kind == "scheduled" else stamp
                intents = evidence[key]
                if not first <= counterpart <= last:
                    cause = "window_alignment_boundary"
                elif len(intents) == 1 and len(left[key]) == 1:
                    cause = intents[0]["skip_evidence"]
                else:
                    cause = "unattributed"
                paper_only.append({**basis, "paper": p, "classification": cause,
                                   "canary_unfilled_intents_for_key": intents})
            else:
                signed = 1 if side == "buy" else -1
                cross = number(10_000 * signed * (c["fill_price"] / p["fill_price"] - 1))
                paired.append({**basis, "paper": p, "canary": c, "canary_vs_paper_fill_bps": cross})
    return paired, paper_only, canary_only


def distribution(values):
    return {"count": len(values), "mean_bps": fmean(values) if values else None,
            "median_bps": median(values) if values else None, "worst_bps": max(values) if values else None}


def aggregate(rows):
    size = math.fsum(row["fill_notional_usd"] for row in rows)
    fee = math.fsum(row["fee_usd"] for row in rows)
    return {
        "fills": len(rows), "fill_notional_usd": size, "fee_usd": fee,
        "fee_bps_weighted": 10_000 * fee / size if size else None,
        "price_slippage": distribution([row["slippage_bps"] for row in rows]),
        "implementation_shortfall": distribution([row["implementation_shortfall_bps"] for row in rows]),
        "unfilled_intent_notional_usd": math.fsum(row["unfilled_intent_notional_usd"] for row in rows),
    }


def unmatched_notional(items, key, all_notional):
    all_unmatched = math.fsum(row[key]["fill_notional_usd"] for row in items)
    within = math.fsum(row[key]["fill_notional_usd"] for row in items
                      if row["classification"] != "window_alignment_boundary")
    return {"count": len(items), "notional_usd": all_unmatched,
            "share_pct": 100 * all_unmatched / all_notional if all_notional else None,
            "within_window_notional_usd": within,
            "within_window_share_pct": 100 * within / all_notional if all_notional else None}


def tracking(paper_marks, canary_marks, paper, live, first, last):
    if first == last:
        return None
    p0, c0 = paper_marks[first], canary_marks[first]
    if min(p0, c0) <= 0:
        raise ValueError("Nonpositive initial equity in comparison window")
    p1, c1 = paper_marks[last], canary_marks[last]
    p_ret, c_ret = p1 / p0 - 1, c1 / c0 - 1
    scale = c0 / p0

    def cost(rows, key):
        # The opening/closing snapshot is end-of-bar equity; trades already in
        # the initial snapshot belong to the baseline, not to the return bridge.
        return math.fsum(row[key] for row in rows if first < utc(row["ledger_bar_open_utc"]) <= last)

    fees = scale * cost(paper, "fee_usd") - cost(live, "fee_usd")
    slip = scale * cost(paper, "slippage_usd") - cost(live, "slippage_usd")
    gap = (c1 - c0) - (p1 - p0) * scale
    return {
        "paper_start_equity_usd": p0, "canary_start_equity_usd": c0,
        "paper_end_equity_usd": p1, "canary_end_equity_usd": c1,
        "paper_start_index": 100.0, "canary_start_index": 100.0,
        "paper_end_index": 100 * (1 + p_ret), "canary_end_index": 100 * (1 + c_ret),
        "paper_return_pct": 100 * p_ret, "canary_return_pct": 100 * c_ret,
        "return_gap_pp": 100 * (c_ret - p_ret), "gap_usd_at_canary_capital": gap,
        "paper_to_canary_capital_scale": scale,
        "fee_gap_usd": fees, "slippage_gap_usd": slip, "position_skip_and_other_residual_usd": gap - fees - slip,
    }


def audit(paper_db, canary_db=None, *, tier="S2-D", canary_run_id=None, alignment="auto"):
    strategy, default_db = TIERS[tier]
    paper_run = "paper_" + strategy
    base = "live_canary_" + strategy
    canary_db = canary_db if canary_db is not None else Path("data") / default_db
    if canary_run_id is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", canary_run_id):
        raise ValueError("Invalid Canary run ID")
    paper_db, canary_db = checked_path(paper_db), checked_path(canary_db)
    result = {
        "tier": tier, "paper_run_id": paper_run, "canary_run_id": canary_run_id,
        "EXEC_HEALTH": "NO_OVERLAP_YET", "window": None, "tracking_gap": None,
        "paired": [], "paper_only": [], "canary_only": [], "canary_unfilled_intents": [],
        "thresholds": {"mean_warn_bps": MEAN_WARN_BPS, "extreme_alert_bps": EXTREME_ALERT_BPS,
                       "tracking_lag_alert_pp": TRACKING_ALERT_PP},
        "health_reasons": [],
        "data_limitations": [
            "The order timestamp is a decision label, not a venue fill timestamp.",
            "Fee source (venue receipt or fallback estimate) is not recorded.",
            "Generic rejections and intent quantity shortfalls do not prove a specific skip cause.",
        ],
    }
    try:
        with readonly_database(paper_db) as paper_conn, readonly_database(canary_db) as canary_conn:
            known = available_runs(canary_conn)
            priorities = (base, base + "_live", base + "_dry_run")
            selected = canary_run_id or next((name for name in priorities if name in known), None)
            result["canary_run_id"] = selected
            if selected is None or selected not in known:
                result["health_reasons"].append("canary_run_not_found")
                return result
            real = selected in priorities[:2] or (selected.endswith("_live") and not selected.endswith("_dry_run"))
            alignment = ("decision" if real else "same-bar") if alignment == "auto" else alignment
            shift = BAR if alignment == "decision" else timedelta(0)
            result.update(canary_mode="dry_run" if selected.endswith("_dry_run") else "live" if real else "custom",
                          pairing_clock=alignment, canary_scheduled_label_shift_hours=4 if shift else 0)

            pmarks, cmarks = snapshots(paper_conn, paper_run), snapshots(canary_conn, selected)
            common = sorted(pmarks.keys() & cmarks.keys())
            if not common:
                result["health_reasons"].append("no_common_closed_snapshot")
                return result
            first, last = common[0], common[-1]
            if any(stamp != bar_open(stamp) for stamp in common):
                raise ValueError("A common snapshot is not a 4H UTC bar")
            result["window"] = {
                "start_bar_open_utc": first.isoformat(), "end_bar_open_utc": last.isoformat(),
                "start_equity_as_of_bar_close_utc": (first + BAR).isoformat(),
                "end_equity_as_of_bar_close_utc": (last + BAR).isoformat(),
                "common_snapshot_count": len(common),
            }
            paper, _ = read_orders(paper_conn, paper_run, first, last)
            live, unfilled = read_orders(canary_conn, selected, first, last)
    except FileNotFoundError:
        result["health_reasons"].append("database_not_available")
        return result

    paired, missed, canary_only = pair_fills(paper, live, unfilled, shift, first, last)
    attributed = tracking(pmarks, cmarks, paper, live, first, last)
    psummary, csummary = aggregate(paper), aggregate(live)
    paired_summary = {
        "paper": aggregate([row["paper"] for row in paired]),
        "canary": aggregate([row["canary"] for row in paired]),
        "canary_vs_paper_fill_bps": distribution([row["canary_vs_paper_fill_bps"] for row in paired]),
    }
    skip_evidence = defaultdict(list)
    for intent in unfilled:
        skip_evidence[intent["skip_evidence"]].append(intent["intent_notional_usd"])
    result.update(paired=paired, paper_only=missed, canary_only=canary_only, canary_unfilled_intents=unfilled,
                  canary_unfilled_intent_summary={
                      reason: {"count": len(sizes), "intent_notional_usd": math.fsum(sizes)}
                      for reason, sizes in skip_evidence.items()
                  },
                  tracking_gap=attributed, paired_statistics=paired_summary,
                  all_paper=psummary, all_canary=csummary,
                  paper_only_totals=unmatched_notional(missed, "paper", psummary["fill_notional_usd"]),
                  canary_only_totals=unmatched_notional(canary_only, "canary", csummary["fill_notional_usd"]))
    if not paired:
        result["health_reasons"].append("no_common_same_side_fills")
        return result

    # Apply the envelope to all Canary fills in the common ledger window.
    slip = csummary["price_slippage"]
    reasons = result["health_reasons"]
    high = slip["worst_bps"] > EXTREME_ALERT_BPS + 1e-8
    lag = attributed is not None and attributed["return_gap_pp"] < -TRACKING_ALERT_PP - 1e-8
    mean = slip["mean_bps"] > MEAN_WARN_BPS + 1e-8
    if high:
        reasons.append("extreme_canary_price_slippage")
    if lag:
        reasons.append("canary_return_lag")
    if mean:
        reasons.append("mean_canary_price_slippage")
    result["EXEC_HEALTH"] = "ALERT" if high or lag else "WARN" if mean else "OK"
    return result


EVIDENCE_TEXT = {
    "recorded_minimum": "记录为最小单限制",
    "recorded_step": "记录为步长限制",
    "consistent_with_7_usd_floor": "已拒绝且意图小于 $7，符合最小单特征",
    "unattributed": "账本证据不足",
    "window_alignment_boundary": "对应账本记录落在窗口边界外",
    "no_paper_fill": "无同向纸盘成交",
}
HEALTH_TEXT = {
    "canary_run_not_found": "找不到对应 Canary 运行记录",
    "no_common_closed_snapshot": "没有共同的闭合账本快照",
    "database_not_available": "纸盘或 Canary 数据库尚未就绪",
    "no_common_same_side_fills": "窗口内暂无可配对同向成交",
    "extreme_canary_price_slippage": "Canary 单笔价格滑点超过 40 bps",
    "canary_return_lag": "Canary 同窗净收益落后纸盘超过 1.5 个百分点",
    "mean_canary_price_slippage": "Canary 平均价格滑点超过 15 bps",
}


def format_report(report):
    def val(value, digits=2):
        return "—" if value is None else f"{value:.{digits}f}"

    status = report["EXEC_HEALTH"]
    label = report["tier"]
    mode = {"dry_run": "演练", "live": "实盘", "custom": "自选账户"}.get(report.get("canary_mode"), "未找到")
    lines = [f"EXEC_HEALTH: {status}   {label} · Canary {mode}"]
    for reason in report["health_reasons"]:
        lines.append("- " + HEALTH_TEXT[reason])
    if report["window"] is None:
        return "\n".join(lines)
    window = report["window"]
    lines += [
        f"共同快照收盘 UTC {window['start_equity_as_of_bar_close_utc']} → "
        f"{window['end_equity_as_of_bar_close_utc']}，{window['common_snapshot_count']} 根。",
        f"配对时钟 {'实盘常规决策标签顺延至纸盘次根开盘（+4H）' if report['pairing_clock'] == 'decision' else '账本同一根开盘'}。",
        "",
        "| 已配对 | 成交 | 价格滑点均值/中位/最差 bps | 实现损耗均值/中位/最差 bps | 账本手续费 USD / bps |",
        "|---|---:|---|---|---|",
    ]
    for key, name in (("paper", "纸盘"), ("canary", "Canary")):
        row = report["paired_statistics"][key]
        slip, short = row["price_slippage"], row["implementation_shortfall"]
        triple = lambda values: " / ".join(val(values[k]) for k in ("mean_bps", "median_bps", "worst_bps"))
        lines.append(f"| {name} | {row['fills']} | {triple(slip)} | {triple(short)} | "
                     f"{val(row['fee_usd'])} / {val(row['fee_bps_weighted'])} |")
    crossed = report["paired_statistics"]["canary_vs_paper_fill_bps"]
    lines.append(f"Canary 相对纸盘成交价（方向调整）均值/中位/最差：{triple(crossed)} bps。")
    gap = report["tracking_gap"]
    if gap:
        lines += [
            f"同窗纸盘 {gap['paper_return_pct']:+.2f}% · Canary {gap['canary_return_pct']:+.2f}% · "
            f"差额 {gap['return_gap_pp']:+.2f} pp（按 Canary 期初本金 {gap['gap_usd_at_canary_capital']:+.2f} USD）。",
            f"费用差 {gap['fee_gap_usd']:+.2f} · 价格滑点差 {gap['slippage_gap_usd']:+.2f} · "
            f"仓位、跳单及其他残差 {gap['position_skip_and_other_residual_usd']:+.2f} USD。",
        ]
    lines += ["", "| 单边成交 | 开盘 UTC | 币种 | 方向 | 成交 USD | 证据 |", "|---|---|---|---|---:|---|"]
    for side, key, label in (("paper_only", "paper", "仅纸盘"), ("canary_only", "canary", "仅 Canary")):
        totals = report[side + "_totals"]
        lines.append(f"| {label}合计 {totals['count']} 笔 | — | — | — | "
                     f"{val(totals['notional_usd'])} | 占本账本 {val(totals['share_pct'])}% |")
        for row in report[side]:
            lines.append(f"| {label} | {row['timestamp_bar_open']} | {row['symbol']} | {row['side']} | "
                         f"{val(row[key]['fill_notional_usd'])} | {EVIDENCE_TEXT[row['classification']]} |")
    for reason, row in report["canary_unfilled_intent_summary"].items():
        lines.append(f"Canary 无成交意图 · {EVIDENCE_TEXT[reason]}：{row['count']} 笔，"
                     f"意图金额 {row['intent_notional_usd']:.2f} USD。")
    residual = report["all_canary"]["unfilled_intent_notional_usd"]
    lines += [
        f"Canary 已成交委托的数量短差按意图价折合 {residual:.2f} USD，可能含步长截断或部分成交。",
        "价格滑点以决策价为基准，账本未保存真实成交延迟或手续费来源标记。"
        "残差还可能包括估值、资金费与资金调整。",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=tuple(TIERS), default="S2-D")
    parser.add_argument("--paper-db", type=Path, default=Path("data/quantcore_paper.db"))
    parser.add_argument("--canary-db", type=Path)
    parser.add_argument("--canary-run-id")
    parser.add_argument("--alignment", choices=("auto", "same-bar", "decision"), default="auto")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = audit(args.paper_db, args.canary_db, tier=args.tier, canary_run_id=args.canary_run_id,
                       alignment=args.alignment)
        output = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) if args.json else format_report(report)
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, ArithmeticError, RuntimeError):
        print("执行审计无法安全读取账本或输入无效。", file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
