#!/usr/bin/env python3
"""Read-only Chinese Markdown report for QuantCore 4H strategy health."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sqlite3

from quantcore.analytics.live_decay_monitor import CANARY, PAPER, Reference, ledger_report, readonly_ledger


def build_report(workspace, tiers, *, canary=False, paper_db=None, reference=Reference()):
    rows = []
    with ExitStack() as stack:
        connections = {}
        for tier in tiers:
            label = f"{'Canary' if canary else 'Paper'} {tier}"
            path = (workspace / "data" / CANARY[tier] if canary
                    else paper_db or workspace / "data/quantcore_paper.db")
            run_id = f"{'live_canary' if canary else 'paper'}_{PAPER[tier]}"
            try:
                if path not in connections:
                    connections[path] = stack.enter_context(readonly_ledger(path))
                conn = connections[path]
                row = ledger_report(conn, run_id, reference)
                if canary and not row["bars"]:
                    dry = ledger_report(conn, run_id + "_dry_run", reference)
                    if dry["bars"]:
                        row = dry
                        label += "（演练）"
            except FileNotFoundError:
                row = {"status": "WARMUP", "bars": 0, "reasons": ["账本尚未生成"]}
            except (OSError, sqlite3.Error, TypeError, ValueError, OverflowError):
                row = {"status": "DATA_ERROR", "reasons": ["账本无法读取或 4H 数据不连续"]}
            rows.append((label, row))
    return rows


def _fmt(value, spec):
    return "—" if value is None else format(value, spec)


def _shortfall(row):
    summary = row.get("execution_shortfall")
    if summary is None:
        return "—"
    prior = _fmt(summary["prior_bps"], ".1f")
    recent = _fmt(summary["recent_bps"], ".1f")
    delta = _fmt(summary["delta_bps"], "+.1f")
    return f"{prior} ({summary['prior_n']}) → {recent} ({summary['recent_n']})，Δ {delta}"


def render(rows, reference=Reference()):
    lines = [
        "# 4H 策略退化体检",
        "",
        f"参考年化夏普 {reference.sharpe_ann:.2f}，年化波动 {reference.vol_ann:.1%}。"
        "执行差额比较前后各 30 天，括号为成交数。分位基于参考正态模型。",
        "",
        "| 账本 | 状态 | 4H 根数 | 最近闭合 UTC | 近 30 天收益 / 夏普 | 当前回撤 | 水下天数 当前 / 最长 | 净值分位 | CUSUM | SPRT / LLR | 执行差额 bps | 原因 |",
        "|---|---|---:|---|---|---:|---|---:|---:|---|---|---|",
    ]
    for label, row in rows:
        get = row.get
        cells = (
            label, row["status"], str(get("bars", "—")), get("last_close_utc") or "—",
            f"{_fmt(get('rolling_return_30d'), '+.2%')} / {_fmt(get('rolling_sharpe_30d'), '.2f')}",
            _fmt(get("drawdown"), ".2%"),
            f"{_fmt(get('underwater_days'), '.1f')} / {_fmt(get('longest_underwater_days'), '.1f')}",
            _fmt(get("equity_percentile"), ".1%"), _fmt(get("cusum"), ".2f"),
            f"{get('sprt_decision', '—')} / {_fmt(get('sprt_llr'), '+.2f')}", _shortfall(row),
            "；".join(row["reasons"]),
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="查看 Paper 或 Canary 的 4H 策略退化体检")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--tier", choices=tuple(PAPER))
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--canary", action="store_true")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--paper-db", type=Path)
    parser.add_argument("--ref-sharpe-ann", type=float, default=1.20)
    parser.add_argument("--ref-vol-ann", type=float, default=.22)
    args = parser.parse_args(argv)
    eligible = CANARY if args.canary else PAPER
    if args.tier and args.tier not in eligible:
        parser.error("该策略没有 Canary 账本")
    try:
        reference = Reference(args.ref_sharpe_ann, args.ref_vol_ann)
    except ValueError as exc:
        parser.error(str(exc))
    tiers = [args.tier] if args.tier else list(eligible) if args.all or args.canary else ["S2-D"]
    rows = build_report(args.workspace, tiers, canary=args.canary, paper_db=args.paper_db, reference=reference)
    print(render(rows, reference))
    return 2 if any(row["status"] == "DATA_ERROR" for _, row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
