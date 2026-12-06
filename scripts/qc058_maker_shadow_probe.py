#!/usr/bin/env python3
"""Replay collected BingX quotes or run a public, zero-order shadow probe."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from quantcore.execution.maker_shadow import (
    DEFAULT_PROBE_SYMBOLS,
    analyze_microstructure_db,
    run_live_maker_shadow_probe,
)


def _fmt(number, *, pct=False):
    if number is None:
        return "—"
    return f"{number:.1%}" if pct else f"{number:.2f}"


def render_replay(report):
    columns = [
        "# QC-058 · BingX Maker-first 盘口回放",
        "",
        "| 币种 | 15m 窗口 | 点差 P50 / P90 bps | 前五档深度 P50 买 / 卖 USD | 严格触及 | 宽松触及 | 策略净节省 bps | 模型判决 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for symbol, row in report["symbols"].items():
        spread = row["spread_bps"]
        columns.append(f"| {symbol} | {row['paired_windows']} | {_fmt(spread['median'])} / {_fmt(spread['p90'])} | "
                       f"{_fmt(row['bid_depth5_usd']['median'])} / {_fmt(row['ask_depth5_usd']['median'])} | "
                       f"{_fmt(row['strict_touch_rate'], pct=True)} | {_fmt(row['loose_touch_rate'], pct=True)} | "
                       f"{_fmt(row['net_saving_bps'])} | {row['verdict']} |")
    portfolio = report["portfolio"]
    columns.extend((
        "",
        f"组合等币种权重严格触及 {_fmt(portfolio['strict_touch_rate'], pct=True)}，"
        f"每单边净节省 {_fmt(portfolio['net_saving_bps'])} bps。模型判决为 {portfolio['verdict']}。",
        "只统计相邻 15 分钟快照。触及为盘口信号，窗口内成交量与排队优先级不可观测。",
    ))
    columns.extend(f"- {warning}" for warning in report["warnings"])
    return "\n".join(columns)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--replay-db", type=Path, help="Replay a locally collected SQLite book")
    modes.add_argument("--live-probe", action="store_true", help="Read public quotes and model two passive legs per symbol")
    parser.add_argument("--symbols", default=",".join(DEFAULT_PROBE_SYMBOLS))
    parser.add_argument("--horizon-sec", type=float, default=60)
    parser.add_argument("--poll-sec", type=float, default=2)
    parser.add_argument("--timeout", type=float, default=10)
    parser.add_argument("--order-notional-usd", type=float, default=30)
    parser.add_argument("--format", choices=("both", "markdown", "json"), default="both",
                        help="Replay output format; the live probe always emits JSON")
    args = parser.parse_args(argv)
    try:
        if args.replay_db is not None:
            result = analyze_microstructure_db(args.replay_db, args.order_notional_usd)
            if args.format != "json":
                print(render_replay(result))
            if args.format == "both":
                print("\n" + "```json")
            if args.format != "markdown":
                print(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
            if args.format == "both":
                print("```")
        else:
            result = run_live_maker_shadow_probe(args.symbols, args.horizon_sec, args.poll_sec, args.timeout)
            print(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        # Keep paths and response bodies out of the default output.
        print(json.dumps({"error": type(exc).__name__}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
