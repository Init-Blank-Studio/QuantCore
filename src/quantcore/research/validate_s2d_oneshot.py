"""QC-019 one-shot validation of frozen S2-D, using local caches only."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.parquet as pq

from quantcore.analytics.metrics import configuration_hash
from quantcore.data.store import ParquetStore, validate_ohlcv
from quantcore.research.live_readiness_1a import (
    MICROSTRUCTURE_FILE, _bounded_frames, _cost_cases, _daily_equity, _json_file, _run, _table, _wick_audit,
)
from quantcore.research.small_capital_1a import _execution_metrics
from quantcore.research.strategy2_bakeoff import Era
from quantcore.research.study_s2d import _mode_a_replay, _study_spec
from quantcore.research.tier_comparison import tier_configuration
from quantcore.research.validate_1a import (
    BAR, BEAR_START, BTC, CANDIDATE, END, FULL_START, HISTORY_START,
    _benchmarks, attribute_engine_run, frozen_specs,
)


FINGERPRINT = "cc571737c28bec5d1bf6961f3cf8f9e396ffe66d26460f846d25356273e8d16d"
LOCK_NAME = "validate_s2d_oneshot.lock.json"
REPORT_FILES = ("validate_s2d_report.json", "validate_s2d_report.md")
COST_NAMES = ("taker_1x", "taker_2x")
CRITERIA = {
    "S1": "Top-12 熊市两档 Sharpe 均 > 0，持仓资金费均为实测",
    "S2": "Top-12 熊市 1x 空头价格盈亏 > 0 且完整插针审计零次触及 2% 维持保证金",
    "S3": "Top-12 熊市 1x 最大回撤 < 25%，净收益和 Sharpe 均严格超过 BTC BH 与 Top-12 EW",
    "S4": "Secondary-12 全段及熊市段的两档 Sharpe 均 > 0",
}


def _assert_frozen(spec: dict) -> dict:
    configuration = tier_configuration(spec)
    if configuration_hash(configuration) != FINGERPRINT:
        raise ValueError("QC-019 frozen S2-D configuration fingerprint mismatch")
    return configuration


def _read_window(path: Path, first: pd.Timestamp) -> pd.DataFrame:
    frame = pq.read_table(path, filters=[
        ("timestamp", ">=", first.to_pydatetime()), ("timestamp", "<=", END.to_pydatetime()),
    ]).to_pandas()
    # A shared Parquet can extend to later forward bars. Reject any rows escaping the predicate.
    return _bounded_frames({str(path): frame}, first, END)[str(path)]


def _load_inputs(store, symbols, first, start, warmup_bars):
    prices, funding, coverage = {}, {}, {}
    grid = pd.date_range(start, END.floor("4h"), freq=BAR)
    warmup = pd.date_range(start - warmup_bars * BAR, start - BAR, freq=BAR)
    settle_grid = pd.date_range(start.ceil("8h"), END.floor("8h"), freq="8h")
    bear_grid = settle_grid[settle_grid >= BEAR_START]
    for symbol in symbols:
        frame = _read_window(store.ohlcv_path("bingx", symbol, "4h"), first)
        validate_ohlcv(frame, "4h")
        timestamps = pd.DatetimeIndex(frame["timestamp"])
        if (not timestamps.equals(timestamps.floor("4h")) or not {start, BEAR_START, grid[-1]}.issubset(timestamps)
                or len(warmup.difference(timestamps))):
            raise ValueError(f"QC-019 incomplete or invalid 4H boundaries/warmup for {symbol}")
        prices[symbol] = frame
        rates = _read_window(store.funding_path("bingx", symbol), first)
        rates["funding_rate"] = rates["funding_rate"].astype(float)
        if not rates["funding_rate"].map(math.isfinite).all():
            raise ValueError(f"QC-019 non-finite funding rate for {symbol}")
        rates = rates.loc[rates["timestamp"].eq(rates["timestamp"].dt.floor("8h"))]
        actual = pd.DatetimeIndex(rates["timestamp"])
        if not len(actual.intersection(bear_grid)):
            raise ValueError(f"QC-019 no observed BingX settlements in bear window for {symbol}")
        funding[symbol] = rates
        coverage[symbol] = {
            "missing_4h_bars": len(grid.difference(timestamps)), "expected_4h_bars": len(grid),
            "observed_funding_rows": len(actual.intersection(settle_grid)),
            "expected_funding_rows": len(settle_grid),
            "bear_observed_funding_rows": len(actual.intersection(bear_grid)),
            "bear_expected_funding_rows": len(bear_grid),
        }
    return prices, funding, coverage


def _preflight(store, top, secondary, rules):
    if missing := sorted(set(top) - rules.keys()):
        raise ValueError(f"QC-019 local L2 snapshot lacks Top-12 rules for {missing}")
    for symbol in top:
        rule = rules[symbol]
        numeric = ("step_size", "min_amt", "eff_min_notional_usd", "mid")
        if any(not math.isfinite(rule[key]) or rule[key] <= 0 for key in numeric):
            raise ValueError(f"QC-019 invalid local L2 rules for {symbol}")
        for side in ("bids_base", "asks_base"):
            if not rule[side] or any(not (math.isfinite(px) and math.isfinite(qty) and px > 0 and qty > 0)
                                     for px, qty in rule[side]):
                raise ValueError(f"QC-019 invalid local L2 depth for {symbol}")
    for symbol in (*top, *secondary):
        for path in (store.ohlcv_path("bingx", symbol, "4h"), store.funding_path("bingx", symbol)):
            if not path.is_file():
                raise FileNotFoundError(f"QC-019 local cache missing: {path}")


def score_validation(top, secondary, benchmarks, wick):
    base = top["taker_1x"]
    gates = {
        "S1": all(top[cost]["sharpe"] > 0 and top[cost]["fallback_held_settlements"] == 0 for cost in COST_NAMES),
        "S2": (base["short_price_pnl_usd"] > 0 and wick["simulated_liquidation_count"] == 0
               and wick["missing_position_bars"] == 0 and wick["audited_position_bars"] > 0),
        "S3": base["max_drawdown_pct"] < 25 and all(
            base["return_pct"] > benchmarks[name]["return_pct"] and base["sharpe"] > benchmarks[name]["sharpe"]
            for name in ("BTC BH", "Top-12 EW")
        ),
        "S4": all(secondary[cost][window]["sharpe"] > 0
                  for cost in COST_NAMES for window in ("Full", "Bear")),
    }
    return {key: {"status": "PASS" if passed else "FAIL", "criterion": CRITERIA[key]}
            for key, passed in gates.items()}


def _audit(result, engine, panel, funding, spec, costs, start):
    evaluation = attribute_engine_run(result, engine, panel, funding, spec, costs, start)
    if (evaluation.bars["observed"].sum() != result.ledger.funding_observed_settlements
            or evaluation.bars["fallback"].sum() != result.ledger.funding_estimated_settlements):
        raise AssertionError("QC-019 funding settlement counts did not reconcile to the ledger")
    if not math.isclose(sum(evaluation.contribution.values()), result.final_equity_usd - evaluation.initial_equity,
                        rel_tol=0, abs_tol=1e-6):
        raise AssertionError("QC-019 per-symbol contributions did not reconcile to net PnL")
    return evaluation


def _evaluate(panel, funding, spec, costs, start, work):
    # The shared runner independently verifies warmup generated zero fills.
    result, engine = _run(
        panel, funding, spec, costs, start, END, work, strategy=spec["strategy"],
    )
    return result, _audit(result, engine, panel, funding, spec, costs, start)


def _evaluate_top(panel, funding, spec, frozen, work, rules):
    models = {}
    for label, model in (("S2-D", spec), ("1A", frozen)):
        models[label] = {}
        for name, costs in _cost_cases(model).items():
            result, evaluation = _evaluate(panel, funding, model, costs, BEAR_START, work)
            models[label][name] = evaluation.summary(BEAR_START, END)
            if label == "S2-D" and name == "taker_1x":
                primary = result

    window = {"Bear": (BEAR_START, END)}
    benchmarks = {
        "BTC BH": _benchmarks({BTC: panel[BTC]}, BEAR_START, window)["Bear"],
        "Top-12 EW": _benchmarks(panel, BEAR_START, window)["Bear"],
    }
    capital = 300
    costs = spec["costs"]
    # Reuse QC-017's exact mode_a and snapshot model with the authorized bear start.
    era = Era("bingx", BEAR_START - spec["strategy"].backtest_history_bars * BAR, BEAR_START, END)
    result, engine, broker, model = _mode_a_replay(
        panel, funding, spec, costs, era, work, rules, capital, use_l2=True, historical=False,
    )
    baseline_daily = _daily_equity(primary, spec["risk"].initial_capital_usd)[1]
    audited = _audit(result, engine, panel, funding, model, costs, BEAR_START)
    small = {
        **_execution_metrics(result, broker, capital, baseline_daily), **audited.summary(BEAR_START, END),
        "initial_capital_usd": capital, "mode": "mode_a_per_symbol_min",
    }
    return {
        "strategies": models, "benchmarks": benchmarks, "small_capital_l2": small,
        "wick": _wick_audit(primary, panel, spec["risk"].initial_capital_usd),
    }


def _evaluate_secondary(panel, funding, spec, work):
    metrics = {}
    for name, cost in _cost_cases(spec).items():
        _, evaluated = _evaluate(panel, funding, spec, cost, FULL_START, work)
        metrics[name] = {"Full": evaluated.summary(FULL_START, END), "Bear": evaluated.summary(BEAR_START, END)}
        if name == "taker_1x":
            contributions = evaluated.contribution
    exclusions = []
    for omitted in sorted(panel):
        subset = {symbol: frame for symbol, frame in panel.items() if symbol != omitted}
        _, evaluated = _evaluate(subset, funding, spec, spec["costs"], FULL_START, work)
        exclusions.append({
            "excluded_symbol": omitted, "original_full_net_contribution_usd": contributions[omitted],
            "Full": evaluated.summary(FULL_START, END), "Bear": evaluated.summary(BEAR_START, END),
        })
    return {
        "strategies": metrics,
        "leave_one_out": {
            "cost_case": "taker_1x", "runs": exclusions,
            "largest_full_contributor": max(exclusions, key=lambda row: row["original_full_net_contribution_usd"]),
            "weakest_full": min(exclusions, key=lambda row: row["Full"]["sharpe"]),
            "weakest_bear": min(exclusions, key=lambda row: row["Bear"]["sharpe"]),
        },
    }


def _run_opened(store, spec, frozen, secondary, microstructure, configuration, work):
    top = tuple(spec["symbols"])
    warmup_bars = spec["strategy"].backtest_history_bars
    primary, primary_funding, primary_coverage = _load_inputs(
        store, top, BEAR_START - warmup_bars * BAR, BEAR_START, warmup_bars,
    )
    cross, cross_funding, cross_coverage = _load_inputs(store, secondary, HISTORY_START, FULL_START, warmup_bars)
    main = _evaluate_top(primary, primary_funding, spec, frozen, work, microstructure["symbols"])
    side = _evaluate_secondary(cross, cross_funding, spec, work)
    main["coverage"] = primary_coverage
    side["coverage"] = cross_coverage
    scorecard = score_validation(main["strategies"]["S2-D"], side["strategies"], main["benchmarks"], main["wick"])
    return {
        "study": "QC-019", "fingerprint": FINGERPRINT, "configuration": configuration,
        "windows_utc": {"Full": [FULL_START.isoformat(), END.isoformat()],
                        "Bear": [BEAR_START.isoformat(), END.isoformat()]},
        "l2_snapshot_utc": microstructure.get("captured_at_utc"), "scorecard": scorecard,
        "passed": all(entry["status"] == "PASS" for entry in scorecard.values()),
        "top12": main, "secondary12": side,
    }


def render_report(report: dict) -> str:
    top, side = report["top12"], report["secondary12"]
    lines = ["# QC-019｜S2-D 单发熊市验证", "", f"冻结指纹 `{report['fingerprint']}`", "",
             "## 预登记评分", ""]
    lines.extend(f"- **{name} {entry['status']}** · {entry['criterion']}"
                 for name, entry in report["scorecard"].items())
    lines.extend(["", f"总判定 **{'PASS' if report['passed'] else 'FAIL'}**",
                  "", f"熊市 {report['windows_utc']['Bear'][0]} 至 {report['windows_utc']['Bear'][1]}",
                  f"次主流全段 {report['windows_utc']['Full'][0]} 至 {report['windows_utc']['Full'][1]}",
                  "", "## Top-12 熊市", ""])
    fields = ("return_pct", "sharpe", "max_drawdown_pct", "net_pnl_usd", "price_pnl_usd", "funding_usd",
              "execution_cost_usd", "long_price_pnl_usd", "short_price_pnl_usd",
              "observed_held_settlements", "fallback_held_settlements")
    headers = ["模型", "净收益 %", "Sharpe", "最大回撤 %", "净盈亏 $", "价格 $", "资金费 $", "成本 $",
               "多头价格 $", "空头价格 $", "实测结算", "回退结算"]
    rows = [(f"{label} · {cost}", row) for label, cases in top["strategies"].items() for cost, row in cases.items()]
    rows += list(top["benchmarks"].items())
    rows.append(("$300 mode_a L2", top["small_capital_l2"]))
    lines.extend(_table(headers, [[label, *(row.get(field) for field in fields)] for label, row in rows]))
    lines.extend(["", "策略回撤按 4H 权益，价格基准回撤按日，价格基准不含交易成本或资金费。",
                  "", "### $300 mode_a L2", "",
                  f"静态五档快照 {report['l2_snapshot_utc']}。该快照不代表熊市历史盘口。"])
    small = top["small_capital_l2"]
    lines.extend(_table(["成交", "跳单率 %", "步长或门槛拒单", "深度拒单", "年化追踪误差 %", "成交滑点 bps"], [[
        small["fills"], small["total_skipped_pct"], small["venue_or_step_rejections"],
        small["l2_depth_rejections"], small["tracking_error_pct_annual"], small["executed_slippage_bps"],
    ]]))
    wick = top["wick"]
    lines.extend(["", "### Top-12 熊市插针 · Taker 1x", ""])
    ratio = wick["min_margin_ratio"]
    lines.extend(_table(["持仓 K 线", "缺失 K 线", "触及 2% 次数", "最低保证金率 %", "最坏盘中回撤 %"], [[
        wick["audited_position_bars"], wick["missing_position_bars"], wick["simulated_liquidation_count"],
        None if ratio is None else ratio * 100, wick["worst_intraday_dd_pct"],
    ]]))
    lines.extend(["", "同一根 K 线用多头最低价和空头最高价估算，用于审查 2% 维持保证金线。",
                  "", "## Secondary-12 横向验证", ""])
    lines.extend(_table(headers, [[f"{cost} · {window}", *(row.get(field) for field in fields)]
                                  for cost, windows in side["strategies"].items() for window, row in windows.items()]))
    lines.extend(["", "### Secondary-12 留一币 · Taker 1x", ""])
    lines.extend(_table(["剔除币种", "原全段净贡献 $", "全段净收益 %", "全段 Sharpe", "熊市净收益 %", "熊市 Sharpe"], [
        [row["excluded_symbol"], row["original_full_net_contribution_usd"], row["Full"]["return_pct"],
         row["Full"]["sharpe"], row["Bear"]["return_pct"], row["Bear"]["sharpe"]]
        for row in side["leave_one_out"]["runs"]
    ]))
    lines.extend(["", "### 本地缓存覆盖", ""])
    lines.extend(_table(["范围", "币种", "缺 4H / 应有", "实测资金费 / 应有", "熊市实测 / 应有"], [
        [group, symbol, f"{row['missing_4h_bars']}/{row['expected_4h_bars']}",
         f"{row['observed_funding_rows']}/{row['expected_funding_rows']}",
         f"{row['bear_observed_funding_rows']}/{row['bear_expected_funding_rows']}"]
        for group, data in (("Top-12", top), ("Secondary-12", side)) for symbol, row in data["coverage"].items()
    ]))
    lines.extend(["", "S2-D 缺失结算使用冻结配置的零现金流并单列回退。S1 要求实际持仓结算全部实测。"])
    return "\n".join(lines) + "\n"


def run_validate_s2d_oneshot(workspace_root: Path = Path(".")) -> dict:
    """Open the authorized cache once. Keep the marker even if the opened run fails."""
    reports = workspace_root / "reports"
    lock = reports / LOCK_NAME
    if lock.exists() or any((reports / name).exists() for name in REPORT_FILES):
        raise FileExistsError(f"QC-019 already opened or outputs exist: {lock}")

    specs, secondary = frozen_specs(workspace_root / "configs/universe.yaml")
    frozen = specs[CANDIDATE]
    spec = _study_spec(frozen)
    configuration = _assert_frozen(spec)
    microstructure = json.loads((reports / MICROSTRUCTURE_FILE).read_text(encoding="utf-8"))
    store = ParquetStore(workspace_root / "data")
    _preflight(store, tuple(spec["symbols"]), secondary, microstructure["symbols"])

    state = {"study": "QC-019", "fingerprint": FINGERPRINT, "status": "started",
             "opened_utc": datetime.now(timezone.utc).isoformat()}
    # The exclusive marker is durable before the first authorized market-data read.
    with lock.open("x", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        with TemporaryDirectory() as temporary:
            report = _run_opened(store, spec, frozen, secondary, microstructure, configuration, Path(temporary))
        with TemporaryDirectory(dir=reports, prefix=".qc019-") as temporary:
            pending = Path(temporary)
            (pending / REPORT_FILES[0]).write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
            )
            (pending / REPORT_FILES[1]).write_text(render_report(report), encoding="utf-8")
            for name in REPORT_FILES:
                (pending / name).replace(reports / name)
    except BaseException as exc:
        _json_file(lock, {**state, "status": "failed", "failed_utc": datetime.now(timezone.utc).isoformat(),
                          "error_type": type(exc).__name__})
        raise
    _json_file(lock, {**state, "status": "completed", "closed_utc": datetime.now(timezone.utc).isoformat(),
                      "passed": report["passed"], "reports": list(REPORT_FILES)})
    return report


def main() -> None:
    report = run_validate_s2d_oneshot()
    print(json.dumps(report["scorecard"], ensure_ascii=True, indent=2))
    print("QC-019 reports/validate_s2d_report.md and reports/validate_s2d_report.json")


if __name__ == "__main__":
    main()
