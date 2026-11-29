"""QC-011 preregistered, single-run validation of frozen Multi-Speed TSMOM."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd
import yaml

from quantcore.analytics.attribution import bar_price_pnl, equal_weight_daily_returns
from quantcore.analytics.metrics import append_trial_registry, configuration_hash
from quantcore.data.bingx_feed import BingXFeed
from quantcore.data.store import ParquetStore
from quantcore.engine.runner import PortfolioEngine
from quantcore.execution.simulated import SimulatedBroker
from quantcore.research.tier_comparison import build_paper_tier_specs, tier_configuration

CANDIDATE = "tsmom_multispeed"
CONTROL = "tier3a_balanced_ls_swap"
BTC = "BTC/USDT:USDT"
FINGERPRINT = "1b6dbfd20cb0c9683816724ad8e4a516afb0a763d53dd31f3355c6cb4b5a0bdf"
TRIAL_SPLIT = "one_shot_oos_qc011"
HISTORY_START = pd.Timestamp("2023-01-01", tz="UTC")
FULL_START = pd.Timestamp("2023-07-01", tz="UTC")
IS_END = pd.Timestamp("2025-05-31T23:59:59Z")
BEAR_START = pd.Timestamp("2025-06-08", tz="UTC")
END = pd.Timestamp("2026-11-28T23:59:59Z")
BAR = pd.Timedelta(hours=4)
WINDOWS = {
    "Full": (FULL_START, END),
    "IS_span": (FULL_START, IS_END),
    "Bear_OOS_span": (BEAR_START, END),
}
CRITERIA = {
    "C1": "Top-12 熊市两档 Taker Sharpe 均 > 0",
    "C2": "Top-12 熊市 Taker 1x 空头价格盈亏 > 0",
    "C3": "Top-12 熊市 Taker 1x 最大回撤 < 25%，净收益和 Sharpe 均超过两条基准",
    "C4": "Secondary-12 全段及熊市的两档 Taker Sharpe 均 > 0",
}
DISCIPLINE = "单发结果仅作上线或淘汰裁决。禁止据此修改 1A 参数。"


def frozen_specs(universe_path: Path) -> tuple[dict, tuple[str, ...]]:
    universe = yaml.safe_load(universe_path.read_text(encoding="utf-8"))
    top = tuple(universe["top12_swap"])
    secondary = tuple(universe["secondary12_swap"])
    if set(top) & set(secondary):
        raise ValueError("Top-12 and Secondary-12 universes overlap")
    if len(top) != 12 or len(set(top)) != 12 or len(secondary) != 12 or len(set(secondary)) != 12:
        raise ValueError("QC-011 requires two universes of 12 distinct symbols")
    specs = {
        spec["id"]: spec for spec in build_paper_tier_specs(
            universe["top4_spot"], universe["top12_spot"], universe["top12_swap"],
        )
        if spec["id"] in (CANDIDATE, CONTROL)
    }
    if configuration_hash(tier_configuration(specs[CANDIDATE])) != FINGERPRINT:
        raise ValueError("Frozen 1A configuration fingerprint mismatch")
    return specs, secondary


def _load_prices(store: ParquetStore, symbols, first, start, *, exact_warmup=False):
    panel = {}
    coverage = {}
    grid = pd.date_range(start, END.floor("4h"), freq=BAR)
    warmup = pd.date_range(first, start - BAR, freq=BAR)
    for symbol in symbols:
        frame = store.load_ohlcv("bingx", symbol, "4h").copy()
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        frame = frame.loc[frame["timestamp"].between(first, END)].sort_values("timestamp")
        have = pd.DatetimeIndex(frame["timestamp"])
        if not have.is_unique or not have.equals(have.floor("4h")):
            raise ValueError(f"{symbol}: duplicate or off-grid 4H cache rows")
        boundaries = {start, END.floor("4h")}
        if start == FULL_START:
            boundaries |= {IS_END.floor("4h"), BEAR_START}
        if not boundaries.issubset(have) or (exact_warmup and len(warmup.difference(have))):
            raise ValueError(f"{symbol}: cache lacks requested evaluation boundaries or complete warmup")
        if not exact_warmup and first not in have:
            raise ValueError(f"{symbol}: cache lacks the preregistered 2023-01-01 history start")
        panel[symbol] = frame
        coverage[symbol] = {"expected": len(grid), "missing": len(grid.difference(have))}
    return panel, coverage


def _load_funding(store, symbols):
    funding = {}
    for symbol in symbols:
        frame = store.load_funding("bingx", symbol)
        if frame is None or frame.empty:
            continue
        frame = frame.copy()
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        frame = frame.loc[frame["timestamp"].between(HISTORY_START, END)]
        if frame["timestamp"].duplicated().any() or not frame["funding_rate"].map(math.isfinite).all():
            raise ValueError(f"{symbol}: duplicate or non-finite funding observations")
        funding[symbol] = frame
    return funding


def _sharpe(daily: pd.Series) -> float:
    volatility = float(daily.std())
    return float(daily.mean() / volatility * math.sqrt(365)) if volatility > 1e-12 else 0.0


def _performance(daily: pd.Series, equity: pd.Series, start_equity: float) -> dict:
    factor = float(equity.iloc[-1] / start_equity)
    peak = equity.cummax().clip(lower=start_equity)
    return {
        "days": len(daily),
        "return_pct": 100 * (factor - 1),
        "cagr_pct": 100 * (factor ** (365 / len(daily)) - 1) if factor > 0 else -100.0,
        "sharpe": _sharpe(daily),
        "max_drawdown_pct": 100 * float((1 - equity / peak).max()),
        "sharpe_excluding_best_10_days": _sharpe(daily.sort_values(kind="stable").iloc[:-10]),
    }


def assert_accounting(metrics: dict) -> None:
    price = metrics["price_pnl_usd"]
    if not abs(price + metrics["funding_usd"] - metrics["execution_cost_usd"] - metrics["net_pnl_usd"]) < 1e-6:
        raise AssertionError("QC-011 price + funding - execution cost did not reconcile to net PnL")
    if not abs(metrics["long_price_pnl_usd"] + metrics["short_price_pnl_usd"] - price) < 1e-6:
        raise AssertionError("QC-011 long and short price PnL did not reconcile to total price PnL")


def assert_no_warmup_fills(fills, start: pd.Timestamp) -> None:
    if any(pd.to_datetime(fill.timestamp, utc=True) < start for fill in fills):
        raise AssertionError("QC-011 warmup generated a fill")


@dataclass
class Evaluation:
    bars: pd.DataFrame
    initial_equity: float
    contribution: dict[str, float]

    def summary(self, start: pd.Timestamp, end: pd.Timestamp) -> dict:
        equity = self.bars["equity"]
        daily = equity.resample("1D").last().dropna()
        daily_returns = (daily / daily.shift(1, fill_value=self.initial_equity) - 1).loc[start:end]
        bars = self.bars.loc[start:end]
        before = equity.loc[equity.index < bars.index[0]]
        starting = float(before.iloc[-1]) if len(before) else self.initial_equity
        activity = bars.sum(numeric_only=True)
        observed, fallback = int(activity["observed"]), int(activity["fallback"])
        average_equity = float(bars["equity"].mean())
        metrics = {
            **_performance(daily_returns, bars["equity"], starting),
            "fills": int(activity["fills"]),
            "ann_turnover_x": float(activity["turnover"]) * 365 / (len(daily_returns) * average_equity)
            if average_equity > 0 else None,
            "net_pnl_usd": float(bars["equity"].iloc[-1]) - starting,
            "funding_usd": float(activity["funding"]),
            "price_pnl_usd": float(activity["price"]),
            "execution_cost_usd": float(activity["cost"]),
            "long_price_pnl_usd": float(activity["long"]),
            "short_price_pnl_usd": float(activity["short"]),
            "long_position_bar_pct": 100 * float(bars["long_held"].mean()),
            "short_position_bar_pct": 100 * float(bars["short_held"].mean()),
            "observed_held_settlements": observed,
            "fallback_held_settlements": fallback,
            "funding_fallback_pct": 100 * fallback / (observed + fallback) if observed + fallback else None,
        }
        assert_accounting(metrics)
        return metrics


def _evaluate(panel, funding, spec, costs, start, workspace):
    engine = PortfolioEngine(
        run_id=spec["id"], strategy=spec["strategy"], risk_config=spec["risk"],
        broker=SimulatedBroker(costs), is_swap=True, workspace_root=workspace,
        default_funding_rate_8h=costs.funding_rate_8h_default,
    )
    result = engine.run_backtest(
        panel, start_utc=start.isoformat(), end_utc=END.isoformat(),
        funding_data=funding, fresh_opens_only=True,
    )
    return attribute_engine_run(result, engine, panel, funding, spec, costs, start)


def attribute_engine_run(result, engine, panel, funding, spec, costs, start):
    fills = result.ledger.fills
    assert_no_warmup_fills(fills, start)
    prices = {symbol: frame.set_index("timestamp")[["open", "close"]].apply(tuple, axis=1).to_dict()
              for symbol, frame in panel.items()}
    rates = {symbol: frame.set_index("timestamp")["funding_rate"].to_dict() for symbol, frame in funding.items()}
    contribution = dict.fromkeys(panel, 0.0)
    executions: dict[pd.Timestamp, list] = {}
    for fill in fills:
        executions.setdefault(pd.Timestamp(fill.timestamp), []).append(fill)

    previous, marks = {}, {}
    rows = []
    for snap in result.ledger.snapshots:
        timestamp = pd.Timestamp(snap.timestamp)
        opens, closes = {}, {}
        funding_cashflow = observed = fallback = 0
        for symbol in sorted(previous.keys() | snap.positions.keys()):
            candle = prices[symbol].get(timestamp)
            opens[symbol], closes[symbol] = candle if candle is not None else (marks[symbol], marks[symbol])
            carried = previous.get(symbol, 0.0)
            if candle is not None and carried and timestamp == timestamp.floor("8h"):
                rate = rates.get(symbol, {}).get(timestamp)
                observed += rate is not None
                fallback += rate is None
                if rate is None:
                    rate = costs.funding_rate_8h_default
                flow = -carried * opens[symbol] * rate
                funding_cashflow += flow
                contribution[symbol] += flow
        long, short, by_symbol = bar_price_pnl(previous, snap.positions, marks, opens, closes)
        for symbol, pnl in by_symbol.items():
            contribution[symbol] += pnl
        cost = turnover = 0.0
        bar_fills = executions.get(timestamp, ())
        for fill in bar_fills:
            opening = opens.get(fill.symbol)
            if opening is None:
                opening = prices[fill.symbol][timestamp][0]
            slip = fill.qty * abs(fill.fill_price - opening)
            execution_cost = fill.fee_usd + slip
            contribution[fill.symbol] -= execution_cost
            cost += execution_cost
            turnover += fill.qty * opening
        held = (*previous.values(), *snap.positions.values())
        rows.append((
            timestamp, snap.equity_usd, funding_cashflow, sum(by_symbol.values()), cost, long, short,
            any(q > 0 for q in held), any(q < 0 for q in held), turnover, len(bar_fills), observed, fallback,
        ))
        previous, marks = snap.positions, closes

    bars = pd.DataFrame(rows, columns=[
        "timestamp", "equity", "funding", "price", "cost", "long", "short", "long_held", "short_held",
        "turnover", "fills", "observed", "fallback",
    ]).set_index("timestamp")
    if not abs(float(bars["funding"].sum()) - result.ledger.total_funding_usd) < 1e-6:
        raise AssertionError("QC-011 funding attribution did not reconcile to the engine")
    if int(bars["fallback"].sum()) != sum(row["periods"] for row in engine.funding_fallback.values()):
        raise AssertionError("QC-011 fallback count did not reconcile to the engine")
    return Evaluation(bars, spec["risk"].initial_capital_usd, contribution)


def _costs(base):
    return {
        "taker_1x": base,
        "taker_2x": base.model_copy(update={"cost_multiplier": 2.0}),
        "maker_reference": base.model_copy(update={"taker_fee": 0.0002, "slippage_bps": 0.0}),
    }


def _benchmarks(panel, start, windows):
    end = max(last for _, last in windows.values())
    grid = pd.date_range(start, end.floor("4h"), freq=BAR)
    frames = {symbol: frame.set_index("timestamp") for symbol, frame in panel.items()}
    closes = pd.DataFrame({s: f["close"] for s, f in frames.items()}).reindex(grid).ffill()
    daily = equal_weight_daily_returns(closes, pd.Series({s: f.at[start, "open"] for s, f in frames.items()}))
    levels = (1 + daily).cumprod()
    output = {}
    for name, (first, last) in windows.items():
        period = daily.loc[first:last]
        before = levels.loc[levels.index < first]
        initial = float(before.iloc[-1]) if len(before) else 1.0
        output[name] = _performance(period, levels.loc[first:last], initial)
    return output


def score_validation(top, secondary, benchmarks) -> dict:
    base = top["taker_1x"]
    passed = {
        "C1": base["sharpe"] > 0 and top["taker_2x"]["sharpe"] > 0,
        "C2": base["short_price_pnl_usd"] > 0,
        "C3": base["max_drawdown_pct"] < 25 and all(
            base["return_pct"] > benchmark["return_pct"] and base["sharpe"] > benchmark["sharpe"]
            for benchmark in benchmarks.values()
        ),
        "C4": all(secondary[cost][window]["sharpe"] > 0
                  for cost in ("taker_1x", "taker_2x") for window in ("Full", "Bear_OOS_span")),
    }
    return {key: {"status": "PASS" if passed[key] else "FAIL", "criterion": rule}
            for key, rule in CRITERIA.items()}


def _validate(store, specs, secondary, workspace):
    top_symbols = specs[CANDIDATE]["symbols"]
    warmup = BEAR_START - 362 * BAR
    primary, primary_coverage = _load_prices(store, top_symbols, warmup, BEAR_START, exact_warmup=True)
    cross, cross_coverage = _load_prices(store, secondary, HISTORY_START, FULL_START)
    btc_full, _ = _load_prices(store, (BTC,), HISTORY_START, FULL_START)
    funding = _load_funding(store, (*top_symbols, *secondary))
    missing_funding = [
        symbol for symbol in top_symbols
        if symbol not in funding or not funding[symbol]["timestamp"].between(BEAR_START, END).any()
    ]
    if missing_funding:
        raise ValueError(f"Top-12 bear window lacks BingX funding observations for {missing_funding}")
    bear_window = {"Bear_OOS_span": WINDOWS["Bear_OOS_span"]}
    top_bench = {
        "benchmark_btc_bh": _benchmarks({BTC: primary[BTC]}, BEAR_START, bear_window)["Bear_OOS_span"],
        "benchmark_top12_ew": _benchmarks(primary, BEAR_START, bear_window)["Bear_OOS_span"],
    }
    secondary_bench = {
        "benchmark_btc_bh": _benchmarks(btc_full, FULL_START, WINDOWS),
        "benchmark_secondary12_ew": _benchmarks(cross, FULL_START, WINDOWS),
    }

    top_rows = {
        name: {case: _evaluate(primary, funding, spec, costs, BEAR_START, workspace).summary(BEAR_START, END)
               for case, costs in _costs(spec["costs"]).items()}
        for name, spec in specs.items()
    }
    spec = specs[CANDIDATE]
    cost_cases = _costs(spec["costs"])
    secondary_rows = {}
    for case in ("taker_1x", "taker_2x"):
        run = _evaluate(cross, funding, spec, cost_cases[case], FULL_START, workspace)
        secondary_rows[case] = {window: run.summary(first, last) for window, (first, last) in WINDOWS.items()}
        if case == "taker_1x":
            ranking = run.contribution

    largest = min(ranking, key=lambda symbol: (-ranking[symbol], symbol))
    omitted = _evaluate({s: f for s, f in cross.items() if s != largest}, funding,
                        spec, cost_cases["taker_1x"], FULL_START, workspace)
    residual = omitted.summary(FULL_START, END)
    return {
        "scorecard": score_validation(top_rows[CANDIDATE], secondary_rows, top_bench),
        "fingerprint": FINGERPRINT,
        "windows_utc": {name: [first.isoformat(), last.isoformat()] for name, (first, last) in WINDOWS.items()},
        "weapon_1": {"strategies": top_rows, "benchmarks": top_bench, "ohlcv_coverage": primary_coverage},
        "weapon_2": {
            "strategies": secondary_rows, "benchmarks": secondary_bench, "ohlcv_coverage": cross_coverage,
            "leave_one_out": {
                "excluded_symbol": largest, "excluded_net_contribution_usd": ranking[largest],
                "full_return_pct": residual["return_pct"], "full_sharpe": residual["sharpe"],
                "cost_case": "taker_1x", "full_baseline_return_pct": secondary_rows["taker_1x"]["Full"]["return_pct"],
                "full_baseline_sharpe": secondary_rows["taker_1x"]["Full"]["sharpe"],
                "all_symbol_net_contribution_usd": ranking,
            },
        },
        "discipline": DISCIPLINE,
    }


METRIC_COLUMNS = (
    ("净收益 %", "return_pct"), ("CAGR %", "cagr_pct"), ("Sharpe", "sharpe"),
    ("最大回撤 %", "max_drawdown_pct"), ("年换手", "ann_turnover_x"), ("成交", "fills"),
    ("净盈亏 USD", "net_pnl_usd"), ("资金费 USD", "funding_usd"), ("价格盈亏 USD", "price_pnl_usd"),
    ("执行成本 USD", "execution_cost_usd"), ("多头价格 USD", "long_price_pnl_usd"),
    ("空头价格 USD", "short_price_pnl_usd"), ("多头 Bar %", "long_position_bar_pct"),
    ("空头 Bar %", "short_position_bar_pct"), ("去最好 10 日 Sharpe", "sharpe_excluding_best_10_days"),
    ("实测结算", "observed_held_settlements"), ("回退结算", "fallback_held_settlements"),
    ("回退 %", "funding_fallback_pct"),
)


def _metric_table(rows, columns=METRIC_COLUMNS):
    headers = ("策略 / 成本 / 窗口", *(heading for heading, _ in columns))
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for label, metrics in rows:
        cells = [label]
        for _, field in columns:
            value = metrics.get(field)
            cells.append("—" if value is None else str(value) if isinstance(value, int) else f"{value:.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _render_report(report):
    top = report["weapon_1"]
    secondary = report["weapon_2"]
    benchmark_columns = (*METRIC_COLUMNS[:4], METRIC_COLUMNS[14])
    loo = secondary["leave_one_out"]
    return "\n".join([
        "# QC-011｜冻结 1A 双场景验证", "", "## 预登记 4 项门槛自动评分卡", "",
        *[f"- **{key} {entry['status']}** · {entry['criterion']}" for key, entry in report["scorecard"].items()],
        "", "资金费按实际持仓结算统计，缺失观测按冻结默认费率回退。基准仅计算价格收益。",
        "Maker 档为 2 bps / 0 滑点执行参考，未建模成交率，不参与评分。",
        "基准在数据缺口沿用最近可见收盘价。策略在缺开盘价时不成交或结算该币。",
        "", "## 武器 1｜Top-12 熊市 OOS（2025-06-08 至 2026-11-28）", "",
        *_metric_table((f"{name} / {cost}", row)
                       for name, cases in top["strategies"].items() for cost, row in cases.items()),
        "", *_metric_table(top["benchmarks"].items(), benchmark_columns),
        "", "## 武器 2｜Secondary-12 横向泛化", "",
        *[f"- {name} · {start[:10]} 至 {end[:10]}" for name, (start, end) in report["windows_utc"].items()],
        "", *_metric_table((f"{cost} / {name}", row)
                           for cost, windows in secondary["strategies"].items() for name, row in windows.items()),
        "", *_metric_table(((f"{name} / {window}", row)
                            for name, windows in secondary["benchmarks"].items() for window, row in windows.items()),
                           benchmark_columns),
        "", "### Secondary-12 留一币", "",
        "| 剔除币种（Taker 1x） | 原组合内净贡献 USD | 原组合全段净收益 % | 原组合 Sharpe | 留一后全段净收益 % | 留一后 Sharpe |",
        "|---|---:|---:|---:|---:|---:|",
        f"| {loo['excluded_symbol']} | {loo['excluded_net_contribution_usd']:.4f} | "
        f"{loo['full_baseline_return_pct']:.4f} | {loo['full_baseline_sharpe']:.4f} | "
        f"{loo['full_return_pct']:.4f} | {loo['full_sharpe']:.4f} |",
        "", report["discipline"], "",
    ])


def run_validate_1a(
    *,
    download_secondary: bool = False,
    universe_path: Path = Path("configs/universe.yaml"),
    data_dir: Path = Path("data"),
    report_dir: Path = Path("reports"),
    registry_path: Path = Path("experiments/trials.jsonl"),
) -> dict[str, Any]:
    """Run the frozen study once per trial registry, using cached data by default."""
    specs, secondary = frozen_specs(universe_path)
    store = ParquetStore(data_dir)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    lock = registry_path.with_name(registry_path.name + ".qc011.lock")
    with lock.open("x", encoding="utf-8"):
        pass
    try:
        if registry_path.is_file():
            with registry_path.open(encoding="utf-8") as history:
                if any(json.loads(line)["metadata"].get("split") == TRIAL_SPLIT for line in history if line.strip()):
                    raise ValueError("QC-011 is already registered; inspect the existing one-shot reports")
        if download_secondary:
            feed = BingXFeed(store=store)
            for symbol in secondary:
                feed.sync_ohlcv(symbol, "4h", start_utc="2023-01-01", repair_from_utc=HISTORY_START)
                feed.sync_funding_history(symbol, start_utc="2025-06-01")
        with TemporaryDirectory() as work:
            report = _validate(store, specs, secondary, Path(work))

        rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        markdown = _render_report(report)
        report_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=report_dir, prefix=".qc011-") as pending:
            paths = {
                "validate_1a_report.json": rendered,
                "validate_1a_report.md": markdown,
            }
            for name, contents in paths.items():
                (Path(pending) / name).write_text(contents, encoding="utf-8")
            append_trial_registry(
                report,
                {"split": TRIAL_SPLIT, "candidate": CANDIDATE, "fingerprint": FINGERPRINT,
                 "windows_utc": report["windows_utc"], "top12_swap": specs[CANDIDATE]["symbols"],
                 "secondary12_swap": list(secondary)},
                registry_path,
            )
            for name in paths:
                (Path(pending) / name).replace(report_dir / name)
        return report
    finally:
        lock.unlink()
