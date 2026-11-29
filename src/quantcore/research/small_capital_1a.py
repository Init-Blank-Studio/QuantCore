"""QC-013 offline comparison of frozen 1A small-capital execution policies."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from quantcore.data.store import ParquetStore
from quantcore.research.live_readiness_1a import (
    HIST_END,
    HIST_START,
    HIST_TRADE,
    HIST_WINDOWS,
    IS_END,
    IS_HARD_CUTOFF,
    IS_START,
    IS_WARMUP,
    MICROSTRUCTURE_FILE,
    LotSizeBroker,
    _bounded_frames,
    _cost_cases,
    _daily_equity,
    _json_file,
    _load_panel,
    _registered_config,
    _run,
    _table,
    quantize_order,
)
from quantcore.research.validate_1a import BTC, FINGERPRINT, _performance, attribute_engine_run
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy

CAPITALS = (200, 250, 300)
HISTORICAL_CAPITAL = 250
GLOBAL_MINIMUM = 20.0
DYNAMIC_FLOOR = 7.0
VENUE_BUFFER = Decimal("1.10")
SLOT_GROSS = 1.20
SLOT_SINGLE = 0.35
SLOT_SCALE_CAP = 1.5
COST_CASES = ("bingx_l2", "taker_2x", "maker_reference")


@dataclass(frozen=True)
class ExecutionMode:
    name: str
    slots: int | None = None

    @property
    def dynamic(self) -> bool:
        return self.name != "baseline_global_20"


MODES = (
    ExecutionMode("baseline_global_20"),
    ExecutionMode("mode_a_per_symbol_min"),
    ExecutionMode("mode_b_top6_slots", 6),
    ExecutionMode("mode_c_top4_slots", 4),
)


def symbol_min_usd(rules: dict, floor_usd: float = DYNAMIC_FLOOR) -> float:
    """Buffer the observed effective venue minimum by 10 percent."""
    amount = Decimal(str(rules["eff_min_notional_usd"]))
    floor = Decimal(str(floor_usd))
    if not amount.is_finite() or not floor.is_finite() or min(amount, floor) < 0:
        raise ValueError("Minimum notional must be finite and nonnegative")
    return float(max(floor, amount * VENUE_BUFFER))


class TopKSlotStrategy(BaseStrategy):
    """Select strongest absolute frozen 1A targets and apply one common scale."""

    def __init__(self, k: int):
        if k not in (4, 6):
            raise ValueError("QC-013 slots must be 4 or 6")
        self.base = MultiSpeedTSMOMStrategy()
        self.k = k
        self.name = f"{self.base.name}_top{k}_slots"
        self.backtest_history_bars = self.base.backtest_history_bars

    def compute_targets(self, history, bar_ts):
        original = self.base.compute_targets(history, bar_ts)
        kept = sorted((symbol for symbol in original if original[symbol]),
                      key=lambda symbol: (-abs(original[symbol]), symbol))[:self.k]
        if not kept:
            return dict.fromkeys(original, 0.0)
        gross = math.fsum(abs(original[symbol]) for symbol in kept)
        largest = abs(original[kept[0]])
        # Round the common scale inward to keep computed weights within their caps.
        scale = math.nextafter(min(SLOT_SCALE_CAP, SLOT_GROSS / gross, SLOT_SINGLE / largest), 0.0)
        targets = dict.fromkeys(original, 0.0)
        targets.update({symbol: original[symbol] * scale for symbol in kept})
        return targets


class SmallCapitalBroker(LotSizeBroker):
    """Reuse QC-012 lot rounding and L2 fills with an order-specific threshold."""

    def __init__(self, costs, rules, *, dynamic: bool, use_l2: bool, allow_unknown_rules: bool = False):
        super().__init__(costs, rules, DYNAMIC_FLOOR if dynamic else GLOBAL_MINIMUM, use_l2=use_l2)
        self.dynamic = dynamic
        self.allow_unknown_rules = allow_unknown_rules

    def _prepare_order(self, intent, execution_price):
        rules = self.rules.get(intent.symbol)
        if rules is not None:
            minimum = symbol_min_usd(rules, self.minimum) if self.dynamic else self.minimum
            return quantize_order(intent.qty, execution_price, rules, minimum)
        if not self.allow_unknown_rules or self.use_l2:
            raise ValueError(f"Missing captured execution rules for {intent.symbol}")
        # Some 2020 Binance contracts have no matching current BingX snapshot.
        # Apply only the known policy minimum and keep floating quantity for those contracts.
        notional = Decimal(str(intent.qty)) * Decimal(str(execution_price))
        if notional < Decimal(str(self.minimum)):
            return 0.0, "strategy_min_notional"
        return intent.qty, None


def guard_bingx_sample(ohlcv, funding):
    """Reject contaminated injected input, independent of Parquet predicate pushdown."""
    if not IS_WARMUP <= IS_START <= IS_END <= IS_HARD_CUTOFF:
        raise ValueError("QC-013 BingX window exceeds the frozen sample cutoff")
    return _bounded_frames(ohlcv, IS_WARMUP, IS_END), _bounded_frames(funding, IS_WARMUP, IS_END)


def _load_bingx_sample(store, symbols):
    guard_bingx_sample({}, {})
    panel, funding = _load_panel(
        store, "bingx", symbols, IS_WARMUP, IS_START, IS_END, warmup_bars=362, allow_late_warmup=True,
    )
    return guard_bingx_sample(panel, funding)


def _replay(panel, funding, spec, mode, capital, costs, start, end, work, rules, *,
            use_l2=False, historical=False):
    updates = {"initial_capital_usd": capital, "min_order_notional_usd": 0}
    strategy = None
    if mode.slots is not None:
        strategy = TopKSlotStrategy(mode.slots)
        updates["max_single_asset_weight"] = SLOT_SINGLE
    # Route notional filtering through the broker so skipped intents remain countable.
    risk = spec["risk"].model_copy(update=updates)
    broker = SmallCapitalBroker(costs, rules, dynamic=mode.dynamic, use_l2=use_l2, allow_unknown_rules=historical)
    result, engine = _run(
        panel, funding, spec, costs, start, end, work, strategy=strategy, risk=risk, broker=broker,
    )
    return result, engine, broker, {**spec, "risk": risk}


def _execution_metrics(result, broker, capital, benchmark):
    equity, daily = _daily_equity(result, capital)
    tracking = daily - benchmark.reindex(daily.index)
    if tracking.isna().any():
        raise ValueError("QC-013 baseline and small-capital returns have different daily coverage")
    metrics = _performance(daily, equity, capital)
    reasons = Counter(row["reason"] for row in broker.attempts if row["reason"] is not None)
    steps = reasons["venue_min_or_step"] + reasons["strategy_min_after_rounding"]
    deviations = defaultdict(list)
    for row in broker.attempts:
        if row["reason"] in {"strategy_min_notional", "insufficient_l2_depth"}:
            continue
        mark = equity.at[row["timestamp"]]
        if mark > 0:
            deviations[row["symbol"]].append(100 * row["weight_delta_usd"] / mark)
    fills = len(result.ledger.fills)
    attempts = len(broker.attempts)
    average = float(equity.mean())
    return {
        **metrics,
        "ann_turnover_x": broker.executed_notional * 365 / (len(daily) * average) if average > 0 else None,
        "tracking_error_pct_annual": float(tracking.std()) * math.sqrt(365) * 100 if len(tracking) > 1 else None,
        "attempted_orders": attempts, "fills": fills,
        "total_skipped_pct": 100 * sum(reasons.values()) / attempts if attempts else None,
        "venue_or_step_rejections": steps, "l2_depth_rejections": reasons["insufficient_l2_depth"],
        "skipped_by_reason": dict(reasons),
        "btc_eth_weight_deviation_pp": {
            base: math.fsum(deviations[symbol]) / len(deviations[symbol]) if deviations[symbol] else None
            for base, symbol in (("BTC", BTC), ("ETH", "ETH/USDT:USDT"))
        },
        "executed_slippage_bps": (
            10_000 * broker.slippage_dollars / broker.executed_notional if broker.executed_notional else None
        ),
        "execution_cost_usd": result.ledger.total_fees_usd + broker.slippage_dollars,
    }


def _evaluate_bingx(panel, funding, spec, rules, work):
    baseline, _ = _run(panel, funding, spec, spec["costs"], IS_START, IS_END, work)
    initial = spec["risk"].initial_capital_usd
    baseline_equity, baseline_daily = _daily_equity(baseline, initial)
    costs = {
        "bingx_l2": spec["costs"],
        "taker_2x": _cost_cases(spec)["taker_2x"],
        "maker_reference": spec["costs"].model_copy(update={"taker_fee": 0.0002, "slippage_bps": 0.0}),
    }
    output = {}
    for mode in MODES:
        capital_results = {}
        for capital in CAPITALS:
            rows = {}
            for case in COST_CASES:
                result, _, broker, _ = _replay(
                    panel, funding, spec, mode, capital, costs[case], IS_START, IS_END, work,
                    rules, use_l2=case == "bingx_l2",
                )
                rows[case] = _execution_metrics(result, broker, capital, baseline_daily)
            rows["maker_reference_gain_bps_annual"] = 100 * (
                rows["maker_reference"]["cagr_pct"] - rows["bingx_l2"]["cagr_pct"]
            )
            capital_results[str(capital)] = rows
        output[mode.name] = capital_results
    return _performance(baseline_daily, baseline_equity, initial), output


def _evaluate_historical(panel, funding, spec, rules, work):
    costs = _cost_cases(spec)["taker_2x"]
    output = {}
    for mode in MODES:
        result, engine, _, run_spec = _replay(
            panel, funding, spec, mode, HISTORICAL_CAPITAL, costs, HIST_TRADE, HIST_END, work,
            rules, historical=True,
        )
        evaluated = attribute_engine_run(result, engine, panel, funding, run_spec, costs, HIST_TRADE)
        output[mode.name] = {
            window: evaluated.summary(*HIST_WINDOWS[window])
            for window in ("Full", "2022 Nuclear Bear")
        }
    return output


def rank_modes(bingx, historical):
    """Apply fixed eligibility first, then lexicographic priorities at 250/300 USD."""
    rows = []
    for mode in MODES:
        name = mode.name
        sample = bingx[name]
        history = historical[name]
        l2 = [sample[str(capital)]["bingx_l2"] for capital in (250, 300)]
        tracking = [row["tracking_error_pct_annual"] for row in l2]
        eligibility = {
            "bingx_taker_2x_250_sharpe_positive": sample["250"]["taker_2x"]["sharpe"] > 0,
            "bingx_taker_2x_300_sharpe_positive": sample["300"]["taker_2x"]["sharpe"] > 0,
            "binance_taker_2x_250_sharpe_positive": history["Full"]["sharpe"] > 0,
            "binance_2022_short_price_pnl_positive": history["2022 Nuclear Bear"]["short_price_pnl_usd"] > 0,
            "l2_tracking_error_available": all(value is not None for value in tracking),
        }
        rows.append({
            "mode": name, "eligible": all(eligibility.values()), "eligibility": eligibility,
            "l2_venue_or_step_rejections_sum": sum(row["venue_or_step_rejections"] for row in l2),
            "l2_tracking_error_pct_annual_mean": math.fsum(tracking) / 2 if all(v is not None for v in tracking) else None,
            "l2_sharpe_mean": math.fsum(row["sharpe"] for row in l2) / 2,
            "maker_reference_gain_bps_annual": {
                str(capital): sample[str(capital)]["maker_reference_gain_bps_annual"] for capital in (250, 300)
            },
        })
    rows.sort(key=lambda row: (
        not row["eligible"], row["l2_venue_or_step_rejections_sum"],
        row["l2_tracking_error_pct_annual_mean"] if row["l2_tracking_error_pct_annual_mean"] is not None else math.inf,
        -row["l2_sharpe_mean"],
    ))
    return {
        "recommended_mode": rows[0]["mode"] if rows[0]["eligible"] else None,
        "ranking": rows,
        "priority": "先过双段 2x Sharpe 与 2022 空头门槛，再依次比较 250/300 USD 的步长拒单合计、平均跟踪误差和平均 L2 Sharpe。",
    }


def _markdown(report):
    recommendation = report["recommendation"]
    selected = recommendation["recommended_mode"] or "没有模式通过全部门槛"
    bingx = report["bingx_is"]
    historical = report["binance_historical"]
    lines = [
        "# QC-013｜1A 小资金执行适配研究", "", f"**样本内推荐 {selected}**", "",
        recommendation["priority"],
        "Maker 为 2 bps 手续费、零滑点的参考上限，未建模挂单成交率。增益按相对 L2 模拟的 CAGR 差换算为年化 bps。",
        "",
        "## BingX 样本内｜2023-07-01 至 2025-05-31", "",
        "跟踪误差以冻结 Top-12 理想浮点 1,000 USD 的日收益为基准。盘口冲击使用单一历史之外的已采样快照静态回放。",
        f"盘口采样时间 {bingx['snapshot_timestamp_utc']}。",
        "", *_table(("基准", "净收益 %", "CAGR %", "Sharpe", "最大回撤 %"), [
            ("冻结 Top-12 / 1,000 USD", *(bingx["ideal_float_1000"][key]
                                         for key in ("return_pct", "cagr_pct", "sharpe", "max_drawdown_pct"))),
        ]),
        "", *_table(("币种", "缓存真实最小额 USD", "缓冲后动态最小额 USD"), (
            (symbol, rules["venue_effective_min_usd"], rules["dynamic_min_usd"])
            for symbol, rules in bingx["minimums"].items()
        )),
        "", *_table(("模式", "本金 USD", "成本口径", "净收益 %", "Sharpe", "最大回撤 %", "年换手",
                    "年化跟踪误差 %", "跳单 %", "步长拒单", "盘口深度拒单", "BTC 偏差 pp", "ETH 偏差 pp"), (
            (name, capital, case, row["return_pct"], row["sharpe"], row["max_drawdown_pct"],
             row["ann_turnover_x"], row["tracking_error_pct_annual"], row["total_skipped_pct"],
             row["venue_or_step_rejections"], row["l2_depth_rejections"],
             row["btc_eth_weight_deviation_pp"]["BTC"], row["btc_eth_weight_deviation_pp"]["ETH"])
            for name, capacities in bingx["modes"].items() for capital, cases in capacities.items()
            for case in COST_CASES for row in [cases[case]]
        )),
        "", "### Maker 年化参考增益", "",
        *_table(("模式", "本金 USD", "相对 L2 的年化增益 bps"), (
            (name, capital, cases["maker_reference_gain_bps_annual"])
            for name, capacities in bingx["modes"].items() for capital, cases in capacities.items()
        )),
        "", "## Binance 历史体制｜250 USD / Taker 2x", "",
        "使用真实 Binance 8H 资金费观测，缺口使用冻结默认费率。已知的 BingX 步长仅作跨代执行假设，不代表 Binance 历史规则。",
        "无缓存规则的币种使用各模式的最小额与浮点量，历史段不使用 L2。缺规则币种 " +
        (", ".join(historical["symbols_without_bingx_rules"]) or "无") + "。",
        "", *_table(("模式", "窗口", "净收益 %", "Sharpe", "最大回撤 %", "空头价格盈亏 USD",
                     "实测资金费结算", "费率回退结算"), (
            (name, window, row["return_pct"], row["sharpe"], row["max_drawdown_pct"], row["short_price_pnl_usd"],
             row["observed_held_settlements"], row["fallback_held_settlements"])
            for name, windows in historical["modes"].items() for window, row in windows.items()
        )),
        "", "## 固定排序", "",
        *_table(("模式", "门槛通过", "250/300 步长拒单合计", "平均跟踪误差 %", "平均 L2 Sharpe"), (
            (row["mode"], "是" if row["eligible"] else "否", row["l2_venue_or_step_rejections_sum"],
             row["l2_tracking_error_pct_annual_mean"], row["l2_sharpe_mean"])
            for row in recommendation["ranking"]
        )),
        "", "## 口径", "",
        "- Top-K 在完整信号计算后按绝对权重降序择位，同分按币种字典序。统一缩放因子取 1.5、1.20/保留总敞口、0.35/最大绝对权重中的最小值。",
        "- 权重偏差按同根收盘净值归一，统计合格意图因步长或取整最低额造成的 BTC/ETH 偏差。",
        "- 推荐仅适用于这次离线样本及盘口假设。",
        "",
    ]
    return "\n".join(lines)


def run_small_capital_1a(
    *,
    universe_path: Path = Path("configs/universe.yaml"),
    freeze_path: Path = Path("configs/research_freeze.yaml"),
    data_dir: Path = Path("data"),
    report_dir: Path = Path("reports"),
    snapshot_path: Path | None = None,
) -> dict[str, Any]:
    """Run QC-013 entirely offline against the preregistered cached windows."""
    spec, historical_symbols = _registered_config(universe_path, freeze_path)
    guard_bingx_sample({}, {})
    snapshot = snapshot_path if snapshot_path is not None else report_dir / MICROSTRUCTURE_FILE
    microstructure = json.loads(snapshot.read_text(encoding="utf-8"))
    rules = microstructure["symbols"]
    top = tuple(spec["symbols"])
    if missing := sorted(set(top) - rules.keys()):
        raise ValueError(f"QC-013 missing BingX microstructure for {missing}")
    panel, funding = _load_bingx_sample(ParquetStore(data_dir), top)

    history, hist_funding = _load_panel(
        ParquetStore(data_dir / "binance_hist"), "binance", historical_symbols,
        HIST_START, HIST_TRADE, HIST_END, warmup_bars=362,
    )
    absent = [symbol for symbol in historical_symbols if symbol not in hist_funding or not
              hist_funding[symbol]["timestamp"].between(HIST_TRADE, HIST_END).any()]
    if absent:
        raise ValueError(f"QC-013 missing Binance historical funding observations for {absent}")
    with TemporaryDirectory() as directory:
        work = Path(directory)
        baseline, bingx_results = _evaluate_bingx(panel, funding, spec, rules, work)
        historical_results = _evaluate_historical(history, hist_funding, spec, rules, work)

    report = {
        "fingerprint": FINGERPRINT,
        "bingx_is": {
            "window_utc": [IS_START.isoformat(), IS_END.isoformat()],
            "snapshot_timestamp_utc": microstructure.get("captured_at_utc"),
            "ideal_float_1000": baseline,
            "minimums": {
                symbol: {
                    "venue_effective_min_usd": rules[symbol]["eff_min_notional_usd"],
                    "dynamic_min_usd": symbol_min_usd(rules[symbol]),
                } for symbol in top
            },
            "modes": bingx_results,
        },
        "binance_historical": {
            "windows_utc": {window: [date.isoformat() for date in HIST_WINDOWS[window]]
                            for window in ("Full", "2022 Nuclear Bear")},
            "capital_usd": HISTORICAL_CAPITAL,
            "cost_case": "taker_2x",
            "symbols_without_bingx_rules": sorted(set(historical_symbols) - rules.keys()),
            "modes": historical_results,
        },
        "recommendation": rank_modes(bingx_results, historical_results),
    }
    _json_file(report_dir / "small_capital_1a.json", report)
    (report_dir / "small_capital_1a.md").write_text(_markdown(report), encoding="utf-8")
    return report
