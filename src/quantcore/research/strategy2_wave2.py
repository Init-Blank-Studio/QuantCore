"""QC-018 fixed second-wave strategy screening on the two bounded local datasets."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from quantcore.research.live_readiness_1a import HIST_WINDOWS, _registered_config, _run
from quantcore.research.strategy2_bakeoff import (
    BEAR, BINGX_CUTOFF, CHOP, ERA_A, ERA_B, _daily, _daily_metrics, _improves, _load_era, _risk,
)
from quantcore.research.strategy_bakeoff import _table
from quantcore.research.validate_1a import CANDIDATE, FINGERPRINT, _costs, attribute_engine_run
from quantcore.strategies._strategy2_weights import (
    BAR_NS, capped_inverse_vol, causal_frame, realized_vol, recent_bars,
)
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.funding_carry_xsec import BTC_SWAP, SettledFunding, inverse_vol_leg
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy

VOL_WINDOW = 60
VOL_FLOOR = 1e-6
TURNOVER_LIMIT = 60.0
RISK_BARS = 42
SPLIT = "is_strategy2_qc018"


class SlowXsecDispersion(BaseStrategy):
    name = "slow_xsec_dispersion"
    score_windows = (84, 180)
    risk_bars = RISK_BARS
    slots = 3
    rebalance_every_n_bars = 24
    deadband = 0.06
    max_weight = 0.50
    max_gross = 1.00
    backtest_history_bars = max(score_windows) + 1

    def compute_targets(self, history, bar_ts):
        targets = dict.fromkeys(sorted(history), 0.0)
        scores, vol = {}, {}
        for symbol in targets:
            bars = recent_bars(history[symbol], bar_ts, self.backtest_history_bars, "close")
            if bars is None:
                continue
            log_returns = np.diff(np.log(bars[0]))
            horizon_scores = []
            for window in self.score_windows:
                returns = log_returns[-window:]
                sigma = float(returns.std(ddof=1))
                if sigma > 1e-12:
                    horizon_scores.append(float(returns.sum()) / (sigma * math.sqrt(window)))
            sigma = realized_vol(bars[0], self.risk_bars)
            if len(horizon_scores) == len(self.score_windows) and sigma > 1e-12:
                scores[symbol] = sum(horizon_scores) / len(horizon_scores)
                vol[symbol] = sigma
        if len(scores) < 2 * self.slots:
            return targets
        ranked = sorted(scores, key=lambda symbol: (scores[symbol], symbol))
        for symbols, gross in ((ranked[-self.slots:], 0.50), (ranked[:self.slots], -0.50)):
            targets.update({symbol: gross * weight for symbol, weight in inverse_vol_leg(symbols, vol).items()})
        return targets


class TrendFilteredFunding(BaseStrategy):
    name = "trend_filtered_funding"
    short_rate = 0.15
    long_rate = -0.10
    trend_bars = 72
    risk_bars = RISK_BARS
    rebalance_every_n_bars = 12
    max_weight = 0.25
    max_gross = 1.00
    backtest_history_bars = trend_bars + 1

    def __init__(self, settled: SettledFunding):
        self.settled = settled

    def compute_targets(self, history, bar_ts):
        targets = dict.fromkeys(sorted(history), 0.0)
        rates = self.settled.annualized_before(bar_ts)
        last = (bar_ts - pd.Timedelta(nanoseconds=1)).floor("8h")
        scheduled = pd.date_range(end=last, periods=3, freq="8h")
        directions, vol = {}, {}
        for symbol in sorted(history.keys() & rates.keys()):
            if not scheduled.isin(self.settled.rates[symbol].index).all():
                continue
            bars = recent_bars(history[symbol], bar_ts, self.backtest_history_bars, "close")
            if bars is None:
                continue
            close, = bars
            rate = rates[symbol]
            sigma = realized_vol(close, self.risk_bars)
            if sigma <= 1e-12:
                continue
            short = rate >= self.short_rate and close[-1] <= close[0]
            long = rate <= self.long_rate and close[-1] >= close[0]
            if short or long:
                directions[symbol] = 1 if long else -1
                vol[symbol] = sigma
        sizing = capped_inverse_vol(vol, self.max_gross, self.max_weight)
        targets.update({symbol: directions[symbol] * weight for symbol, weight in sizing.items()})
        return targets


class SlowTurtleChannel(BaseStrategy):
    name = "slow_turtle_channel"
    entry_bars = 120
    exit_bars = 48
    risk_bars = RISK_BARS
    rebalance_every_n_bars = 6
    max_weight = 0.25
    max_gross = 1.20
    backtest_history_bars = entry_bars + rebalance_every_n_bars

    def __init__(self):
        self.directions: dict[str, int] = {}
        self.last_decision: pd.Timestamp | None = None

    def compute_targets(self, history, bar_ts):
        if self.last_decision is not None and bar_ts < self.last_decision:
            raise ValueError("Turtle decisions must arrive in chronological order")
        targets = dict.fromkeys(sorted(history), 0.0)
        directions, vol = {}, {}
        for symbol in targets:
            frame = causal_frame(history[symbol], bar_ts)
            stamps = frame.index if isinstance(frame, pd.DataFrame) and "timestamp" not in frame else frame["timestamp"]
            times = stamps.to_numpy(dtype="datetime64[ns]")[-self.backtest_history_bars:]
            if len(times) <= self.entry_bars:
                continue
            columns = ("close", "high", "low")
            close, high, low = (frame[col].to_numpy(dtype=float)[-len(times):] for col in columns)
            start = (np.searchsorted(times, self.last_decision.to_datetime64(), side="right")
                     if self.last_decision is not None else len(times) - 1)
            direction = self.directions.get(symbol, 0)
            # The engine calls this strategy at the six-bar schedule. Replay any
            # closed bars since the last decision so a between-check exit is retained.
            for i in range(max(self.entry_bars, start), len(times)):
                entry = slice(i - self.entry_bars, i)
                exit_ = slice(i - self.exit_bars, i)
                if not (np.diff(times[i - self.entry_bars:i + 1]) == BAR_NS).all():
                    continue
                if direction == 1:
                    if close[i] < low[exit_].min():
                        direction = 0
                elif direction == -1:
                    if close[i] > high[exit_].max():
                        direction = 0
                elif close[i] > high[entry].max():
                    direction = 1
                elif close[i] < low[entry].min():
                    direction = -1
            self.directions[symbol] = direction
            eligible = times[-1] == bar_ts.to_datetime64() and (
                np.diff(times[-(self.risk_bars + 1):]) == BAR_NS
            ).all()
            if direction and eligible:
                directions[symbol] = direction
                vol[symbol] = realized_vol(close, self.risk_bars)
        self.last_decision = bar_ts
        sizing = capped_inverse_vol(vol, self.max_gross, self.max_weight)
        targets.update({symbol: directions[symbol] * weight for symbol, weight in sizing.items()})
        return targets


CANDIDATES = (SlowXsecDispersion.name, TrendFilteredFunding.name, SlowTurtleChannel.name)
LABELS = dict(zip((CANDIDATE, *CANDIDATES), ("1A", "S2-E", "S2-F", "S2-G"), strict=True))
WINDOWS = {
    "A": {"Full": (ERA_A.start, ERA_A.end)},
    "B": {"Full": (ERA_B.start, ERA_B.end), BEAR: HIST_WINDOWS[BEAR], CHOP: HIST_WINDOWS[CHOP]},
}


def models(funding):
    settled = SettledFunding(funding)
    return {
        CANDIDATE: MultiSpeedTSMOMStrategy,
        SlowXsecDispersion.name: SlowXsecDispersion,
        TrendFilteredFunding.name: lambda: TrendFilteredFunding(settled),
        SlowTurtleChannel.name: SlowTurtleChannel,
    }


def causal_risk_parity(returns: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Weight daily sleeves with at most 60 strictly prior UTC observations."""
    if (returns.shape[1] != 2 or not returns.index.is_unique or not returns.index.is_monotonic_increasing
            or not np.isfinite(returns.to_numpy()).all()):
        raise ValueError("QC-018 needs finite and aligned returns for two chronological sleeves")
    prior = returns.shift(1)
    vol = prior.rolling(VOL_WINDOW, min_periods=2).std()
    # Exclude all-zero histories explicitly and suppress floating-point residuals.
    nonzero = prior.ne(0).where(prior.notna()).rolling(VOL_WINDOW, min_periods=2).sum()
    active = vol.ge(VOL_FLOOR) & nonzero.gt(0)
    inverse = 1 / vol.where(active)
    weights = inverse.div(inverse.sum(axis=1), axis=0).where(active, 0.0)
    weights.iloc[:2] = 0.5
    return (weights * returns).sum(axis=1), weights


def evaluate(prices, funding, spec, strategy, costs, era, workspace):
    # Reuse QC-015 risk overrides and shared engine. Candidate target sizing
    # inherits the frozen 1A protective halts and minimum order amount.
    risk = _risk(spec, strategy)
    result, engine = _run(
        prices, funding, spec, costs, era.start, era.end, workspace,
        strategy=strategy, risk=risk,
    )
    evaluation = attribute_engine_run(result, engine, prices, funding, spec, costs, era.start)
    if (
        int(evaluation.bars["observed"].sum()) != result.ledger.funding_observed_settlements
        or int(evaluation.bars["fallback"].sum()) != result.ledger.funding_estimated_settlements
        or not math.isclose(sum(evaluation.contribution.values()),
                            result.final_equity_usd - evaluation.initial_equity, rel_tol=0, abs_tol=1e-6)
    ):
        raise AssertionError("QC-018 symbol contribution or funding counts do not reconcile")
    evaluation.bars["net_exposure"] = [snap.net_exposure for snap in result.ledger.snapshots]
    return evaluation


def summary(evaluation, start, end):
    values = evaluation.summary(start, end)
    carry = values["funding_usd"] - values["execution_cost_usd"]
    values["carry_net_after_cost"] = carry
    if not math.isclose(values["price_pnl_usd"] + carry, values["net_pnl_usd"], rel_tol=0, abs_tol=1e-6):
        raise AssertionError("QC-018 price PnL plus carry after cost does not match net PnL")
    exposures = evaluation.bars.loc[start:end, "net_exposure"]
    values["mean_net_exposure_pct"] = 100 * float(exposures.mean())
    values["mean_abs_net_exposure_pct"] = 100 * float(exposures.abs().mean())
    return values


def correlation(x, y):
    x, y = x.align(y, join="inner")
    if len(x) < 2 or x.std() < VOL_FLOOR or y.std() < VOL_FLOOR:
        return None
    return float(x.corr(y))


def btc_beta(candidate, btc):
    x, market = candidate.align(btc, join="inner")
    return float(x.cov(market) / market.var()) if len(x) >= 2 and market.std() >= VOL_FLOOR else None


def portfolios_for(base, candidate, windows):
    returns = pd.concat({"1A": _daily(base), "candidate": _daily(candidate)}, axis=1)
    combined, weights = causal_risk_parity(returns)
    output = {}
    for name, (start, end) in windows.items():
        sample = combined.loc[start:end]
        window_weights = weights.loc[start:end]
        active_legs = weights.iloc[2:].loc[start:end].gt(0).sum(axis=1)
        baseline = _daily_metrics(returns["1A"].loc[start:end])
        mixed = _daily_metrics(sample)
        row = {
            "baseline": baseline,
            "combined": mixed,
            "single_leg_days": int(active_legs.eq(1).sum()),
            "both_active_days": int(active_legs.eq(2).sum()),
            "both_inactive_days": int(active_legs.eq(0).sum()),
            "bootstrap_days": len(sample) - len(active_legs),
            "mean_weights": window_weights.mean().to_dict(),
            "delta_return_pct_points": mixed["return_pct"] - baseline["return_pct"],
            "delta_sharpe": mixed["sharpe"] - baseline["sharpe"],
            "delta_max_drawdown_pct_points": mixed["max_drawdown_pct"] - baseline["max_drawdown_pct"],
        }
        row["improves"] = _improves(row)
        output[name] = row
    return output


def scorecard(results, diagnostics, portfolios):
    scores = {}
    for name in CANDIDATES:
        full = {era: results[era][name]["taker_1x"]["Full"] for era in ("A", "B")}
        corr = diagnostics[name]["correlation"]
        gates = {
            "P1": all(results[era][name][tier]["Full"]["sharpe"] > 0
                      for era in full for tier in ("taker_1x", "taker_2x")),
            "P2": all(corr[era] is not None and corr[era] <= 0.35 for era in full),
            "P3": all(portfolios[name][era]["improves"] for era in full),
            "P4": all(row["ann_turnover_x"] is not None and row["ann_turnover_x"] < TURNOVER_LIMIT
                      for row in full.values()) and diagnostics[name]["leave_one_out"]["sharpe"] > 0,
        }
        scores[name] = {**gates, "passed": all(gates.values())}
    return scores


def trial_metadata(strategy, era, tier, costs, spec, dataset):
    parameters = {
        key: value for key, value in vars(type(strategy)).items()
        if not key.startswith("_") and key != "name" and isinstance(value, (float, int, tuple))
    }
    if strategy.name == CANDIDATE:
        parameters["base_fingerprint"] = FINGERPRINT
    if strategy.name == TrendFilteredFunding.name:
        parameters.update(settlement_lookback_hours=24, required_settlements=3)
    return {
        "study": "QC-018", "split": SPLIT, "era": era, "strategy": strategy.name,
        "parameters": parameters, "risk": _risk(spec, strategy).model_dump(),
        "cost_tier": tier, "costs": costs.model_dump(),
        **{key: dataset[key] for key in ("symbols", "funding_source", "start_utc", "end_utc", "warmup_start_utc")},
    }


def screen(spec, eras, universes, windows, loader, work):
    """Run the fixed model and cost grid against a bounded cache loader."""
    costs = _costs(spec["costs"].model_copy(update={"funding_rate_8h_default": 0.0}))
    results, datasets, trials = {}, {}, []
    diagnostics = {name: {"correlation": {}, "btc_beta": {}, "sharpe_excluding_best_10_days": {}}
                   for name in CANDIDATES}
    portfolios = {name: {} for name in CANDIDATES}
    for key, era in eras.items():
        symbols = universes[key]
        prices, funding, coverage = loader(era, symbols)
        source = "Binance proxy" if key == "A" else "Binance historical settlements"
        dataset = {
            "venue": era.venue, "warmup_start_utc": era.warmup.isoformat(), "start_utc": era.start.isoformat(),
            "end_utc": era.end.isoformat(), "symbols": list(symbols), "funding_source": source,
            "coverage": coverage,
        }
        datasets[key] = dataset
        evaluations, results[key], configs = {}, {}, {}
        for name, factory in models(funding).items():
            print(f"QC-018 {key} {LABELS[name]} {name}", flush=True)
            results[key][name] = {}
            for tier, cost in costs.items():
                strategy = factory()
                evaluation = evaluate(prices, funding, spec, strategy, cost, era, work)
                metrics = {win: summary(evaluation, start, end) for win, (start, end) in windows[key].items()}
                results[key][name][tier] = metrics
                metadata = trial_metadata(strategy, key, tier, cost, spec, dataset)
                trials.append({"metadata": metadata, "metrics": metrics["Full"]})
                if tier == "taker_1x":
                    evaluations[name] = evaluation
                    configs[name] = metadata

        btc_close = prices[BTC_SWAP].set_index("timestamp")["close"].resample("1D").last()
        btc_returns = btc_close.pct_change(fill_method=None).dropna()
        baseline = evaluations[CANDIDATE]
        for name in CANDIDATES:
            candidate = evaluations[name]
            diagnostics[name]["correlation"][key] = correlation(_daily(baseline), _daily(candidate))
            diagnostics[name]["btc_beta"][key] = btc_beta(_daily(candidate), btc_returns)
            diagnostics[name]["sharpe_excluding_best_10_days"][key] = (
                results[key][name]["taker_1x"]["Full"]["sharpe_excluding_best_10_days"]
            )
            combo_windows = {key: windows[key]["Full"]}
            if CHOP in windows[key]:
                combo_windows[CHOP] = windows[key][CHOP]
            portfolios[name].update(portfolios_for(baseline, candidate, combo_windows))
            if key == "A":
                excluded = min(candidate.contribution, key=lambda symbol: (-candidate.contribution[symbol], symbol))
                subset = {s: frame for s, frame in prices.items() if s != excluded}
                subset_funding = {s: funding[s] for s in subset}
                strategy = models(subset_funding)[name]()
                reduced = evaluate(subset, subset_funding, spec, strategy, costs["taker_1x"], era, work)
                metrics = summary(reduced, era.start, era.end)
                diagnostics[name]["leave_one_out"] = {
                    "excluded_symbol": excluded, "excluded_net_contribution_usd": candidate.contribution[excluded],
                    "net_contribution_by_symbol_usd": candidate.contribution, **metrics,
                }
                trials.append({
                    "metadata": {**configs[name], "variant": "leave_one_out", "excluded_symbol": excluded,
                                 "symbols": sorted(subset)},
                    "metrics": metrics,
                })
    return {
        "study": "QC-018", "split": SPLIT, "frozen_1a_fingerprint": FINGERPRINT,
        "bingx_hard_cutoff_utc": BINGX_CUTOFF.isoformat(), "datasets": datasets,
        "results": results, "diagnostics": diagnostics, "portfolios": portfolios,
        "scorecard": scorecard(results, diagnostics, portfolios), "trials": trials,
        "execution_costs_bps": {
            tier: {"fee": cost.taker_fee * cost.cost_multiplier * 10_000,
                   "slippage": cost.slippage_bps * cost.cost_multiplier}
            for tier, cost in costs.items()
        },
    }


def render(report):
    lines = [
        "# QC-018 · 第二套策略二轮海选", "",
        f"BingX 缓存截止 {report['bingx_hard_cutoff_utc']}。1A 冻结指纹为 "
        f"`{report['frozen_1a_fingerprint']}`。", "",
        "沿用 QC-015 的初始资金、风控及三档成本。资金费只用已观测结算，缺失结算现金流记零并独立计数。"
        "Maker 档用于成本敏感性，评分只看 Taker。", "",
        "S2-E 以对数收益除以相同窗长的累计波动计算强弱，两侧目标各 50%，用 42 根波动率配权。"
        "实际净敞口会随死区与行情漂移，另列对 BTC 的已实现 Beta。S2-F 使用决策时间戳前严格已结算的三期资金费。"
        "S2-G 用收盘价比较前序高低通道，每个调仓点回放之间已经收盘的信号，退出后最早下一根重新入场。", "",
        "风险平价使用前 60 个 UTC 日收益，首两天各半。全部零收益或波动率低于 1e-6 的腿不占风险预算。"
        "双腿都不活跃则保留现金。组合用日收盘回撤，未计入腿间再平衡的额外成本。", "",
        *_table(["成本档", "费率 bps", "滑点 bps"], [
            [key, row["fee"], row["slippage"]] for key, row in report["execution_costs_bps"].items()
        ]),
    ]
    columns = {
        "return_pct": "收益 %", "cagr_pct": "CAGR %", "sharpe": "Sharpe", "max_drawdown_pct": "MaxDD %",
        "ann_turnover_x": "年换手", "net_pnl_usd": "净损益 USD", "price_pnl_usd": "价格损益 USD",
        "long_price_pnl_usd": "多头 USD", "short_price_pnl_usd": "空头 USD", "funding_usd": "资金费 USD",
        "execution_cost_usd": "执行成本 USD", "carry_net_after_cost": "扣成本后 Carry USD",
        "sharpe_excluding_best_10_days": "剔最佳10日 Sharpe",
        "mean_abs_net_exposure_pct": "平均绝对净敞口 %",
    }
    for era, dataset in report["datasets"].items():
        lines.extend(["", f"## 时代 {era} · {dataset['venue']}", "",
                      f"{dataset['start_utc']} 至 {dataset['end_utc']}。资金费来源为 {dataset['funding_source']}。", ""])
        lines.extend(_table(["模型", "成本", "窗口", *columns.values()], [
            [LABELS[name], cost, window, *(row[k] for k in columns)]
            for name, costs in report["results"][era].items()
            for cost, windows in costs.items() for window, row in windows.items()
        ]))
    lines.extend(["", "## 正交性与时代 A 留一币", ""])
    lines.extend(_table(["候选", "与 1A 相关 A", "与 1A 相关 B", "BTC Beta A", "BTC Beta B", "剔除币",
                         "剔除币净贡献 USD", "重跑净损益 USD", "重跑 Sharpe"], [
        [LABELS[name], row["correlation"]["A"], row["correlation"]["B"], row["btc_beta"]["A"], row["btc_beta"]["B"],
         row["leave_one_out"]["excluded_symbol"], row["leave_one_out"]["excluded_net_contribution_usd"],
         row["leave_one_out"]["net_pnl_usd"], row["leave_one_out"]["sharpe"]]
        for name, row in report["diagnostics"].items()
    ]))
    lines.extend(["", "## 1A 加候选的因果风险平价 · Taker 1×", ""])
    lines.extend(_table(["候选", "窗口", "收益差 pp", "1A Sharpe", "组合 Sharpe", "1A 回撤 %",
                         "组合回撤 %", "单腿日", "双腿日", "现金日", "启动日", "均值权重 1A", "均值候选权重"], [
        [LABELS[name], window, row["delta_return_pct_points"], row["baseline"]["sharpe"], row["combined"]["sharpe"],
         row["baseline"]["max_drawdown_pct"], row["combined"]["max_drawdown_pct"], row["single_leg_days"],
         row["both_active_days"], row["both_inactive_days"], row["bootstrap_days"],
         row["mean_weights"]["1A"], row["mean_weights"]["candidate"]]
        for name, windows in report["portfolios"].items() for window, row in windows.items()
    ]))
    lines.extend([
        "", "## P1–P4 淘汰评分卡", "",
        "- P1 要求双时代的 Taker 1×、2× Sharpe 为正。",
        "- P2 要求双时代与 1A 的日收益相关性 ≤ 0.35。",
        "- P3 要求双时代全窗口组合均提高 Sharpe，或降低回撤且保留至少 95% 的 1A Sharpe。"
        "2023 H1 Chop 单列诊断。",
        "- P4 要求双时代 Taker 1× 年换手均 < 60×，且时代 A 剔除最大净贡献币后 Sharpe 为正。", "",
    ])
    lines.extend(_table(["候选", "P1", "P2", "P3", "P4", "通过"], [
        [LABELS[name], *(row[key] for key in ("P1", "P2", "P3", "P4", "passed"))]
        for name, row in report["scorecard"].items()
    ]))
    passed = [LABELS[name] for name, row in report["scorecard"].items() if row["passed"]]
    lines.extend(["", ("晋级候选为 " + "、".join(passed) + "。") if passed else "本轮没有候选同时通过四项门槛。", ""])
    return "\n".join(lines)


def run_strategy2_wave2(workspace_root=Path(".")):
    spec, history = _registered_config(
        workspace_root / "configs/universe.yaml", workspace_root / "configs/research_freeze.yaml",
    )
    with TemporaryDirectory() as directory:
        return screen(
            spec, {"A": ERA_A, "B": ERA_B}, {"A": tuple(spec["symbols"]), "B": history}, WINDOWS,
            lambda era, symbols: _load_era(workspace_root / "data", era, symbols), Path(directory),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, default=Path("."))
    args = parser.parse_args()
    report_dir = args.workspace_root / "reports"
    outputs = (report_dir / "strategy2_wave2.json", report_dir / "strategy2_wave2.md")
    if any(output.exists() for output in outputs):
        parser.error("QC-018 report already exists")
    study = run_strategy2_wave2(args.workspace_root)
    content = (json.dumps(study, ensure_ascii=False, indent=2, allow_nan=False) + "\n", render(study))
    for output, value in zip(outputs, content, strict=True):
        with output.open("x", encoding="utf-8") as file:
            file.write(value)
    print("QC-018 finished", flush=True)


if __name__ == "__main__":
    main()
