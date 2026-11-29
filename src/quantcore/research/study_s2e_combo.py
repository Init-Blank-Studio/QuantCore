"""QC-020 S2-E robustness and single-account target netting on bounded local data."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from quantcore.research.live_readiness_1a import (
    MAINTENANCE, MICROSTRUCTURE_FILE, DelayedEngine, _cost_cases, _daily_equity,
    _registered_config, _run, worst_wick,
)
from quantcore.research.small_capital_1a import SmallCapitalBroker
from quantcore.research.strategy2_bakeoff import ERA_A, ERA_B, _load_era
from quantcore.research.strategy2_wave2 import SlowXsecDispersion, WINDOWS
from quantcore.research.strategy_bakeoff import _table
from quantcore.research.validate_1a import BAR, FINGERPRINT, _performance
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy

GRID = tuple(product((18, 24, 36), ((60, 120), (84, 180), (120, 240)), (0.06, 0.08, 0.10)))
BASE_POINT = (24, (84, 180), 0.06)
FAST_CADENCE = 6
SLOW_CADENCE = 24
GROSS_CAP = 1.20
SYMBOL_CAP = 0.30
L2_CAPITALS = (300, 500)
MODELS = {
    "solo_1a": (MultiSpeedTSMOMStrategy, False),
    "solo_s2d": (CovVolTargetTSMOMStrategy, False),
    "combo_1a_s2e_60_40": (MultiSpeedTSMOMStrategy, True),
    "combo_s2d_s2e_60_40": (CovVolTargetTSMOMStrategy, True),
}


class GridS2E(SlowXsecDispersion):
    def __init__(self, point=BASE_POINT):
        self.rebalance_every_n_bars, self.score_windows, self.deadband = point
        self.backtest_history_bars = max(self.score_windows) + 1


def net_targets(fast, slow, fast_share):
    symbols = sorted(fast.keys() | slow.keys())
    return {symbol: fast_share * fast.get(symbol, 0.0) + (1 - fast_share) * slow.get(symbol, 0.0)
            for symbol in symbols}


def cancel_turnover(previous, current):
    """One-way target-weight turnover offset by opposite sleeve changes, before constraints."""
    names = set().union(*(leg.keys() for leg in (*previous, *current)))
    gross = net = 0.0
    for symbol in sorted(names):
        changes = [new.get(symbol, 0.0) - old.get(symbol, 0.0)
                   for old, new in zip(previous, current, strict=True)]
        gross += sum(map(abs, changes))
        net += abs(sum(changes))
    return gross, net


class NettingPortfolioAllocator(BaseStrategy):
    name = "qc020_netting_portfolio"
    rebalance_every_n_bars = FAST_CADENCE

    def __init__(self, fast, slow=None):
        self.fast, self.slow = fast, slow
        self.fast_share = 0.60 if slow is not None else 1.0
        self.backtest_history_bars = max(fast.backtest_history_bars, slow.backtest_history_bars if slow else 0)
        self.slow_targets = {}
        self.reference_ts = None
        self.slow_bucket = None
        self.last_legs = ({}, {})
        self.cancellation = []

    def compute_targets(self, history, bar_ts):
        if self.reference_ts is None:
            self.reference_ts = bar_ts
        bars_elapsed = (bar_ts - self.reference_ts) // BAR
        bucket = bars_elapsed // SLOW_CADENCE
        if self.slow is not None and bucket != self.slow_bucket:
            self.slow_targets = self.slow.compute_targets(history, bar_ts)
            self.slow_bucket = bucket
        fast_targets = self.fast.compute_targets(history, bar_ts)
        if self.slow is not None:
            legs = (
                {symbol: self.fast_share * value for symbol, value in fast_targets.items()},
                {symbol: (1 - self.fast_share) * value for symbol, value in self.slow_targets.items()},
            )
            self.cancellation.append((bar_ts, *cancel_turnover(self.last_legs, legs)))
            self.last_legs = legs
        return net_targets(fast_targets, self.slow_targets, self.fast_share)


class HistoricalL2Broker(SmallCapitalBroker):
    """Scale recorded depth by USD size, with explicit fallback for unmapped historical names."""

    def __init__(self, costs, rules):
        super().__init__(costs, rules, dynamic=True, use_l2=True, allow_unknown_rules=True)
        self.fallback_orders = Counter()

    def submit_order(self, intent, ledger, execution_price):
        if intent.symbol in self.rules:
            return super().submit_order(intent, ledger, execution_price)
        self.use_l2 = False
        try:
            result = super().submit_order(intent, ledger, execution_price)
            if result is not None:
                self.fallback_orders[intent.symbol] += 1
            return result
        finally:
            self.use_l2 = True


@dataclass
class Account:
    initial: float
    equity: pd.Series
    daily: pd.Series
    fills: pd.DataFrame
    snapshots: list
    broker: HistoricalL2Broker | None


def risk_for(spec, strategy, capital, *, common_caps=False, l2=False):
    updates = {
        "initial_capital_usd": capital,
        "rebalance_every_n_bars": strategy.rebalance_every_n_bars,
    }
    if isinstance(strategy, GridS2E):
        updates.update(
            max_single_asset_weight=SYMBOL_CAP if common_caps else strategy.max_weight,
            max_gross_exposure=strategy.max_gross,
            rebalance_deadband_weight=strategy.deadband,
        )
    if isinstance(strategy, NettingPortfolioAllocator):
        updates.update(max_single_asset_weight=SYMBOL_CAP, max_gross_exposure=GROSS_CAP)
    if l2:
        updates["min_order_notional_usd"] = 0  # QC-013 mode_a sizing lives in the broker.
    return spec["risk"].model_copy(update=updates)


def replay(prices, funding, spec, strategy, costs, era, work, *, capital=None, rules=None, delay=False,
           common_caps=False):
    capital = spec["risk"].initial_capital_usd if capital is None else capital
    risk = risk_for(spec, strategy, capital, common_caps=common_caps, l2=rules is not None)
    broker = HistoricalL2Broker(costs, rules) if rules is not None else None
    engine_args = {"engine_type": DelayedEngine} if delay else {}
    result, _ = _run(prices, funding, spec, costs, era.start, era.end, work,
                     strategy=strategy, risk=risk, broker=broker, **engine_args)
    equity, daily = _daily_equity(result, capital)
    fills = pd.DataFrame(
        [(pd.Timestamp(fill.timestamp), fill.qty * fill.decision_price,
          fill.fee_usd + fill.qty * abs(fill.fill_price - fill.decision_price))
         for fill in result.ledger.fills],
        columns=("timestamp", "notional", "execution_cost"),
    ).astype({"timestamp": "datetime64[ns, UTC]"}).set_index("timestamp")
    return Account(capital, equity, daily, fills, result.ledger.snapshots, broker)


def account_stats(initial, equity, daily, fills, start, end):
    marks = equity.loc[start:end]
    prior = equity.loc[:start - pd.Timedelta(nanoseconds=1)]
    capital = float(prior.iloc[-1]) if len(prior) else initial
    executed = fills.loc[(fills.index >= start) & (fills.index <= end)]
    notional = float(executed["notional"].sum())
    average = float(marks.mean())
    return {
        **_performance(daily.loc[start:end], marks, capital),
        "fills": len(executed), "notional_traded_usd": notional,
        "execution_cost_usd": float(executed["execution_cost"].sum()),
        "ann_turnover_x": 365 * notional / (len(daily.loc[start:end]) * average) if average > 0 else None,
    }


def stats(account, start, end):
    return account_stats(account.initial, account.equity, account.daily, account.fills, start, end)


def wick_prices(prices):
    return {
        symbol: {ts: (opening, low, high) for ts, opening, low, high in
                 frame[["timestamp", "open", "low", "high"]].itertuples(index=False, name=None)}
        for symbol, frame in prices.items()
    }


def audit_wicks(account, bars, start, end):
    prior = account.equity.loc[:start - pd.Timedelta(nanoseconds=1)]
    peak = float(prior.iloc[-1]) if len(prior) else account.initial
    exposed = missing = breaches = 0
    worst_margin = worst_drawdown = None
    for snap in account.snapshots:
        ts = pd.Timestamp(snap.timestamp)
        if ts < start or ts > end:
            continue
        if snap.positions:
            candles = {symbol: bars[symbol][ts] for symbol in snap.positions if ts in bars[symbol]}
            wick = worst_wick(snap.cash_usd, snap.positions, candles, peak)
            if wick is None:
                missing += 1
            else:
                exposed += 1
                breaches += int(wick["liquidation"])
                margin = wick["min_margin_ratio"]
                drawdown = wick["worst_intraday_dd_pct"]
                if margin is not None and (worst_margin is None or margin < worst_margin["min_margin_ratio"]):
                    worst_margin = {"timestamp_utc": ts.isoformat(), **wick}
                if drawdown is not None and (worst_drawdown is None or drawdown > worst_drawdown):
                    worst_drawdown = drawdown
        peak = max(peak, snap.equity_usd)
    return {
        "audited_position_bars": exposed, "missing_position_bars": missing,
        "simulated_liquidation_count": breaches,
        "min_margin_ratio": worst_margin["min_margin_ratio"] if worst_margin else None,
        "worst_intraday_dd_pct": worst_drawdown, "worst_margin_bar": worst_margin,
    }


def grid_record(point, values):
    cadence, pair, deadband = point
    return {"rebalance_every_n_bars": cadence, "lookback_pair": pair, "rebalance_deadband_weight": deadband,
            **values}


def distribution(values):
    return {"min": min(values), "median": float(np.median(values)), "max": max(values)}


def summarize_grid(rows):
    return {
        tier: {
            cadence: {
                "sharpe": distribution([row[tier]["sharpe"] for row in group]),
                "ann_turnover_x": distribution([row[tier]["ann_turnover_x"] for row in group]),
                "positive_sharpe_pct": 100 * sum(row[tier]["sharpe"] > 0 for row in group) / len(group),
                "points_below_45x": sum(row[tier]["ann_turnover_x"] < 45 for row in group),
                "points_positive_and_below_45x": sum(
                    row[tier]["sharpe"] > 0 and row[tier]["ann_turnover_x"] < 45 for row in group
                ),
                "points": len(group),
            }
            for cadence, group in (
                ("all", rows), ("36", [row for row in rows if row["rebalance_every_n_bars"] == 36]),
            )
        }
        for tier in ("taker_1x", "taker_2x")
    }


def run_s2e(prices, funding, spec, costs, era, windows, work, bars, points):
    grid = []
    base = {}
    for point in points:
        values = {}
        for tier, cost in costs.items():
            account = replay(prices, funding, spec, GridS2E(point), cost, era, work)
            values[tier] = stats(account, era.start, era.end)
            if point == BASE_POINT:
                delayed = replay(prices, funding, spec, GridS2E(point), cost, era, work, delay=True)
                delayed_stats = stats(delayed, era.start, era.end)
                base[tier] = {
                    "normal": {window: stats(account, start, end) for window, (start, end) in windows.items()},
                    "delay_4h": delayed_stats,
                    "delay_sharpe_delta": delayed_stats["sharpe"] - values[tier]["sharpe"],
                    "delay_return_delta_pct_points": delayed_stats["return_pct"] - values[tier]["return_pct"],
                    "wicks": {window: audit_wicks(account, bars, start, end)
                              for window, (start, end) in windows.items()},
                }
        grid.append(grid_record(point, values))
    leave_one = {}
    for excluded in sorted(prices):
        subset = {symbol: frame for symbol, frame in prices.items() if symbol != excluded}
        rates = {symbol: funding[symbol] for symbol in subset}
        leave_one[excluded] = {}
        for tier, cost in costs.items():
            account = replay(subset, rates, spec, GridS2E(), cost, era, work)
            leave_one[excluded][tier] = {
                **stats(account, era.start, era.end), "wick": audit_wicks(account, bars, era.start, era.end),
            }
    return {"grid": grid, "distribution": summarize_grid(grid), "base": base, "leave_one_out": leave_one}


def independent_stats(fast, slow, start, end):
    equity = fast.equity + slow.equity
    capital = fast.initial + slow.initial
    daily = equity.resample("1D").last()
    returns = daily / daily.shift(1, fill_value=capital) - 1
    fills = pd.concat([fast.fills, slow.fills], ignore_index=False)
    return account_stats(capital, equity, returns, fills, start, end)


def cancellations(allocator, start, end):
    # A target calculated at close is ordinarily eligible at the next 4H open.
    gross = net = 0.0
    for stamp, gross_delta, net_delta in allocator.cancellation:
        if start <= stamp + BAR <= end:
            gross += gross_delta
            net += net_delta
    return {
        "standalone_target_turnover_weights": gross, "net_target_turnover_weights": net,
        "target_turnover_cancelled_pct": 100 * (gross - net) / gross if gross else None,
    }


def separate_controls(prices, funding, spec, costs, era, work, *, capital, rules=None):
    slow = replay(prices, funding, spec, GridS2E(), costs, era, work,
                  capital=0.40 * capital, rules=rules, common_caps=True)
    fast = {factory: replay(prices, funding, spec, NettingPortfolioAllocator(factory()), costs, era, work,
                            capital=0.60 * capital, rules=rules)
            for factory, combo in MODELS.values() if combo}
    return fast, slow


def separate_wick(fast_audit, slow_audit):
    margins = [row["min_margin_ratio"] for row in (fast_audit, slow_audit) if row["min_margin_ratio"] is not None]
    return {
        "fast": fast_audit, "slow": slow_audit,
        "min_margin_ratio": min(margins, default=None),
        "simulated_liquidation_count": (fast_audit["simulated_liquidation_count"]
                                        + slow_audit["simulated_liquidation_count"]),
    }


def account_run(prices, funding, spec, costs, era, windows, work, bars, *, capital, rules=None):
    results = {}
    fast_control, slow_control = separate_controls(prices, funding, spec, costs, era, work,
                                                   capital=capital, rules=rules)
    slow_wicks = {window: audit_wicks(slow_control, bars, start, end)
                  for window, (start, end) in windows.items()}
    for name, (factory, combo) in MODELS.items():
        allocator = NettingPortfolioAllocator(factory(), GridS2E() if combo else None)
        account = replay(prices, funding, spec, allocator, costs, era, work, capital=capital, rules=rules)
        rows = {
            window: {**stats(account, start, end), "wick": audit_wicks(account, bars, start, end)}
            for window, (start, end) in windows.items()
        }
        results[name] = {"single_account": rows}
        if account.broker is not None:
            results[name]["l2"] = {
                "filled_without_snapshot": dict(account.broker.fallback_orders),
                "rejections": dict(Counter(row["reason"] for row in account.broker.attempts if row["reason"])),
            }
        if combo:
            fast = fast_control[factory]
            independent = {}
            for window, (start, end) in windows.items():
                separate = independent_stats(fast, slow_control, start, end)
                single = rows[window]
                independent[window] = {
                    **separate,
                    "wick": separate_wick(audit_wicks(fast, bars, start, end), slow_wicks[window]),
                    "independent_minus_netted_turnover_x": separate["ann_turnover_x"] - single["ann_turnover_x"],
                    "independent_minus_netted_execution_cost_usd": (
                        separate["execution_cost_usd"] - single["execution_cost_usd"]
                    ),
                    "independent_minus_netted_notional_usd": (
                        separate["notional_traded_usd"] - single["notional_traded_usd"]
                    ),
                    "single_minus_independent_sharpe": single["sharpe"] - separate["sharpe"],
                    "single_minus_independent_maxdd_pp": single["max_drawdown_pct"] - separate["max_drawdown_pct"],
                    **cancellations(allocator, start, end),
                }
            results[name]["independent_accounts"] = independent
    return results


def study(spec, eras, universes, windows, loader, rules, work, *, points=GRID, l2_capitals=L2_CAPITALS):
    costs = _cost_cases(spec)
    costs = {tier: cost.model_copy(update={"funding_rate_8h_default": 0.0}) for tier, cost in costs.items()}
    datasets, s2e, accounts = {}, {}, {}
    for key, era in eras.items():
        symbols = universes[key]
        prices, funding, coverage = loader(era, symbols)
        bars = wick_prices(prices)
        datasets[key] = {
            "venue": era.venue, "start_utc": era.start.isoformat(), "end_utc": era.end.isoformat(),
            "warmup_start_utc": era.warmup.isoformat(), "symbols": list(symbols), "coverage": coverage,
            "symbols_without_bingx_l2_rules": sorted(set(symbols) - rules.keys()),
        }
        print(f"QC-020 {key} S2-E grid and leave-one-out", flush=True)
        s2e[key] = run_s2e(prices, funding, spec, costs, era, windows[key], work, bars, points)
        print(f"QC-020 {key} netting and independent accounts", flush=True)
        capital = spec["risk"].initial_capital_usd
        accounts[key] = {
            tier: account_run(prices, funding, spec, cost, era, windows[key], work, bars, capital=capital)
            for tier, cost in costs.items()
        }
        for amount in l2_capitals:
            accounts[key][f"mode_a_l2_{amount}"] = account_run(
                prices, funding, spec, costs["taker_1x"], era, windows[key], work, bars,
                capital=amount, rules=rules,
            )
    return {
        "study": "QC-020", "frozen_1a_fingerprint": FINGERPRINT,
        "bingx_hard_cutoff_utc": ERA_A.end.isoformat(), "maintenance_margin_ratio": MAINTENANCE,
        "datasets": datasets, "s2e": s2e, "accounts": accounts,
    }


def fmt(wick):
    margin = wick["min_margin_ratio"]
    return margin * 100 if margin is not None else None


def render(report):
    lines = [
        "# QC-020 · S2-E 深度体检与双引擎净额合流", "",
        "只使用本地 4H 行情与已结算 Binance 资金费。BingX 读入截止 2025-05-31T23:59:59Z，"
        "由 Parquet 谓词与二次校验共同限制。缺报资金费现金流计零。", "",
        "组合按固定 60/40 合并目标后共用一个账户和风控。单币上限 0.30、总敞口上限 1.20。"
        "快腿每 6 根更新；慢腿每 24 根更新目标，其间保持目标，主账户仍可因价格和权益变化调整持仓。"
        "独立对照将初始本金拆为 60/40，各腿按自己的周期、各自权益与风控交易，期间无资金划转。"
        "实际换手差包含死区、限额和权益路径差异。目标轧差比例只衡量同一目标更新时相反变动抵消的份额，"
        "计算在限额、仓位和数量约束之前。", "",
        "插针按当根开盘成交后的持仓，把多头同时记到最低、空头同时记到最高，权益/总名义 ≤ 2% 记一根触线。"
        "这是保守标记审计，模型在触线后继续回放。独立账户各算保证金，表中取较低保证金率、累加触线根数。缺行情的持仓根数列在 JSON。", "",
        f"小本金两档重放采用 {report.get('l2_snapshot_utc', '测试夹具')} 的 BingX 深度、数量步长和最小下单约束，"
        "按逐笔美元名义重算快照 L2 冲击。历史未映射合约按 7 USD 策略门槛与固定 Taker 1× 滑点回退，"
        "快照用于执行敏感度分析，历史逐时深度缺失。", "",
    ]
    for era, dataset in report["datasets"].items():
        s2e = report["s2e"][era]
        cases = report["accounts"][era]
        lines.extend(["", f"## 时代 {era} · {dataset['venue']}", "",
                      f"{dataset['start_utc']} 至 {dataset['end_utc']}。"
                      f"缺 BingX L2 规格的币种 {'、'.join(dataset['symbols_without_bingx_l2_rules']) or '无'}。", "",
                      "### 参数高原与 36-bar 降换手", ""])
        headers = ["成本", "组", "点数", "Sharpe 最小/中位/最大", "正 Sharpe %", "换手最小/中位/最大",
                   "<45× 点数", "正 Sharpe 且 <45×"]
        lines.extend(_table(headers, [
            [tier, group, row["points"],
             " / ".join(f"{row['sharpe'][k]:.2f}" for k in ("min", "median", "max")),
             row["positive_sharpe_pct"],
             " / ".join(f"{row['ann_turnover_x'][k]:.2f}" for k in ("min", "median", "max")),
             row["points_below_45x"], row["points_positive_and_below_45x"]]
            for tier, groups in s2e["distribution"].items() for group, row in groups.items()
        ]))
        lines.extend(["", "### 基准延迟与插针", ""])
        lines.extend(_table(["成本", "原 Sharpe", "延迟 Sharpe", "收益差 pp", "最低保证金 %",
                             "最坏盘中回撤 %", "触线根数"], [
            [tier, row["normal"]["Full"]["sharpe"], row["delay_4h"]["sharpe"],
             row["delay_return_delta_pct_points"], fmt(row["wicks"]["Full"]),
             row["wicks"]["Full"]["worst_intraday_dd_pct"], row["wicks"]["Full"]["simulated_liquidation_count"]]
            for tier, row in s2e["base"].items()
        ]))
        lines.extend(["", "### 逐币重跑", ""])
        lines.extend(_table(["剔除合约", "成本", "收益 %", "Sharpe", "换手 ×", "最低保证金 %",
                             "最坏盘中回撤 %", "触线根数"], [
            [symbol, tier, row["return_pct"], row["sharpe"], row["ann_turnover_x"], fmt(row["wick"]),
             row["wick"]["worst_intraday_dd_pct"], row["wick"]["simulated_liquidation_count"]]
            for symbol, costs in s2e["leave_one_out"].items() for tier, row in costs.items()
        ]))
        lines.extend(["", "### 单账户与独立账户对照", ""])
        lines.extend(_table(["执行", "账户", "窗口", "收益 %", "Sharpe", "MaxDD %", "换手 ×",
                             "最低保证金 %", "触线根数", "独立减合流换手 ×", "独立减合流成本 USD",
                             "目标变动抵消 %"], [
            [tier, model, window, row["return_pct"], row["sharpe"], row["max_drawdown_pct"],
             row["ann_turnover_x"], fmt(row["wick"]), row["wick"]["simulated_liquidation_count"],
             result.get("independent_accounts", {}).get(window, {}).get("independent_minus_netted_turnover_x"),
             result.get("independent_accounts", {}).get(window, {}).get("independent_minus_netted_execution_cost_usd"),
             result.get("independent_accounts", {}).get(window, {}).get("target_turnover_cancelled_pct")]
            for tier, models in cases.items() for model, result in models.items()
            for window, row in result["single_account"].items()
        ]))
        lines.extend(["", "独立账户本体", ""])
        lines.extend(_table(["执行", "组合", "窗口", "收益 %", "Sharpe", "MaxDD %", "换手 ×", "成本 USD",
                             "较低保证金 %", "触线账户根数"], [
            [tier, model, window, row["return_pct"], row["sharpe"], row["max_drawdown_pct"],
             row["ann_turnover_x"], row["execution_cost_usd"], fmt(row["wick"]),
             row["wick"]["simulated_liquidation_count"]]
            for tier, models in cases.items() for model, result in models.items()
            for window, row in result.get("independent_accounts", {}).items()
        ]))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.workspace_root
    out = root / "reports"
    paths = (out / "study_s2e_combo.json", out / "study_s2e_combo.md")
    if any(path.exists() for path in paths):
        parser.error("QC-020 report already exists")
    spec, historical = _registered_config(root / "configs/universe.yaml", root / "configs/research_freeze.yaml")
    top = tuple(spec["symbols"])
    snapshot = json.loads((out / MICROSTRUCTURE_FILE).read_text(encoding="utf-8"))
    rules = snapshot["symbols"]
    if missing := sorted(set(top) - rules.keys()):
        raise ValueError(f"Incomplete BingX L2 snapshot: {missing}")
    with TemporaryDirectory() as directory:
        report = study(
            spec, {"A": ERA_A, "B": ERA_B}, {"A": top, "B": historical}, WINDOWS,
            lambda era, symbols: _load_era(root / "data", era, symbols),
            rules, Path(directory),
        )
    report["l2_snapshot_utc"] = snapshot["captured_at_utc"]
    contents = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", render(report))
    for path, content in zip(paths, contents, strict=True):
        with path.open("x", encoding="utf-8") as handle:
            handle.write(content)
    print("QC-020 finished", flush=True)


if __name__ == "__main__":
    main()
