"""QC-039 offline cost-aware portfolio construction, HRP and RMT."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import json
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

# This replay runs independent small linear-algebra jobs in separate processes.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import Bounds, LinearConstraint, minimize
from scipy.spatial.distance import squareform

from quantcore.analytics.metrics import configuration_hash
from quantcore.engine.runner import PortfolioEngine
from quantcore.research.live_readiness_1a import _run
from quantcore.research.study_s2e_combo import wick_prices
from quantcore.research.validate_1a import frozen_specs
from quantcore.research.wave3_oi_basis import COST_BPS, DerivativeStrategy
from quantcore.research.wave3_oi_fullhist import BlendedS2D
from quantcore.research.wave3_oi_physical import LEVERAGE, MAINTENANCE, PhysicalBroker, wick_audit
from quantcore.research.wave4_kelly_frontier import (
    BAR, BARS_PER_YEAR, LAST, MODELS, START, MemoizedTargets, equity_returns,
    load_contract_rules, load_inputs,
)
from quantcore.research.wave4_pbo_risk_math import REGIMES, metrics_for_window
from quantcore.risk.manager import RiskManager
from quantcore.strategies._strategy2_weights import recent_bars
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy

BASE = "frozen_90"
L1_PENALTIES = {"P1_L1_1x": 1, "P1_L1_2x": 2}
METHODS = (BASE, *L1_PENALTIES, "P2_HRP", "P3_RMT")
TARGET_VOL = 0.25
LAMBDA = 1.0 / TARGET_VOL**2
LOOKBACK = 90
MAX_WEIGHT = 0.30
MAX_GROSS = 1.20
EPS = 1e-10
SOURCES = {
    "Gârleanu–Pedersen": "https://w4.stern.nyu.edu/facdir/lpederse/papers/DynamicTrading.pdf",
    "Boyd 等凸交易": "https://www.web.stanford.edu/~boyd/papers/port_opt_bound.html",
    "López de Prado HRP": "https://doi.org/10.3905/jpm.2016.42.4.059",
    "Laloux 等相关性去噪": "https://arxiv.org/abs/cond-mat/9810255",
}


@lru_cache(maxsize=12)
def _linear_limits(n):
    eye, zero = np.eye(n), np.zeros((n, n))
    gross = np.r_[np.zeros(2 * n), np.ones(n)]
    matrix = np.vstack((np.c_[eye, -eye, zero], np.c_[-eye, -eye, zero],
                        np.c_[eye, zero, -eye], np.c_[-eye, zero, -eye], gross))
    lo = np.r_[np.full(n, -MAX_WEIGHT), np.zeros(2 * n)]
    hi = np.r_[np.full(n, MAX_WEIGHT), np.full(n, np.inf), np.full(n, MAX_WEIGHT)]
    return matrix, Bounds(lo, hi)


def solve_cost_qp(signal, covariance, previous, penalty, *, risk_aversion=LAMBDA):
    """Solve the stated convex problem with two absolute-value epigraphs."""
    signal, covariance, previous = (np.asarray(x, dtype=float) for x in (signal, covariance, previous))
    n = len(signal)
    if n == 0:
        return signal.copy()
    matrix, bounds = _linear_limits(n)
    upper = np.r_[previous, -previous, np.zeros(2 * n), MAX_GROSS]

    def value(x):
        weights = x[:n]
        return .5 * risk_aversion * (weights @ covariance @ weights) - signal @ weights + penalty @ x[n:2*n]

    def gradient(x):
        return np.r_[risk_aversion * (covariance @ x[:n]) - signal, penalty, np.zeros(n)]

    penalty = np.broadcast_to(np.asarray(penalty, dtype=float), (n,))
    feasible = np.clip(previous, -MAX_WEIGHT, MAX_WEIGHT)
    gross = np.abs(feasible).sum()
    if gross > MAX_GROSS:
        feasible *= MAX_GROSS / gross
    linear = LinearConstraint(matrix, -np.inf, upper)
    last_error = "no feasible solution"
    for guess in (feasible, np.zeros(n)):
        x0 = np.r_[guess, np.abs(guess - previous), np.abs(guess)]
        fit = minimize(value, x0, jac=gradient, bounds=bounds, constraints=linear, method="SLSQP",
                       options={"ftol": 1e-10, "maxiter": 140})
        weights = fit.x[:n]
        if (fit.success and np.isfinite(weights).all()
                and np.max(np.abs(weights)) <= MAX_WEIGHT + 1e-8
                and np.abs(weights).sum() <= MAX_GROSS + 1e-8
                and np.max(matrix @ fit.x - upper) <= 1e-8):
            return np.where(np.abs(weights) <= EPS, 0.0, weights)
        last_error = str(fit.message)
    raise RuntimeError(f"QC-039 convex optimizer failed: {last_error}")


def cluster_hrp(covariance):
    n = len(covariance)
    if n <= 1:
        return np.ones(n)
    sigma = np.sqrt(np.diag(covariance))
    corr = np.clip(covariance / np.outer(sigma, sigma), -1.0, 1.0)
    distance = np.sqrt(np.maximum(0.0, (1.0 - corr) * .5))
    np.fill_diagonal(distance, 0.0)
    order = leaves_list(linkage(squareform(distance, checks=False), method="single"))
    weights = np.ones(n)

    def variance(indices):
        sub = covariance[np.ix_(indices, indices)]
        inverse = 1 / np.diag(sub)
        local = inverse / inverse.sum()
        return float(local @ sub @ local)

    pending = [order]
    while pending:
        group = pending.pop()
        if len(group) < 2:
            continue
        left, right = np.split(group, [len(group) // 2])
        vl, vr = variance(left), variance(right)
        fraction = vr / (vl + vr) if vl + vr > EPS else .5
        weights[left] *= fraction
        weights[right] *= 1 - fraction
        pending.extend((left, right))
    return weights / weights.sum()


def denoise_correlation(correlation, observations):
    """Replace the MP noise band by its mean eigenvalue and restore unit diagonal."""
    eigenvalues, vectors = np.linalg.eigh(correlation)
    upper = (1 + np.sqrt(len(correlation) / observations)) ** 2
    mask = eigenvalues <= upper
    if mask.any():
        eigenvalues[mask] = eigenvalues[mask].mean()
    estimate = (vectors * np.maximum(eigenvalues, EPS)) @ vectors.T
    sigma = np.sqrt(np.diag(estimate))
    normalized = estimate / np.outer(sigma, sigma)
    return (normalized + normalized.T) * 0.5


def _window_returns(history, stamp):
    output = {}
    for symbol in sorted(history):
        prices = recent_bars(history[symbol], stamp, LOOKBACK + 1, "close")
        if prices is not None:
            close, = prices
            series = close[1:] / close[:-1] - 1
            if np.isfinite(series).all() and series.std() > EPS:
                output[symbol] = series
    return output


class CausalCovariance:
    def __init__(self):
        self.cache = {}

    def read(self, history, stamp):
        if stamp not in self.cache:
            rows = _window_returns(history, stamp)
            names = tuple(rows)
            raw = np.atleast_2d(np.cov(list(rows.values()), ddof=1)) if names else np.empty((0, 0))
            self.cache[stamp] = (names, raw)
        return self.cache[stamp]


def vol_scaled(weights, covariance):
    gross = np.abs(weights).sum()
    if gross <= EPS:
        return weights
    projected = np.sqrt(max(0.0, float(weights @ covariance @ weights)) * BARS_PER_YEAR)
    scale = min(1.50, MAX_WEIGHT / np.abs(weights).max(), MAX_GROSS / gross)
    if projected > EPS:
        scale = min(scale, TARGET_VOL / projected)
    return weights * scale


class HRPTargets(BaseStrategy):
    def __init__(self, source, cov):
        self.source = source
        self.cov = cov
        self.backtest_history_bars = source.backtest_history_bars

    def compute_targets(self, history, stamp):
        frozen = self.source.compute_targets(history, stamp)
        names, covariance = self.cov.read(history, stamp)
        active = [i for i, symbol in enumerate(names) if abs(frozen.get(symbol, 0.0)) > EPS]
        if not active:
            return dict.fromkeys(frozen, 0.0)
        if any(abs(w) > EPS and symbol not in names for symbol, w in frozen.items()):
            return frozen
        sample = covariance[np.ix_(active, active)]
        symbols = [names[i] for i in active]
        signs = np.sign([frozen[s] for s in symbols])
        weights = vol_scaled(signs * cluster_hrp(sample), sample)
        return dict.fromkeys(frozen, 0.0) | dict(zip(symbols, weights.tolist(), strict=True))


class RMTCore(BaseStrategy):
    backtest_history_bars = CovVolTargetTSMOMStrategy.backtest_history_bars

    def __init__(self, base, cov):
        self.base = base
        self.cov = cov

    def compute_targets(self, history, stamp):
        frozen = self.base.compute_targets(history, stamp)
        names, covariance = self.cov.read(history, stamp)
        if not names or any(abs(w) > EPS and s not in names for s, w in frozen.items()):
            return dict.fromkeys(frozen, 0.0)
        sigma = np.sqrt(np.diag(covariance))
        corr = covariance / np.outer(sigma, sigma)
        estimate = denoise_correlation(corr, LOOKBACK) * np.outer(sigma, sigma)
        weights = vol_scaled(np.array([frozen.get(s, 0.0) for s in names]), estimate)
        return dict.fromkeys(frozen, 0.0) | dict(zip(names, weights.tolist(), strict=True))


class L1Signals(BaseStrategy):
    def __init__(self, source, cov, penalties):
        self.source = source
        self.cov = cov
        self.penalties = penalties
        self.last = None
        self.backtest_history_bars = source.backtest_history_bars

    def compute_targets(self, history, stamp):
        signal = self.source.compute_targets(history, stamp)
        names, covariance = self.cov.read(history, stamp)
        self.last = (stamp, names, .70 * covariance + .30 * np.diag(np.diag(covariance)))
        return signal


class L1RiskManager(RiskManager):
    solved = 0
    missing_covariance = 0

    def __init__(self, config, workspace_root, signal):
        super().__init__(config, workspace_root=workspace_root)
        self.signal = signal

    def evaluate(self, *, run_id, timestamp, raw_targets, ledger, prices, min_notional_by_symbol=None):
        cadence = self.config.rebalance_every_n_bars
        if self.bar_counter % cadence == 0 and not self.permanent_halt and self.signal.last and raw_targets:
            prior_stamp, names, covariance = self.signal.last
            if prior_stamp + BAR != pd.Timestamp(timestamp):
                raise ValueError("QC-039 optimizer requires the immediately preceding completed signal")
            current = ledger.current_weights(prices)
            required = {s for s, w in raw_targets.items() if abs(w) > EPS}
            required.update(s for s, w in current.items() if abs(w) > EPS)
            if not required.issubset(names) or not set(names).issubset(prices):
                self.missing_covariance += 1
                raw_targets = current
            elif required:
                weights = solve_cost_qp([raw_targets.get(s, 0.0) for s in names],
                                        covariance * BARS_PER_YEAR,
                                        [current.get(s, 0.0) for s in names],
                                        [self.signal.penalties[s] for s in names])
                raw_targets = dict(zip(names, weights.tolist(), strict=True))
                self.solved += 1
        return super().evaluate(run_id=run_id, timestamp=timestamp, raw_targets=raw_targets,
                                ledger=ledger, prices=prices, min_notional_by_symbol=min_notional_by_symbol)


class L1Engine(PortfolioEngine):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        original = self.risk_manager
        risk = original.config.model_copy(update={"rebalance_deadband_weight": 0.0})
        self.risk_manager = L1RiskManager(risk, original.workspace_root, self.strategy)


def _run_stats(result, engine, broker, candles, capital, physical, wicks):
    returns = equity_returns(result, capital)
    if not np.isfinite(returns).all() or np.any(returns <= -1):
        raise ValueError("Invalid QC-039 4H return sequence")
    grid = pd.date_range(START, LAST, freq=BAR)
    equity = pd.Series(result.snapshots["equity_usd"].to_numpy(dtype=float), index=grid)
    tape = pd.Series(returns, index=grid)
    notional = Counter()
    for fill in result.ledger.fills:
        notional[pd.Timestamp(fill.timestamp)] += abs(fill.qty) * fill.fill_price
    traded = pd.Series(notional, dtype=float).reindex(grid, fill_value=0.0)

    def summarized(segment):
        annual_turnover = traded.loc[segment.index].sum() / equity.loc[segment.index].mean()
        return {**metrics_for_window(segment.to_numpy()),
                "annualized_turnover_x": float(annual_turnover * BARS_PER_YEAR / len(segment)),
                "cagr": float(np.expm1(np.log1p(segment).sum() * BARS_PER_YEAR / len(segment)))}

    stats = {
        **summarized(tape), "fills": result.fills_count, "permanent_halt": engine.risk_manager.permanent_halt,
        "regimes": {label: summarized(tape.loc[first:last]) for label, (first, last) in REGIMES.items()},
        "observed_funding_settlements": result.ledger.funding_observed_settlements,
        "estimated_funding_settlements": result.ledger.funding_estimated_settlements,
    }
    if wicks:
        stats["wick"] = wick_audit(result, candles, capital)
    if physical:
        rejected = Counter(a["reason"] for a in broker.attempts if a["reason"] is not None)
        attempts = len(broker.attempts)
        if sum(rejected.values()) + stats["fills"] != attempts:
            raise ValueError("QC-039 physical attempts did not reconcile")
        stats["physical"] = {
            "attempts": attempts, "skip_reasons": dict(rejected),
            "skip_rate": sum(rejected.values()) / attempts if attempts else None,
        }
    if isinstance(engine.risk_manager, L1RiskManager):
        stats["optimizer"] = {
            "solved_rebalances": engine.risk_manager.solved,
            "missing_covariance_rebalances": engine.risk_manager.missing_covariance,
        }
    return stats


def replay(payload, model, omitted=None):
    with open(payload, "rb") as handle:
        prices, funding, choices, spec, rules = pickle.load(handle)
    if omitted is not None:
        for mapping in (prices, funding, choices, rules):
            del mapping[omitted]
        spec["symbols"] = [s for s in spec["symbols"] if s != omitted]
    fees = {rule["taker_fee"] for rule in rules.values()}
    if len(fees) != 1:
        raise ValueError("QC-039 continuous run requires the common recorded BingX Taker fee")
    base_costs = spec["costs"].model_copy(update={
        "taker_fee": fees.pop(), "slippage_bps": COST_BPS, "funding_rate_8h_default": 0.0,
    })
    candles = wick_prices(prices) if omitted is None else None
    covariance = CausalCovariance()
    raw = MemoizedTargets(MultiSpeedTSMOMStrategy())
    core = CovVolTargetTSMOMStrategy()
    core.base = raw
    frozen = MemoizedTargets(core)
    rmt = MemoizedTargets(RMTCore(raw, covariance))
    overlay = MemoizedTargets(DerivativeStrategy("S3-B2", choices))

    def targets(sleeve):
        return sleeve if model == "S2-D-12" else BlendedS2D(model, .85, overlay, fast=sleeve)

    output = {}
    with TemporaryDirectory(prefix="qc039-book-") as work:
        for method in METHODS:
            books = {}
            scenarios = ((1000, 2),) if omitted else tuple(product((1000, 300), (1, 2)))
            for capital, multiplier in scenarios:
                physical = capital == 300
                costs = base_costs.model_copy(update={"cost_multiplier": multiplier})
                risk = spec["risk"].model_copy(update={
                    "initial_capital_usd": capital, "max_gross_exposure": MAX_GROSS,
                    "max_single_asset_weight": MAX_WEIGHT, "rebalance_every_n_bars": 6,
                    "min_order_notional_usd": 0 if physical else spec["risk"].min_order_notional_usd,
                })
                engine_class = PortfolioEngine
                strategy = targets(rmt if method == "P3_RMT" else frozen)
                if method in L1_PENALTIES:
                    # Both objective penalty levels are evaluated under each actual execution-cost multiplier.
                    p = L1_PENALTIES[method]
                    penalties = {symbol: p * (rule["taker_fee"] + COST_BPS / 10_000)
                                 for symbol, rule in rules.items()}
                    strategy = L1Signals(strategy, covariance, penalties)
                    engine_class = L1Engine
                elif method == "P2_HRP":
                    strategy = HRPTargets(strategy, covariance)
                broker = PhysicalBroker(costs, rules) if physical else None
                result, engine = _run(prices, funding, spec, costs, START, LAST, Path(work),
                                      strategy=strategy, risk=risk, engine_type=engine_class, broker=broker)
                books[f"{capital}_{multiplier}x"] = _run_stats(
                    result, engine, broker, candles, capital, physical, wicks=omitted is None,
                )
            output[method] = books
        print(f"QC-039 completed {model} | {omitted or 'full-universe'}", flush=True)
    return output


def compare(candidate, baseline):
    return {
        "sharpe_delta": candidate["sharpe"] - baseline["sharpe"],
        "drawdown_delta": candidate["max_drawdown"] - baseline["max_drawdown"],
        "turnover_delta": candidate["annualized_turnover_x"] - baseline["annualized_turnover_x"],
    }


def joint_improvement(delta):
    return delta["sharpe_delta"] > EPS and delta["drawdown_delta"] <= EPS


def pass_gates(full, paired, physical, physical_wicks):
    return {
        "full_2x_sharpe_ge_005": full["sharpe_delta"] >= .05 - EPS,
        "full_2x_drawdown_nonworse": full["drawdown_delta"] <= EPS,
        "loo_joint_ge_10_of_12": len(paired) == 12 and sum(map(joint_improvement, paired.values())) >= 10,
        "physical_2x_joint_improvement": joint_improvement(physical),
        "physical_zero_liquidation_and_complete": len(physical_wicks) == 2 and all(
            audit["simulated_liquidation_count"] == 0 and audit["missing_position_bars"] == 0
            and audit["audited_position_bars"] > 0 for audit in physical_wicks
        ),
    }


def summary(replays, symbols, fees):
    result, records = [], []
    for model in MODELS:
        full = replays[(model, None)]
        for method, books in full.items():
            paired = {omitted: compare(replays[(model, omitted)][method]["1000_2x"],
                                       replays[(model, omitted)][BASE]["1000_2x"]) for omitted in symbols}
            paired_2x = compare(books["1000_2x"], full[BASE]["1000_2x"])
            paired_physical = compare(books["300_2x"], full[BASE]["300_2x"])
            gates = pass_gates(paired_2x, paired, paired_physical, [books[b]["wick"] for b in ("300_1x", "300_2x")])
            result.append({
                "model": model, "method": method, "replays": books, "deltas_2x": paired_2x,
                "physical_deltas_2x": paired_physical, "loo_2x_deltas": paired,
                "loo_joint_improvements": sum(map(joint_improvement, paired.values())), "gates": gates,
                "verdict": "BASELINE" if method == BASE else "PASS" if all(gates.values()) else "FAIL",
            })
            cases = [(None, book, stats) for book, stats in books.items()]
            cases.extend((s, "1000_2x", replays[(model, s)][method]["1000_2x"]) for s in symbols)
            for excluded, book, stats in cases:
                capital, cost = book.split("_")
                config = {
                    "study": "QC-039", "split": "is_wave4_qc039_portfolio_opt", "model": model,
                    "method": method, "excluded_symbol": excluded, "capital_usd": int(capital),
                    "cost_tier": f"taker_{cost}", "start_utc": START.isoformat(), "end_utc": LAST.isoformat(),
                    "covariance_bars": LOOKBACK, "target_vol": TARGET_VOL, "gross_limit": MAX_GROSS,
                    "single_limit": MAX_WEIGHT, "optimizer_lambda": LAMBDA if method in L1_PENALTIES else None,
                    "l1_penalty_cost_multiplier": L1_PENALTIES.get(method),
                    "taker_fee_by_symbol": {s: fee for s, fee in fees.items() if s != excluded},
                    "slippage_bps_1x": COST_BPS,
                }
                records.append({"config_hash": configuration_hash(config), "metadata": config, "metrics": stats})
    return result, records


def run_study(workspace, workers):
    spec = frozen_specs(workspace / "configs/universe.yaml")[0]["tsmom_multispeed"]
    symbols = tuple(spec["symbols"])
    prices, funding, choices, coverage, repairs = load_inputs(workspace, symbols)
    rules, capture = load_contract_rules(workspace, symbols)
    with TemporaryDirectory(prefix="qc039-grid-") as scratch:
        payload = Path(scratch) / "inputs.pkl"
        with payload.open("wb") as handle:
            pickle.dump((prices, funding, choices, spec, rules), handle, protocol=pickle.HIGHEST_PROTOCOL)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            cases = list(product(MODELS, (None,))) + list(product(MODELS, symbols))
            tasks = {case: pool.submit(replay, payload, *case) for case in cases}
            results = {case: task.result() for case, task in tasks.items()}
    fees = {s: rule["taker_fee"] for s, rule in rules.items()}
    analyzed, trials = summary(results, symbols, fees)
    return {
        "study": "QC-039", "start_utc": START.isoformat(), "last_bar_open_utc": LAST.isoformat(),
        "final_close_utc": (LAST + BAR).isoformat(), "symbols": symbols, "cache_coverage": coverage,
        "perp_gap_repairs_from_binance_hist": repairs,
        "contract_metadata_captured_utc": capture, "contract_rules": rules,
        "optimizer_lambda_on_annual_covariance": LAMBDA,
        "one_way_l1_rates": {method: {s: factor * (fee + COST_BPS / 10_000) for s, fee in fees.items()}
                             for method, factor in L1_PENALTIES.items()},
        "mode_a_initial_margin_leverage": LEVERAGE, "maintenance_margin": MAINTENANCE,
        "sources": SOURCES, "models": analyzed, "trial_records": trials,
    }


def pct(number):
    return "—" if number is None else f"{number:.2%}"


def render(report):
    lines = [
        "# QC-039｜机构组合构造研究", "",
        f"样本内 UTC 从 {report['start_utc']} 至开盘 {report['last_bar_open_utc']}，收盘截至 "
        f"{report['final_close_utc']}。沿用 QC-034 的只读 Binance 价格与实际结算资金费，"
        "同所第二份样本内缓存补齐永续蜡烛。执行用 QC-031 留存的 BingX Taker 费率、"
        "最小数量与动态最小名义额。1× 模拟滑点 1.14 bps，2× 同时倍增费率与滑点。",
        "",
        "P1 将冻结目标权重直接作为线性评分 s，Σ 为 90 根 30% 对角收缩协方差的年化值，"
        "固定 λ=1/0.25²=16。组合评分未按训练收益拟合。开盘用实际持仓和开盘价得到 w_prev，"
        "s 与协方差由前一根已闭合 4H 决定。SciPy SLSQP 以辅助变量求完整 L1 凸问题，"
        "单币限额 30%、总敞口 1.20，保留引擎净敞口限额及原有风控。仅 P1 取消 6pp 死区；"
        "连续账户仍有 $20 引擎最小额，物理账户继续真实数量筛单。"
        "目标函数仅测真实单边成本 6.14 与 12.28 bps 两档。该设定采用有成本部分调仓思想和"
        "凸成本形式上的启发。", "",
        "P2 用 90 根资产相关性及 single-linkage 递归二分风险；按冻结净信号符号赋方向，"
        "以 25% 目标波动率及相同敞口限额缩放。P3 对可交易 90 根相关性矩阵做 MP 低谱均值截断，"
        "恢复单位对角，再还原样本波动率，替换 S2-D 核心原收缩，混合比例维持 85/15。"
        "两模型都保留引擎原有 6pp 死区。", "",
        "方法参考 " + " · ".join(f"[{name}]({link})" for name, link in report["sources"].items()),
        "",
        "## 淘汰门槛", "",
        "全期连续账户 2× Sharpe 至少提高 0.05、收盘 MaxDD 不升；配对留一币双改善至少 10/12；"
        "$300 在 2× 仍同时改善 Sharpe 与收盘 MaxDD，且 1×/2× 持仓蜡烛齐全、均无盘中强平。",
        "",
        "|策略|方法|2× ΔSharpe|2× ΔMaxDD|2× Δ年换手|留一币双改善|$300 ΔSharpe|$300 ΔMaxDD|裁决|",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["models"]:
        a, b = row["deltas_2x"], row["physical_deltas_2x"]
        lines.append(
            f"|{row['model']}|{row['method']}|{a['sharpe_delta']:+.3f}|{100*a['drawdown_delta']:+.2f} pp|"
            f"{a['turnover_delta']:+.2f}×|{row['loo_joint_improvements']}/12|"
            f"{b['sharpe_delta']:+.3f}|{100*b['drawdown_delta']:+.2f} pp|{row['verdict']}|"
        )
    lines += ["", "## 全期和市场分段", "",
              "|策略|方法|本金/成本|阶段|累计收益|CAGR|Sharpe|收盘 MaxDD|年换手|",
              "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for row in report["models"]:
        for book, full in row["replays"].items():
            for section, metrics in {"全期": full, **full["regimes"]}.items():
                lines.append(
                    f"|{row['model']}|{row['method']}|{book}|{section}|{pct(metrics['return'])}|"
                    f"{pct(metrics['cagr'])}|{metrics['sharpe']:.3f}|{pct(metrics['max_drawdown'])}|"
                    f"{metrics['annualized_turnover_x']:.2f}×|"
                )
    lines += ["", "## $300 物理模式与盘中极值", "",
              f"对多头低点、空头高点同时估值，以 {report['mode_a_initial_margin_leverage']}× 全仓和 "
              f"{pct(report['maintenance_margin'])} 维护保证金假设审计。",
              "",
              "|策略|方法|成本|跳单率|盘中 MaxDD|最低保证金|模拟强平根|持仓缺根|永久停机|",
              "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for row in report["models"]:
        for book in ("300_1x", "300_2x"):
            case = row["replays"][book]
            wicks = case["wick"]
            dd = wicks["worst_intraday_dd_pct"]
            lines.append(
                f"|{row['model']}|{row['method']}|{book}|{pct(case['physical']['skip_rate'])}|"
                f"{pct(dd / 100 if dd is not None else None)}|{pct(wicks['min_margin_ratio'])}|"
                f"{wicks['simulated_liquidation_count']}|{wicks['missing_position_bars']}|"
                f"{'是' if case['permanent_halt'] else '否'}|"
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=8)
    args = parser.parse_args()
    outputs = [Path(f"reports/wave4_portfolio_opt.{ext}") for ext in ("json", "md")]
    if any(path.exists() for path in outputs):
        parser.error("QC-039 reports already exist")
    report = run_study(Path.cwd(), args.workers)
    contents = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", render(report))
    for filename, body in zip(outputs, contents, strict=True):
        with filename.open("x", encoding="utf-8") as handle:
            handle.write(body)
    print("QC-039 complete", flush=True)


if __name__ == "__main__":
    main()
