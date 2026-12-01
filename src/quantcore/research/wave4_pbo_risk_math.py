"""QC-036 offline covariance ablation and exact CSCV over aligned daily returns."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from quantcore.analytics.metrics import configuration_hash
from quantcore.research.study_s2d import GRID
from quantcore.research.study_s2e_combo import wick_prices
from quantcore.research.validate_1a import frozen_specs
from quantcore.research.wave3_oi_basis import COST_BPS, DerivativeStrategy
from quantcore.research.wave3_oi_fullhist import BlendedS2D
from quantcore.research.wave4_kelly_frontier import (
    BAR, BARS_PER_YEAR, GROSS_CAPS, LAST, MODELS, START, TARGETS, MemoizedTargets,
    daily_returns, load_contract_rules, load_inputs, registry_calibration, replay_book,
)
from quantcore.strategies._strategy2_weights import causal_frame, recent_bars
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy

BASE = "frozen_90"
METHODS = (BASE, "M1_EWMA36", "M1_EWMA54", "M2_DOWN", "M3_THROTTLE")
REGIMES = {
    "2022 熊市": ("2022-01-01", "2022-12-31"),
    "2023 震荡": ("2023-01-01", "2023-12-31"),
    "2024–2025 牛震": ("2024-01-01", "2025-05-31"),
}
PAPER = "https://escholarship.org/uc/item/4w1110bb"
LOOKBACK = 90
CORRELATION_REFERENCE = 360
THROTTLE_FACTOR = 0.75
EPS = 1e-12


def risk_covariance(returns, method, signs):
    """Sample covariance, unbiased EWMA, or a zero-target lower partial co-moment."""
    if method == "M2_DOWN":
        downside = np.minimum(returns * signs[:, None], 0.0) * signs[:, None]
        return downside @ downside.T / returns.shape[1]
    if method in {"M1_EWMA36", "M1_EWMA54"}:
        half_life = int(method.removeprefix("M1_EWMA"))
        age = np.arange(returns.shape[1] - 1, -1, -1)
        w = np.exp2(-age / half_life)
        w /= w.sum()
        centered = returns - (returns @ w)[:, None]
        return (centered * w) @ centered.T / (1.0 - w @ w)
    if method == BASE:
        return np.atleast_2d(np.cov(returns, ddof=1))
    raise ValueError(f"Unknown covariance method: {method}")


class CovarianceExperiment(CovVolTargetTSMOMStrategy):
    """Keep 1A directions, frozen portfolio scaling and all exposure caps."""

    def __init__(self, base, method):
        super().__init__()
        self.base = base
        self.method = method

    def compute_targets(self, history, bar_ts):
        history = {s: causal_frame(frame, bar_ts) for s, frame in history.items()}
        raw = self.base.compute_targets(history, bar_ts)
        active = {s: weight for s, weight in raw.items() if weight}
        if not active:
            return raw
        returns = []
        for symbol in active:
            prices = recent_bars(history[symbol], bar_ts, self.covariance_bars + 1, "close")
            if prices is None:
                return dict.fromkeys(raw, 0.0)
            close, = prices
            returns.append(close[1:] / close[:-1] - 1)
        w = np.array(list(active.values()))
        sample = risk_covariance(np.array(returns), self.method, np.sign(w))
        covariance = (1 - self.shrinkage) * sample + self.shrinkage * np.diag(np.diag(sample))
        ann_vol = np.sqrt(max(0.0, float(w @ covariance @ w)) * BARS_PER_YEAR)
        scale = min(self.max_scale, self.max_weight / np.abs(w).max(),
                    self.max_gross / np.abs(w).sum())
        if ann_vol > 0:
            scale = min(scale, self.target_portfolio_ann_vol / ann_vol)
        return {s: float(weight * scale) for s, weight in raw.items()}


def crowding_flags(prices, *, lookback=LOOKBACK, reference=CORRELATION_REFERENCE):
    """Compare mean contemporaneous pair correlations against their prior-only empirical P90."""
    grid = pd.date_range(START, LAST, freq=BAR)
    panel = pd.DataFrame({s: f.set_index("timestamp")["close"].reindex(grid) for s, f in prices.items()})
    return correlation_throttle(panel, lookback, reference)


def correlation_throttle(close, lookback, reference):
    changes = close.pct_change(fill_method=None)
    pair_corr = [changes[left].rolling(lookback).corr(changes[right]).clip(-1, 1)
                 for left, right in combinations(changes.columns, 2)]
    if not pair_corr:
        return pd.Series(False, index=close.index)
    mean_corr = pd.concat(pair_corr, axis=1).mean(axis=1)
    prior_q90 = mean_corr.shift(1).rolling(reference).quantile(0.90)
    return mean_corr.gt(prior_q90)


class ThrottledTargets(BaseStrategy):
    def __init__(self, source, flags):
        self.source = source
        self.flags = flags
        self.backtest_history_bars = source.backtest_history_bars

    def compute_targets(self, history, bar_ts):
        targets = self.source.compute_targets(history, bar_ts)
        if self.flags.get(bar_ts, False):
            return {symbol: weight * THROTTLE_FACTOR for symbol, weight in targets.items()}
        return targets


def exact_cscv(daily, blocks=16):
    """Post-selection holdout ranks across every ordered half/half split."""
    values = np.asarray(daily, dtype=float)
    if (values.ndim != 2 or values.shape[1] < 2 or len(values) < 2 * blocks
            or blocks < 2 or blocks % 2 or not np.isfinite(values).all()):
        raise ValueError("CSCV requires a finite aligned matrix and an even block count")
    ranges = np.array_split(values, blocks)
    counts = np.array([len(block) for block in ranges])
    totals = np.array([block.sum(axis=0) for block in ranges])
    squares = np.array([(block**2).sum(axis=0) for block in ranges])
    select = np.zeros((len(list(combinations(range(blocks), blocks // 2))), blocks), dtype=bool)
    for row, indices in enumerate(combinations(range(blocks), blocks // 2)):
        select[row, list(indices)] = True

    def annual_sharpe(mask):
        count = (mask @ counts)[:, None]
        mean = (mask @ totals) / count
        sigma = np.sqrt(np.maximum(0.0, (mask @ squares) / count - mean**2))
        return np.divide(mean * np.sqrt(365), sigma, out=np.zeros_like(mean), where=sigma > EPS)

    train, test = annual_sharpe(select), annual_sharpe(~select)
    champion = np.isclose(train, train.max(axis=1, keepdims=True), atol=EPS, rtol=0)
    weights = champion / champion.sum(axis=1, keepdims=True)
    rank = rankdata(test.round(12), method="average", axis=1) / (values.shape[1] + 1)
    logits = np.log(rank / (1 - rank))
    x, y = (weights * train).sum(axis=1), (weights * test).sum(axis=1)
    x_mean, y_mean = np.mean(x), np.mean(y)
    var_x, var_y = np.var(x), np.var(y)
    cov = np.mean((x - x_mean) * (y - y_mean))
    return {
        "pbo": float(np.mean((weights * (logits <= 0)).sum(axis=1))),
        "candidates": values.shape[1], "days": len(values), "blocks": blocks, "splits": len(select),
        "oos_on_is_sharpe_slope": float(cov / var_x) if var_x > EPS else None,
        "regression_r2": float(cov**2 / (var_x * var_y)) if min(var_x, var_y) > EPS else None,
        "mean_winner_is_sharpe": float(x_mean), "mean_winner_oos_sharpe": float(y_mean),
        "mean_oos_minus_is_sharpe": float(y_mean - x_mean),
        "median_logit_per_split": float(np.median((weights * logits).sum(axis=1))),
        "probability_negative_oos_sharpe": float(np.mean((weights * (test < 0)).sum(axis=1))),
    }


def metrics_for_window(tape):
    sd = tape.std()
    logs = np.r_[0.0, np.cumsum(np.log1p(tape))]
    return {
        "return": float(np.expm1(logs[-1])),
        "sharpe": float(tape.mean() / sd * np.sqrt(BARS_PER_YEAR)) if sd else 0.0,
        "max_drawdown": float(-np.expm1(np.min(logs - np.maximum.accumulate(logs)))),
    }


def regime_metrics(tape):
    index = pd.date_range(START, LAST, freq=BAR)
    series = pd.Series(tape, index=index)
    return {name: metrics_for_window(series.loc[start:end].to_numpy()) for name, (start, end) in REGIMES.items()}


def _costs(spec, rules, multiplier):
    fees = {rule["taker_fee"] for rule in rules.values()}
    if len(fees) != 1:
        raise ValueError("Continuous replay requires one observed trading fee across the selected symbols")
    return spec["costs"].model_copy(update={
        "taker_fee": fees.pop(), "cost_multiplier": multiplier,
        "slippage_bps": COST_BPS, "funding_rate_8h_default": 0.0,
    })


def _load(payload, omitted=None):
    with open(payload, "rb") as handle:
        prices, funding, choices, spec, rules = pickle.load(handle)
    if omitted is not None:
        for mapping in (prices, funding, choices, rules):
            del mapping[omitted]
        spec["symbols"] = [s for s in spec["symbols"] if s != omitted]
    return prices, funding, choices, spec, rules


def _variant(model, core, overlay):
    return core if model == "S2-D-12" else BlendedS2D(model, 0.85, overlay, fast=core)


def covariance_family(payload, omitted=None):
    prices, funding, choices, spec, rules = _load(payload, omitted)
    candles = wick_prices(prices)
    flags = crowding_flags(prices)
    raw = MemoizedTargets(MultiSpeedTSMOMStrategy())
    overlay = MemoizedTargets(DerivativeStrategy("S3-B2", choices))
    variants = []
    with TemporaryDirectory(prefix="qc036-book-") as work:
        for method in METHODS:
            core = MemoizedTargets(CovarianceExperiment(raw, BASE if method == "M3_THROTTLE" else method))
            for model in MODELS:
                metrics, daily = {}, None
                scenarios = ((1000, 2),) if omitted else tuple(product((1000, 300), (1, 2)))
                for capital, multiplier in scenarios:
                    strategy = _variant(model, core, overlay)
                    if method == "M3_THROTTLE":
                        strategy = ThrottledTargets(strategy, flags)
                    book = f"{capital}_{multiplier}x"
                    stats, tape = replay_book(
                        prices, funding, spec, strategy, 1.20, _costs(spec, rules, multiplier),
                        rules, candles, capital, Path(work), physical=capital == 300,
                    )
                    if capital == 1000 and multiplier == 2 and omitted is None:
                        stats["regimes"] = regime_metrics(tape)
                        daily = daily_returns(tape)
                    if capital == 300 and multiplier == 2:
                        stats["regimes"] = regime_metrics(tape)
                    metrics[book] = stats
                variants.append((model, method, metrics, daily))
        print(f"QC-036 covariance family complete: {omitted or 'full-universe'}", flush=True)
    return variants


def audit_pool(payload, group):
    prices, funding, choices, spec, rules = _load(payload)
    candles = wick_prices(prices)
    raw = MemoizedTargets(MultiSpeedTSMOMStrategy())
    overlay = MemoizedTargets(DerivativeStrategy("S3-B2", choices))
    cost = _costs(spec, rules, 2)
    configurations = []
    if group == "other":
        core = MemoizedTargets(CovarianceExperiment(raw, BASE))
        configurations = [
            (f"QC-030_BLEND_{share}", BlendedS2D("blend", share, overlay, fast=core), 1.20)
            for share in (0.90, 0.80, 0.75)
        ]
        configurations += [("1A", raw, 1.20)]
        configurations += [(f"QC-027_{name}", DerivativeStrategy(name, choices), 1.20)
                           for name in ("S3-B1", "S3-B2", "S3-B3")]
    else:
        for gross in GROSS_CAPS:
            if gross == 1.20 and group == 0.25:
                continue  # Both 25%/1.20 tapes already come from the full-universe risk ablation.
            cov = CovarianceExperiment(raw, BASE)
            cov.target_portfolio_ann_vol, cov.max_gross = group, gross
            core = MemoizedTargets(cov)
            configurations += [(f"QC-034_{model}_{group:.2f}_{gross:.2f}", _variant(model, core, overlay), gross)
                               for model in MODELS]
        for point in GRID:
            if point.target_portfolio_ann_vol != group or (point.cov_window, point.shrinkage) == (90, .70):
                continue  # The plateau point is already in QC-034.
            core = point.configure(CovarianceExperiment(raw, BASE))
            configurations.append(
                (f"QC-017_S2-D_{group:.2f}_{point.cov_window}_{point.shrinkage:.2f}", core, 1.20),
            )
    columns = {}
    with TemporaryDirectory(prefix="qc036-pbo-") as work:
        for label, strategy, gross in configurations:
            _, tape = replay_book(prices, funding, spec, strategy, gross, cost, rules, candles, 1000,
                                  Path(work), physical=False)
            columns[label] = daily_returns(tape)
    print(f"QC-036 aligned audit group {group}: {len(columns)} tapes", flush=True)
    return columns


def paired_comparison(candidate, baseline):
    return {"sharpe_delta": candidate["sharpe"] - baseline["sharpe"],
            "max_drawdown_delta": candidate["closing_max_dd"] - baseline["closing_max_dd"]}


def gate(full, loo):
    return (full["sharpe_delta"] >= 0.05 - EPS and full["max_drawdown_delta"] <= EPS
            and len(loo) == 12 and sum(d["sharpe_delta"] > EPS and d["max_drawdown_delta"] <= EPS
                                       for d in loo.values()) >= 11)


def evaluate(full, loo):
    keyed = {(name, method): stats for name, method, stats, _ in full}
    loo_books = {
        om: {(name, method): stats["1000_2x"] for name, method, stats, _ in values}
        for om, values in loo.items()
    }
    output, trials = [], []
    for model, method in keyed:
        replay = keyed[(model, method)]
        benchmark = keyed[(model, BASE)]
        full_delta = paired_comparison(replay["1000_2x"], benchmark["1000_2x"])
        pairs = {om: paired_comparison(books[(model, method)], books[(model, BASE)])
                 for om, books in loo_books.items()}
        candidate = method != BASE
        output.append({
            "model": model, "method": method, "replays": replay, "full_2x_delta": full_delta,
            "loo_2x_delta": pairs,
            "loo_sharpe_improved_count": sum(d["sharpe_delta"] > EPS for d in pairs.values()),
            "loo_joint_improved_count": sum(d["sharpe_delta"] > EPS and d["max_drawdown_delta"] <= EPS
                                            for d in pairs.values()),
            "verdict": ("PASS" if gate(full_delta, pairs) else "FAIL") if candidate else "BASELINE",
        })
        cases = [(None, book, stats) for book, stats in replay.items()]
        cases += [(om, "1000_2x", books[(model, method)]) for om, books in loo_books.items()]
        for om, book, stats in cases:
            capital, multiplier = book.split("_")
            metadata = {
                "study": "QC-036", "split": "is_wave4_qc036_covariance", "model": model,
                "method": method, "target_vol": .25, "max_gross": 1.20, "covariance_bars": 90,
                "diagonal_shrinkage": .30, "excluded_symbol": om,
                "capital_usd": int(capital), "cost_tier": f"taker_{multiplier}",
                "start_utc": START.isoformat(), "end_utc": LAST.isoformat(),
                "throttle": {"history": CORRELATION_REFERENCE, "percentile": .90,
                             "scale": THROTTLE_FACTOR} if method == "M3_THROTTLE" else None,
            }
            trials.append({"config_hash": configuration_hash(metadata), "metadata": metadata, "metrics": stats})
    return output, trials


def run_study(workspace, workers):
    spec = frozen_specs(workspace / "configs/universe.yaml")[0]["tsmom_multispeed"]
    symbols = tuple(spec["symbols"])
    prices, funding, choices, coverage, repairs = load_inputs(workspace, symbols)
    rules, capture = load_contract_rules(workspace, symbols)
    registry, _ = registry_calibration(workspace / "experiments/trials.jsonl")
    with TemporaryDirectory(prefix="qc036-grid-") as scratch:
        payload = Path(scratch) / "inputs.pkl"
        with payload.open("wb") as handle:
            pickle.dump((prices, funding, choices, spec, rules), handle, protocol=pickle.HIGHEST_PROTOCOL)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {None: pool.submit(covariance_family, payload)}
            jobs.update({s: pool.submit(covariance_family, payload, s) for s in symbols})
            audit = [pool.submit(audit_pool, payload, group) for group in (*TARGETS, "other")]
            full = jobs.pop(None).result()
            loo = {s: job.result() for s, job in jobs.items()}
            pool_tapes = {k: v for job in audit for k, v in job.result().items()}

    covariance, trials = evaluate(full, loo)
    pool_tapes.update({f"QC-034_{model}_0.25_1.20" if method == BASE else f"QC-036_{model}_{method}": tape
                       for model, method, _, tape in full})
    keys = sorted(pool_tapes)
    flat = [key for key in keys if pool_tapes[key].std() <= EPS]
    eligible = [key for key in keys if key not in flat]
    qc034 = [key for key in eligible if key.startswith("QC-034_")]
    s2d_blend = [key for key in eligible if "S2-D" in key or "BLEND" in key]
    pbo = {}
    for name, columns in (
        ("qc034_16", qc034), ("s2d_blend_family", s2d_blend), ("replayable_repository_pool", eligible),
    ):
        pbo[name] = exact_cscv(np.column_stack([pool_tapes[key] for key in columns]))
        pbo[name]["candidate_names"] = sorted(columns)
    dates = pd.date_range(START.normalize(), LAST.normalize(), freq="D")
    for key in keys:
        tape = pool_tapes[key]
        sd = tape.std()
        metadata = {"study": "QC-036", "split": "is_wave4_qc036_cscv_pool", "model": key,
                    "cost_tier": "taker_2x", "start_utc": START.isoformat(), "end_utc": LAST.isoformat()}
        if not key.startswith("QC-036_") and key not in ("QC-034_S2-D-12_0.25_1.20",
                                                         "QC-034_BLEND-85-15_0.25_1.20"):
            trials.append({
                "config_hash": configuration_hash(metadata), "metadata": metadata,
                "metrics": {"sharpe": float(tape.mean() / sd * np.sqrt(365)) if sd > EPS else None,
                            "return": float(np.expm1(np.log1p(tape).sum()))},
            })
    return {
        "study": "QC-036", "start_utc": START.isoformat(), "last_bar_open_utc": LAST.isoformat(),
        "final_close_utc": (LAST + BAR).isoformat(), "paper": PAPER, "symbols": symbols,
        "cache_coverage": coverage, "perp_gap_repairs_from_binance_hist": repairs,
        "contract_metadata_captured_utc": capture,
        "registry": registry, "whole_historical_registry_pbo": None,
        "whole_historical_registry_pbo_reason": "No shared daily net-return matrix for all registry rows. "
        "The reconstructed pool uses a common sample window and fees; historical summary Sharpe is insufficient.",
        "pbo": pbo, "zero_variance_candidates_excluded_from_pbo": flat,
        "aligned_2x_daily_returns": {
            "utc_dates": [day.strftime("%Y-%m-%d") for day in dates],
            "columns": {key: pool_tapes[key].tolist() for key in keys},
        },
        "covariance": covariance, "trial_records": trials,
    }


def pct(value):
    return "—" if value is None else f"{value:.2%}"


def num(value):
    return "—" if value is None else f"{value:.3f}"


def render(report):
    lines = [
        "# QC-036｜CSCV PBO 与协方差风险研究",
        "",
        f"样本内 {report['start_utc']} 至开盘 {report['last_bar_open_utc']}，"
        f"收盘截至 {report['final_close_utc']}。沿用 QC-034 两份只读 Binance 价格缓存，"
        "执行费率及 mode_a 合约限额使用 QC-031 保存的 BingX 合约快照。"
        "1× 滑点 1.14 bps，2× 同时加倍 Taker 费与滑点。",
        "",
        "## 16 段 CSCV",
        "",
        "用 2× 费后日收益分成 16 段，枚举全部 12,870 个有方向的 8/8 对称切分。"
        "每个切分从训练块选 Sharpe 冠军，并以验证块排名计算中位数以下（含中位数）的频率。"
        "训练并列平均分配，验证并列平均排名。退化斜率回归验证块 Sharpe 对训练块 Sharpe。"
        f"所有训练和验证块都在样本内。[Bailey 等原论文]({PAPER})",
        "",
        "|收益面板|列数|切分|PBO|验证对训练斜率|R²|训练冠军均值|验证均值|验证−训练|PBO <20%|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, value in report["pbo"].items():
        lines.append(
            f"|{name}|{value['candidates']}|{value['splits']:,}|{pct(value['pbo'])}|"
            f"{num(value['oos_on_is_sharpe_slope'])}|{num(value['regression_r2'])}|"
            f"{num(value['mean_winner_is_sharpe'])}|{num(value['mean_winner_oos_sharpe'])}|"
            f"{num(value['mean_oos_minus_is_sharpe'])}|{'PASS' if value['pbo'] < .20 else 'FAIL'}|"
        )
    registry = report["registry"]
    lines += [
        "",
        f"登记表共 {registry['registry_rows']} 行、{registry['unique_config_hashes']} 个唯一历史哈希。"
        "历史报告未保存可对齐的全仓逐日净收益，历史全池 PBO 无法计算。"
        "扩展面板以统一时段重跑 QC-017 协方差平台、QC-034 波动率/总敞口、QC-027 OI 三策略、"
        "QC-030 混合权重、1A 及 QC-036 升级。JSON 附可审计的真实引擎日收益矩阵。",
        f"零方差列保留在 JSON 并从排名中排除。列名：{', '.join(report['zero_variance_candidates_excluded_from_pbo']) or '无'}。",
        "",
        "## 风险数学与裁决",
        "",
        "M1 使用 90 根窗口，半衰期 36/54 根，中心化并除以 1−Σw²。M2 对各持仓方向的负收益取"
        "二阶下偏矩，多头下跌、空头上涨计作损失。M1/M2 保持 30% 对角收缩和冻结 1A 方向。"
        "M3 用 90 根相关性、过去 360 根相关性的第 90 百分位为触发线，触发后整组目标乘 0.75；"
        "缩放本身无反手，权重变化仍可产生减仓。",
        "",
        "通过须满足 2× 全期 Sharpe 至少提高 0.05、收盘 MaxDD 不升，并至少 11/12 个留一币同时"
        "满足 Sharpe 改善和 MaxDD 不升。三段 Sharpe 用 4H 收益年化。留一币基线在同一缺币宇宙重跑。",
        "",
        "|策略|方法|2× ΔSharpe|2× ΔMaxDD|LOO Sharpe 改善|LOO 双指标改善|结论|",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in report["covariance"]:
        d = row["full_2x_delta"]
        lines.append(f"|{row['model']}|{row['method']}|{num(d['sharpe_delta'])}|{pct(d['max_drawdown_delta'])}|"
                     f"{row['loo_sharpe_improved_count']}/12|{row['loo_joint_improved_count']}/12|{row['verdict']}|")
    lines += [
        "", "## 分阶段比较", "",
        "|策略|方法|阶段|本金|2× 收益|2× Sharpe|2× 收盘 MaxDD|",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in report["covariance"]:
        for book in ("1000_2x", "300_2x"):
            for name, data in row["replays"][book]["regimes"].items():
                lines.append(f"|{row['model']}|{row['method']}|{name}|{book.split('_')[0]}|"
                             f"{pct(data['return'])}|{num(data['sharpe'])}|{pct(data['max_drawdown'])}|")
    lines += [
        "", "## 全期物理与盘中极值", "",
        "|策略|方法|本金/成本|CAGR|Sharpe|收盘 MaxDD|盘中 MaxDD|最低保证金|模拟强平根|持仓缺根|跳单|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["covariance"]:
        for book, replay in row["replays"].items():
            wick = replay["wick"]
            dd = wick["worst_intraday_dd_pct"]
            lines.append(f"|{row['model']}|{row['method']}|{book}|{pct(replay['cagr'])}|{num(replay['sharpe'])}|"
                         f"{pct(replay['closing_max_dd'])}|{pct(dd / 100 if dd is not None else None)}|"
                         f"{pct(wick['min_margin_ratio'])}|{wick['simulated_liquidation_count']}|"
                         f"{wick['missing_position_bars']}|{pct(replay.get('skip_rate'))}|")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=8)
    args = parser.parse_args()
    outputs = [Path(f"reports/wave4_pbo_risk_math.{ext}") for ext in ("json", "md")]
    if any(path.exists() for path in outputs):
        parser.error("QC-036 reports already exist")
    report = run_study(Path.cwd(), args.workers)
    contents = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", render(report))
    for path, content in zip(outputs, contents, strict=True):
        with path.open("x", encoding="utf-8") as file:
            file.write(content)
    print("QC-036 complete", flush=True)


if __name__ == "__main__":
    main()
