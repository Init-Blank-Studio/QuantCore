#!/usr/bin/env python3
"""QC-062: in-sample exposure matching, DVOL placebos, and physical risk scaling."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import qc060_dvol_forward_vol_study as qc060
import numpy as np
import pandas as pd
import yaml

from quantcore.analytics.metrics import configuration_hash
from quantcore.engine.runner import PortfolioEngine
from quantcore.ops.live_canary import CANARY_TARGETS
from quantcore.research.tier_comparison import S2D_TIER, build_paper_tier_specs, tier_configuration
from quantcore.research.wave4_kelly_frontier import load_contract_rules

ROOT, START, END, GRID, BAR = qc060.ROOT, qc060.START, qc060.END, qc060.GRID, qc060.BAR
prior = qc060.prior
OUTPUT = ROOT / "reports/qc062_dvol_causal_attribution"
REFERENCE = ROOT / "reports/qc060_dvol_forward_vol_study.json"
CAPITALS = (300, 1000)
MULTIPLIERS = (1., 1.5, 2., 2.5, 3.)
SEED = 20261206
SHUFFLES = 20
BLOCK_HOURS = 14 * 24
LAG_HOURS = 30 * 24
BOOT_REPEATS = 2_000
BOOT_DAYS = 5
EQUAL_EXPOSURE_TOL = .003
RISK_TOL = .003
_WORK = None


@dataclass(frozen=True)
class Job:
    name: str
    capital: int
    weights: dict
    deadband: float


def placebo_hours(observed):
    if not observed.index.is_monotonic_increasing or not np.isfinite(observed.to_numpy()).all():
        raise ValueError("Invalid QC-060 hourly tape")
    median = float(observed.mean(axis=1).median())
    lagged = observed.shift(LAG_HOURS)
    lagged.iloc[:LAG_HOURS] = observed.iloc[0].to_numpy()
    values = observed.to_numpy()
    whole, remainder = divmod(len(values), BLOCK_HOURS)
    blocks = values[:whole * BLOCK_HOURS].reshape(whole, BLOCK_HOURS, values.shape[1])
    rng = np.random.default_rng(SEED)
    shuffled, orders, seen = {}, {}, set()
    for i in range(SHUFFLES):
        while True:
            order = tuple(int(j) for j in rng.permutation(whole))
            if order not in seen and order != tuple(range(whole)):
                seen.add(order)
                break
        name = f"SHUFFLE_DVOL_BLOCK_{i + 1:02d}"
        rearranged = blocks[list(order)].reshape(-1, values.shape[1])
        if remainder:
            rearranged = np.concatenate((rearranged, values[-remainder:]))
        shuffled[name] = pd.DataFrame(rearranged, index=observed.index, columns=observed.columns)
        orders[name] = list(order)
    return median, lagged, shuffled, orders, remainder


class DirectionTape:
    def __init__(self, strategy):
        self.strategy = strategy
        self.capture = qc060.SignalCapture(strategy.base)
        self.strategy.base = self.capture
        self.backtest_history_bars = strategy.backtest_history_bars
        self.rows = {}

    def compute_targets(self, history, bar_ts):
        baseline = self.strategy.compute_targets(history, bar_ts)
        raw = dict(self.capture.raw)
        rv = qc060.portfolio_volatility(self.strategy, history, bar_ts, raw)
        if rv is not None:
            compare = qc060.weights_at_volatility(self.strategy, raw, rv)
            if set(compare) != set(baseline) or any(abs(compare[s] - baseline[s]) > 1e-12 for s in compare):
                raise ValueError("Frozen S2-D covariance scale does not reproduce")
        self.rows[bar_ts] = baseline, raw, rv
        return baseline


def amplifying_weights(strategy, raw, volatility, mult):
    magnitudes = [abs(weight) for weight in raw.values()]
    ceiling = min(strategy.max_scale, strategy.max_weight / max(magnitudes), strategy.max_gross / sum(magnitudes))
    scale = min(ceiling, strategy.target_portfolio_ann_vol * mult / volatility) if volatility > 0 else ceiling
    return {symbol: float(weight * scale) for symbol, weight in raw.items()}


def build_weights(tape, index_vol, mult=1.):
    results = {}
    for stamp, (baseline, raw, port_rv) in tape.rows.items():
        dvol = index_vol.loc[stamp + BAR]
        if port_rv is None or pd.isna(dvol):
            result = baseline
        else:
            result = amplifying_weights(tape.strategy, raw, (port_rv + dvol) / 2, mult)
        if any(result[symbol] * baseline[symbol] < 0 for symbol in baseline):
            raise ValueError("Risk overlay changed the direction")
        if sum(abs(v) for v in result.values()) > tape.strategy.max_gross + 1e-10:
            raise ValueError("Risk overlay exceeded frozen strategy gross")
        results[stamp] = result
    return results


def aligned_market_dvol(observed):
    aligned, _ = qc060.latest_closed(observed, qc060.CLOCK)
    return aligned.mean(axis=1, skipna=False)


def init_worker(spec, lots, market, cfg):
    global _WORK
    prior.TAKER = qc060.TAKER_FEE_BPS / 2
    prior.SLIP = qc060.SLIPPAGE_BPS / 2
    _WORK = (spec, lots, market, cfg)


def replay(job):
    spec, lots, market, cfg = _WORK
    cap = cfg["max_capital_usd"] if job.capital == 300 else None
    trial = prior.Trial("S2-D", job.capital, 2, job.name, job.deadband, capital_cap=cap)
    config = spec["risk"].model_copy(update={
        "initial_capital_usd": job.capital, "min_order_notional_usd": 0.,
        "rebalance_deadband_weight": job.deadband,
    })
    broker = prior.ReplayBroker(spec, trial, lots)
    default = spec["costs"].funding_rate_8h_default
    with TemporaryDirectory(prefix="qc062-risk-") as directory:
        work = Path(directory)
        engine = PortfolioEngine(run_id="qc062", strategy=prior.Playback(job.weights), risk_config=config,
                                 broker=broker, workspace_root=work, is_swap=True, default_funding_rate_8h=default)
        policy = prior.StudyRisk(config, work, trial, broker, cfg["min_capital_usd"])
        engine.risk_manager = policy
        opens, closes, rates, thresholds = market
        for i, stamp in enumerate(GRID):
            broker.minimums, broker.marks = thresholds[i], opens[i]
            funding, missing = {}, set()
            if stamp.hour % 8 == 0:
                missing = opens[i].keys() - rates[i].keys()
                funding = rates[i] | dict.fromkeys(missing, default)
            engine.step_bar(bar_ts=stamp, open_prices=opens[i], close_prices=closes[i], causal_history={},
                            funding_rates=funding, estimated_funding_symbols=missing, min_notional_by_symbol=thresholds[i])
    ledger = engine.ledger
    if len(ledger.snapshots) != len(GRID):
        raise ValueError("Incomplete physical replay")
    equity = np.array([s.equity_usd for s in ledger.snapshots])
    path = equity / np.r_[float(job.capital), equity[:-1]] - 1
    stats = {}
    for label, (a, b) in prior.SEGMENTS.items():
        left, right = GRID.searchsorted([a, b])
        start_equity = equity[left - 1] if left else float(job.capital)
        daily = equity[left:right][5::6]
        returns = daily / np.r_[start_equity, daily[:-1]] - 1
        stats[qc060.LABELS[label]] = {
            **prior.metrics(ledger, ledger.snapshots[left:right], start_equity),
            "realized_ann_vol": float(np.std(returns, ddof=1) * math.sqrt(365)),
        }
    if ledger.fills and not math.isclose(stats["FULL"]["fee_rate_of_turnover"], .001, abs_tol=1e-12):
        raise ValueError("Unexpected physical taker fee")
    return {"name": job.name, "capital": job.capital, "deadband": job.deadband, "metrics": stats,
            "permanent_halt": policy.permanent_halt, "capital_floor_hit": policy.capital_floor_hit,
            "observed_funding_settlements": ledger.funding_observed_settlements,
            "estimated_funding_settlements": ledger.funding_estimated_settlements,
            "funding_pnl_usd": ledger.total_funding_usd, "physical_rejections": dict(broker.rejections)}, path


def verify_anchors(reference, results, paths):
    for capital in CAPITALS:
        ref = reference["variants_by_capital"][str(capital)]
        for arm, old in (("BASE_A", "A"), ("D1a", "D1a")):
            current = results[capital][arm]["metrics"]
            for segment, expected in ref[old]["metrics"].items():
                for field, value in expected.items():
                    actual = current[segment][field]
                    if value is None:
                        if actual is not None:
                            raise ValueError(f"{capital}/{arm} QC-060 parity failed: {segment}/{field}")
                    elif not math.isclose(actual, value, abs_tol=1e-10, rel_tol=1e-12):
                        raise ValueError(f"{capital}/{arm} QC-060 parity failed: {segment}/{field}")
            expected_days = reference["daily_returns_panel"][str(capital)]["net_returns"][old]
            daily = np.prod(1 + paths[capital][arm].reshape(-1, 6), axis=1) - 1
            if not np.allclose(daily, expected_days, atol=1e-12, rtol=0.):
                raise ValueError(f"{capital}/{arm} daily returns drift from QC-060")


def bracket(points, target):
    gaps = [(right - left, left, right) for (left, lo), (right, hi) in zip(points, points[1:])
            if (lo - target) * (hi - target) < 0]
    return min(gaps)[1:] if gaps else None


def match_target(evaluate, target, tolerance, points, *, max_steps=9):
    points = dict(points)

    def closest():
        return min(points, key=lambda k: (abs(points[k] - target), k))

    for _ in range(max_steps):
        if abs(points[closest()] - target) <= tolerance:
            break
        bounds = bracket(sorted(points.items()), target)
        if bounds is None:
            break
        k = round(sum(bounds) / 2, 9)
        if k in points:
            break
        points[k] = evaluate(k)
    k = closest()
    return {"parameter": k, "matched_value": points[k], "target": target, "gap": points[k] - target,
            "within_tolerance": abs(points[k] - target) <= tolerance,
            "tolerance": tolerance, "evaluated": dict(sorted(points.items()))}


def scaled_targets(weights, k):
    return {stamp: {s: w * k for s, w in row.items()} for stamp, row in weights.items()}


def boot_indices(days):
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, days - BOOT_DAYS + 1, (BOOT_REPEATS, math.ceil(days / BOOT_DAYS)))
    return (starts[:, :, None] + np.arange(BOOT_DAYS)).reshape(BOOT_REPEATS, -1)[:, :days]


def bootstrap_metrics(intraday_log_returns, indices):
    chosen = intraday_log_returns[indices]
    daily = np.expm1(chosen.sum(axis=2))
    dev = daily.std(axis=1, ddof=1)
    sharpe = np.divide(daily.mean(axis=1) * math.sqrt(365), dev,
                       out=np.zeros_like(dev), where=dev > 0)
    cumulative = np.cumsum(chosen.reshape(len(indices), -1), axis=1)
    high = np.maximum(0., np.maximum.accumulate(cumulative, axis=1))
    max_dd = np.max(-np.expm1(cumulative - high), axis=1)
    cagr = np.expm1(cumulative[:, -1] * (365 / indices.shape[1]))
    calmar = np.divide(cagr, max_dd, out=np.full_like(cagr, np.nan), where=max_dd > 0)
    return sharpe, calmar


def paired_bootstrap(paths, results, indices):
    groups = ("D1a", "STATIC_MATCH", "STATIC_CONST_DVOL", "BASE_A")
    metrics = {}
    for arm in groups:
        tape = np.log1p(paths[arm]).reshape(-1, 6)
        batches = [bootstrap_metrics(tape, cut) for cut in np.array_split(indices, 20)]
        metrics[arm] = tuple(np.concatenate(component) for component in zip(*batches, strict=True))
    evidence = {}
    for control in groups[1:]:
        comparison = {}
        for i, name in enumerate(("sharpe", "calmar")):
            differences = metrics["D1a"][i] - metrics[control][i]
            valid = differences[np.isfinite(differences)]
            a, b = results["D1a"]["metrics"]["FULL"], results[control]["metrics"]["FULL"]
            comparison[name] = {
                "observed_delta": a[name] - b[name],
                "one_sided_95_lower": float(np.quantile(valid, .05)) if len(valid) == BOOT_REPEATS else None,
                "valid_resamples": len(valid),
            }
        evidence[control] = comparison
    return evidence


def shuffle_summary(results):
    names = [name for name in results if name.startswith("SHUFFLE_DVOL_BLOCK_")]
    if len(names) != SHUFFLES:
        raise ValueError("Missing placebo repetitions")
    answer = {}
    for field in ("cagr", "sharpe", "calmar", "max_drawdown", "avg_gross_exposure",
                  "realized_ann_vol", "annual_turnover"):
        samples = np.asarray([results[name]["metrics"]["FULL"][field] for name in names])
        observed = results["D1a"]["metrics"]["FULL"][field]
        if not np.isfinite(samples).all():
            raise ValueError(f"Invalid shuffle statistic {field}")
        higher = field not in ("max_drawdown",)
        better = int(np.sum(observed > samples if higher else observed < samples))
        answer[field] = {
            "mean": float(samples.mean()), "median": float(np.median(samples)),
            "d1a_value": observed, "d1a_beats": better, "d1a_win_ratio": better / len(samples),
            "one_sided_empirical_p": (len(samples) - better + 1) / (len(samples) + 1)
            if field in ("cagr", "sharpe", "calmar", "max_drawdown") else None,
        }
    return answer


def gain_bridge(results):
    steps = ("BASE_A", "STATIC_MATCH", "STATIC_CONST_DVOL", "D1a")
    out = {}
    for field in ("sharpe", "calmar"):
        x = [results[name]["metrics"]["FULL"][field] for name in steps]
        deltas = np.diff(x)
        total = x[-1] - x[0]
        names = ("deleveraging_plus_deadband", "constant_formula_residual", "time_varying_dvol_residual")
        out[field] = {"total_delta": total, "components": {
            name: {"delta": float(change), "share_of_total": float(change / total) if abs(total) > 1e-12 else None}
            for name, change in zip(names, deltas, strict=True)
        }}
    return out


def classify(boot, shuffle, bridge, matched):
    both = {
        group: all((item["one_sided_95_lower"] or 0.) > 0 for item in boot[group].values())
        for group in ("STATIC_MATCH", "STATIC_CONST_DVOL")
    }
    placebo = all(shuffle[field]["one_sided_empirical_p"] <= .05 for field in ("sharpe", "calmar"))
    dominant = all(
        bridge[field]["total_delta"] > 0
        and (bridge[field]["components"]["deleveraging_plus_deadband"]["share_of_total"] or 0.) >= .5
        for field in ("sharpe", "calmar")
    )
    if matched and all(both.values()) and placebo:
        return "TRUE_DVOL_ALPHA"
    if matched and dominant and not any(both.values()) and not placebo:
        return "SELECTIVE_FILTER_ALPHA"
    return "MIXED"



def research(workers):
    if (START.isoformat(), END.isoformat(), len(GRID)) != (
        "2022-06-01T00:00:00+00:00", "2025-06-08T00:00:00+00:00", 6618,
    ):
        raise ValueError("Unexpected sample bounds")
    if qc060.CACHE.resolve() != qc060.CACHE or not qc060.CACHE.is_file():
        raise FileNotFoundError("QC-060's bounded DVOL cache is required")
    reference = json.loads(REFERENCE.read_bytes())
    if (reference["sample"]["first_open_utc"] != START.isoformat()
            or reference["sample"]["cutoff_exclusive_utc"] != END.isoformat()):
        raise ValueError("QC-060 reference window mismatch")
    observed, provenance = qc060.load_dvol(qc060.CACHE)
    if provenance["sha256"] != reference["dvol"]["sha256"]:
        raise ValueError("QC-060 DVOL cache provenance changed")
    median, lag, surrogates, orders, tail = placebo_hours(observed)
    universe = yaml.safe_load((ROOT / "configs/universe.yaml").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / "configs/live_canary_s2d.yaml").read_text(encoding="utf-8"))
    symbols = universe["top12_swap"]
    args = universe["top4_spot"], universe["top12_spot"], symbols
    spec = next(row for row in build_paper_tier_specs(*args) if row["id"] == S2D_TIER)
    fingerprint = configuration_hash(tier_configuration(spec))
    if fingerprint != cfg["strategy_fingerprint"] or fingerprint != CANARY_TARGETS[S2D_TIER][0]:
        raise ValueError("Frozen S2-D fingerprint mismatch")
    deadband = spec["risk"].rebalance_deadband_weight
    if deadband != .06 or spec["risk"].rebalance_every_n_bars != 6 or spec["strategy"].max_scale > 1.5:
        raise ValueError("Frozen deadband/cadence/cap differs")
    lot_rows, capture = load_contract_rules(ROOT, symbols)
    lots = {symbol: prior.Lot.from_metadata(row) for symbol, row in lot_rows.items()}
    prices, market, coverage = prior.load_market(ROOT, symbols, lots, Decimal(str(cfg["per_symbol_min_floor_usd"])),
                                               Decimal(str(cfg["venue_min_buffer"])))
    tape = DirectionTape(spec["strategy"])
    baseline_weights = prior.compute_signals(tape, prices, 6)
    tape.strategy.base = tape.capture.base
    real = aligned_market_dvol(observed)
    const = pd.Series(median, index=qc060.CLOCK).where(real.notna())
    variants = {"BASE_A": (baseline_weights, deadband),
                "D1a": (build_weights(tape, real), deadband),
                "STATIC_CONST_DVOL": (build_weights(tape, const), deadband),
                "LAG_DVOL_30D": (build_weights(tape, aligned_market_dvol(lag)), deadband),
                "DEADBAND_FILTER_ONLY_10": (baseline_weights, .10), "DEADBAND_FILTER_ONLY_12": (baseline_weights, .12)}
    for arm, surrogate in surrogates.items():
        variants[arm] = build_weights(tape, aligned_market_dvol(surrogate)), deadband
    amp_weights = {mult: build_weights(tape, real, mult) for mult in MULTIPLIERS}
    for mult in MULTIPLIERS[1:]:
        variants[f"D1a_X{mult:g}"] = amp_weights[mult], deadband
        variants[f"D1a_NO_DEADBAND_DISTORTION_X{mult:g}"] = amp_weights[mult], deadband * mult
    results = {capital: {} for capital in CAPITALS}
    paths = {capital: {} for capital in CAPITALS}
    static, risk_matching = {}, {}

    def record(payload):
        row, array = payload
        results[row["capital"]][row["name"]] = row
        paths[row["capital"]][row["name"]] = array
        return row["metrics"]["FULL"]

    def full(capital, name):
        return results[capital][name]["metrics"]["FULL"]

    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                             initargs=(spec, lots, market, cfg)) as pool:
        anchors = [Job(arm, capital, *variants[arm]) for capital in CAPITALS for arm in ("BASE_A", "D1a")]
        for result in pool.map(replay, anchors):
            record(result)
        verify_anchors(reference, results, paths)
        print("QC-062: QC-060 anchor metrics and both daily tapes match", flush=True)
        jobs = [Job(name, capital, weights, band) for capital in CAPITALS
                for name, (weights, band) in variants.items() if name not in ("BASE_A", "D1a")]
        for result in pool.map(replay, jobs):
            record(result)
        print(f"QC-062: {len(jobs) + len(anchors)} ledger paths complete; matching exposure and risk", flush=True)

        for capital in CAPITALS:
            base = full(capital, "BASE_A")
            target = full(capital, "D1a")["avg_gross_exposure"]
            calibration = {1.: "BASE_A"}
            def static_eval(k):
                if k not in calibration:
                    name = f"STATIC_CAL_{k:.9f}"
                    record(pool.submit(replay, Job(name, capital, scaled_targets(baseline_weights, k), deadband)).result())
                    calibration[k] = name
                return full(capital, calibration[k])["avg_gross_exposure"]
            probes = {0.: 0., 1.: base["avg_gross_exposure"]}
            for k, payload in zip((.25, .50, .75), pool.map(
                replay, [Job(f"STATIC_CAL_{k:.9f}", capital, scaled_targets(baseline_weights, k), deadband)
                         for k in (.25, .50, .75)]
            ), strict=True):
                probes[k] = record(payload)["avg_gross_exposure"]
                calibration[k] = payload[0]["name"]
            match = match_target(static_eval, target, EQUAL_EXPOSURE_TOL, probes, max_steps=12)
            if match["parameter"] == 0:
                static_eval(0.)
            chosen = calibration[match["parameter"]]
            results[capital]["STATIC_MATCH"] = {**results[capital][chosen], "name": "STATIC_MATCH"}
            paths[capital]["STATIC_MATCH"] = paths[capital][chosen]
            static[capital] = match

            amp_names = {m: "D1a" if m == 1 else f"D1a_X{m:g}" for m in MULTIPLIERS}
            preserve_names = {m: "D1a" if m == 1 else f"D1a_NO_DEADBAND_DISTORTION_X{m:g}" for m in MULTIPLIERS}
            def amp_eval(mult, key):
                if mult not in amp_names:
                    name = f"D1a_RISK_{mult:.9f}"
                    weights = amp_weights[mult] if mult in amp_weights else build_weights(tape, real, mult)
                    record(pool.submit(replay, Job(name, capital, weights, deadband)).result())
                    amp_names[mult] = name
                return full(capital, amp_names[mult])[key]
            risk_matching[capital] = {}
            for key in ("realized_ann_vol", "max_drawdown"):
                samples = {mult: full(capital, name)[key] for mult, name in amp_names.items()}
                risk = match_target(lambda m: amp_eval(m, key), base[key], RISK_TOL, samples, max_steps=9)
                m = risk["parameter"]
                if m not in preserve_names:
                    name = f"D1a_NO_DEADBAND_DISTORTION_RISK_{m:.9f}"
                    record(pool.submit(replay, Job(name, capital, build_weights(tape, real, m), deadband*m)).result())
                    preserve_names[m] = name
                risk_matching[capital][key] = {
                    **risk, "arm": amp_names[m], "deadband_preserved_arm": preserve_names[m],
                }
            for name in set(calibration.values()) - {"BASE_A"}:
                results[capital].pop(name)
                paths[capital].pop(name)

    indices = boot_indices(len(GRID) // 6)
    stats, verdicts = {}, {}
    for capital in CAPITALS:
        comparisons = paired_bootstrap(paths[capital], results[capital], indices)
        shuffles = shuffle_summary(results[capital])
        bridge = gain_bridge(results[capital])
        selected = classify(comparisons, shuffles, bridge, static[capital]["within_tolerance"])
        stats[capital] = {"bootstrap": comparisons, "shuffle_summary": shuffles, "gain_bridge": bridge}
        verdicts[capital] = selected
    overall = next(iter(verdicts.values())) if len(set(verdicts.values())) == 1 else "MIXED"
    return {
        "sample": reference["sample"], "dvol": provenance, "market_coverage": coverage,
        "contract_metadata_capture": capture, "s2d_fingerprint": fingerprint,
        "qc060_anchor_parity": True, "costs_per_side_bps": reference["cost_per_side_bps"],
        "deadband": deadband, "cadence_bars": 6, "multipliers": list(MULTIPLIERS),
        "risk_caps": {"model_scalar": spec["strategy"].max_scale, "single_weight": spec["strategy"].max_weight,
                      "target_gross": spec["strategy"].max_gross, "physical_risk_gross": spec["risk"].max_gross_exposure,
                      "physical_cap_300_usd": cfg["max_capital_usd"]},
        "placebo_spec": {"constant_dvol_median": median, "lag_hours": LAG_HOURS,
                         "block_hours": BLOCK_HOURS, "unchanged_tail_hours": tail, "orders": orders,
                         "seed": SEED, "shuffles": SHUFFLES, "constant_and_shuffle_are_in_sample_nulls": True},
        "bootstrap_spec": {"paired": True, "non_circular": True, "block_days": BOOT_DAYS,
                           "repetitions": BOOT_REPEATS, "seed": SEED, "alpha_one_sided": .05,
                           "calmar_drawdown": "4H within resampled contiguous daily blocks"},
        "static_calibration": static, "same_risk_calibration": risk_matching, "statistics_by_capital": stats,
        "verdict_by_capital": verdicts, "science_verdict": overall,
        "runs": results,
        "daily_returns_panel": {str(capital): {
            "dates_utc": [stamp.strftime("%Y-%m-%d") for stamp in GRID[::6]],
            "returns": {name: (np.prod(1 + array.reshape(-1, 6), axis=1) - 1).tolist()
                        for name, array in rows.items()}
        } for capital, rows in paths.items()},
    }


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def pp(value):
    return f"{100 * value:+.2f} pp"


def num(value):
    return "—" if value is None else f"{value:.3f}"


def _metrics_row(name, segment, metrics):
    m = metrics[segment]
    return (f"| {name} | {segment} | {pct(m['cagr'])} | {num(m['sharpe'])} | "
            f"{pct(m['realized_ann_vol'])} | {pct(m['max_drawdown'])} | {num(m['calmar'])} | "
            f"{pct(m['avg_gross_exposure'])} | {num(m['annual_turnover'])} |")


def render(data):
    lines = [
        "# QC-062 · D1a 等敞口归因与同风险回补", "",
        f"**总判定 {data['science_verdict']}**。全部证据来自 2022-06-01 至 2025-06-07 UTC 的同一连续样本，"
        "使用 6,618 根 4H 柱、冻结方向和物理账本，BASE_A 与 D1a 指标及逐日净收益逐项复现 QC-060。",
        "执行采用 6% 死区、原日度节奏、原币种/组合上限，单边 10 bps 佣金及 2.28 bps 滑点。"
        "放大只修改协方差/DVOL 混合公式的目标波动率。保门槛组将 6% 乘放大系数，保留原退出、物理步长、"
        "资本限额及风控；由于这些非线性与路径依赖，这组测试并不等于持仓逐笔严格同比。",
        f"常数 DVOL 为全期中位数 {pct(data['placebo_spec']['constant_dvol_median'])}。"
        "滞后组用 720 根小时柱、开头以首值填充。BTC/ETH 成对打乱 14 天整块，"
        f"固定随机种子 {SEED}，保持最后 {data['placebo_spec']['unchanged_tail_hours']} 小时尾块不动。"
        "常数和块打乱有意使用同一 IS 内重排信息作为零假设。",
        "双组 5 日移动块自助法共 2,000 次，配对使用同样的抽样块，Calmar 从块内 4H 路径重建最大回撤。"
        "显著门槛为两个静态对照的 ΔSharpe 和 ΔCalmar 单侧下界均为正，且打乱组两项经验 p 值均 ≤ 0.05。"
        "若两个风险调整指标的至少一半增益都可由等敞口静态对照解释，且没有成对显著证据，判为 SELECTIVE_FILTER_ALPHA。",
        "",
    ]
    table = ("| 路径 | 区间 | 净 CAGR | Sharpe | 实现年波动 | 最大回撤 | Calmar | 平均敞口 | 年换手(倍) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for cap, runs in data["runs"].items():
        match = data["static_calibration"][cap]
        lines.extend([f"## {cap} USD · {data['verdict_by_capital'][cap]}", "",
                      f"STATIC_MATCH 采用 k={match['parameter']:.9f}，实际平均总敞口 {pct(match['matched_value'])}，"
                      f"目标 {pct(match['target'])}，误差 {pp(match['gap'])}。", "", "### 实验 A · 因果对照", "", *table])
        for name in ("BASE_A", "D1a", "STATIC_MATCH", "STATIC_CONST_DVOL", "LAG_DVOL_30D",
                     "DEADBAND_FILTER_ONLY_10", "DEADBAND_FILTER_ONLY_12"):
            lines.append(_metrics_row(name, "FULL", runs[name]["metrics"]))
        stats = data["statistics_by_capital"][cap]
        lines.extend(["", "| 20 次块打乱 | 均值 | 中位数 | D1a 胜出次数 | 单侧经验 p |",
                      "|---|---:|---:|---:|---:|"])
        for field in ("cagr", "sharpe", "calmar", "max_drawdown", "avg_gross_exposure",
                      "realized_ann_vol", "annual_turnover"):
            values = stats["shuffle_summary"][field]
            fmt = num if field in ("sharpe", "calmar", "annual_turnover") else pct
            wins = f"{values['d1a_beats']}/20" if field in ("cagr", "sharpe", "calmar", "max_drawdown") else "—"
            lines.append(f"| {field} | {fmt(values['mean'])} | {fmt(values['median'])} | "
                         f"{wins} | {num(values['one_sided_empirical_p'])} |")
        lines.extend(["", "| D1a 减对照 | ΔSharpe | 95% 单侧下界 | ΔCalmar | 95% 单侧下界 |",
                      "|---|---:|---:|---:|---:|"])
        for arm, evidence in stats["bootstrap"].items():
            sharpe, calmar = evidence["sharpe"], evidence["calmar"]
            lines.append(f"| {arm} | {num(sharpe['observed_delta'])} | {num(sharpe['one_sided_95_lower'])} | "
                         f"{num(calmar['observed_delta'])} | {num(calmar['one_sided_95_lower'])} |")
        lines.extend(["", "增益桥接按 A → 等敞口静态 → 常数 DVOL → 真实 DVOL 依次相减。"
                      "份额可以为负或超过 100%，是受路径依赖影响的样本内归因，不能视作独立因果效应。"])
        for field, a in stats["gain_bridge"].items():
            shares = [pct(v["share_of_total"]) for v in a["components"].values()]
            lines.append(f"- Δ{field} {num(a['total_delta'])}，缩仓及死区 {shares[0]}、"
                         f"常数公式差额 {shares[1]}、DVOL 时变残差 {shares[2]}。")
        lines.extend(["", "### 实验 B · 同风险放大", "", *table])
        names = ["BASE_A", "D1a"]
        for mult in MULTIPLIERS[1:]:
            names.extend([f"D1a_X{mult:g}", f"D1a_NO_DEADBAND_DISTORTION_X{mult:g}"])
        for record in data["same_risk_calibration"][cap].values():
            for arm in ("arm", "deadband_preserved_arm"):
                if record[arm] not in names:
                    names.append(record[arm])
        for name in names:
            for segment in ("FULL", "Y1", "Y2", "Y3"):
                lines.append(_metrics_row(name, segment, runs[name]["metrics"]))
        lines.append("")
        for risk, values in data["same_risk_calibration"][cap].items():
            sizing = runs[values["arm"]]["metrics"]["FULL"]
            context = "达到 ±0.30 pp" if values["within_tolerance"] else "未达到 ±0.30 pp"
            lines.append(f"- {risk} 匹配倍率 {values['parameter']:.6f}×，{context}，"
                         f"差 {pp(values['gap'])}；净 CAGR {pct(sizing['cagr'])}，"
                         f"Sharpe {num(sizing['sharpe'])}，另一项风险见上表。保门槛对照 {values['deadband_preserved_arm']}。")
        lines.append("")
    lines.append("影子验证配置见回执。这里的风险倍率、常数和等敞口参数只用本 IS 求得。")
    return "\n".join(lines) + "\n"


def self_check():
    observed = pd.DataFrame(np.arange(26472 * 2).reshape(-1, 2), columns=["BTC", "ETH"],
                            index=pd.date_range(START + pd.Timedelta(hours=1), END, freq="h"))
    _, lag, paths, orders, tail = placebo_hours(observed)
    assert np.array_equal(lag.iloc[LAG_HOURS].to_numpy(), observed.iloc[0].to_numpy())
    assert len(set(tuple(order) for order in orders.values())) == SHUFFLES
    for series in paths.values():
        assert np.array_equal(np.sort(series.BTC.to_numpy()), observed.BTC.to_numpy())
        assert np.array_equal(series.iloc[-tail:].to_numpy(), observed.iloc[-tail:].to_numpy())
    match = match_target(lambda k: .4*k, .133, .003, {0.: 0., 1.: .4})
    assert match["within_tolerance"]
    rng = np.random.default_rng(SEED)
    values = rng.normal(.0001, .003, (10, 6))
    idx = np.array([np.arange(10), np.arange(10)[::-1]])
    sharpe, calmar = bootstrap_metrics(values, idx)
    assert np.isfinite(sharpe).all() and np.isfinite(calmar).all()
    assert abs(sharpe[0] - sharpe[1]) < 1e-12
    assert np.all(np.diff(boot_indices(12)[:, :BOOT_DAYS]) == 1)
    qc060.self_check()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("QC-062 multipliers, bootstrap, block permutations and cutoff self-check PASS")
        return
    if any(OUTPUT.with_suffix(suffix).exists() for suffix in (".json", ".md")):
        raise FileExistsError("QC-062 outputs already exist")
    started = perf_counter()
    report = research(args.workers)
    report["elapsed_seconds"] = round(perf_counter() - started, 2)
    texts = {".json": json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
             ".md": render(report)}
    for suffix, content in texts.items():
        with OUTPUT.with_suffix(suffix).open("x", encoding="utf-8") as file:
            file.write(content)
    print(f"QC-062 complete in {report['elapsed_seconds']:.2f}s: {report['science_verdict']}", flush=True)


if __name__ == "__main__":
    main()
