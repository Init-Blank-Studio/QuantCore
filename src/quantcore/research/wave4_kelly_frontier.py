"""QC-034 offline target-volatility frontier and circular block bootstrap."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import rankdata

from quantcore.analytics.metrics import configuration_hash, deflated_sharpe_ratio
from quantcore.data.derivatives_feed import BAR, cache_path, guard_frame
from quantcore.research.live_readiness_1a import MAINTENANCE, _run
from quantcore.research.study_s2e_combo import wick_prices
from quantcore.research.validate_1a import frozen_specs
from quantcore.research.wave3_oi_fullhist import BlendedS2D
from quantcore.research.wave3_oi_physical import LEVERAGE, PhysicalBroker, wick_audit
from quantcore.research.wave3_oi_stress import prepare
from quantcore.research.wave3_oi_basis import COST_BPS, DerivativeStrategy, signals
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy


START = pd.Timestamp("2021-12-01T00:00:00Z")
LAST = pd.Timestamp("2025-05-31T16:00:00Z")
IS_CUTOFF = pd.Timestamp("2025-05-31T23:59:59Z")
OOS_START = pd.Timestamp("2025-06-08T00:00:00Z")
TARGETS = (0.20, 0.25, 0.30, 0.35)
GROSS_CAPS = (1.20, 1.60)
MODELS = ("S2-D-12", "BLEND-85-15")
CAPITALS = (250, 300)
BARS_PER_YEAR = 2190
PATHS = 10_000
SEED = 340033
BLOCKS = (18, 42)


def guarded_partition(workspace, kind, symbol, first, last):
    if not START <= first <= last <= LAST or last + BAR >= OOS_START:
        raise ValueError("QC-034 cache read outside the authorized sample")
    root = workspace.resolve() / "data" / "derivatives"
    if root.resolve() != root:
        raise ValueError("QC-034 requires the sample-in derivatives directory")
    path = cache_path(root, kind, symbol, first)
    if not path.resolve().is_relative_to(root) or any(
        p.is_symlink() for p in (path, path.parent, path.parent.parent)
    ):
        raise ValueError("QC-034 cache path escapes the sample-in directory")
    if not path.is_file():
        return None
    data = pd.read_parquet(path, filters=[
        ("timestamp", ">=", first.to_pydatetime()),
        ("timestamp", "<=", last.to_pydatetime()),
    ])
    return guard_frame(data, first, last)


def fill_perp_gaps(workspace, symbol, candles):
    if candles is None or candles.empty:
        raise ValueError(f"No primary perpetual data for {symbol}")
    observed = pd.DatetimeIndex(candles["timestamp"])
    # The first observed candle defines eligibility for late listings.
    missing = pd.date_range(max(START, observed.min()), LAST, freq=BAR).difference(observed)
    if missing.empty:
        return candles, []
    name = symbol.replace("/", "_").replace(":", "__")
    root = workspace.resolve() / "data" / "binance_hist" / "ohlcv" / "binance" / "swap"
    path = root / f"{name}_4h.parquet"
    if root.resolve() != root or path.resolve().parent != root or path.is_symlink():
        raise ValueError("QC-034 backup cache path escapes the sample-in directory")
    if not path.is_file():
        return candles, []
    # Only open the missing timestamps; avoid replacing any frozen primary rows.
    columns = ["timestamp", "open", "high", "low", "close", "volume"]
    patch = pd.read_parquet(path, columns=columns, filters=[
        ("timestamp", "in", list(missing.to_pydatetime())),
        ("timestamp", ">=", START.to_pydatetime()),
        ("timestamp", "<=", LAST.to_pydatetime()),
    ])
    patch = guard_frame(patch, START, LAST)
    values = patch[columns[1:]]
    valid = (patch["timestamp"].isin(missing).all() and np.isfinite(values).all().all()
             and values[["open", "high", "low", "close"]].gt(0).all().all()
             and patch["volume"].ge(0).all()
             and patch["high"].ge(values[["open", "close", "low"]].max(axis=1)).all()
             and patch["low"].le(values[["open", "close"]].min(axis=1)).all())
    if not valid:
        raise ValueError(f"QC-034 invalid perpetual gap repair for {symbol}")
    result = guard_frame(pd.concat([candles, patch], ignore_index=True), START, LAST)
    return result, [stamp.isoformat() for stamp in patch["timestamp"]]


def load_inputs(workspace, symbols):
    frames = {}
    for kind in ("spot", "perp", "funding", "oi"):
        frames[kind] = {}
        for symbol in symbols:
            chunks = []
            for month in pd.date_range(START, LAST, freq="MS"):
                end = min(LAST, month + pd.offsets.MonthBegin() - pd.Timedelta(nanoseconds=1000))
                chunk = guarded_partition(workspace, kind, symbol, month, end)
                if chunk is not None and not chunk.empty:
                    chunks.append(chunk)
            frames[kind][symbol] = guard_frame(pd.concat(chunks, ignore_index=True)) if chunks else None
    repairs = {}
    for symbol in symbols:
        frames["perp"][symbol], patched = fill_perp_gaps(workspace, symbol, frames["perp"][symbol])
        if patched:
            repairs[symbol] = patched
    prices, funding, features = prepare(frames, symbols, LAST)
    coverage = {
        kind: {symbol: {"rows": len(frame), "first": frame["timestamp"].iloc[0].isoformat(),
                        "last": frame["timestamp"].iloc[-1].isoformat()}
               for symbol, frame in source.items()}
        for kind, source in frames.items()
    }
    return prices, funding, {symbol: signals(features[symbol]) for symbol in symbols}, coverage, repairs


def load_contract_rules(workspace, symbols):
    # Read only contract metadata from the QC-031 sample-in physical report.
    report = json.loads((workspace / "reports/wave3_oi_physical.json").read_text(encoding="utf-8"))
    rules = {symbol: report["contract_rules"][symbol] for symbol in symbols}
    for rule in rules.values():
        values = [rule[k] for k in ("step_size", "min_amt", "min_cost_usd", "taker_fee")]
        if not all(np.isfinite(values)) or min(values[:2]) <= 0 or values[2] < 0 or not 0 < values[3] < 0.05:
            raise ValueError("QC-031 BingX contract metadata is invalid")
    return rules, report["contract_rules_captured_utc"]


class MemoizedTargets(BaseStrategy):
    """Reuse identical pure signal calculations across books, preserving each engine's cadence."""

    def __init__(self, source):
        self.source = source
        self.backtest_history_bars = source.backtest_history_bars
        self.rebalance_every_n_bars = getattr(source, "rebalance_every_n_bars", 6)
        self.cache = {}

    def compute_targets(self, history, bar_ts):
        if bar_ts not in self.cache:
            self.cache[bar_ts] = self.source.compute_targets(history, bar_ts)
        return self.cache[bar_ts].copy()


def equity_returns(result, capital):
    frame = result.snapshots
    grid = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], utc=True))
    expected = pd.date_range(START, LAST, freq=BAR)
    if not grid.equals(expected):
        raise ValueError("QC-034 replay does not contain every authorized 4H slot")
    equity = frame["equity_usd"].to_numpy(dtype=float)
    return equity / np.r_[capital, equity[:-1]] - 1


def replay_book(prices, funding, spec, strategy, gross, costs, rules, candles, capital, work, physical):
    # The paper research book retains the existing $20 threshold. Mode A
    # applies actual BingX step sizes, quantity minimums and dynamic notional.
    risk = spec["risk"].model_copy(update={
        "initial_capital_usd": capital, "max_gross_exposure": gross,
        "max_single_asset_weight": 0.30, "rebalance_every_n_bars": 6,
        "min_order_notional_usd": 0 if physical else spec["risk"].min_order_notional_usd,
    })
    broker = PhysicalBroker(costs, rules) if physical else None
    result, engine = _run(prices, funding, spec, costs, START, LAST, work,
                          strategy=strategy, risk=risk, broker=broker)
    returns = equity_returns(result, capital)
    if not np.isfinite(returns).all() or np.any(returns <= -1):
        raise ValueError("QC-034 replay contains nonpositive equity; multiplicative resampling is invalid")
    log_equity = np.r_[0.0, np.cumsum(np.log1p(returns))]
    scale = np.sqrt(BARS_PER_YEAR)
    annual_vol = float(np.std(returns, ddof=0) * scale)
    stats = {
        "cagr": float(np.expm1(log_equity[-1] * BARS_PER_YEAR / len(returns))),
        "total_return": float(np.expm1(log_equity[-1])),
        "annualized_volatility": annual_vol,
        "sharpe": float(returns.mean() * BARS_PER_YEAR / annual_vol) if annual_vol > 0 else None,
        "closing_max_dd": float(-np.expm1(np.min(log_equity - np.maximum.accumulate(log_equity)))),
        "fills": result.fills_count, "permanent_halt": engine.risk_manager.permanent_halt,
        "observed_funding_settlements": result.ledger.funding_observed_settlements,
        "estimated_funding_settlements": result.ledger.funding_estimated_settlements,
        "max_closing_gross": float(result.snapshots["gross_exposure"].max()),
        "closing_gross_above_1_2_fraction": float(result.snapshots["gross_exposure"].gt(1.20).mean()),
        "wick": wick_audit(result, candles, capital),
    }
    if physical:
        rejected = Counter(a["reason"] for a in broker.attempts if a["reason"] is not None)
        attempts = len(broker.attempts)
        if attempts != result.fills_count + sum(rejected.values()):
            raise ValueError("QC-034 execution counts did not reconcile")
        stats.update(attempts=attempts, skip_rate=sum(rejected.values()) / attempts if attempts else None,
                     skip_reasons=dict(rejected))
    return stats, returns


def block_statistics(log_returns, length):
    extended = np.resize(log_returns, len(log_returns) + length - 1)
    sampled = sliding_window_view(extended, length)
    prefix = np.column_stack((np.zeros(len(log_returns)), np.cumsum(sampled, axis=1)))
    drawdown = np.max(np.maximum.accumulate(prefix, axis=1) - prefix, axis=1)
    return prefix[:, -1], prefix.min(axis=1), prefix.max(axis=1), drawdown


def circular_bootstrap(returns, block, *, paths=PATHS, seed=SEED, horizons=(2190, 4380)):
    """Combine exact within-block path statistics without materializing every 4H draw."""
    returns = np.asarray(returns, dtype=float)
    if not len(returns) or not np.isfinite(returns).all() or np.any(returns <= -1):
        raise ValueError("Bootstrap requires finite returns with positive equity")
    if block < 1 or paths < 1 or not horizons or min(horizons) < 1:
        raise ValueError("Bootstrap horizons, block size, and path count must be positive")
    log_returns = np.log1p(returns)
    rng = np.random.default_rng(seed)
    n_blocks = (max(horizons) + block - 1) // block
    indices = rng.integers(len(log_returns), size=(n_blocks, paths))
    full = block_statistics(log_returns, block)
    terminal = np.zeros(paths)
    minimum = np.zeros(paths)
    peak = np.zeros(paths)
    max_drawdown = np.zeros(paths)
    reports = {}

    def append(start, stats):
        total, low, high, drawdown = (column[start] for column in stats)
        return (terminal + total, np.minimum(minimum, terminal + low),
                np.maximum(peak, terminal + high),
                np.maximum.reduce((max_drawdown, drawdown, peak - (terminal + low))))

    for i, starts in enumerate(indices):
        left = i * block
        for bars in horizons:
            if left < bars <= left + block:
                use = full if bars - left == block else block_statistics(log_returns, bars - left)
                end, bottom, _, dd = append(starts, use)
                reports[str(bars)] = {
                    "p_soft_dd_25": float(np.mean(dd >= -np.log(0.75) - 1e-14)),
                    "p_hard_dd_40": float(np.mean(dd >= -np.log(0.60) - 1e-14)),
                    "p_floor_250": float(np.mean(bottom < np.log(150 / 250) - 1e-14)),
                    "p_floor_300": float(np.mean(bottom < np.log(150 / 300) - 1e-14)),
                    "end_equity_multiple_p5_p50_p95": np.quantile(np.exp(end), [0.05, 0.50, 0.95]).tolist(),
                    "expected_geometric_cagr": float(np.expm1(end.mean() * BARS_PER_YEAR / bars)),
                }
        terminal, minimum, peak, max_drawdown = append(starts, full)
    return reports


def kelly_frontier(returns):
    """Maximize empirical expected log growth on the positive-wealth domain."""
    r = np.asarray(returns, dtype=float)
    mean, vol = float(r.mean()), float(r.std())
    z = (r - mean) / vol if vol > 0 else None
    out = {"mean_4h": mean, "variance_4h": vol**2,
           "skewness": float(np.mean(z**3)) if z is not None else None,
           "kurtosis": float(np.mean(z**4)) if z is not None else None,
           "gaussian_kelly_approx": mean / vol**2 if vol > 0 else None,
           "reference_realized_annual_vol": vol * np.sqrt(BARS_PER_YEAR)}
    if mean <= 0:
        full = 0.0
    elif r.min() >= 0:
        full = None
    else:
        upper = np.nextafter(-1 / float(r.min()), 0)
        full = float(brentq(lambda f: np.mean(r / (1 + f * r)), 0, upper))
    out["fractions"] = {
        name: {"multiple": full * fraction if full is not None else None,
               "implied_annual_vol": vol * np.sqrt(BARS_PER_YEAR) * full * fraction if full is not None else None}
        for name, fraction in (("full", 1.0), ("half", 0.50), ("quarter", 0.25))
    }
    out["current_fraction_of_full"] = 1 / full if full else None
    return out


def registry_calibration(path):
    total = excluded = 0
    hashes = set()
    eligible = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            metadata = row.get("metadata", {})
            if row.get("config_hash"):
                hashes.add(row["config_hash"])
            if "oos" in str(metadata.get("split", "")).lower() or not metadata.get("end_utc"):
                excluded += 1
                continue
            end = pd.to_datetime(metadata["end_utc"], utc=True, errors="coerce")
            if pd.isna(end) or not end <= IS_CUTOFF:
                excluded += 1
                continue
            metrics = row.get("metrics", {})
            value = metrics.get("sharpe", (metrics.get("全期") or {}).get("sharpe"))
            if isinstance(value, (int, float)) and np.isfinite(value):
                digest = row.get("config_hash") or configuration_hash(metadata)
                eligible[digest] = float(value)
    return ({"registry_rows": total, "unique_config_hashes": len(hashes),
             "excluded_by_sample_label_or_end": excluded, "sample_in_sharpes": len(eligible)},
            list(eligible.values()))


def cscv_pbo(returns, blocks=8):
    """Rank the training winner out of fold across contiguous in-sample blocks."""
    if blocks < 2 or blocks % 2:
        raise ValueError("CSCV requires an even number of blocks")
    matrix = np.asarray(returns, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] < 2 or matrix.shape[0] < 2 * blocks:
        raise ValueError("CSCV requires aligned return histories for multiple candidates")
    partitions = np.array_split(matrix, blocks)
    all_blocks = set(range(blocks))

    def sharpes(indices):
        values = np.concatenate([partitions[j] for j in indices], axis=0)
        sd = values.std(axis=0)
        return np.divide(values.mean(axis=0), sd, where=sd > 0, out=np.zeros_like(sd))

    bad = splits = 0
    for train in combinations(range(blocks), blocks // 2):
        test = sorted(all_blocks.difference(train))
        training = sharpes(train)
        winners = training == training.max()
        ranks = rankdata(sharpes(test), method="average") / (matrix.shape[1] + 1)
        bad += float(np.mean(ranks[winners] < 0.5))
        splits += 1
    return {"pbo": bad / splits, "cscv_splits": splits, "candidate_count": matrix.shape[1], "blocks": blocks}


def run_grid_point(payload, target, gross):
    with open(payload, "rb") as handle:
        prices, funding, choices, spec, rules = pickle.load(handle)
    candles = wick_prices(prices)
    fees = {rule["taker_fee"] for rule in rules.values()}
    if len(fees) != 1:
        raise ValueError("Continuous book requires a common recorded BingX taker fee")
    base_costs = spec["costs"].model_copy(update={
        "taker_fee": fees.pop(), "slippage_bps": COST_BPS, "funding_rate_8h_default": 0.0,
    })
    cov = CovVolTargetTSMOMStrategy()
    cov.target_portfolio_ann_vol, cov.max_gross = target, gross
    core = MemoizedTargets(cov)
    overlay = MemoizedTargets(DerivativeStrategy("S3-B2", choices))
    grid = []
    with TemporaryDirectory(prefix="qc034-book-") as work:
        for model in MODELS:
            replay, tapes = {}, {}
            for cost_multiplier, capital in product((1, 2), (1000, *CAPITALS)):
                costs = base_costs.model_copy(update={"cost_multiplier": cost_multiplier})
                strategy = core if model == "S2-D-12" else BlendedS2D(model, 0.85, overlay, fast=core)
                book = f"{capital}_{cost_multiplier}x"
                replay[book], returns = replay_book(
                    prices, funding, spec, strategy, gross, costs, rules, candles, capital,
                    Path(work), physical=capital in CAPITALS,
                )
                if cost_multiplier == 2:
                    tapes[capital] = returns
                print(f"QC-034 replay {model} vol={target:.0%} gross={gross:.2f} {book}", flush=True)
            bootstrap = {str(capital): {str(block): circular_bootstrap(tape, block) for block in BLOCKS}
                         for capital, tape in tapes.items()}
            grid.append(({"model": model, "target_vol": target, "max_gross": gross,
                          "replays": replay, "bootstrap": bootstrap}, tapes[1000]))
    return grid


def safety_and_growth(row):
    wick = [book["wick"] for book in row["replays"].values()]
    complete = all(w["missing_position_bars"] == 0 and w["audited_position_bars"] > 0 for w in wick)
    floors, growth = {}, []
    for capital in CAPITALS:
        main = [row["bootstrap"][str(capital)][str(block)][str(BARS_PER_YEAR)] for block in BLOCKS]
        floors[str(capital)] = max(out[f"p_floor_{capital}"] for out in main)
        growth.extend(out["expected_geometric_cagr"] for out in main)
    return {
        "complete_wick_coverage": complete,
        "max_liquidation_bars": max(w["simulated_liquidation_count"] for w in wick),
        "worst_floor_probability": floors,
        "worst_expected_geometric_cagr": min(growth),
        "passes": complete and all(w["simulated_liquidation_count"] == 0 for w in wick)
        and all(value < .05 for value in floors.values()),
    }


def _config(row):
    return {key: row[key] for key in ("model", "target_vol", "max_gross")}


def recommendation(rows, gross):
    options = [row for row in rows if row["max_gross"] == gross and row["safety"]["passes"]]
    if not options:
        return None
    best = max(options, key=lambda row: (row["safety"]["worst_expected_geometric_cagr"], -row["target_vol"]))
    return {**_config(best), **best["safety"]}


def daily_returns(returns):
    series = pd.Series(np.log1p(returns), index=pd.date_range(START, LAST, freq=BAR))
    return np.expm1(series.resample("1D").sum().to_numpy())


def run_study(workspace, workers):
    spec = frozen_specs(workspace / "configs/universe.yaml")[0]["tsmom_multispeed"]
    symbols = tuple(spec["symbols"])
    prices, funding, choices, coverage, repairs = load_inputs(workspace, symbols)
    rules, capture = load_contract_rules(workspace, symbols)
    registry, sharpe_pool = registry_calibration(workspace / "experiments/trials.jsonl")
    grid = tuple(product(TARGETS, GROSS_CAPS))
    with TemporaryDirectory(prefix="qc034-grid-") as scratch:
        payload = Path(scratch) / "inputs.pkl"
        with payload.open("wb") as handle:
            pickle.dump((prices, funding, choices, spec, rules), handle, protocol=pickle.HIGHEST_PROTOCOL)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_grid_point, payload, *params) for params in grid]
            computed = [entry for future in futures for entry in future.result()]

    rows, trials, daily_tapes = [], [], []
    for row, tape in computed:
        daily = daily_returns(tape)
        daily_tapes.append(daily)
        row["dsr"] = deflated_sharpe_ratio(daily, sharpe_pool, registry["registry_rows"])
        row["safety"] = safety_and_growth(row)
        if row["target_vol"] == .25 and row["max_gross"] == 1.20:
            row["kelly"] = kelly_frontier(tape)
        for book, data in row["replays"].items():
            capital, multiplier = book.split("_")
            metadata = {
                "study": "QC-034", "split": "is_wave4_qc034_kelly", **_config(row),
                "capital_usd": int(capital), "cost_tier": f"taker_{multiplier}",
                "execution": "historical_mode_a" if int(capital) in CAPITALS else "continuous",
                "start_utc": START.isoformat(), "end_utc": LAST.isoformat(),
                "symbols": symbols, "taker_fee_by_symbol": {s: rules[s]["taker_fee"] for s in symbols},
                "slippage_bps_1x": COST_BPS,
            }
            trials.append({"config_hash": configuration_hash(metadata), "metadata": metadata, "metrics": data})
        rows.append(row)
    result = {
        "study": "QC-034", "start_utc": START.isoformat(), "last_bar_open_utc": LAST.isoformat(),
        "final_close_utc": (LAST + BAR).isoformat(), "cache_coverage": coverage, "engine_bars": len(tape),
        "perp_gap_repairs_from_binance_hist": repairs,
        "symbols": symbols, "contract_metadata_source": "QC-031 BingX public contract snapshot",
        "contract_metadata_captured_utc": capture, "contract_rules": rules,
        "maintenance_margin": MAINTENANCE, "initial_margin_leverage": LEVERAGE,
        "funding_source": "Binance historical measured settlements; missing settlements modeled as zero",
        "bootstrap_design": {"paths_per_cell_and_block": PATHS, "blocks": BLOCKS, "seed": SEED,
                             "horizons": (2190, 4380), "method": "circular 4h net return blocks"},
        "registry_calibration": registry,
        "pbo": cscv_pbo(np.column_stack(daily_tapes)),
        "recommendations": {str(gross): recommendation(rows, gross) for gross in GROSS_CAPS},
        "grid": rows, "trial_records": trials,
    }
    return result


def _pct(number):
    return "—" if number is None else f"{number:.2%}"


def _num(number):
    return "—" if number is None else f"{number:.3f}"


def render(report):
    registry = report["registry_calibration"]
    lines = [
        "# QC-034｜Wave-4 凯利边界与目标波动率",
        "",
        f"样本内开盘范围 {report['start_utc']} 至 {report['last_bar_open_utc']}，"
        f"收盘截止 {report['final_close_utc']}，共 {report['engine_bars']:,} 根 4H。"
        "各币只在缓存出现后进入引擎，依原策略累积其所需的因果窗口。",
        "",
        f"行情与已结算资金费来自既有 Binance 分区。4H 永续缺根仅用 Binance 第二份样本内缓存补齐，"
        f"共 {sum(map(len, report['perp_gap_repairs_from_binance_hist'].values()))} 个币种时点。执行用 QC-031 留存的 BingX 合约规则、币种 Taker 费率"
        f"和 {COST_BPS:g} bps（1×）滑点假设。2× 对费率和滑点同时加倍。两档敞口都按 2× 全仓保证金审计，"
        f"维护保证金假设为 {MAINTENANCE:.2%}。盘中压力用多头最低价和空头最高价同时标记，"
        "以历史收盘峰值与当根开盘孰高计算回撤。强平次数按达到门槛的 4H 根数统计。",
        "",
        "## 约束下的选择",
        "",
        "入围需所有 1×/2× 回放盘中零强平、持仓蜡烛齐全，且 $250、$300 的物理账户 1 年跌破 $150 的"
        "概率在两种块长下均低于 5%。按两种本金与块长里最低的几何 CAGR 最大化排序。",
        "",
    ]
    for gross, choice in report["recommendations"].items():
        if choice:
            floor = choice["worst_floor_probability"]
            lines.append(f"- Gross {gross}。{choice['model']}，目标 {choice['target_vol']:.0%}，保守几何 CAGR "
                         f"{_pct(choice['worst_expected_geometric_cagr'])}，$250/$300 下限概率 "
                         f"{_pct(floor['250'])}/{_pct(floor['300'])}。")
        else:
            lines.append(f"- Gross {gross}。本档没有组合同时通过预设门槛。")
    lines.extend(["", "Akira 的风险偏好选择（均取 2× 成本、18 根主测）", ""])
    for model in MODELS:
        base = next(row for row in report["grid"]
                    if row["model"] == model and row["target_vol"] == .25 and row["max_gross"] == 1.20)
        options = [row for row in report["grid"] if row["model"] == model and row["safety"]["passes"]]
        alt = max(options, key=lambda r: r["safety"]["worst_expected_geometric_cagr"]) if options else None
        baseline = base["bootstrap"]["250"]["18"]["2190"]
        lines.append(f"- {model}。A 保留 25% / 1.20，$250 年软回撤概率 "
                     f"{_pct(baseline['p_soft_dd_25'])}，几何 CAGR {_pct(baseline['expected_geometric_cagr'])}。")
        if alt and alt != base:
            candidate = alt["bootstrap"]["250"]["18"]["2190"]
            delta_dd = 100 * (candidate["p_soft_dd_25"] - baseline["p_soft_dd_25"])
            delta_cagr = 100 * (candidate["expected_geometric_cagr"] - baseline["expected_geometric_cagr"])
            lines.append(f"  B 选本策略通过的最高保守复利档 {alt['target_vol']:.0%} / {alt['max_gross']:.2f}，"
                         f"年软回撤概率变化 {delta_dd:+.2f} 个百分点，几何 CAGR 变化 {delta_cagr:+.2f} 个百分点。")
        elif alt is None:
            lines.append("  B 暂不提高油门，本策略没有档位通过全部约束。")
        else:
            lines.append("  B 如优先少触及软回撤线，可从下表比较 20% 档的概率和复利。")
    lines += [
        "", "## 全档真实引擎回放", "",
        "|策略|目标|Gross|本金/成本|CAGR|Sharpe|实年波|尾值收益|收盘 DD|盘中 DD|最低保证金|强平根|永久停机|跳单|",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in report["grid"]:
        for book, value in row["replays"].items():
            wick = value["wick"]
            lines.append(
                f"|{row['model']}|{row['target_vol']:.0%}|{row['max_gross']:.2f}|{book}|"
                f"{_pct(value['cagr'])}|{_num(value['sharpe'])}|{_pct(value['annualized_volatility'])}|"
                f"{_pct(value['total_return'])}|{_pct(value['closing_max_dd'])}|"
                f"{_pct(wick['worst_intraday_dd_pct'] / 100) if wick['worst_intraday_dd_pct'] is not None else '—'}|"
                f"{_pct(wick['min_margin_ratio'])}|{wick['simulated_liquidation_count']}|"
                f"{'是' if value['permanent_halt'] else '否'}|{_pct(value.get('skip_rate'))}|"
            )
    lines += [
        "", "## 10,000 条 4H 净收益路径", "",
        "反复抽取连续区块，以期初净值为第一个峰值。路径命中线只作触及计数，"
        "路径尾值沿原净收益块继续累计。尾值 P5/P50/P95 用初始资本倍数，"
        "几何 CAGR 是终值对数均值年化。每档连续账户及两档物理本金都使用自身的 2× 净收益序列。",
        "",
        "|策略|目标|Gross|收益来源本金|块长|年|P(软线)|P(硬线)|P($250<$150)|P($300<$150)|尾值 P5/P50/P95|几何 CAGR|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in report["grid"]:
        for capital, by_block in row["bootstrap"].items():
            for block, by_horizon in by_block.items():
                for periods, value in by_horizon.items():
                    quantiles = "/".join(_num(x) for x in value["end_equity_multiple_p5_p50_p95"])
                    lines.append(
                        f"|{row['model']}|{row['target_vol']:.0%}|{row['max_gross']:.2f}|{capital}|{block}|"
                        f"{int(periods) // BARS_PER_YEAR}|{_pct(value['p_soft_dd_25'])}|{_pct(value['p_hard_dd_40'])}|"
                        f"{_pct(value['p_floor_250'])}|{_pct(value['p_floor_300'])}|{quantiles}|"
                        f"{_pct(value['expected_geometric_cagr'])}|"
                    )
    lines += [
        "", "## 凯利、DSR 和 PBO", "",
        "凯利用 25% / 1.20 连续账户 2× 成本的 4H 净收益最大化经验期望对数增长，直接保留偏度、"
        "峰度及尾部形状。波动率为将该净收益线性缩放后的理论值。过高倍数可能越过保证金和引擎限制，"
        "实测决策以回放与 Bootstrap 为准。",
        "",
    ]
    for row in report["grid"]:
        if "kelly" not in row:
            continue
        result = row["kelly"]
        fractions = "、".join(f"{key} {_num(val['multiple'])}× / {_pct(val['implied_annual_vol'])}"
                             for key, val in result["fractions"].items())
        lines += [
            f"- {row['model']}。实际年波 {_pct(result['reference_realized_annual_vol'])}，"
            f"当前处于全凯利的 {_pct(result['current_fraction_of_full'])}。{fractions}。",
            f"  4H 均值 {result['mean_4h']:.8f}，方差 {result['variance_4h']:.8f}，"
            f"偏度 {_num(result['skewness'])}，峰度 {_num(result['kurtosis'])}，"
            f"高斯近似 {_num(result['gaussian_kelly_approx'])}×。",
        ]
    lines += [
        "",
        f"校准检索池共 {registry['registry_rows']} 行、{registry['unique_config_hashes']} 个唯一历史哈希。"
        f"DSR 以总行数计多重筛选惩罚，离散度取 {registry['sample_in_sharpes']} 条有数值的样本内历史 Sharpe，"
        "新候选以 2× 连续账户日频收益计算。历史试验共享样本与近似参数，DSR 作选择惩罚的敏感度参考。",
        f"QC-034 对 {report['pbo']['candidate_count']} 档的样本内对齐日收益切成 "
        f"{report['pbo']['blocks']} 个连续区块，CSCV {report['pbo']['cscv_splits']} 次的 "
        f"PBO 为 {_pct(report['pbo']['pbo'])}。历史登记表没有全池对齐收益矩阵，因此只计算 QC-034 的 PBO。",
        "",
        "|策略|目标|Gross|DSR|收盘 Gross >1.20 的根占比（2× 连续）|",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["grid"]:
        lines.append(f"|{row['model']}|{row['target_vol']:.0%}|{row['max_gross']:.2f}|{_pct(row['dsr'])}|"
                     f"{_pct(row['replays']['1000_2x']['closing_gross_above_1_2_fraction'])}|")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    outputs = [Path(f"reports/wave4_kelly_frontier.{ext}") for ext in ("json", "md")]
    if any(path.exists() for path in outputs):
        parser.error("QC-034 reports already exist")
    report = run_study(Path.cwd(), args.workers)
    contents = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", render(report))
    for path, content in zip(outputs, contents, strict=True):
        with path.open("x", encoding="utf-8") as file:
            file.write(content)
    print("QC-034 complete", flush=True)


if __name__ == "__main__":
    main()
