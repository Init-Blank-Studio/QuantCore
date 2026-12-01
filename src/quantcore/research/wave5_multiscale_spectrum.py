"""QC-045 bounded hourly return spectrum and causal multiscale replay."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.signal import correlate

from quantcore.analytics.metrics import configuration_hash
from quantcore.engine.runner import PortfolioEngine
from quantcore.research.live_readiness_1a import _run
from quantcore.research.study_s2e_combo import wick_prices
from quantcore.research.validate_1a import frozen_specs
from quantcore.research.wave3_oi_basis import COST_BPS
from quantcore.research.wave3_oi_physical import PhysicalBroker
from quantcore.research.wave4_kelly_frontier import BAR, LAST, START, daily_returns, equity_returns, load_contract_rules, load_inputs
from quantcore.research.wave4_mtf_1h_timing import HOUR, LAST as LAST_HOUR, load_hours
from quantcore.research.wave4_pbo_risk_math import REGIMES, exact_cscv
from quantcore.research.wave4_portfolio_opt import CausalCovariance, _run_stats, compare, pass_gates, vol_scaled
from quantcore.risk.manager import RiskManager
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_cov_rmt import TsmomCovRmtStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy


SCALES = {"1H": 1, "4H": 4, "12H": 12, "1D": 24, "3D": 72, "7D": 168, "28D": 672, "60D": 1440, "90D": 2160}
TREND = {"6h": 6, "1d": 24, "4d": 96, "12d": 288, "28d": 672, "60d": 1440, "90d": 2160}
BANDS = (("4d", "12d"), ("28d",), ("60d", "90d"))
FAMILY = ("S2-D-12", "P3-RMT", "MH-1", "MH-2", "MH-3")
BOOKS = (("continuous", 1000), ("mode_a_300", 300), ("mode_a_1000", 1000))
BAR_GRID = pd.date_range(START, LAST, freq=BAR)
HOUR_GRID = pd.date_range(START + HOUR, LAST_HOUR + HOUR, freq=HOUR)
EPS = 1e-12
METHOD_URLS = {
    "Lo–MacKinlay": "https://web.mit.edu/Alo/www/Papers/lo-mackinlay-88.html",
    "Gârleanu–Pedersen": "https://w4.stern.nyu.edu/facdir/lpederse/papers/DynamicTrading.pdf",
}


def hourly_closes(frames):
    close = {}
    for symbol, frame in frames.items():
        opens = pd.DatetimeIndex(frame["timestamp"])
        if (opens.empty or opens.tz is None or not opens.is_unique or not opens.is_monotonic_increasing
                or not opens.isin(HOUR_GRID - HOUR).all()):
            raise ValueError(f"QC-045 hourly prices outside the authorized grid: {symbol}")
        values = frame["close"].to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("Nonpositive or nonfinite hourly mark")
        close[symbol] = pd.Series(values, index=opens + HOUR)
    return pd.DataFrame(close).reindex(HOUR_GRID)


def runs(values):
    indices = np.flatnonzero(np.isfinite(values))
    for group in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
        if len(group):
            yield values[group]


def variance_ratios(log_prices, horizons):
    """Overlapping debiased variance ratios and heteroskedasticity-robust z."""
    segments = list(runs(np.diff(np.asarray(log_prices, dtype=float))))
    result = {}
    for k in horizons:
        usable = [x for x in segments if len(x) >= max(3, 2 * k)]
        n = sum(map(len, usable))
        overlap = sum(len(x) - k + 1 for x in usable)
        if not n:
            result[k] = {"vr": None, "z": None, "overlaps": overlap}
            continue
        mean = sum(x.sum() for x in usable) / n
        centered = [x - mean for x in usable]
        sum_squares = sum(float(x @ x) for x in centered)
        if sum_squares <= EPS:
            result[k] = {"vr": None, "z": None, "overlaps": overlap}
            continue
        if k == 1:
            result[k] = {"vr": 1.0, "z": None, "overlaps": n}
            continue

        weighted_lags = (2 * (1 - np.arange(1, k) / k))**2
        long_ss = correction = robust = 0.0
        for x in centered:
            prefix = np.r_[0.0, np.cumsum(x)]
            changes = prefix[k:] - prefix[:-k]
            long_ss += float(np.sum(changes**2))
            correction += k * len(changes) * (1 - k / len(x))
            square = x**2
            acov = correlate(square, square, method="fft")
            robust += float(weighted_lags @ np.maximum(0, acov[len(x):len(x) + k - 1]))
        vr = (long_ss / correction) / (sum_squares / (n - 1))
        var = robust / sum_squares**2
        result[k] = {"vr": float(vr), "z": float((vr - 1) / np.sqrt(var)) if var > EPS else None,
                     "overlaps": overlap}
    return result

def sign_correlations(log_prices, hours):
    steps = np.diff(np.asarray(log_prices, dtype=float))
    complete = len(steps) // hours * hours
    # Anchor every non-overlapping interval to the first timestamp in its regime.
    signs = np.sign(steps[:complete].reshape(-1, hours).sum(axis=1))
    result = {}
    for lag in (1, 2, 3):
        left, right = signs[:-lag], signs[lag:]
        usable = np.isfinite(left) & np.isfinite(right)
        a, b = left[usable], right[usable]
        result[str(lag)] = {"pairs": len(a), "rho": float(np.corrcoef(a, b)[0, 1])
                            if len(a) >= 3 and a.std() > EPS and b.std() > EPS else None}
    return result


def spectrum(close):
    log_prices = np.log(close)
    windows = {"全期": log_prices, **{k: log_prices.loc[a:b] for k, (a, b) in REGIMES.items()}}
    result = {}
    for name, window in windows.items():
        variants = {s: variance_ratios(window[s], tuple(SCALES.values())) for s in window}
        groups = {}
        for label, hours in SCALES.items():
            items = {s: {**variants[s][hours], "sign_acf": sign_correlations(window[s], hours)} for s in window}
            available = [row["vr"] for row in items.values() if row["vr"] is not None]
            median = float(np.median(available)) if available else None
            regimes = ("insufficient" if median is None else "near_random" if abs(median - 1) <= .05
                       else "mean_reversion" if median < 1 else "trend_persistence")
            groups[label] = {
                "median_vr": median, "descriptive_regime": regimes, "valid_assets": len(available),
                "significant_up_assets": sum(r["z"] is not None and r["z"] >= 1.96 for r in items.values()),
                "significant_down_assets": sum(r["z"] is not None and r["z"] <= -1.96 for r in items.values()),
                "assets": items,
            }
        result[name] = groups
    return result


def signal_tables(close, decision_labels):
    """Hourly close stamps are availability, 4H open stamps are engine labels."""
    available = decision_labels + BAR
    log_close = np.log(close)
    sigma = log_close.diff().rolling(168, min_periods=120).std()
    signals = {}
    for label, hours in TREND.items():
        observed = close.notna().rolling(hours + 1).sum().eq(hours + 1)
        ratios = ((log_close - log_close.shift(hours)) / (sigma.where(sigma > EPS) * np.sqrt(hours)))
        signals[label] = ratios.where(observed).clip(-1, 1).reindex(available).set_axis(decision_labels)
    daily_vol = (sigma * np.sqrt(24)).reindex(available).set_axis(decision_labels)
    prices4 = close.reindex(available).set_axis(decision_labels)
    return signals, daily_vol, prices4


def scaled_book(signal, daily_vol):
    weights = (signal / daily_vol.where(daily_vol > EPS)).fillna(0.0)
    gross = weights.abs().sum(axis=1)
    return weights.div(gross.where(gross > EPS), axis=0).fillna(0.0) * .8


def mean_signal(tables):
    combined = tables[0].copy()
    for table in tables[1:]:
        combined += table
    return combined / len(tables)


def agree(signs):
    return np.abs(np.mean(np.sign(np.nan_to_num(signs, nan=0.0)), axis=0))


def reschedule(frame, stride, buffer):
    values = frame.fillna(0.0).to_numpy()
    held = np.zeros_like(values)
    last = np.zeros(values.shape[1])
    for i, row in enumerate(values):
        if i % stride == 0:
            last = np.where(np.abs(row - last) >= buffer, row, last)
        held[i] = last
    return pd.DataFrame(held, index=frame.index, columns=frame.columns)


def raw_allocations(signals, daily_vol, prices4):
    standalone = {name: scaled_book(table, daily_vol) for name, table in signals.items()}
    bands = [mean_signal([signals[k] for k in band]) for band in BANDS]
    band_targets = [scaled_book(signal, daily_vol) for signal in bands]
    asset_returns = prices4.pct_change(fill_method=None)
    # Exposure from the prior decision earns the completed 4H return.
    shadow = pd.concat([
        (target.shift(1) * asset_returns).sum(axis=1, min_count=1).rename(i)
        for i, target in enumerate(band_targets)
    ], axis=1)
    sigma = shadow.rolling(90, min_periods=45).std()
    inv = (1 / sigma.where(sigma > EPS)).where(shadow.notna()).fillna(0.0)
    active = pd.concat([frame.abs().sum(axis=1).gt(EPS).rename(i) for i, frame in enumerate(band_targets)], axis=1)
    inv = inv.where(active, 0)
    parity = inv.div(inv.sum(axis=1).where(lambda x: x > EPS), axis=0)
    active_equal = active.div(active.sum(axis=1).where(lambda x: x > 0), axis=0)
    parity = parity.fillna(active_equal).fillna(0.0)
    mh1 = sum(frame.mul(parity[i], axis=0) for i, frame in enumerate(band_targets))
    fast = reschedule(bands[0].where(bands[0].abs() >= .5, 0.0), 6, 0.0)
    middle, slow = reschedule(bands[1], 18, .04), reschedule(bands[2], 42, .04)
    mh2 = scaled_book((fast + middle + slow) / 3, daily_vol)
    agreement = pd.DataFrame(agree(np.stack([frame.to_numpy() for frame in bands])),
                             index=prices4.index, columns=prices4.columns)
    return standalone, mh1, mh2, agreement


class TableTargets(BaseStrategy):
    backtest_history_bars = 92

    def __init__(self, table):
        self.table = table

    def compute_targets(self, history, bar_ts):
        return {s: float(w) for s, w in self.table.loc[bar_ts].items() if s in history}


class StandaloneTargets(TableTargets):
    def __init__(self, table, covariance):
        super().__init__(table)
        self.covariance = covariance

    def compute_targets(self, history, bar_ts):
        raw = super().compute_targets(history, bar_ts)
        names, cov = self.covariance.read(history, bar_ts)
        if any(s not in names and abs(w) > EPS for s, w in raw.items()) or not names:
            return dict.fromkeys(raw, 0.0)
        weights = np.array([raw.get(s, 0.0) for s in names])
        shrink = .70 * cov + .30 * np.diag(np.diag(cov))
        return dict.fromkeys(raw, 0.0) | dict(zip(names, vol_scaled(weights, shrink).tolist(), strict=True))


class AgreementTargets(BaseStrategy):
    backtest_history_bars = TsmomCovRmtStrategy.backtest_history_bars

    def __init__(self, votes):
        self.source = TsmomCovRmtStrategy()
        self.votes = votes

    def compute_targets(self, history, bar_ts):
        return {s: w * (.5 + .5 * self.votes.at[bar_ts, s])
                for s, w in self.source.compute_targets(history, bar_ts).items()}


class MatchedRisk(RiskManager):
    def __init__(self, config, workspace, daily_vol, costs):
        super().__init__(config, workspace)
        self.vol = daily_vol
        self.costs = costs

    def _build_orders(self, *, timestamp, approved, current_weights, force_flatten, **kwargs):
        if not force_flatten:
            previous = pd.Timestamp(timestamp) - BAR
            if previous not in self.vol.index:
                return []
            filtered = {}
            for symbol, weight in approved.items():
                current = current_weights.get(symbol, 0.)
                sigma = self.vol.at[previous, symbol]
                if abs(current) > EPS and (weight * current <= 0 or abs(weight) < abs(current)):
                    # Preserve ordinary reductions and exits.
                    filtered[symbol] = weight if weight * current >= 0 else 0.
                if (np.isfinite(sigma) and sigma > EPS and
                        abs(weight - current) >= max(.02, self.costs[symbol] / sigma)):
                    filtered[symbol] = weight
            # Dropping individual buys can increase directional net risk. Reapply caps to
            # the effective target including untouched holdings before handing off.
            effective = {s: filtered.get(s, current_weights.get(s, 0.0)) for s in approved}
            gross, net = sum(abs(w) for w in effective.values()), abs(sum(effective.values()))
            if gross > self.config.max_gross_exposure or net > self.config.max_net_exposure:
                scale = min(1., self.config.max_gross_exposure / max(gross, EPS),
                            self.config.max_net_exposure / max(net, EPS))
                filtered = {s: w * scale for s, w in effective.items()}
            approved = filtered
        return super()._build_orders(timestamp=timestamp, approved=approved, current_weights=current_weights,
                                     force_flatten=force_flatten, **kwargs)


class MatchedEngine(PortfolioEngine):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.risk_manager = MatchedRisk(self.risk_manager.config, self.risk_manager.workspace_root,
                                        self.strategy.causal_vol, self.strategy.oneway)


def close_price_edge(ledger):
    """Gross price PnL from decision marks on closed quantity, before fees/slip/funding."""
    holdings = {}
    pnl = entry_notional = 0.0
    events = 0
    for fill in ledger.fills:
        signed = fill.qty if fill.side.value.lower() == "buy" else -fill.qty
        prior, entry = holdings.get(fill.symbol, (0.0, 0.0))
        mark = fill.decision_price
        if prior * signed < 0:
            closed = min(abs(prior), abs(signed))
            pnl += closed * np.sign(prior) * (mark - entry)
            entry_notional += closed * entry
            events += 1
        after = prior + signed
        if abs(after) <= EPS or prior * after <= 0:
            entry = mark
        elif prior * signed > 0:
            entry = (abs(prior) * entry + abs(signed) * mark) / abs(after)
        holdings[fill.symbol] = (after, entry)
    return {"closed_trade_events": events, "gross_price_pnl_usd": float(pnl),
            "gross_edge_bps": float(pnl / entry_notional * 10_000) if entry_notional > EPS else None}


def make_strategy(label, tables, fees):
    standalone, mh1, mh2, agreement, daily_vol = tables
    engine = PortfolioEngine
    if label in TREND:
        strategy = StandaloneTargets(standalone[label], CausalCovariance())
    elif label == "S2-D-12":
        strategy = CovVolTargetTSMOMStrategy()
    elif label == "P3-RMT":
        strategy = TsmomCovRmtStrategy()
    elif label == "MH-3":
        strategy = AgreementTargets(agreement)
    else:
        strategy = TsmomCovRmtStrategy()
        strategy.base = TableTargets(mh1 if label == "MH-1" else mh2)
        if label == "MH-2":
            strategy.causal_vol = daily_vol
            strategy.oneway = {s: 2 * fee for s, fee in fees.items()}
            engine = MatchedEngine
    return strategy, engine


def replay_job(payload, labels, excluded=None):
    with open(payload, "rb") as handle:
        prices, funding, spec, rules, tables = pickle.load(handle)
    if excluded is not None:
        for mapping in (prices, funding, rules):
            del mapping[excluded]
        spec["symbols"] = [s for s in spec["symbols"] if s != excluded]
        signals, daily_vol, prices4 = tables
        signals = {k: v.drop(columns=excluded) for k, v in signals.items()}
        tables = signals, daily_vol.drop(columns=excluded), prices4.drop(columns=excluded)
    signals, daily_vol, prices4 = tables
    strategies = (*raw_allocations(signals, daily_vol, prices4), daily_vol)
    fees = {s: row["taker_fee"] + COST_BPS / 10_000 for s, row in rules.items()}
    captured_fees = {row["taker_fee"] for row in rules.values()}
    if len(captured_fees) != 1:
        raise ValueError("QC-045 continuous books require a common captured Taker fee")
    base = spec["costs"].model_copy(update={"taker_fee": captured_fees.pop(), "slippage_bps": COST_BPS,
                                           "funding_rate_8h_default": 0.0})
    candles = wick_prices(prices) if excluded is None else None
    output = {}
    with TemporaryDirectory(prefix="qc045-engine-") as work:
        for label in labels:
            rows = {}
            if excluded is not None:
                cases = (("continuous", 1000, 2),)
            elif label in TREND:
                cases = (("continuous", 1000, 1), ("continuous", 1000, 2))
            else:
                cases = tuple((name, capital, cost) for (name, capital), cost in product(BOOKS, (1, 2)))
            for book, capital, multiplier in cases:
                physical = book != "continuous"
                strategy, engine_type = make_strategy(label, strategies, fees)
                cost = base.model_copy(update={"cost_multiplier": multiplier})
                risk = spec["risk"].model_copy(update={
                    "initial_capital_usd": capital, "max_gross_exposure": 1.20, "max_single_asset_weight": .30,
                    "rebalance_every_n_bars": 1 if label in TREND else 6,
                    "rebalance_deadband_weight": .02 if label == "MH-2" else spec["risk"].rebalance_deadband_weight,
                    "min_order_notional_usd": 0 if physical else spec["risk"].min_order_notional_usd,
                })
                broker = PhysicalBroker(cost, rules) if physical else None
                run, engine = _run(prices, funding, spec, cost, START, LAST, Path(work), strategy=strategy,
                                   risk=risk, engine_type=engine_type, broker=broker)
                stats = _run_stats(run, engine, broker, candles, capital, physical, wicks=physical)
                stats.update(close_price_edge(run.ledger))
                tape = daily_returns(equity_returns(run, capital)) if excluded is None else None
                rows[f"{book}_{multiplier}x"] = (stats, tape)
            output[label] = rows
    print(f"QC-045 {'/'.join(labels)} | {excluded or 'full-universe'} complete", flush=True)
    return output


def evaluate(full, omitted):
    models = {}
    for model in FAMILY[2:]:
        books = {}
        for baseline in FAMILY[:2]:
            delta = lambda case: compare(full[model][case][0], full[baseline][case][0])
            loo = {s: compare(results[model]["continuous_2x"][0], results[baseline]["continuous_2x"][0])
                   for s, results in omitted.items()}
            physical = full[model]
            gates = pass_gates(delta("continuous_2x"), loo, delta("mode_a_300_2x"),
                               [physical[f"mode_a_300_{multiplier}x"][0]["wick"] for multiplier in (1, 2)])
            gates["mode_a_1000_zero_liquidation_and_complete"] = all(
                (wick := physical[f"mode_a_1000_{cost}x"][0]["wick"])["simulated_liquidation_count"] == 0
                and wick["missing_position_bars"] == 0 and wick["audited_position_bars"] > 0 for cost in (1, 2)
            )
            books[baseline] = {
                "continuous_2x": delta("continuous_2x"), "mode_a_300_2x": delta("mode_a_300_2x"),
                "loo": loo, "loo_joint": sum(v["sharpe_delta"] > EPS and v["drawdown_delta"] <= EPS
                                             for v in loo.values()), "gates": gates,
            }
        models[model] = {"compared_to": books, "verdict": "PASS" if all(
            all(base["gates"].values()) for base in books.values()
        ) else "FAIL"}
    return models


def run_study(workspace, workers):
    spec = frozen_specs(workspace / "configs/universe.yaml")[0]["tsmom_multispeed"]
    symbols = tuple(spec["symbols"])
    hourly, hour_coverage = load_hours(workspace, symbols)
    close = hourly_closes(hourly)
    spectra = spectrum(close)
    del hourly
    prices, funding, _, cache_coverage, patches = load_inputs(workspace, symbols)
    rules, capture = load_contract_rules(workspace, symbols)
    signals = signal_tables(close, BAR_GRID)
    with TemporaryDirectory(prefix="qc045-grid-") as scratch:
        payload = Path(scratch) / "data.pkl"
        with payload.open("wb") as file:
            pickle.dump((prices, funding, spec, rules, signals), file, protocol=pickle.HIGHEST_PROTOCOL)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            full_jobs = [pool.submit(replay_job, payload, (variant,)) for variant in (*FAMILY, *TREND)]
            loo_jobs = {s: pool.submit(replay_job, payload, FAMILY, s) for s in symbols}
            full = {k: v for task in full_jobs for k, v in task.result().items()}
            omitted = {s: task.result() for s, task in loo_jobs.items()}
    daily = {f"{label}|{book}": tape for label, study in full.items() for book, (_, tape) in study.items()}
    panel = pd.DataFrame(daily, index=pd.date_range(START.normalize(), LAST.normalize(), freq="D"))
    if not np.isfinite(panel.to_numpy()).all():
        raise ValueError("QC-045 aligned daily returns contain missing values")
    primary = [f"{label}|continuous_2x" for label in FAMILY]
    expanded = [*primary, *(f"{label}|continuous_2x" for label in TREND)]
    pbo = {"fusion_and_frozen": exact_cscv(panel[primary]),
           "with_standalone_trends": exact_cscv(panel[expanded])}
    pbo["fusion_and_frozen"]["columns"] = primary
    pbo["with_standalone_trends"]["columns"] = expanded
    correlation = panel[expanded[len(primary):]].corr()
    normalized = {label: {name: stats for name, (stats, _) in config.items()} for label, config in full.items()}
    trials = []
    for dropped, books in [(None, full), *omitted.items()]:
        for label, dataset in books.items():
            for case, (metrics, _) in dataset.items():
                metadata = {
                    "study": "QC-045", "split": "is_wave5_qc045_multiscale", "model": label, "book": case,
                    "dropped": dropped, "start_utc": START.isoformat(), "end_utc": LAST.isoformat(),
                    "lookback_hours": TREND.get(label), "symbols": [s for s in symbols if s != dropped],
                }
                trials.append({"config_hash": configuration_hash(metadata), "metadata": metadata, "metrics": metrics})
    return {
        "study": "QC-045", "start_utc": START.isoformat(), "spectrum_end_close_utc": HOUR_GRID[-1].isoformat(),
        "replay_end_close_utc": (LAST + BAR).isoformat(), "version": 1, "symbols": list(symbols),
        "sources": METHOD_URLS, "hourly_coverage": hour_coverage, "4h_cache_coverage": cache_coverage,
        "4h_gap_repair": patches, "bingx_rule_captured_utc": capture,
        "spectrum": spectra, "replays": normalized, "standalone_daily_correlation_2x": {
            a.split("|")[0]: {b.split("|")[0]: None if pd.isna(value) else float(value) for b, value in values.items()}
            for a, values in correlation.to_dict().items()
        },
        "daily_returns_panel": {"utc_dates": panel.index.strftime("%Y-%m-%d").tolist(),
                                "columns": {k: panel[k].tolist() for k in panel}},
        "pbo": pbo, "adjudication": evaluate(full, omitted), "trial_records": trials,
    }


def render(report):
    pct = lambda x: "—" if x is None else f"{100*x:.2f}%"
    num = lambda x: "—" if x is None else f"{x:.3f}"
    lines = [
        "# QC-045｜多时间尺度频谱与跨尺度融合", "",
        f"1H 统计截至 {report['spectrum_end_close_utc']}，统一 4H 回放截至 "
        f"{report['replay_end_close_utc']}。Top-12 只用既有 Binance 样本内缓存，"
        "成交使用旧 BingX 合约元数据、实测 Taker 费率、1.14 bps 模拟滑点与 8H 实测资金费。", "",
        "VR 按连续小时子序列重叠计算并做有限样本校正，z 用异方差稳健估计。"
        "中位数距 1 不超过 0.05 标为近随机游走；显著性列为单币双侧 |z|≥1.96 的方向计数，"
        "不合并为组合显著性。符号相关基于不重叠收益，晚上市或缺根不补造价格。"
        "1H 是 VR 的单位基准，长尺度有效符号对数及单币统计见 JSON。", "",
        "| 区间 | 尺度 | Top-12 VR 中位 | 描述 | 有效币 | 显著上/下 | 符号 ACF1/2/3 中位 |",
        "|---|---|---:|---|---:|---|---|",
    ]
    for period, scales in report["spectrum"].items():
        for label, row in scales.items():
            correlations = []
            for lag in ("1", "2", "3"):
                usable = [data["sign_acf"][lag]["rho"] for data in row["assets"].values()
                          if data["sign_acf"][lag]["rho"] is not None]
                correlations.append(num(float(np.median(usable)) if usable else None))
            regime = {"near_random": "近随机", "mean_reversion": "均值回归", "trend_persistence": "趋势持续",
                      "insufficient": "未足样本"}[row["descriptive_regime"]]
            lines.append(f"|{period}|{label}|{num(row['median_vr'])}|{regime}|{row['valid_assets']}|"
                         f"{row['significant_up_assets']}/{row['significant_down_assets']}|{' / '.join(correlations)}|")
    lines += [
        "", "## 单尺度净收益与成交毛利", "",
        "七档信号从已收盘 1H 数据计算，在同一 4H 成交引擎逐根调仓。毛利用交易决策价和持仓均价匹配已平数量，"
        "按入场名义额加权，未扣费／资金费。30 bps 是工单自定的毛利门槛。", "",
        "|回看|1× Sharpe|2× Sharpe|2× CAGR|2× MaxDD|2× 年换手|2× 平仓毛利 bps|距 30 bps|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in TREND:
        one, two = (report["replays"][label][f"continuous_{cost}x"] for cost in (1, 2))
        edge = two["gross_edge_bps"]
        lines.append(f"|{label}|{num(one['sharpe'])}|{num(two['sharpe'])}|{pct(two['cagr'])}|"
                     f"{pct(two['max_drawdown'])}|{num(two['annualized_turnover_x'])}|{num(edge)}|"
                     f"{num(edge - 30 if edge is not None else None)}|")
    correlations = report["standalone_daily_correlation_2x"]
    lines.extend(["", "|2× 日收益|" + "|".join(TREND) + "|",
                  "|---|" + "|".join("---:" for _ in TREND) + "|"])
    for label in TREND:
        lines.append(f"|{label}|" + "|".join(num(correlations[label][other]) for other in TREND) + "|")
    lines += [
        "", "## 融合裁决与留一币", "",
        "MH-1 按 4–12d / 28d / 60–90d 分带，用滞后一根持仓形成的影子腿 90 根实现波动率倒数配权。"
        "MH-2 快/中/慢信号按 1/3/7 日更新，快带强度门槛 0.5、中慢带分数缓冲 0.04；"
        "小变动相对实际持仓低于 max(2pp, 2×单边成本/日波动) 时跳过，保留减仓和平仓。"
        "MH-3 用 abs(mean(sign)) 形成共振系数，冻结 RMT 权重乘 0.5+0.5×系数。"
        "两基线和融合均在相同 4H 引擎按各自风控节奏执行。", "",
        "|模型|对照|2× ΔSharpe|2× ΔMaxDD|2× Δ年换手|LOO 双改善|$300 ΔSharpe|$300 ΔMaxDD|裁决|",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for label, verdict in report["adjudication"].items():
        for base, row in verdict["compared_to"].items():
            live, physical = row["continuous_2x"], row["mode_a_300_2x"]
            lines.append(f"|{label}|{base}|{num(live['sharpe_delta'])}|{pct(live['drawdown_delta'])}|"
                         f"{num(live['turnover_delta'])}|{row['loo_joint']}/12|{num(physical['sharpe_delta'])}|"
                         f"{pct(physical['drawdown_delta'])}|{verdict['verdict']}|")
    lines += [
        "", "## 全期和分段真实引擎表现", "",
        "|模型|账本与成本|区间|累计收益|CAGR|Sharpe|收盘 MaxDD|年换手|",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, entries in report["replays"].items():
        for book, overall in entries.items():
            for section, row in {"全期": overall, **overall["regimes"]}.items():
                lines.append(f"|{label}|{book}|{section}|{pct(row['return'])}|{pct(row['cagr'])}|"
                             f"{num(row['sharpe'])}|{pct(row['max_drawdown'])}|{num(row['annualized_turnover_x'])}|")
    lines += [
        "", "## 物理模式与盘中极值", "",
        "|模型|账本与成本|跳单|盘中 MaxDD|最低保证金|强平根|持仓缺根|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, entries in report["replays"].items():
        for book, row in entries.items():
            if "physical" in row:
                wick = row["wick"]
                lines.append(f"|{label}|{book}|{pct(row['physical']['skip_rate'])}|"
                             f"{num(wick['worst_intraday_dd_pct'])}%|{pct(wick['min_margin_ratio'])}|"
                             f"{wick['simulated_liquidation_count']}|{wick['missing_position_bars']}|")
    lines += ["", "## 对齐净收益与 CSCV", "",
              "JSON 保存全样本每个候选、成本档与账本的对齐日收益，供后续 PBO。"
              "本页 CSCV 使用 16 段、12,870 个对称切分的 2× 连续净收益。"]
    for name, row in report["pbo"].items():
        lines.append(f"- {name}，{row['candidates']} 列，PBO {pct(row['pbo'])}，"
                     f"验证对训练 Sharpe 斜率 {num(row['oos_on_is_sharpe_slope'])}。")
    lines.extend(["", "方法来源 " + " · ".join(f"[{k}]({v})" for k, v in report["sources"].items())])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 13))
    args = parser.parse_args()
    outputs = [Path(f"reports/wave5_multiscale_spectrum.{e}") for e in ("json", "md")]
    if any(path.exists() for path in outputs):
        parser.error("QC-045 reports already exist")
    report = run_study(Path.cwd(), args.workers)
    contents = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", render(report))
    for path, body in zip(outputs, contents, strict=True):
        with path.open("x", encoding="utf-8") as file:
            file.write(body)
    print("QC-045 complete", flush=True)


if __name__ == "__main__":
    main()
