"""QC-048 synchronized bar-permutation test for four frozen strategy books."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from quantcore.data.derivatives_feed import BAR, CUTOFF, guard_frame
from quantcore.research.live_readiness_1a import _run, _table
from quantcore.research.validate_1a import frozen_specs
from quantcore.research.wave3_oi_basis import COST_BPS, DerivativeStrategy, feature_frame, signals
from quantcore.research.wave3_oi_fullhist import CANDIDATE, BlendedS2D, fetch_oi
from quantcore.research.wave4_kelly_frontier import START, LAST, fill_perp_gaps, guarded_partition
from quantcore.strategies.tsmom_cov_rmt import TsmomCovRmtStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy

try:
    from numba import njit
except ImportError:
    def njit(function):
        return function

SEED = 48012026
N = 1000
MODEL_NAMES = ("1A", "S2-D", "P3-RMT", "BLEND-85-15")
METRICS = ("sharpe", "cagr", "calmar")
GRID = pd.date_range(START, LAST, freq=BAR)
FIELDS = ("open", "high", "low", "close")
CAPITAL = 10_000.0
EPS = 1e-10
ANNUAL = 2190


def load_bounded(root, symbols):
    sources = {}
    repair = {}
    for kind in ("perp", "spot", "funding"):
        sources[kind] = {}
        for symbol in symbols:
            frames = []
            for month in pd.date_range(START, LAST, freq="MS"):
                limit = min(LAST, month + pd.offsets.MonthBegin() - pd.Timedelta(microseconds=1))
                frame = guarded_partition(root, kind, symbol, month, limit)
                if frame is not None and not frame.empty:
                    frames.append(frame)
            if not frames:
                raise ValueError(f"No bounded QC-048 {kind} input for {symbol}")
            frame = guard_frame(pd.concat(frames, ignore_index=True), START, LAST)
            if kind == "perp":
                frame, repair[symbol] = fill_perp_gaps(root, symbol, frame)
                if (frame["timestamp"] + BAR > CUTOFF).any():
                    raise ValueError("QC-048 found a candle closing outside the authorized window")
            sources[kind][symbol] = frame
    cache = root.resolve() / "data" / "derivatives"
    if cache.resolve() != cache:
        raise ValueError("QC-048 expected the sample-in derivatives cache")
    from quantcore.data.derivatives_feed import cache_path
    from quantcore.research.wave3_oi_fullhist import oi_partitions

    for symbol, first, last in oi_partitions(symbols):
        path = cache_path(cache, "oi", symbol, first)
        if not path.resolve().is_relative_to(cache) or not START <= first <= last <= CUTOFF:
            raise ValueError("QC-048 OI path or timestamp escapes sample-in")
    oi, status = fetch_oi(cache, symbols, 12, download=False)
    if any(v.get("uncached") for v in status.values()):
        raise ValueError("Missing existing bounded OI cache")
    price = sources["perp"]
    settle = {s: f.loc[f["timestamp"].eq(f["timestamp"].dt.floor("8h"))] for s, f in sources["funding"].items()}
    frames = {s: feature_frame(sources["spot"][s], price[s], settle[s], oi[s], START, LAST) for s in symbols}
    ohlc = np.stack([price[s].set_index("timestamp").reindex(GRID)[list(FIELDS)].to_numpy() for s in symbols], axis=1)
    rates = np.column_stack([settle[s].set_index("timestamp")["funding_rate"].reindex(GRID) for s in symbols])
    basis = np.column_stack([frames[s]["basis"] for s in symbols])
    oic = np.column_stack([frames[s]["oi_change"] for s in symbols])
    return price, settle, frames, ohlc, rates, basis, oic, repair


def anchors(ohlc):
    available = np.isfinite(ohlc[:, :, 0])
    whole = np.isfinite(ohlc).all(axis=2)
    if not np.array_equal(available, whole) or np.any(ohlc[available] <= 0):
        raise ValueError("Missing or invalid OHLC geometry")
    if (np.any(ohlc[:, :, 1][available] < np.maximum(ohlc[:, :, 0], ohlc[:, :, 3])[available])
            or np.any(ohlc[:, :, 2][available] > np.minimum(ohlc[:, :, 0], ohlc[:, :, 3])[available])):
        raise ValueError("OHLC extrema do not enclose opening and closing")
    if not available.any(axis=0).all():
        raise ValueError("Missing entire price history")
    first = available.argmax(axis=0)
    last = len(available) - 1 - available[::-1].argmax(axis=0)
    for col, (a, b) in enumerate(zip(first, last, strict=True)):
        if not available[a:b + 1, col].all():
            raise ValueError("QC-048 found an internal OHLC gap after bounded gap repair")
    return available, first, last


def encode_bars(ohlc):
    available, first, last = anchors(ohlc)
    logs = np.log(ohlc)
    relatives = logs[:, :, 1:] - logs[:, :, 0:1]
    gap = np.zeros(available.shape)
    gap[1:] = logs[1:, :, 0] - logs[:-1, :, 3]
    gap[first, np.arange(len(first))] = 0.0
    return available, first, last, gap, relatives


def make_strata(available, first, settlement):
    # Hold the first real bar of each listed market fixed. All other synchronized rows
    # exchange only with the same market-availability and UTC funding-settlement class.
    fixed = set(first.tolist())
    groups = {}
    for row, (listing, settles) in enumerate(zip(available, settlement, strict=True)):
        if row not in fixed:
            groups.setdefault((listing.tobytes(), bool(settles)), []).append(row)
    return tuple(np.asarray(indices, dtype=int) for indices in groups.values())


def draw_order(length, strata, rng):
    permutation = np.arange(length)
    for rows in strata:
        permutation[rows] = rng.permutation(rows)
    return permutation


def permute_bars(original, codec, order):
    available, first, last, gap, relative = codec
    values = np.full_like(original, np.nan)
    for col, (a, b) in enumerate(zip(first, last, strict=True)):
        selected = order[a:b + 1]
        gaps, shape = gap[selected, col], relative[selected, col]
        movement = gaps + shape[:, 2]
        prefix = np.r_[0.0, np.cumsum(movement[:-1])]
        log_open = np.log(original[a, col, 0]) + prefix + gaps
        values[a:b + 1, col, 0] = np.exp(log_open)
        values[a:b + 1, col, 1:] = np.exp(log_open[:, None] + shape)
        # Re-anchor after rounding. Keep the final candle's internal geometry intact.
        values[b, col] *= original[b, col, 3] / values[b, col, 3]
        values[b, col, 3] = original[b, col, 3]
        values[a, col, 0] = original[a, col, 0]
        if a != b:
            values[a, col] = original[a, col]
    if not np.array_equal(np.isfinite(values[:, :, 0]), available):
        raise ValueError("QC-048 permutation changed asset availability")
    return values


def contemporaneous(ohlc):
    close = np.log(ohlc[:, :, 3])
    returns = np.diff(close, axis=0)
    common = np.isfinite(returns).all(axis=1)
    return np.corrcoef(returns[common], rowvar=False)


def intrabar_lag(ohlc):
    returns = np.log(ohlc[:, :, 3] / ohlc[:, :, 0])
    values = []
    for series in returns.T:
        mask = np.isfinite(series[1:] + series[:-1])
        values.append(float(np.corrcoef(series[:-1][mask], series[1:][mask])[0, 1]))
    return float(np.mean(values))


def invariant_errors(real, synthetic, codec, matrix):
    _, first, last, _, _ = codec
    symbols = np.arange(len(first))
    open_error = np.max(np.abs(real[first, symbols, 0] - synthetic[first, symbols, 0]))
    close_error = np.max(np.abs(real[last, symbols, 3] - synthetic[last, symbols, 3]))
    corr_error = np.max(np.abs(contemporaneous(synthetic) - matrix))
    return float(max(open_error, close_error)), float(corr_error)


def p_value(real, draws):
    draws = np.asarray(draws, dtype=float)
    if draws.ndim != 1 or len(draws) < 1 or not np.isfinite(draws).all() or not math.isfinite(real):
        raise ValueError("Need a finite nonempty empirical null")
    return (np.count_nonzero(draws >= real) + 1) / (len(draws) + 1)


def grade(p):
    return "STRONG PASS" if p < .01 else "BORDERLINE" if p < .05 else "FAIL"


def trailing(values, times, length):
    window = np.lib.stride_tricks.sliding_window_view(values, length, axis=0)
    return window[times - length + 1]


def fast_trend(close, times):
    out = np.zeros((len(times), close.shape[1]))
    ready = times >= 361
    t = times[ready]
    if not len(t):
        return out
    last = close[t]
    vote = np.zeros_like(last)
    for lag in (12, 36, 72, 168, 360):
        window = trailing(close, t, lag)
        middle = .5 * (window.max(axis=2) + window.min(axis=2))
        past = close[t - lag]
        vote += ((last > past) & (last > middle)).astype(float) - ((last < past) & (last < middle))
    prices = trailing(close, t, 43)
    vol = np.std(np.diff(np.log(prices), axis=2), axis=2, ddof=1) * np.sqrt(ANNUAL)
    vol = np.where(np.isfinite(vol) & (vol >= .05), vol, .50)
    n = np.isfinite(last).sum(axis=1)
    enough = np.isfinite(close[t - 361]) & np.isfinite(last)
    out[ready] = np.where(enough, vote / 5 * np.minimum(1.5, .45 / vol) / n[:, None], 0)
    return out


def scale_weights(weights, covariance):
    var = np.einsum("...i,...ij,...j->...", weights, covariance, weights, optimize=True)
    projected = np.sqrt(np.maximum(0., var) * ANNUAL)
    gross = np.abs(weights).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.minimum.reduce((np.full(len(weights), 1.5), .30 / np.max(np.abs(weights), axis=1),
                                   1.2 / gross, np.where(projected > EPS, .25 / projected, np.inf)))
    return weights * np.where(gross <= EPS, 1, scale)[:, None]


def fast_covariance(close, times, trend):
    s2d, rmt = np.zeros_like(trend), np.zeros_like(trend)
    keep = (times >= 90) & np.any(trend != 0, axis=1)
    t = times[keep]
    if not len(t):
        return s2d, rmt
    windows = trailing(close, t, 91)
    returns = windows[:, :, 1:] / windows[:, :, :-1] - 1
    valid = np.isfinite(returns).all(axis=2)
    centered = np.where(valid[:, :, None], returns, 0)
    centered = centered - centered.mean(axis=2, keepdims=True)
    sample = (centered @ centered.transpose(0, 2, 1)) / 89
    variance = np.diagonal(sample, axis1=1, axis2=2)
    idx = np.arange(close.shape[1])
    shrink = .70 * sample
    shrink[:, idx, idx] += .30 * variance
    w = trend[keep]
    s2d[keep] = np.where(np.all(valid | (w == 0), axis=1)[:, None], scale_weights(w, shrink), 0)

    orders = np.flatnonzero(keep)
    good = valid & (np.sqrt(variance * 89 / 90) > EPS)
    for mask in np.unique(good, axis=0):
        group = np.flatnonzero((good == mask).all(axis=1) & np.all((abs(w) <= EPS) | good, axis=1))
        cols = np.flatnonzero(mask)
        if not len(group) or not len(cols):
            continue
        data = sample[group[:, None, None], cols[None, :, None], cols[None, None, :]]
        sd = np.sqrt(np.diagonal(data, axis1=1, axis2=2))
        outer = sd[:, :, None] * sd[:, None, :]
        eigen, vector = np.linalg.eigh(data / outer)
        noise = eigen <= (1 + np.sqrt(len(cols) / 90)) ** 2
        n = noise.sum(axis=1)
        means = (np.where(noise, eigen, 0).sum(axis=1) / np.maximum(n, 1))[:, None]
        eigen = np.where(noise, means, eigen)
        cov = (vector * np.maximum(eigen, EPS)[:, None, :]) @ vector.transpose(0, 2, 1)
        weights = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
        norm = weights[:, :, None] * weights[:, None, :]
        cov = (cov + cov.transpose(0, 2, 1)) * .5 / norm * outer
        rmt[orders[group, None], cols] = scale_weights(w[group[:, None], cols], cov)
    return s2d, rmt


@njit
def capped_slow(vol, direction):
    output = np.zeros(vol.shape)
    for row in range(vol.shape[0]):
        inverse = np.zeros(vol.shape[1])
        for col in range(vol.shape[1]):
            if direction[row, col] != 0 and np.isfinite(vol[row, col]) and vol[row, col] > 1e-12:
                inverse[col] = 1.0 / vol[row, col]
        limit = min(1., (inverse > 0).sum() * .25)
        while limit > 1e-12 and inverse.sum() > 0:
            total = inverse.sum()
            capped = False
            for col in range(inverse.size):
                weight = limit * inverse[col] / total
                if weight > .25:
                    output[row, col] = .25 * direction[row, col]
                    inverse[col] = -inverse[col]
                    capped = True
            if not capped:
                for col in range(inverse.size):
                    output[row, col] += limit * inverse[col] / total * direction[row, col]
                break
            for col in range(inverse.size):
                if inverse[col] < 0:
                    inverse[col] = 0
                    limit -= .25
    return output


def fast_slow(close, basis, rates, change, times, settlement):
    result = np.zeros((len(times), close.shape[1]))
    ts = times[(times >= 42) & (times % 12 == 0)]
    prior = trailing(basis, ts - 1, 42)
    median = np.median(prior, axis=2)
    spread = prior.std(axis=2, ddof=1)
    z = np.divide(basis[ts] - median, spread, out=np.full_like(spread, np.nan), where=spread > 0)
    funding = trailing(np.where(settlement[:, None], rates, 0.), ts - 1, 6).sum(axis=2) / 3
    pct = close[ts] / close[ts - 6] - 1
    direction = np.select([(change[ts] <= -.05) & (z <= -1.5),
                           (change[ts] >= .08) & (pct >= .03) & (z >= 1.5) & (funding >= 0)],
                          [1, -1], default=0)
    vol = np.diff(np.log(trailing(close, ts, 43)), axis=2).std(axis=2, ddof=1)
    result[np.searchsorted(times, ts)] = capped_slow(vol, direction)
    return np.repeat(result[::2], 2, axis=0)[:len(times)]


def targets(ohlc, basis, rates, oi, settlement):
    close = ohlc[:, :, 3]
    decide = np.arange(0, len(ohlc), 6)
    trend = fast_trend(close, decide)
    s2d, rmt = fast_covariance(close, decide, trend)
    slow = fast_slow(close, basis, rates, oi, decide, settlement)
    return np.stack((trend, s2d, rmt, .85 * s2d + .15 * slow))


@njit
def replay_book(opens, closes, rates, funding_grid, weights, constants):
    capital, weight_max, gross_max, net_max, min_order, band, soft, hard, daily, cooldown_bars, fee, slip = constants
    length, n = opens.shape
    cash = peak = risk_peak = day_base = capital
    qty = np.zeros(n)
    path = np.full(length, capital)
    previous_day = -1
    halted = permanent = False
    cooldown = fills = 0
    proposed = np.zeros(n)
    deltas = np.zeros(n)
    for i in range(length):
        if funding_grid[i]:
            for j in range(n):
                if abs(qty[j]) >= 1e-12 and np.isfinite(opens[i, j]) and np.isfinite(rates[i, j]):
                    cash -= qty[j] * opens[i, j] * rates[i, j]
        if i > 0:
            equity = cash
            for j in range(n):
                if abs(qty[j]) >= 1e-12:
                    equity += qty[j] * opens[i, j]
            highest = max(equity, peak)
            hard_dd = max(0., (highest - equity) / highest)
            rebalance = (i - 1) % 6 == 0
            if permanent or hard_dd >= hard:
                halted = permanent = True
            else:
                risk_peak = max(risk_peak, equity)
                soft_dd = max(0., (risk_peak - equity) / risk_peak)
                if i // 6 != previous_day:
                    previous_day = i // 6
                    day_base = equity
                daily_loss = max(0., (day_base - equity) / day_base) if day_base > 0 else 0.
                if halted:
                    cooldown = max(0, cooldown - 1)
                    if cooldown == 0:
                        halted = False
                        soft_dd = daily_loss = 0.
                        risk_peak = day_base = equity
                if not halted:
                    if soft_dd >= soft:
                        halted = True
                        cooldown = int(cooldown_bars)
                    elif daily_loss >= daily:
                        halted = True
                        cooldown = max(1, int(cooldown_bars) // 3)

            if halted or (rebalance and equity > 1e-6):
                gross = net = 0.
                for j in range(n):
                    w = weights[(i - 1) // 6, j]
                    proposed[j] = max(-weight_max, min(weight_max, w)) if not halted else 0.
                    gross += abs(proposed[j])
                if gross > gross_max:
                    for j in range(n):
                        proposed[j] *= gross_max / gross
                for j in range(n):
                    net += proposed[j]
                if abs(net) > net_max:
                    for j in range(n):
                        proposed[j] *= net_max / abs(net)
                for j in range(n):
                    deltas[j] = 0.
                    mark = opens[i, j]
                    if not np.isfinite(mark):
                        continue
                    if halted:
                        delta = -qty[j] * mark
                        is_exit = abs(qty[j]) > 1e-12
                    else:
                        current = (qty[j] * mark) / equity
                        move = proposed[j] - current
                        is_exit = abs(proposed[j]) < 1e-9 and abs(current) > 1e-9
                        if not is_exit and abs(move) < band:
                            continue
                        delta = move * equity
                    if abs(delta) < min_order and not (is_exit and abs(delta) >= 1.):
                        continue
                    if abs(delta / mark) > 1e-12:
                        deltas[j] = delta
                for j in np.argsort(deltas):
                    delta = deltas[j]
                    if delta == 0:
                        continue
                    price = opens[i, j]
                    filled = delta / price if not halted else -qty[j]
                    execution = price * (1 + slip if filled > 0 else 1 - slip)
                    cash -= filled * execution
                    cash -= abs(filled) * execution * fee
                    qty[j] += filled
                    if abs(qty[j]) < 1e-12:
                        qty[j] = 0.
                    fills += 1
        equity = cash
        for j in range(n):
            if abs(qty[j]) >= 1e-12:
                equity += qty[j] * closes[i, j]
        path[i] = equity
        peak = max(peak, equity)
    return path, fills


def metrics(values):
    equity = np.asarray(values, dtype=float)
    if not np.isfinite(equity).all() or equity.min() <= 0:
        raise ValueError("Nonpositive QC-048 replay equity")
    days = np.r_[equity[5::6], equity[-1]] if len(equity) % 6 else equity[5::6]
    returns = days / np.r_[CAPITAL, days[:-1]] - 1
    std = float(returns.std(ddof=1))
    sharpe = float(returns.mean()) * math.sqrt(365) / std if std > 0 else 0.0
    cagr = (float(equity[-1]) / CAPITAL) ** (ANNUAL / len(equity)) - 1
    maxdd = float((1 - equity / np.maximum.accumulate(np.r_[CAPITAL, equity])[1:]).max())
    return {"sharpe": sharpe, "cagr": cagr, "calmar": cagr / maxdd if maxdd else 0.0,
            "max_drawdown": maxdd, "terminal_equity_usd": float(equity[-1])}


def fast_replay(ohlc, basis, rates, oi, settlement, constants):
    by_model = targets(ohlc, basis, rates, oi, settlement)
    result, paths, fills = {}, {}, {}
    for model, w in zip(MODEL_NAMES, by_model, strict=True):
        equity, fills[model] = replay_book(ohlc[:, :, 0], ohlc[:, :, 3], rates, settlement, w, constants)
        paths[model] = equity
        result[model] = metrics(equity)
    return result, paths, fills


def replay_settings(spec):
    impact = COST_BPS / 10_000 * 2
    commission = .0005 * 2
    cost = spec["costs"].model_copy(update={"taker_fee": .0005, "slippage_bps": COST_BPS,
                                           "cost_multiplier": 2., "funding_rate_8h_default": 0.})
    risk = spec["risk"].model_copy(update={"initial_capital_usd": CAPITAL, "max_gross_exposure": 1.20,
                                           "max_single_asset_weight": .30, "rebalance_every_n_bars": 6})
    if not risk.allow_short:
        raise ValueError("QC-048 frozen swap risk must permit shorts")
    cfg = np.array([CAPITAL, risk.max_single_asset_weight, risk.max_gross_exposure, risk.max_net_exposure,
                    risk.min_order_notional_usd, risk.rebalance_deadband_weight, risk.max_trailing_drawdown_pct,
                    risk.max_hard_drawdown_pct, risk.max_daily_loss_pct, risk.cooldown_bars_after_halt,
                    commission, impact], dtype=float)
    return risk, cost, cfg


def calibrate(spec, price, rates, features, ohlc, rate_matrix, basis, oi, settlement, symbols):
    risk, cost, settings = replay_settings(spec)
    fast, curves, fills = fast_replay(ohlc, basis, rate_matrix, oi, settlement, settings)
    choices = {s: signals(f) for s, f in features.items()}
    models = (MultiSpeedTSMOMStrategy(), CovVolTargetTSMOMStrategy(), TsmomCovRmtStrategy(),
              BlendedS2D("BLEND-85-15", .85, DerivativeStrategy(CANDIDATE, choices)))
    calibration = {}
    arrays = targets(ohlc, basis, rate_matrix, oi, settlement)
    with TemporaryDirectory(prefix="qc048-calibration-") as work:
        for index, (model, strategy) in enumerate(zip(MODEL_NAMES, models, strict=True)):
            native, _ = _run(price, rates, spec, cost, START, LAST, Path(work), strategy=strategy, risk=risk)
            stamp = pd.DatetimeIndex(native.snapshots["timestamp"])
            if not stamp.equals(GRID):
                raise ValueError("QC-048 runner real-data grid drift")
            equity = native.snapshots["equity_usd"].to_numpy()
            canonical = metrics(equity)
            errors = {k: abs(canonical[k] - fast[model][k]) for k in METRICS}
            path_error = float(np.max(np.abs(equity - curves[model])))
            valid = (max(errors.values()) < 1e-8 and path_error < 1e-6 and len(native.ledger.fills) == fills[model])
            calibration[model] = {"certified": valid, "native": canonical, "accelerated": fast[model],
                                  "absolute_metric_error": errors, "max_equity_difference_usd": path_error,
                                  "native_fills": len(native.ledger.fills), "fast_fills": fills[model]}
            if not valid:
                # Diagnose the first differing target for a parity failure rather than continue into the null.
                checker = models[index] if index < 3 else BlendedS2D(
                    "BLEND-85-15", .85, DerivativeStrategy(CANDIDATE, choices),
                )
                sliced = {s: price[s].set_index("timestamp") for s in symbols}
                for row_no, t in enumerate(GRID[::6]):
                    history = {s: f.loc[:t] for s, f in sliced.items() if f.index[0] <= t}
                    expected = checker.compute_targets(history, t)
                    error = np.max(np.abs(arrays[index, row_no] - [expected.get(s, 0.) for s in symbols]))
                    if error > 1e-9:
                        calibration[model]["first_target_mismatch"] = [t.isoformat(), float(error)]
                        break
    return calibration, settings


def init_worker(payload):
    global CONTEXT
    CONTEXT = payload


def run_batch(first, last):
    ohlc, rates, basis, oi, settlement, settings, codec, strata, matrix = CONTEXT
    output = []
    for i in range(first, last):
        rng = np.random.default_rng(np.random.SeedSequence((SEED, i)))
        order = draw_order(len(ohlc), strata, rng)
        synthetic = permute_bars(ohlc, codec, order)
        endpoint, correlation = invariant_errors(ohlc, synthetic, codec, matrix)
        if not (endpoint < 1e-9 and correlation < 1e-12):
            raise ValueError(f"QC-048 joint tape invariant failed for draw {i}: {endpoint}, {correlation}")
        results, _, _ = fast_replay(synthetic, basis[order], rates[order], oi[order], settlement, settings)
        output.append({"draw": i, "models": results, "endpoints_usd_error": endpoint, "correlation_error": correlation,
                       "mean_intrabar_lag1": intrabar_lag(synthetic),
                       "order_sha256": hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()})
    return output


def summary(calibration, rows):
    result = {}
    for model in MODEL_NAMES:
        result[model] = {}
        for metric in METRICS:
            real = calibration[model]["native"][metric]
            values = [r["models"][model][metric] for r in rows]
            p = p_value(real, values)
            q = np.quantile(values, [.5, .95, .99])
            result[model][metric] = {"real": real, "p50": float(q[0]), "p95": float(q[1]), "p99": float(q[2]),
                                     "exceedances": sum(value >= real for value in values),
                                     "p_value": p, "verdict": grade(p)}
    return result


def study(root, workers, calibration_only=False):
    spec = frozen_specs(root / "configs/universe.yaml")[0]["tsmom_multispeed"]
    symbols = tuple(sorted(spec["symbols"]))
    price, rates, features, ohlc, rate_matrix, basis, oi, repair = load_bounded(root, symbols)
    settlement = GRID.hour.to_numpy() % 8 == 0
    codec = encode_bars(ohlc)
    matrix = contemporaneous(ohlc)
    strata = make_strata(codec[0], codec[1], settlement)
    calibration, constants = calibrate(spec, price, rates, features, ohlc, rate_matrix, basis, oi, settlement, symbols)
    print("QC-048 real runner calibration", json.dumps(calibration), flush=True)
    if not all(c["certified"] for c in calibration.values()):
        raise ValueError("QC-048 cannot continue without independent real runner parity")
    if calibration_only:
        return None

    payload = (ohlc, rate_matrix, basis, oi, settlement, constants, codec, strata, matrix)
    batch = 25
    jobs = [(i, min(i + batch, N)) for i in range(0, N, batch)]
    rows = []
    if workers == 1:
        init_worker(payload)
        for start, end in jobs:
            rows.extend(run_batch(start, end))
            print(f"QC-048 permutations {len(rows)}/{N}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(payload,)) as pool:
            futures = [pool.submit(run_batch, start, end) for start, end in jobs]
            for f in as_completed(futures):
                rows.extend(f.result())
                print(f"QC-048 permutations {len(rows)}/{N}", flush=True)
    rows.sort(key=lambda r: r["draw"])
    if [r["draw"] for r in rows] != list(range(N)) or len({r["order_sha256"] for r in rows}) != N:
        raise ValueError("Missing or repeated QC-048 permutation")
    prices = {s: {"first_open_utc": GRID[a].isoformat(), "last_close_utc": (GRID[b] + BAR).isoformat(),
                  "first_open": float(ohlc[a, i, 0]), "last_close": float(ohlc[b, i, 3])}
              for i, (s, a, b) in enumerate(zip(symbols, codec[1], codec[2], strict=True))}
    tests = summary(calibration, rows)
    return {"study": "QC-048", "seed": SEED, "draws": N, "start_utc": START.isoformat(),
            "last_close_utc": (LAST + BAR).isoformat(), "cutoff_utc": CUTOFF.isoformat(),
            "market_anchors": prices, "gap_repairs": repair, "stratum_sizes": [len(s) for s in strata],
            "pinned_open_rows": sorted(set(codec[1].tolist())),
            "calibration": calibration, "invariants": {
                "max_price_endpoint_error_usd": max(r["endpoints_usd_error"] for r in rows),
                "max_joint_close_return_corr_error": max(r["correlation_error"] for r in rows),
                "real_mean_intrabar_lag1": intrabar_lag(ohlc),
                "median_permutation_intrabar_lag1": float(np.median([r["mean_intrabar_lag1"] for r in rows])),
                "real_correlation": matrix.tolist()},
            "summary": tests, "permutation_runs": rows,
            "trial_records": [{"model": model, "metric": metric, **s} for model, ms in tests.items() for metric, s in ms.items()]}


def render(result):
    inv = result["invariants"]
    lines = ["# QC-048 跨币同步 K 线置换检验", "",
             f'样本起点 {result["start_utc"]}，最后收盘 {result["last_close_utc"]}，'
             f'硬截止 {result["cutoff_utc"]}。种子 {result["seed"]}，每条策略 {result["draws"]} 次。', "",
             "固定每币首笔可用 K 线，其中 SUI 从实际上市后的首根开始。保持 8H UTC 结算档和币池可用集合，"
             "在层内用同一行排列重排所有币的收开跳空、同柱 OHLC 对数偏移、OI 变化率、基差和资金费。"
             "初末价格精确锚定，末根 OHLC 同比调整只消除浮点累加误差。"
             "对每条假行情重新计算动量、协方差、BLEND 基差 z 与前 24h 费率。仓位使用前一已收盘信号。", "",
             "报告的 p 为单侧 +1 经验值，等于或高于真实值的抽样均计入。"
             "这是固定样本和条件可交换性下的单指标检验，重排也破坏高阶串行结构。"
             "不以该结果单独归因趋势或推断样本外表现；未对已选择的策略与多指标校正。", "",
             "[Timothy Masters 原著方法](https://link.springer.com/chapter/10.1007/978-1-4842-4173-8_7)", "",
             "## 独立原引擎对拍", "",
             "使用 2× BingX Taker 成本，单边基础费 5 bps 及滑点 1.14 bps 按倍数计。"
             "Sharpe 用净日收益与样本标准差，CAGR 与 Calmar 的最大回撤基于 4H 收盘，包含末日剩余 K 线。", ""]
    lines.extend(_table(["策略", "Sharpe 误差", "CAGR 误差", "Calmar 误差", "权益路径最大误差 USD", "原/快成交"], [
        [k, *(f'{c["absolute_metric_error"][m]:.3g}' for m in METRICS),
         f'{c["max_equity_difference_usd"]:.3g}', f'{c["native_fills"]}/{c["fast_fills"]}']
        for k, c in result["calibration"].items()
    ]))
    lines.extend(["", "## 正式经验 p 值", ""])
    lines.extend(_table(["模型", "统计量", "真值", "P50", "P95", "P99", "假行情≥真值", "p", "裁决"], [
        [r["model"], r["metric"], *(f'{r[k]:.6f}' for k in ("real", "p50", "p95", "p99")),
         r["exceedances"], f'{r["p_value"]:.6f}', r["verdict"]] for r in result["trial_records"]
    ]))
    lines.extend(["", "## 1000 次置换逐次守恒审计", "",
                  f'最大首尾价格误差 {inv["max_price_endpoint_error_usd"]:.3g} USD。'
                  f'同期 12 币收盘对数收益相关矩阵的最大绝对误差 {inv["max_joint_close_return_corr_error"]:.3g}。',
                  f'柱内对数涨跌的一阶自相关，跨币平均真值 {inv["real_mean_intrabar_lag1"]:.5f}，'
                  f'置换分布中位数 {inv["median_permutation_intrabar_lag1"]:.5f}。'
                  "每次置换的索引摘要、指标及守恒误差保存在 JSON。"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = Path.cwd().resolve()
    data = study(root, args.workers, args.calibration_only)
    if data is None:
        return
    files = {"json": json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "md": render(data)}
    for suffix, content in files.items():
        with (root / "reports" / f"wave5_permutation_test.{suffix}").open("x", encoding="utf-8") as file:
            file.write(content)
    print("QC-048 completed all 1,000 draws for all four strategies", flush=True)


if __name__ == "__main__":
    main()
