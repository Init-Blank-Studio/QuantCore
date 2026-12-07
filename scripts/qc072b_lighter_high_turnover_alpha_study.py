#!/usr/bin/env python3
"""QC-072b. Frozen high-turnover variants and causal IS-only physical replay."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from decimal import Decimal
import itertools
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, rankdata, skew

import qc057_live_utilization_and_maker_study as physical
import qc059_orthogonal_sleeve_sprint as qc
import qc068b_active_short_horizon_study as active
from quantcore.analytics.metrics import configuration_hash
from quantcore.engine.runner import PortfolioEngine
from quantcore.research.tier_comparison import S2D_TIER, build_paper_tier_specs, tier_configuration
from quantcore.research.wave4_pbo_risk_math import exact_cscv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/qc072b_lighter_high_turnover_alpha_study.json"
START = pd.Timestamp("2022-05-01T00:00:00Z")
LAST = pd.Timestamp("2025-06-07T23:59:59Z")
END = pd.Timestamp("2025-06-08T00:00:00Z")
BAR = pd.Timedelta(hours=4)
GRID = pd.date_range(START, END - BAR, freq=BAR)
DAYS = GRID[::6].normalize()
SEGMENTS = {
    "FULL": (START, END),
    "Y1": (START, pd.Timestamp("2023-05-01T00:00:00Z")),
    "Y2": (pd.Timestamp("2023-05-01T00:00:00Z"), pd.Timestamp("2024-05-01T00:00:00Z")),
    "Y3": (pd.Timestamp("2024-05-01T00:00:00Z"), END),
}
SYMBOLS = tuple(f"{s}/USDT:USDT" for s in ("BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "LINK",
                                       "SUI", "LTC", "TRX"))
BTC = SYMBOLS[0]
FROZEN = "ea1432c6ce4d22cb86de11cec5b9f1814287af03f1449554f42caf5ece4d9816"
BASE = "S2D_BASE"
CAPITALS = (300, 1000)
COSTS = {"2.00": (0., 2.), "4.00": (0., 4.), "6.50": (4.5, 2.)}
EPS = 1e-12
BLOCK = 42  # seven days; divisible by all decision cadences
DONOR_BLOCKS, PLACEBOS, SEED = 12, 20, 72072
BURN = BLOCK * DONOR_BLOCKS


@dataclass(frozen=True)
class Variant:
    name: str
    family: str
    cadence: int
    window: int
    exit_bars: int = 0
    atr: float = 0.
    mode: str = ""


VARIANTS = (
    Variant("RESID_FAST_CS_2D_12H", "A", 3, 12),
    Variant("RESID_FAST_CS_3D_24H", "A", 6, 18),
    Variant("RESID_FAST_CS_2D5D_24H", "A", 6, 12, mode="dual"),
    Variant("CS_REVERSAL_8H_8H", "B", 2, 2),
    Variant("CS_REVERSAL_12H_12H", "B", 3, 3),
    Variant("CS_REVERSAL_RESID24H_12H", "B", 3, 6, mode="residual"),
    Variant("FUND_CARRY_TREND_24H_12H", "C", 3, 3),
    Variant("FUND_CARRY_TREND_72H_24H", "C", 6, 9),
    Variant("FUND_CARRY_TREND_EXTREME_8H", "C", 2, 3, mode="extreme"),
    Variant("VOL_IMPULSE_48H", "D", 1, 12, 6, 2.),
    Variant("VOL_IMPULSE_72H", "D", 1, 18, 6, 2.5),
    Variant("VOL_IMPULSE_CS_FILTER", "D", 1, 12, 6, 2.5, "filter"),
    Variant("BTC_LEAD_LAG_4H_HOLD8H", "E", 1, 1, 2),
    Variant("BTC_LEAD_LAG_8H_HOLD12H", "E", 1, 2, 3),
    Variant("BTC_LEAD_LAG_PAIRED", "E", 1, 1, 3, mode="paired"),
)
INDEX = {v.name: v for v in VARIANTS}


def engine_window():
    physical.START, physical.END, physical.GRID = START, END, GRID
    qc.START, qc.END, qc.GRID, qc.DAILY, qc.SEGMENTS = START, END, GRID, DAYS, SEGMENTS


def load():
    engine_window()
    spots = [s.split(":")[0] for s in SYMBOLS]
    spec = next(s for s in build_paper_tier_specs(spots[:4], spots, list(SYMBOLS)) if s["id"] == S2D_TIER)
    if configuration_hash(tier_configuration(spec)) != FROZEN:
        raise ValueError("Frozen S2-D fingerprint mismatch")
    # Same archived quantity rules, quote buffer and June splice as QC-069b.
    rules, captured = physical.load_contract_rules(ROOT, SYMBOLS)
    lots = {s: physical.Lot.from_metadata(v) for s, v in rules.items()}
    for sym in SYMBOLS:
        if sym.split("/")[0] != "SUI":
            for kind in ("perp", "funding"):
                if not physical.cache_path(ROOT / "data/derivatives", kind, sym, START).is_file():
                    raise FileNotFoundError(f"May {kind} cache: {sym}")
    original_read = physical.read_bounded

    def checked_read(*args, **kwargs):
        frame = original_read(*args, **kwargs)
        if len(frame) and not (pd.to_datetime(frame["timestamp"], utc=True).between(START, LAST)).all():
            raise ValueError("A loaded cache row falls outside the inclusive IS bounds")
        return frame

    with patch.object(physical, "read_bounded", checked_read):
        frames, market, coverage = physical.load_market(ROOT, SYMBOLS, lots, Decimal("10"), Decimal("1.10"))
    for s, frame in frames.items():
        stamps = pd.DatetimeIndex(frame["timestamp"])
        if not (stamps.min() >= START and stamps.max() <= LAST and stamps.max() + BAR == END):
            raise ValueError(f"{s}: out-of-bounds price data")
        if s != SYMBOLS[9] and stamps.min() != START:
            raise ValueError(f"Missing May price coverage: {s}")
    qc.restore_real_funding(market, coverage)
    # Every event comes from the bounded caches or the archived observed
    # SUI June supplement. The funding loader also checks full 8H coverage.
    if GRID[-1] > LAST or any(row and (GRID[i].hour % 8 or GRID[i] > LAST)
                             for i, row in enumerate(market[2])):
        raise ValueError("Out-of-window settlement")
    return spec, lots, frames, market, coverage, captured


def prior_roll(series, n):
    return series.shift(1).rolling(n)


def zscore(series, n=84):
    hist = prior_roll(series, n)
    vol = hist.std()
    return (series - hist.mean()) / vol.where(vol > EPS)


def features(frames, rates, grid=GRID):
    table = {k: pd.DataFrame({s: f.set_index("timestamp")[k].reindex(grid) for s, f in frames.items()})
             for k in ("open", "high", "low", "close", "volume")}
    close, high, low = table["close"], table["high"], table["low"]
    logs = np.log(close)
    ret = logs.diff()
    btc = ret[BTC]
    btc_var = prior_roll(btc, 84).var()
    beta = ret.rolling(84).cov(btc).shift(1).div(btc_var.where(btc_var > EPS), axis=0)
    residual = ret - beta.mul(btc, axis=0)
    dv = prior_roll(ret, 84).std()
    rv = prior_roll(residual, 84).std()
    tr = np.maximum(high - low, np.maximum((high-close.shift(1)).abs(), (low-close.shift(1)).abs()))
    fee = pd.DataFrame([rates[i] for i in range(0, len(grid), 2)], index=grid[::2]).reindex(columns=close.columns)
    # Decision after a close only sees the most recent actual settlement.
    def align(x):
        return x.reindex(grid).ffill(limit=1)

    hist = fee.shift(1).rolling(90)
    q95, q05 = hist.quantile(.95), hist.quantile(.05)
    extreme = pd.DataFrame(np.where(fee > q95, 1., np.where(fee < q05, -1., 0.)),
                           index=fee.index, columns=fee.columns).where(q95.notna() & fee.notna())
    return {
        **table, "ret": ret, "beta": beta, "dv": dv,
        "atr": prior_roll(tr, 14).mean(), "volume_z": zscore(table["volume"], 42),
        "raw": {n: logs.diff(n).div(dv.where(dv > EPS) * math.sqrt(n)) for n in (1, 2, 3, 6, 18)},
        "resid_score": {n: residual.rolling(n).sum().div(rv.where(rv > EPS) * math.sqrt(n))
                        for n in (6, 12, 18, 30)},
        "ret24_z": zscore(logs.diff(6)),
        "btc_z": {n: zscore(logs[BTC].diff(n)) for n in (1, 2)},
        "relative": {n: logs.diff(n).sub(beta.mul(logs[BTC].diff(n), axis=0))
                     for n in (1, 2)},
        "rates": {n: align(fee.rolling(n).mean()) for n in (3, 9)},
        "extreme": align(extreme),
        "donchian": {n: (prior_roll(high, n).max(), prior_roll(low, n).min()) for n in (12, 18)},
    }


def sides(score, long_ok=None, short_ok=None):
    ranked = sorted((s for s, x in score.items() if np.isfinite(x)), key=lambda s: (score[s], s))
    longs = [s for s in reversed(ranked) if long_ok is None or s in long_ok][:3]
    shorts = [s for s in ranked if s not in longs and (short_ok is None or s in short_ok)][:3]
    k = min(len(longs), len(shorts), 3)
    return longs[:k], shorts[:k]


def equal_dollars(longs, shorts, gross=.60):
    if not longs or len(longs) != len(shorts):
        return {}
    leg = gross / (2 * len(longs))
    return dict.fromkeys(longs, leg) | dict.fromkeys(shorts, -leg)


def risk_target(longs, shorts, data, i):
    if len(longs) != 3 or len(shorts) != 3:
        return {}
    names = longs + shorts
    sample = data["ret"][names].iloc[i-83:i+1].to_numpy()
    sigma = data["dv"][names].iloc[i].to_numpy()
    if len(sample) != 84 or not np.isfinite(sample).all() or not (sigma > EPS).all():
        return {}
    x, y = 1 / sigma[:3], 1 / sigma[3:]
    target = np.r_[x / x.sum(), -y / y.sum()] * .5
    vol = math.sqrt(max(0., float(target @ np.cov(sample, rowvar=False) @ target)) * 2190)
    if vol <= EPS:
        return {}
    scale = min(1.2, .15 / vol, .45 / max(abs(target)))
    return {s: float(w * scale) for s, w in zip(names, target, strict=True)}


def signal_plans(data, grid=GRID):
    plans = {}
    for v in VARIANTS:
        events = [None] * len(grid)
        for i in range(v.cadence-1, len(grid)-1, v.cadence):
            if v.family == "A":
                score = data["resid_score"][v.window].iloc[i]
                if v.mode == "dual":
                    score = (score + data["resid_score"][30].iloc[i]) / 2
                events[i] = risk_target(*sides(score), data, i)
            elif v.family == "B":
                stream = data["resid_score"] if v.mode else data["raw"]
                longs, shorts = sides(-stream[v.window].iloc[i])
                events[i] = equal_dollars(longs, shorts) if len(longs) == 3 else {}
            elif v.family == "C":
                rate = data["rates"][v.window].iloc[i]
                if v.mode:
                    rate = rate.rank(pct=True) + .5 * data["extreme"].iloc[i]
                z = data["ret24_z"].iloc[i]
                longs, shorts = sides(-rate, set(z[z >= -2].index), set(z[z <= 2].index))
                events[i] = equal_dollars(longs, shorts) if len(longs) == 3 else {}
            elif v.family == "D":
                h, l = (x.iloc[i] for x in data["donchian"][v.window])
                px, atr = data["close"].iloc[i], data["atr"].iloc[i]
                vol_ok = data["volume_z"].iloc[i].gt(1.5) & atr.gt(EPS)
                strengths = data["raw"][18].iloc[i].rank(pct=True) if v.mode else None
                picks = []
                for sym in px.index[vol_ok]:
                    if px[sym] > h[sym] and (strengths is None or strengths[sym] >= .75):
                        picks.append(((px[sym]-h[sym])/atr[sym], sym, .15))
                    elif px[sym] < l[sym] and (strengths is None or strengths[sym] <= .25):
                        picks.append(((l[sym]-px[sym])/atr[sym], sym, -.15))
                events[i] = {s: side for _, s, side in sorted(picks, key=lambda x: (-x[0], x[1]))}
            else:
                impulse = data["btc_z"][v.window].iloc[i]
                if not np.isfinite(impulse) or abs(impulse) <= 1.5:
                    continue
                sign = 1 if impulse > 0 else -1
                relative = data["relative"][v.window].iloc[i].drop(labels=[BTC]) * sign
                lag = sorted((s for s in relative.index if np.isfinite(relative[s])),
                             key=lambda s: (relative[s], s))
                if len(lag) < 6:
                    continue
                if v.mode:
                    events[i] = dict.fromkeys(lag[:3], sign*.1) | dict.fromkeys(lag[-3:], -sign*.1)
                else:
                    events[i] = dict.fromkeys(lag[:3], sign*.2)
        plans[v.name] = events
    return plans

@dataclass
class Leg:
    entered: int
    direction: int
    extreme: float
    stop: float | None = None
    exiting: bool = False


class EventBook:
    def __init__(self, variant, wicks):
        self.v, self.wicks, self.legs = variant, wicks, {}

    def after_close(self, i, opportunity, positions, price):
        for s in self.legs.keys() - positions.keys():
            del self.legs[s]
        for s, qty in positions.items():
            side = 1 if qty > 0 else -1
            if s not in self.legs or self.legs[s].direction != side:
                self.legs[s] = Leg(i, side, price[s])
        kept = {}
        for s, leg in self.legs.items():
            age = i - leg.entered + 1
            touched = False
            if self.v.family == "D" and not leg.exiting:
                high, low, atr = self.wicks[s][i]
                candidate = leg.extreme - leg.direction * self.v.atr * atr
                if leg.stop is not None:
                    candidate = max(leg.stop, candidate) if leg.direction > 0 else min(leg.stop, candidate)
                touched = low <= candidate if leg.direction > 0 else high >= candidate
                leg.stop = candidate
                leg.extreme = max(leg.extreme, high) if leg.direction > 0 else min(leg.extreme, low)
            leg.exiting = leg.exiting or touched or age >= self.v.exit_bars
            if not leg.exiting:
                kept[s] = leg.direction * (.15 if self.v.family == "D" else .1 if self.v.mode else .2)
        entries = {}
        if opportunity and self.v.family == "D":
            room = max(0, 4 - len(positions))
            entries = dict(itertools.islice(((s, w) for s, w in opportunity.items() if s not in positions), room))
        elif opportunity and not positions:
            entries = opportunity
        if not entries and len(kept) == len(self.legs):
            return None
        return kept | entries


def date_map(seed):
    rng = np.random.default_rng(seed)
    donor_length = DONOR_BLOCKS * BLOCK
    source = np.full(len(GRID), -1, dtype=int)
    indices = np.arange(len(GRID))
    for start in range(donor_length, len(GRID), donor_length):
        donors = rng.permutation(np.arange(start-donor_length, start, BLOCK))
        for j, donor in enumerate(donors):
            i = start + j*BLOCK
            size = max(0, min(BLOCK, len(GRID)-i))
            source[i:i+size] = donor + np.arange(size)
    if not ((source < indices).all() and (source[BURN:] >= 0).all()):
        raise ValueError("Noncausal placebo donor")
    return source


def summary(ledger, accrued, capital, risk, broker):
    segments, daily = qc.account_metrics(ledger, accrued, capital)
    for label, (a, b) in SEGMENTS.items():
        lo, hi = DAYS.searchsorted([a, b])
        r = daily[lo:hi]
        downside = float(np.sqrt(np.mean(np.minimum(r, 0.)**2)))
        sub = segments[label]
        sub["sortino"] = float(r.mean()) * math.sqrt(365) / downside if downside > EPS else None
        sub["active_trade_days"] = len({f.timestamp.date() for f in ledger.fills if a <= f.timestamp < b})
    balance = segments["FULL"]["end_equity_usd"]
    if (len(ledger.snapshots) != len(GRID) or ledger.funding_estimated_settlements
            or not math.isclose(capital * np.prod(1. + daily), balance, rel_tol=1e-10)):
        raise ValueError("Incomplete physical cash ledger")
    return {
        "segments": segments, "permanent_halt": risk.permanent_halt,
        "capital_floor_hit": risk.capital_floor_hit, "capital_cap_bars": risk.cap_bars,
        "observed_funding_settlements": ledger.funding_observed_settlements,
        "estimated_funding_settlements": ledger.funding_estimated_settlements,
        "physical_rejections": dict(broker.rejections),
    }, daily


_BUNDLE = None


def init(bundle):
    global _BUNDLE
    _BUNDLE = bundle
    engine_window()


def replay(job):
    capital, level, model, experiment, seed = job
    spec, lots, market, anchor, plans, wicks = _BUNDLE
    cfg = spec["risk"]
    variant = INDEX.get(model)
    if variant:
        gross = 1.2 if variant.family == "A" else .60
        cfg = cfg.model_copy(update={"max_gross_exposure": gross, "max_net_exposure": gross,
                                     "max_single_asset_weight": .45})
    band = 0. if variant and variant.family in ("D", "E") else .06
    cfg = cfg.model_copy(update={
        "initial_capital_usd": capital, "min_order_notional_usd": 0., "rebalance_deadband_weight": band,
    })
    trial = physical.Trial(model, capital, 2, model, band, capital_cap=350. if capital == 300 else None)
    fee, slip = COSTS[level]
    donor = date_map(seed) if experiment == "block_shuffle" else None
    actual_after_burn = experiment == "matched_actual_after_burn"
    if model == BASE and experiment != "main":
        raise ValueError("Placebo only applies to candidates")
    dynamic = EventBook(variant, wicks) if variant and variant.family in ("D", "E") else None
    opens, closes, rates, minimums = market
    with TemporaryDirectory(prefix="qc072b-") as work, patch.object(
        physical, "cost_components", lambda *_: (0., 0., fee/10_000, slip/10_000)
    ):
        broker = physical.ReplayBroker(spec, trial, lots)
        engine = PortfolioEngine(run_id=model, strategy=qc.PrebuiltTargets(), risk_config=cfg,
                                 broker=broker, workspace_root=Path(work), is_swap=True)
        risk_type = active.FullExitRisk if variant else qc.CausalRisk
        risk = risk_type(cfg, Path(work), trial, broker, 150.)
        engine.risk_manager = risk
        cumulative = np.empty(len(GRID))
        pending = None
        for i, t in enumerate(GRID):
            broker.minimums, broker.marks = minimums[i], opens[i]
            event = pending if variant else anchor.get(i)
            risk.scheduled = event is not None
            if risk.scheduled:
                engine.pending_targets = event
            snap = engine.step_bar(bar_ts=t, open_prices=opens[i], close_prices=closes[i],
                                   causal_history={}, funding_rates=rates[i], min_notional_by_symbol=minimums[i])
            cumulative[i] = engine.ledger.total_funding_usd
            if not variant or i+1 == len(GRID):
                continue
            origin = int(donor[i]) if donor is not None else -1 if actual_after_burn and i < BURN else i
            desired = plans[model][origin] if origin >= 0 else None
            if dynamic:
                entry = {s: engine.ledger.positions[s].avg_entry_price for s in snap.positions}
                desired = dynamic.after_close(i, desired, snap.positions, entry)
            pending = None if desired is None else dict.fromkeys(SYMBOLS, 0.) | desired
    row, daily = summary(engine.ledger, cumulative, capital, risk, broker)
    full = row["segments"]["FULL"]
    expected = math.fsum(f.fill_price * f.qty for f in engine.ledger.fills) * fee/10_000
    if not math.isclose(full["fees_usd"], expected, rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError("Wrong commission accounting")
    return job, row, daily


def moments(daily):
    vol = np.std(daily, ddof=1)
    if vol <= EPS:
        return None, None, None
    return float(daily.mean()/vol), float(skew(daily, bias=False)), float(kurtosis(daily, fisher=False, bias=False))


def sharpe(daily):
    s, _, _ = moments(daily)
    return None if s is None else s * math.sqrt(365)


def compute_dsr(series, trials, sigma):
    obs, sk, ku = moments(series)
    if obs is None:
        return {"dsr": None, "daily_sharpe": None, "reason": "zero variation"}
    gamma = .5772156649015329
    hurdle = sigma * ((1-gamma)*norm.ppf(1-1/trials) + gamma*norm.ppf(1-1/(trials*math.e)))
    denom = 1 - sk*obs + (ku-1)*obs**2/4
    value = norm.cdf((obs - hurdle)*math.sqrt(len(series)-1)/math.sqrt(denom)) if denom > EPS else None
    return {"dsr": None if value is None else float(value), "daily_sharpe": obs,
            "daily_sharpe_hurdle": float(hurdle), "skew": sk, "pearson_kurtosis": ku, "observations": len(series)}


def daily_stats(series, capital):
    balance = capital * np.cumprod(1. + series)
    peak = np.maximum.accumulate(np.r_[capital, balance])[1:]
    cagr = float((balance[-1]/capital)**(365/len(series)) - 1)
    maxdd = float(np.max(1-balance/peak))
    return {"cagr": cagr, "sharpe": sharpe(series), "max_drawdown_daily": maxdd,
            "calmar_daily": cagr/maxdd if maxdd > EPS else None, "end_equity_usd": float(balance[-1])}


def delta(blob, base, columns):
    return {k: blob[k]-base[k] if blob[k] is not None and base[k] is not None else None for k in columns}


def walk_forward(panel):
    # Five chronological fixed 180-day train / 90-day tests, no model refit.
    result = []
    for left in (0, 180, 360, 540, 720):
        cut, end = left + 180, left + 270
        rows = [(sharpe(values[left:cut]), name) for name, values in panel.items()]
        winner = min(rows, key=lambda a: (-(a[0] if a[0] is not None else -np.inf), a[1]))[1]
        result.append({
            "train_start": DAYS[left].date().isoformat(), "test_start": DAYS[cut].date().isoformat(),
            "test_end_inclusive": DAYS[end-1].date().isoformat(), "winner": winner,
            "train_sharpe": sharpe(panel[winner][left:cut]), "test": daily_stats(panel[winner][cut:end], 1000),
        })
    return result


def selection_pbo(panel):
    labels = list(panel)
    daily = np.column_stack([panel[n] for n in labels])
    result = exact_cscv(daily, blocks=16)
    blocks = np.array_split(daily, 16)
    counts = np.asarray([len(x) for x in blocks])
    totals = np.asarray([x.sum(axis=0) for x in blocks])
    squares = np.asarray([(x*x).sum(axis=0) for x in blocks])
    mask = np.zeros((math.comb(16, 8), 16), dtype=int)
    for i, columns in enumerate(itertools.combinations(range(16), 8)):
        mask[i, columns] = 1

    def quality(m):
        n = (m@counts)[:, None]
        mean = (m@totals)/n
        sd = np.sqrt(np.maximum(0., (m@squares)/n-mean**2))
        return np.divide(mean*math.sqrt(365), sd, where=sd>EPS, out=np.zeros_like(mean))

    train, test = quality(mask), quality(1-mask)
    winners = np.isclose(train, train.max(axis=1, keepdims=True), atol=EPS, rtol=0.)
    weights = winners / winners.sum(axis=1, keepdims=True)
    under = rankdata(test.round(12), method="average", axis=1)/(len(labels)+1) <= .5
    totals = weights.sum(axis=0)
    losses = (weights*under).sum(axis=0)
    if not math.isclose(float(losses.sum()/len(mask)), result["pbo"], abs_tol=1e-12):
        raise ValueError("CSCV independent rank check failed")
    result["conditional_by_variant"] = {
        n: {"selected_split_weight": float(totals[i]),
            "pbo_when_selected": float(losses[i]/totals[i]) if totals[i] else None}
        for i, n in enumerate(labels)
    }
    result["block_day_counts"] = counts.tolist()
    return result


def self_check():
    assert len(VARIANTS) == 15 and len(set(INDEX)) == 15 and len(GRID) == len(DAYS)*6
    assert GRID[-1] <= LAST and GRID[-1] + BAR == END
    for v in VARIANTS:
        assert BLOCK % v.cadence == 0
    a = date_map(SEED)
    assert np.array_equal(a, date_map(SEED)) and not np.array_equal(a, date_map(SEED+1))
    assert np.all(a[:BURN] == -1) and np.all(a[BURN:] < np.arange(BURN, len(a)))
    a0 = a[BURN:2*BURN]
    assert set(a0) == set(range(BURN))
    assert math.isclose(sum(equal_dollars(["A", "B", "C"], ["D", "E", "F"]).values()), 0., abs_tol=EPS)
    book = EventBook(INDEX["BTC_LEAD_LAG_4H_HOLD8H"], {})
    assert book.after_close(0, {"A": .2}, {}, {}) == {"A": .2}
    assert book.after_close(1, None, {"A": 1.}, {"A": 100.}) is None
    assert book.after_close(2, None, {"A": 1.}, {"A": 100.}) == {}
    rng = np.random.default_rng(SEED)
    sample = rng.normal(.001, .01, len(DAYS))
    assert compute_dsr(sample, 5000, .03)["dsr"] < compute_dsr(sample, 20, .03)["dsr"]
    print("QC-072b self-check PASS", flush=True)

def statistical_report(results, daily, prior_count, placebo):
    primary = daily[1000]["2.00"]
    search = {name: primary[name] for name in INDEX}
    cscv = {c: {level: selection_pbo({n: panel[n] for n in INDEX}) for level, panel in grid.items()}
            for c, grid in daily.items()}
    daily_sharpes = [moments(daily[c][lev][n])[0] for c in CAPITALS for lev in COSTS for n in INDEX]
    scaled = [x for x in daily_sharpes if x is not None]
    empirical = float(np.std(scaled, ddof=1))
    sigma = max(empirical, float(1 / math.sqrt(len(DAYS)-1)))
    main_count = len(CAPITALS)*len(COSTS)*(len(VARIANTS)+1)
    blends_count = len(CAPITALS)*len(COSTS)*len(VARIANTS)
    n_total = prior_count+main_count+blends_count+sum(map(len, placebo.values()))
    dsr = {n: compute_dsr(series, n_total, sigma) for n, series in search.items()}
    nulls, decisions = {}, {}
    for model, records in placebo.items():
        actual = records[0]["evaluation"]["sharpe"]
        distribution = [r["evaluation"]["sharpe"] for r in records[1:]]
        count = sum(x >= actual for x in distribution if x is not None) if actual is not None else None
        p = (1+count)/(1+PLACEBOS) if count is not None and None not in distribution else None
        nulls[model] = {"observed_matched_sharpe": actual, "shuffled_sharpes": distribution,
                        "exceedances": count, "p_value": p}
    for model in INDEX:
        row = results[1000]["2.00"][model]
        full = row["segments"]["FULL"]
        stress = results[1000]["4.00"][model]["segments"]["FULL"]["sharpe"]
        corr = row["correlation_to_s2d"]
        p = nulls.get(model, {}).get("p_value")
        search_pbo = cscv[1000]["2.00"]["pbo"]
        checks = {"cagr_gt_25": full["cagr"] > .25,
                  "sharpe_gt_1_5": full["sharpe"] is not None and full["sharpe"] > 1.5,
                  "maxdd_lt_18": full["max_drawdown"] < .18,
                  "calmar_gt_1_5": full["calmar"] is not None and full["calmar"] > 1.5,
                  "three_segments_positive": all(row["segments"][y]["net_return"] > 0 for y in ("Y1","Y2","Y3")),
                  "stress_sharpe_gt_1": stress is not None and stress > 1.,
                  "family_search_pbo_lt_20": search_pbo < .20,
                  "placebo_p_le_10": p is not None and p <= .10,
                  "correlation_lt_35": corr is not None and corr < .35}
        decisions[model] = {"passes": all(checks.values()), "checks": checks,
                            "stress_sharpe": stress, "placebo_p": p, "search_pbo": search_pbo}
    return {
        "cscv_pbo": cscv, "dsr": dsr,
        "dsr_burden": {"N_total": n_total, "prior_jsonl_rows": prior_count, "new_physical_full": main_count,
                       "new_50_50_derived": blends_count, "new_placebo_and_matched": sum(map(len, placebo.values())),
                       "empirical_cross_grid_daily_sharpe_sd": empirical,
                       "reference_daily_sharpe_sd": sigma,
                       "variance_note": "Max of empirical 90-case sample sigma and iid 1/sqrt(T-1); historical trial rows counted conservatively, no historical return sigma imputed."},
        "placebo_statistics": nulls, "promotion": decisions, "walk_forward": walk_forward(search),
    }


def build(workers, prior_count):
    spec, lots, frames, market, coverage, captured = load()
    feature = features(frames, market[2])
    plans = signal_plans(feature)
    wicks = {s: np.column_stack([feature[k][s].to_numpy(dtype=float) for k in ("high", "low", "atr")])
             for s in SYMBOLS}
    anchors = physical.compute_signals(spec["strategy"], frames, spec["risk"].rebalance_every_n_bars)
    anchor = {GRID.get_loc(t)+1: row for t, row in anchors.items() if t+BAR < END}
    bundle = (spec, lots, market, anchor, plans, wicks)
    print(f"QC-072b bounded cache ready: {len(GRID)} bars, {len(DAYS)} days", flush=True)
    jobs = [(c, lev, n, "main", None) for c in CAPITALS for lev in COSTS for n in (BASE, *INDEX)]
    results = {c: {lev: {} for lev in COSTS} for c in CAPITALS}
    daily = {c: {lev: {} for lev in COSTS} for c in CAPITALS}
    blends = {c: {lev: {} for lev in COSTS} for c in CAPITALS}
    placebo = {}

    def execute(mapper):
        for (c, lev, n, _, _), row, series in mapper(replay, jobs):
            results[c][lev][n] = row
            daily[c][lev][n] = series
            if len(results[c][lev]) == len(INDEX)+1:
                print(f"QC-072b primary matrix finished {c} @ {lev} bps", flush=True)
        for c in CAPITALS:
            for lev in COSTS:
                base = daily[c][lev][BASE]
                baseline = daily_stats(base, c)
                for n in INDEX:
                    series = daily[c][lev][n]
                    value = (base + series) / 2.
                    view = daily_stats(value, c)
                    results[c][lev][n]["correlation_to_s2d"] = qc.correlation(series, base)
                    blends[c][lev][n] = {
                        "metrics": view, "base_daily_metrics": baseline, "daily_returns": value.tolist(),
                        "increment_vs_base_daily": delta(view, baseline, ("sharpe", "max_drawdown_daily", "calmar_daily")),
                    }
        rank = sorted(INDEX, key=lambda n: (
            -(results[1000]["2.00"][n]["segments"]["FULL"]["sharpe"]
              if results[1000]["2.00"][n]["segments"]["FULL"]["sharpe"] is not None else -np.inf),
            -results[1000]["2.00"][n]["segments"]["FULL"]["cagr"], n))
        chosen = [n for i, n in enumerate(rank) if i < 3 or (sharpe(daily[1000]["2.00"][n]) or 0.) > 1.2]
        print("QC-072b placebo candidates: " + ", ".join(chosen), flush=True)
        tasks = [job for n in chosen for job in [
            (1000, "2.00", n, "matched_actual_after_burn", None),
            *((1000, "2.00", n, "block_shuffle", SEED+k) for k in range(PLACEBOS)),
        ]]
        for (_, _, n, mode, seed), row, series in mapper(replay, tasks):
            if np.any(series[:BURN//6] != 0.):
                raise ValueError("Placebo or matched book entered during donor startup")
            evaluation = daily_stats(series[BURN//6:], 1000)
            placebo.setdefault(n, []).append({"mode": mode, "seed": seed, "result": row,
                                               "evaluation": evaluation, "daily_returns": series.tolist()})
            if len(placebo[n]) == PLACEBOS+1:
                print(f"QC-072b placebo finished {n}", flush=True)

    if workers == 1:
        init(bundle)
        execute(map)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(bundle,)) as pool:
            execute(lambda fn, args: pool.map(fn, args, chunksize=2))
    stats = statistical_report(results, daily, prior_count, placebo)
    return {
        "sample": {"start": START.isoformat(), "cutoff_inclusive": LAST.isoformat(),
                   "end_exclusive": END.isoformat(), "maximum_candle_open": GRID[-1].isoformat(),
                   "bars": len(GRID), "days": len(DAYS),
                   "segments": {k: [a.isoformat(), b.isoformat()] for k, (a, b) in SEGMENTS.items()}},
        "data": {"source": "QC-057 bounded local 4H/observed funding splice + QC-059 actual SUI June supplement",
                 "market_coverage": coverage, "contract_metadata_capture": captured,
                 "universe": SYMBOLS, "frozen_s2d_fingerprint": FROZEN},
        "costs_per_side_bps": {k: {"taker": pair[0], "slippage": pair[1]} for k, pair in COSTS.items()},
        "frozen_variant_parameters": [asdict(v) for v in VARIANTS],
        "model_assumptions": {
            "execution": "Decision on closed t only; trade next 4H open. D wick trigger confirmed at close with previous extrema; no intrabar execution or venue-specific liquidation simulator. Observed 8H cashflows before trading; no missing-rate proxy.",
            "physical": "Original lot and 1.10 cushion (at least USD 10 for opening), explicit reduce-only exits. Frozen 25%/40% and daily-loss controls, USD 150 floor, USD 350 sizing cap only at 300 capital. No data loaded from production configs.",
            "A": "84 bars past beta and residual normalization, paired three-per-side inverse 84-bar vol, 15% annualized portfolio vol using last 84 closed observations, gross cap 120%, constituent cap 45%, 6% deadband; dual 2D and 5D equal normalized scores.",
            "B": "Three per side, equal USD 60% gross, 6% deadband. For exact 8H variant use 2 4H bars; residual 24H uses past 84-bar BTC beta.",
            "C": "Equal USD 60% gross, three each, 6% deadband; 24H z momentum veto at +/-2, z uses 84 preceding 4H observations of overlapping 24H return. Extreme = cross-sectional 24H mean rate rank plus 0.5 times signed current settlement extreme versus 90 prior observations. No forward estimate.",
            "D": "Prior 42-bar base volume z>1.5, close beyond prior channel; filtered variant requires top/bottom quartile of standardized 3D momentum. Max 4 actual positions, 15% each at entry or exit events; trailing stops tighten only, final time limit six bars, no deadband.",
            "E": "Past-normalized BTC 4H/8H impulse, abs(z)>1.5. Directional lag is BTC-signed return residual versus past 84-bar beta. Three 20% directional legs, or paired three 10% each side; non-overlapping cohorts keyed by actual held positions, no deadband.",
            "blends": "Fixed 50/50 daily return arithmetic reweight, each sleeve physically replayed; no account netting, turnover from resizing between sleeves, or portfolio-level hard stops. Compare daily drawdowns and Calmar on the same sampling.",
            "WFA": "Five fixed chronological 180-day train / 90-day diagnostics, no parameter resets; all evaluations remain in IS.",
            "gate_PBO": "Full 15-variant panel on matching capital and cost; 16 contiguous blocks, all 12,870 unordered train selections with complementary test; conditional rates reported but not substituted.",
        },
        "results": results, "exploratory_50_50": blends, "placebo_replays": placebo, **stats,
        "placebo_design": {
            "count": PLACEBOS, "seeds": list(range(SEED, SEED+PLACEBOS)), "block_days": BLOCK//6,
            "initial_donor_days": BURN//6, "first_evaluated_day": DAYS[BURN//6].date().isoformat(),
            "method": "Each 84-day test epoch receives a uniform permutation without replacement of the prior 12 seven-day signal blocks. Same clock and mapping for all candidates, no future donor. Reruns physical execution against unchanged prices and funding; dynamic exits use actual past market. Matched actual starts trading after same burn. One-sided add-one p uses ties as exceedances.",
        },
        "daily_returns_panel": {"dates": [x.date().isoformat() for x in DAYS],
                                "by_capital": {c: {l: {n: x.tolist() for n, x in g.items()} for l, g in z.items()}
                                               for c, z in daily.items()}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-trial-count", type=int)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        return
    if args.prior_trial_count is None or args.prior_trial_count <= 0 or args.workers < 1:
        parser.error("Provide the original JSONL row count and positive workers")
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    report = build(args.workers, args.prior_trial_count)
    report["elapsed_seconds"] = perf_counter()-start
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with OUT.open("x", encoding="utf-8", newline="\n") as out:
        out.write(encoded + "\n")
    assert json.loads(OUT.read_text(encoding="utf-8"))["sample"] == report["sample"]
    print(f"QC-072b complete in {report['elapsed_seconds']:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
