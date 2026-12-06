#!/usr/bin/env python3
"""QC-059 standalone and single-account netted sleeve research, bounded before 2025-06-08."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from decimal import Decimal
from itertools import combinations
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import yaml

import qc057_live_utilization_and_maker_study as physical
from quantcore.analytics.metrics import configuration_hash
from quantcore.engine.runner import PortfolioEngine
from quantcore.ops.live_canary import CANARY_TARGETS
from quantcore.research.tier_comparison import S2D_TIER, build_paper_tier_specs, tier_configuration
from quantcore.strategies.base import BaseStrategy

ROOT = Path(__file__).resolve().parents[1]
START, END, GRID, BAR = physical.START, physical.END, physical.GRID, physical.BAR
DAILY = GRID[::6].normalize()
SEGMENTS = dict(zip(("FULL", "Y1", "Y2", "Y3"), physical.SEGMENTS.values(), strict=True))
CAPITALS = (1000, 300)
MODES = ("70/30", "IVOL")
GROSS = .60
DAYS = 60
EPS = 1e-12
BLOCKS = 10
BTC = "BTC/USDT:USDT"
SUI = "SUI/USDT:USDT"
REPORT = "qc059_orthogonal_sleeve_sprint"
PBO_REFERENCE = "https://escholarship.org/uc/item/4w1110bb"
FUNDING_REFERENCE = "https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History"

# Public SUIUSDT fundingRate, 2025-06-01 inclusive to 2025-06-08 exclusive.
# Retain the exchange timestamps (minor publication jitter) for provenance and offline replay.
SUI_JUNE = [[1748736000001,"0.00004798"],
    [1748764800002,"0.00002293"],
    [1748793600000,"0.00001054"],
    [1748822400001,"0.00001727"],
    [1748851200000,"0.00002250"],
    [1748880000000,"0.00010000"],
    [1748908800000,"0.00010000"],
    [1748937600000,"-0.00001019"],
    [1748966400001,"-0.00002536"],
    [1748995200000,"0.00000264"],
    [1749024000000,"0.00001486"],
    [1749052800000,"0.00000450"],
    [1749081600016,"0.00005270"],
    [1749110400000,"0.00003685"],
    [1749139200000,"0.00010000"],
    [1749168000002,"0.00001347"],
    [1749196800000,"-0.00006855"],
    [1749225600006,"0.00001455"],
    [1749254400000,"0.00000803"],
    [1749283200000,"0.00001389"],
    [1749312000002,"0.00002888"]]


@dataclass(frozen=True)
class Variant:
    family: str
    horizon_days: int
    cadence_bars: int
    deadband: float
    signal: str
    legs: int = 3
    adx_limit: int = 0

    @property
    def key(self):
        suffix = f"-ADX{self.adx_limit}" if self.adx_limit else ""
        return (f"{self.family}-{self.signal}-{self.horizon_days}D-{self.cadence_bars * 4}H"
                f"-{100*self.deadband:g}%DB-{self.legs}L{suffix}")


def variants():
    return [
        *(Variant("X1", h, n, db, score) for h in (7, 14, 28) for n in (6, 18)
          for db in (.05, .06) for score in ("rank", "residual")),
        *(Variant("X2", h, n, .06, shield, k) for h in (3, 7) for n in (6, 18)
          for k in (2, 3) for shield in ("veto", "half")),
        *(Variant("X3", h, 42, .06, "reversal", 3, adx) for h in (3, 5) for adx in (18, 22)),
    ]


def restore_real_funding(market, coverage):
    opens, _, rates, _ = market
    for epoch, fee in SUI_JUNE:
        observed = pd.Timestamp(epoch, unit="ms", tz="UTC")
        slot = observed.floor("8h")
        if not physical.SEAM <= slot <= observed < END or observed - slot > pd.Timedelta(seconds=1):
            raise ValueError("SUI observation outside the authorized historical funding window")
        value = float(fee)
        i = GRID.get_loc(slot)
        if SUI in rates[i] or not math.isfinite(value):
            raise ValueError("Invalid/duplicate June funding supplement")
        rates[i][SUI] = value
    row = coverage[SUI]
    row["supplemented_real_binance_funding"] = len(SUI_JUNE)
    row["missing_8h_funding_rows"] -= len(SUI_JUNE)
    row["funding_8h_rows"] += len(SUI_JUNE)
    for i, t in enumerate(GRID):
        if t.hour % 8 == 0 and opens[i].keys() != rates[i].keys():
            raise ValueError(f"Missing observed funding at {t}")
    return rates


def wilder_adx(high, low, close):
    up, down = high.diff(), -low.diff()
    plus = up.where((up > down) & up.gt(0.), 0.).where(high.notna())
    minus = down.where((down > up) & down.gt(0.), 0.).where(low.notna())
    previous = close.shift()
    tr = pd.DataFrame(
        np.maximum.reduce([(high-low).to_numpy(), (high-previous).abs().to_numpy(),
                           (low-previous).abs().to_numpy()]), index=close.index, columns=close.columns,
    )
    plus_s, minus_s, atr = [
        f.ewm(alpha=1/84, adjust=False, min_periods=84).mean() for f in (plus, minus, tr)
    ]
    di_plus, di_minus = plus_s / atr, minus_s / atr
    ratio = (di_plus-di_minus).abs() / (di_plus+di_minus)
    return 100 * ratio.ewm(alpha=1/84, adjust=False, min_periods=84).mean()


def signals(prices, rates, symbols):
    def column(name):
        return pd.DataFrame({s: prices[s].set_index("timestamp")[name] for s in symbols}).reindex(GRID)

    close, high, low = (column(c) for c in ("close", "high", "low"))
    logp = np.log(close)
    ret = logp.diff()
    vol = ret.rolling(120).std()
    ranking = {h: logp.diff(h*6) / (vol * math.sqrt(h*6)) for h in (3, 5, 7, 14, 28)}
    btc = ret[BTC]
    beta = ret.rolling(360).cov(btc).div(btc.rolling(360).var(), axis=0)
    residual_std = np.sqrt((ret.rolling(120).var()
                            + beta.pow(2).mul(btc.rolling(120).var(), axis=0)
                            - 2*beta*ret.rolling(120).cov(btc)).clip(lower=0))
    residual = {h: (logp.diff(h*6) - beta.mul(logp[BTC].diff(h*6), axis=0))
                / (residual_std * math.sqrt(h*6)) for h in (7, 14, 28)}
    events = pd.DataFrame([rates[i] for i in range(0, len(GRID), 2)], index=GRID[::2], columns=symbols)
    # Back/forward alignment uses already settled events; clip only the ranking inputs.
    carry = {h: events.clip(-.001, .001).rolling(h*3).sum().reindex(GRID, method="ffill") for h in (3, 7)}
    shield = (close > close.rolling(120).mean()) & (logp.diff(18) > 1.5 * vol * math.sqrt(18))
    adx = wilder_adx(high, low, close)
    ratio = (ret.rolling(18).std() / vol).median(axis=1)
    adx_market = adx.mean(axis=1).where(adx.notna().sum(axis=1) >= 8)
    return dict(vol=vol, ranking=ranking, beta=beta, residual=residual, carry=carry,
                shield=shield, adx_market=adx_market, compression=ratio, daily_btc=close[BTC].resample("D").last())


def tilt_beta(weights, betas, goal):
    current = float(weights @ betas)
    if abs(current-goal) <= EPS:
        return weights
    j = int(np.argmax(betas) if goal > current else np.argmin(betas))
    alpha = min(1., max(0., (goal-current) / (betas[j]-current)))
    adjusted = weights * (1.-alpha)
    adjusted[j] += alpha
    return adjusted


def pair_weights(longs, shorts, vol, betas=None, cuts=None):
    if min(len(longs), len(shorts)) < 2:
        return {}
    left = np.array([1 / vol[s] for s in longs])
    right = np.array([1 / vol[s] for s in shorts])
    side = GROSS/2
    if cuts is not None:
        scaled = right * np.array([cuts.get(s, 1.) for s in shorts])
        side *= float(scaled.sum()/right.sum())
        right = scaled
    left /= left.sum()
    right /= right.sum()
    if betas is not None:
        b_left, b_right = (np.array([betas[s] for s in names]) for names in (longs, shorts))
        low, high = max(min(b_left), min(b_right)), min(max(b_left), max(b_right))
        if high < low:
            return {}
        goal = float(np.clip((left @ b_left + right @ b_right)/2, low, high))
        left, right = tilt_beta(left, b_left, goal), tilt_beta(right, b_right, goal)
    out = dict(zip(longs + shorts, [*left * side, *-right * side], strict=True))
    out[longs[0]] -= math.fsum(out.values())
    if abs(math.fsum(out.values())) > 2e-15 or sum(abs(w) for w in out.values()) > GROSS + EPS:
        raise ValueError("Non-neutral target")
    if betas is not None and abs(math.fsum(w * betas[s] for s, w in out.items())) > 1e-10:
        raise ValueError("Residual target beta imbalance")
    return out


def rank_arms(score, vol, k, *, carry=False, veto=None):
    names = [s for s in score.index if math.isfinite(score[s]) and math.isfinite(vol[s]) and vol[s] > EPS]
    ranked = sorted(names, key=lambda s: (score[s], s))
    if len(ranked) < 2 * k:
        return [], []
    if carry:
        shorts = [s for s in ranked[::-1] if score[s] > 0 and (veto is None or not veto[s])][:k]
        longs = [s for s in ranked if s not in shorts][:len(shorts)]
    else:
        shorts, longs = ranked[:k], ranked[-k:]
    return longs, shorts


def schedule_variant(variant, features, symbols):
    regime = None
    if variant.family == "X3":
        regime = ((features["adx_market"] < variant.adx_limit) & (features["compression"] < 1.0)).to_numpy()
    by_index, active, veto_hits, beta_abs, selected = {}, 0, 0, [], 0
    events = set(range(0, len(GRID)-1, variant.cadence_bars))
    if regime is not None:
        events.update(i for i in range(1, len(GRID)-1) if regime[i-1] and not regime[i])
    for i in sorted(events):
        weights = {}
        selected += int(i % variant.cadence_bars == 0)
        if regime is None or regime[i]:
            vol = features["vol"].iloc[i]
            if variant.family == "X1":
                score = features["ranking"][variant.horizon_days].iloc[i]
                beta = None
                if variant.signal == "residual":
                    score = features["residual"][variant.horizon_days].iloc[i]
                    beta = features["beta"].iloc[i]
                longs, shorts = rank_arms(score, vol, variant.legs)
                weights = pair_weights(longs, shorts, vol, betas=beta)
                if weights and beta is not None:
                    beta_abs.append(abs(math.fsum(w*beta[s] for s,w in weights.items())))
            elif variant.family == "X2":
                score = features["carry"][variant.horizon_days].iloc[i]
                flag = features["shield"].iloc[i]
                _, raw_short = rank_arms(score, vol, variant.legs, carry=True)
                veto_hits += sum(bool(flag[s]) for s in raw_short)
                longs, shorts = rank_arms(score, vol, variant.legs, carry=True,
                                          veto=flag if variant.signal == "veto" else None)
                weights = pair_weights(longs, shorts, vol,
                                       cuts={s:.5 for s in shorts if flag[s]} if variant.signal == "half" else None)
            else:
                score = -features["ranking"][variant.horizon_days].iloc[i]
                longs, shorts = rank_arms(score, vol, variant.legs)
                weights = pair_weights(longs, shorts, vol)
        active += int(bool(weights))
        by_index[i+1] = {s: weights.get(s, 0.) for s in symbols}
    return by_index, {
        "signals": selected, "target_updates": len(by_index), "active_target_updates": active,
        "max_target_abs_net": max(abs(math.fsum(x.values())) for x in by_index.values()),
        "max_target_abs_btc_beta": max(beta_abs, default=None), "shield_hits": veto_hits,
        "regime_bars": int(np.sum(regime)) if regime is not None else None,
    }


class PrebuiltTargets(BaseStrategy):
    """Only explicit causal execution events set pending targets."""

    def compute_targets(self, history, bar_ts):
        raise RuntimeError("Unexpected computation in prebuilt replay")


class CausalRisk(physical.StudyRisk):
    scheduled = False

    def is_rebalance_bar(self):
        return self.scheduled

    def should_compute_next_targets(self):
        return False


def inverse_vol(anchor, sleeve):
    anchor_vol = pd.Series(anchor, index=DAILY).rolling(DAYS).std(ddof=1).shift(1)
    sleeve_vol = pd.Series(sleeve, index=DAILY).rolling(DAYS).std(ddof=1).shift(1)
    total = anchor_vol + sleeve_vol
    weight = (anchor_vol / total).where(anchor_vol.gt(EPS) & sleeve_vol.gt(EPS))
    return weight.fillna(.30).to_numpy()


def compose(anchor, sleeve, symbols, allocation):
    events = {}
    core, sub = {}, {}
    weight = .30
    observed = []
    for i in sorted(anchor.keys() | sleeve.keys()):
        if i in anchor:
            core = anchor[i]
            weight = float(allocation[i//6]) if allocation is not None else .30
            observed.append(weight)
        if i in sleeve:
            sub = sleeve[i]
        events[i] = {s: (1-weight)*core.get(s, 0.) + weight*sub.get(s, 0.) for s in symbols}
    return events, observed


def account_metrics(ledger, funding_cumulative, starting):
    data = {}
    series = []
    for label, (a, b) in SEGMENTS.items():
        lo, hi = GRID.searchsorted([a, b])
        start = ledger.snapshots[lo-1].equity_usd if lo else starting
        history = ledger.snapshots[lo:hi]
        m = physical.metrics(ledger, history, start)
        funding = float(funding_cumulative[hi-1] - (funding_cumulative[lo-1] if lo else 0.))
        end = m["end_equity_usd"]
        m.update({
            "net_return": end/start - 1., "funding_pnl_usd": funding,
            "price_pnl_before_execution_usd": end - start - funding + m["fees_usd"] + m["slippage_usd"],
            "funding_annual_share_of_mean_equity": funding/m["avg_equity_usd"]*365/m["days"],
            "mean_abs_net_exposure": float(np.mean([abs(s.net_exposure) for s in history])),
            "max_abs_net_exposure": max(abs(s.net_exposure) for s in history),
            "one_sided_bars": sum(s.gross_exposure > EPS and abs(s.net_exposure) >= s.gross_exposure-EPS for s in history),
        })
        data[label] = m
    close = np.array([s.equity_usd for s in ledger.snapshots[5::6]], dtype=float)
    series = close / np.concatenate(([starting], close[:-1])) - 1
    return data, series


def replay(spec, plan, market, lots, capital, deadband, cap, work):
    trial = physical.Trial("S2-D", capital, 2, "QC059", deadband, capital_cap=cap)
    # The QC-057 broker scales its input slippage by the cost multiplier. Here 2.28 is already stressed.
    physical.SLIP = 1.14
    config = spec["risk"].model_copy(update={
        "initial_capital_usd": capital, "min_order_notional_usd": 0., "rebalance_deadband_weight": deadband,
    })
    broker = physical.ReplayBroker(spec, trial, lots)
    risk = CausalRisk(config, work, trial, broker, 150.)
    engine = PortfolioEngine(run_id="qc059", risk_config=config, strategy=PrebuiltTargets(), broker=broker,
                             workspace_root=work, is_swap=True)
    engine.risk_manager = risk
    opens, closes, rates, minima = market
    funding = np.empty(len(GRID), dtype=float)
    for i, t in enumerate(GRID):
        broker.minimums, broker.marks = minima[i], opens[i]
        risk.scheduled = i in plan
        if risk.scheduled:
            engine.pending_targets = plan[i]
        engine.step_bar(bar_ts=t, open_prices=opens[i], close_prices=closes[i], causal_history={},
                        funding_rates=rates[i], min_notional_by_symbol=minima[i])
        funding[i] = engine.ledger.total_funding_usd
    data, series = account_metrics(engine.ledger, funding, capital)
    if engine.ledger.funding_estimated_settlements or not np.isfinite(series).all():
        raise ValueError("Estimated funding or non-finite returns")
    return {"segments": data, "permanent_halt": risk.permanent_halt, "capital_floor_hit": risk.capital_floor_hit,
            "physical_rejections": dict(broker.rejections), "cap_bars": risk.cap_bars,
            "observed_funding_settlements": engine.ledger.funding_observed_settlements}, series


def correlation(x, y):
    if min(np.std(x), np.std(y)) <= EPS:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def cross_stats(record, pnl, anchor, btc):
    for label, (a,b) in SEGMENTS.items():
        lo, hi = DAILY.searchsorted([a,b])
        x, y, bret = pnl[lo:hi], anchor[lo:hi], btc[lo:hi]
        record["segments"][label]["correlation_to_s2d"] = correlation(x, y)
        sample = np.isfinite(bret)
        record["segments"][label]["beta_btc_daily"] = (
            float(np.cov(x[sample], bret[sample], ddof=1)[0,1]/np.var(bret[sample], ddof=1))
            if np.std(bret[sample]) > EPS else None
        )


_CONTEXT = None


def worker_init(payload):
    global _CONTEXT
    _CONTEXT = payload


def run_variant(variant):
    spec, symbols, baseline_plan, market, lots, cap_limit, baseline, btc, plans = _CONTEXT
    plan = plans[variant.key]
    records, daily_panel = {}, {}
    with TemporaryDirectory(prefix="qc059-risk-") as workdir:
        work = Path(workdir)
        for capital in CAPITALS:
            cap = cap_limit if capital == 300 else None
            anchor = baseline[capital][1]
            solo, daily = replay(spec, plan, market, lots, capital, variant.deadband, cap, work)
            cross_stats(solo, daily, anchor, btc)
            row, returns = {"solo": solo}, {"solo": daily}
            risk_weights = inverse_vol(anchor, daily)
            for mode in MODES:
                combined, observed = compose(baseline_plan, plan, symbols, risk_weights if mode == "IVOL" else None)
                combo, pnl = replay(spec, combined, market, lots, capital, physical_threshold(spec), cap, work)
                cross_stats(combo, pnl, anchor, btc)
                combo["sleeve_risk_budget"] = {
                    "average": float(np.mean(observed)), "min": min(observed), "max": max(observed),
                    "days_using_70_30_fallback_or_equal_allocation": int(np.sum(risk_weights == .30)) if mode == "IVOL" else None,
                }
                row[mode], returns[mode] = combo, pnl
            records[capital], daily_panel[capital] = row, returns
    return variant.key, records, daily_panel


def physical_threshold(spec):
    return spec["risk"].rebalance_deadband_weight


def pbo(panel):
    keys = list(panel)
    if len(keys) < 2:
        raise ValueError("CSCV requires multiple trials")
    matrix = np.column_stack([panel[key] for key in keys])
    n, m = matrix.shape
    use = n // BLOCKS * BLOCKS
    if use < BLOCKS or not np.isfinite(matrix).all():
        raise ValueError("Invalid CSCV panel")
    blocks = matrix[:use].reshape(BLOCKS, use//BLOCKS, m)
    sums, squared = blocks.sum(axis=1), np.square(blocks).sum(axis=1)
    sample_size = use//2

    def quality(values, squares):
        mean = values/sample_size
        sd = np.sqrt(np.maximum(0., (squares - values*mean)/(sample_size-1)))
        return np.divide(mean, sd, out=np.zeros_like(mean), where=sd > EPS)

    full_sum, full_sq = sums.sum(axis=0), squared.sum(axis=0)
    totals, mean_logits, ties, walks = [], [], 0, []
    selections = dict.fromkeys(keys, 0.)
    for ix in combinations(range(BLOCKS), BLOCKS//2):
        ins, ins_sq = sums[list(ix)].sum(axis=0), squared[list(ix)].sum(axis=0)
        q_in, q_out = quality(ins, ins_sq), quality(full_sum-ins, full_sq-ins_sq)
        best = np.flatnonzero(np.isclose(q_in, q_in.max(), atol=1e-14, rtol=0))
        ranks = rankdata(q_out, method="average")[best]
        w = ranks / (m+1)
        logits = np.log(w/(1-w))
        prob = float(np.mean(logits <= 0))
        for index in best:
            selections[keys[index]] += 1/len(best)
        ties += int(len(best)>1)
        totals.append(prob)
        mean_logits.append(float(np.mean(logits)))
        walks.append({"train_blocks": list(ix), "chosen": [keys[index] for index in best],
                      "test_ranks": ranks.tolist(), "overfit_weight": prob})
    return {"pbo": float(np.mean(totals)), "slices": len(walks), "columns": m, "trials": keys,
            "block_days": use//BLOCKS, "trimmed_trailing_days": n-use, "train_tie_splits": ties,
            "mean_rank_logit": float(np.mean(mean_logits)), "selections": selections, "splits": walks}


def qualify(capital, model, base, by_capital, pbo_result):
    stat = by_capital[capital][model]
    row = stat["solo"]["segments"]
    full = row["FULL"]
    years = sum(row[year]["net_return"] > 0 for year in ("Y1","Y2","Y3"))
    corr = full["correlation_to_s2d"]
    solo_ok = full["sharpe"] is not None and full["sharpe"] >= .5 and years >= 2
    independent = corr is not None and corr < .25
    family = model.split("-")[0]
    scores = pbo_result[str(capital)][family]
    pbo_ok = scores["solo"]["pbo"] < .30 and scores["combined_modes"]["pbo"] < .30
    baseline = base[capital][0]["segments"]
    out = {}
    for mode in MODES:
        s = stat[mode]["segments"]
        d_sh = (s["FULL"]["sharpe"] - baseline["FULL"]["sharpe"]) if s["FULL"]["sharpe"] is not None else None
        d_ca = (s["FULL"]["calmar"] - baseline["FULL"]["calmar"]) if s["FULL"]["calmar"] is not None else None
        d_dd = s["FULL"]["max_drawdown"] - baseline["FULL"]["max_drawdown"]
        wins = sum(s[y]["net_return"] > baseline[y]["net_return"] for y in ("Y1","Y2","Y3"))
        combination = d_sh is not None and d_ca is not None and d_sh > 0 and d_ca > 0 and wins >= 2
        gates = {"solo_sharpe_and_years": solo_ok, "correlation": independent,
                 "combination_improvement": combination, "family_pbo": pbo_ok}
        out[mode] = {"verdict": "PROMOTE_TO_SHADOW" if all(gates.values()) else "REJECT",
                     "gates": gates, "solo_positive_years": years, "combination_wins": wins,
                     "delta_sharpe": d_sh, "delta_calmar": d_ca, "delta_drawdown": d_dd}
    return out


def build(workers):
    universe = yaml.safe_load((ROOT/"configs/universe.yaml").read_text(encoding="utf-8"))
    symbols = universe["top12_swap"]
    config = yaml.safe_load((ROOT/"configs/live_canary_s2d.yaml").read_text(encoding="utf-8"))
    spec = next(row for row in build_paper_tier_specs(universe["top4_spot"], universe["top12_spot"], symbols)
                if row["id"] == S2D_TIER)
    fingerprint = configuration_hash(tier_configuration(spec))
    if fingerprint != CANARY_TARGETS[S2D_TIER][0] or fingerprint != config["strategy_fingerprint"]:
        raise ValueError("Registered S2-D fingerprint mismatch")
    if config["execution_mode"] != "mode_a_per_symbol_min" or config["min_capital_usd"] != 150:
        raise ValueError("Unexpected physical constraints")
    if spec["risk"].rebalance_every_n_bars != 6:
        raise ValueError("Frozen S2-D cadence changed")
    raw_lots, captured = physical.load_contract_rules(ROOT, symbols)
    lots = {s: physical.Lot.from_metadata(v) for s,v in raw_lots.items()}
    cap = float(config["max_capital_usd"])
    frames, market, coverage = physical.load_market(
        ROOT, symbols, lots, Decimal(str(config["per_symbol_min_floor_usd"])),
        Decimal(str(config["venue_min_buffer"])))
    rates = restore_real_funding(market, coverage)
    features = signals(frames, rates, symbols)
    plan0 = physical.compute_signals(spec["strategy"], frames, 6)
    anchor = {GRID.get_loc(t)+1: v for t,v in plan0.items() if t+BAR < END}
    btc = features["daily_btc"].pct_change(fill_method=None).to_numpy()
    candidates = variants()
    plans, diagnostics = {}, {}
    for variant in candidates:
        plans[variant.key], diagnostics[variant.key] = schedule_variant(variant, features, symbols)
    base = {}
    with TemporaryDirectory(prefix="qc059-baseline-") as temp:
        for capital in CAPITALS:
            base[capital] = replay(spec, anchor, market, lots, capital, physical_threshold(spec),
                                   cap if capital == 300 else None, Path(temp))
            cross_stats(*base[capital], base[capital][1], btc)
    payload = (spec, symbols, anchor, market, lots, cap, base, btc, plans)
    print(f"QC-059: {len(GRID)} bars, {len(candidates)} variants, {len(candidates)*6+2} physical replays",
          flush=True)
    if workers == 1:
        worker_init(payload)
        results = list(map(run_variant, candidates))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=worker_init, initargs=(payload,)) as pool:
            results = list(pool.map(run_variant, candidates))
    by_capital, daily = {}, {}
    significance = {}
    for capital in CAPITALS:
        by_capital[capital] = {key: record[capital] for key, record, _ in results}
        daily[capital] = {key: returns[capital] for key, _, returns in results}
        entries = {}
        for family in ("X1","X2","X3","ALL"):
            selected = {k:v for k,v in daily[capital].items() if family == "ALL" or k.startswith(family + "-")}
            entries[family] = {
                "solo": pbo({k: v["solo"] for k,v in selected.items()}),
                "70/30": pbo({k: v["70/30"] for k,v in selected.items()}),
                "IVOL": pbo({k: v["IVOL"] for k,v in selected.items()}),
                "combined_modes": pbo({f"{k}|{mode}": v[mode] for k,v in selected.items() for mode in MODES}),
            }
        significance[str(capital)] = entries
    checks = {v.key: {str(c): qualify(c, v.key, base, by_capital, significance) for c in CAPITALS}
              for v in candidates}
    for model, decision in checks.items():
        passing = [mode for mode in MODES if all(decision[str(c)][mode]["verdict"] == "PROMOTE_TO_SHADOW" for c in CAPITALS)]
        decision["overall"] = "PROMOTE_TO_SHADOW" if passing else "REJECT"
        decision["passing_modes_both_capitals"] = passing
    return {
        "method": dict(start_inclusive=START.isoformat(), cutoff_exclusive=END.isoformat(),
                       last_bar_open=GRID[-1].isoformat(), bars=len(GRID), days=len(DAILY), price_splice=physical.SEAM.isoformat(),
                       cost_bps={"taker": 10., "slippage": 2.28}, benchmark_fingerprint=fingerprint,
                       base_deadband=physical_threshold(spec), risk_budget_lookback_days=DAYS, nominal_gross=GROSS,
                       funding_sui_source=FUNDING_REFERENCE, funding_sui_raw=SUI_JUNE, market_rules_captured_utc=captured),
        "data_coverage": coverage, "candidates": {v.key: asdict(v) | diagnostics[v.key] for v in candidates},
        "benchmarks": {str(c): base[c][0] for c in CAPITALS},
        "standalone_and_combinations": by_capital, "pbo": significance, "qualification": checks,
        "daily_returns_panel": {"dates": [str(d.date()) for d in DAILY],
                                "by_capital": {str(c): {"S2-D": base[c][1].tolist()} | {
                                    f"{k}|{mode}": series.tolist() for k,v in daily[c].items()
                                    for mode, series in v.items()} for c in CAPITALS}},
    }

def self_check():
    grid = variants()
    assert len(grid) == 44 and len({v.key for v in grid}) == 44
    assert len(DAILY) == 1103 and len(GRID) == 6618 and GRID[-1]+BAR == END
    assert GRID[0] == pd.Timestamp("2022-06-01T00:00Z") and END == pd.Timestamp("2025-06-08T00:00Z")
    weights = pair_weights(["a","b"], ["c","d"], dict.fromkeys("abcd", .2),
                           betas={"a":.4,"b":1.3,"c":1.,"d":1.2})
    assert abs(math.fsum(weights.values())) <= EPS
    assert abs(sum(weights[k]*v for k,v in {"a":.4,"b":1.3,"c":1.,"d":1.2}.items())) <= EPS
    assert pair_weights(["a","b"], ["c","d"], dict.fromkeys("abcd", .2),
                        betas={"a":.4,"b":.5,"c":1.,"d":1.2}) == {}
    example = np.linspace(-.01, .01, len(DAILY))
    alt = inverse_vol(example, 2*example)
    assert np.allclose(alt[:DAYS], .30) and np.allclose(alt[DAYS:], 1/3)
    changed = example.copy()
    changed[350] = 100
    assert inverse_vol(changed, 2*example)[350] == alt[350]
    # Two opposed variants: whichever is best in a training half is worst in its complement.
    means = np.arange(10)*.001 + np.arange(10)**2*.00001
    means -= means.mean()
    walk = np.repeat(means, 20) + np.tile(np.linspace(-.01,.01,20),10)
    r = pbo({"A":walk,"B":-walk})
    assert r["slices"] == 252 and r["pbo"] == 1.
    print("QC-059 self-check PASS", flush=True)



def num(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def pct(value):
    return "—" if value is None else f"{100*value:.2f}%"


def diff(value, digits=2):
    return "—" if value is None else f"{value:+.{digits}f}"


def maximum(items, score):
    return max(items, key=lambda x: -math.inf if score(x) is None else score(x))


def picks(result, capital, family):
    variants_by_capital = result["standalone_and_combinations"][capital]
    selected = [(key, v) for key,v in variants_by_capital.items() if key.startswith(family + "-")]
    individual = maximum(selected, lambda v:v[1]["solo"]["segments"]["FULL"]["sharpe"])
    combinations_ranked = [(key, mode, r[mode]["segments"]["FULL"]) for key,r in selected for mode in MODES]
    combined = maximum(combinations_ranked, lambda v:v[2]["sharpe"])
    return individual[0], combined[0], combined[1]


def rejected_by(verdict):
    labels = {"solo_sharpe_and_years": "独立门槛", "correlation": "相关性", "combination_improvement": "组合改进",
              "family_pbo": "族 PBO"}
    return "、".join(labels[gate] for gate, passed in verdict["gates"].items() if not passed) or "全部通过"



def family_observations(result):
    focus = "1000"
    by_capital = result["standalone_and_combinations"][focus]
    checks = result["qualification"]
    leaders = {family:picks(result, focus, family)[0] for family in ("X1","X2","X3")}
    rows = {f:by_capital[k]["solo"]["segments"]["FULL"] for f,k in leaders.items()}
    funding = rows["X2"]
    observations = []
    for family,key in leaders.items():
        stats = rows[family]
        matching = [v[focus] for k,v in checks.items() if k.startswith(family + "-")]
        solo = sum(v["70/30"]["gates"]["solo_sharpe_and_years"] for v in matching)
        correlation = sum(v["70/30"]["gates"]["correlation"] for v in matching)
        joint = sum(row["gates"]["combination_improvement"] for v in matching for row in v.values())
        observations.append(
            f"- {family}（$1,000）有 {solo}/{len(matching)} 个变体达独立门槛，{correlation}/{len(matching)} "
            f"个变体达相关门槛，{joint}/{2*len(matching)} 个组合达到收益与风险的组合门槛。"
            f"独立 Sharpe 最高版本的实现平均绝对净敞口 {pct(stats['mean_abs_net_exposure'])}，"
            f"BTC 日 beta {num(stats['beta_btc_daily'])}。"
        )
    observations.append(
        f"- X2 独立 Sharpe 最高版本 {leaders['X2']} 的资金费净额 {diff(funding['funding_pnl_usd'])} USDT、"
        f"毛价格损益 {diff(funding['price_pnl_before_execution_usd'])} USDT，"
        f"佣金 {num(funding['fees_usd'])} USDT、滑点 {num(funding['slippage_usd'])} USDT。"
    )
    x3 = result["candidates"][leaders["X3"]]
    observations.append(f"- X3 独立 Sharpe 最高版本的震荡开关生效 {x3['regime_bars']:,} 根 4H，"
                        f"全年段 {x3['active_target_updates']} 次生成非零目标，空仓日也计入净收益与相关性。")
    return observations


def report(result):
    by_capital = result["standalone_and_combinations"]
    baselines = result["benchmarks"]
    pbo_stats = result["pbo"]
    gates = result["qualification"]
    promoted = [key for key, v in gates.items() if v["overall"] == "PROMOTE_TO_SHADOW"]
    lines = [
        "# QC-059 · 第二正交副引擎攻关", "",
        f"**晋级结论：{len(promoted)}/{len(gates)} 个候选进入 60 天影子纸盘。**"
        + (f"晋级候选为 {'、'.join(promoted)}。" if promoted else "三类候选保留研究记录，当前继续以冻结 S2-D 对照。"),
        "", "## 1. 最强观察与淘汰原因", "",
        "| 本金 | 族 | 独立 Sharpe 最高 | 独立 CAGR / Sharpe / ρ | 组合 Sharpe 最高 | ΔSharpe / ΔCalmar | 年度胜出 | 该组合未过门槛 |",
        "|---:|---|---|---|---|---|---:|---|",
    ]
    for capital in map(str, CAPITALS):
        for family in ("X1","X2","X3"):
            solo, combo, mode = picks(result, capital, family)
            s = by_capital[capital][solo]["solo"]["segments"]["FULL"]
            score = gates[combo][capital][mode]
            lines.append("| " + " | ".join(
                [capital,family,solo,f"{pct(s['cagr'])} / {num(s['sharpe'])} / {num(s['correlation_to_s2d'])}",
                 f"{combo} · {mode}",f"{diff(score['delta_sharpe'])} / {diff(score['delta_calmar'])}",
                 f"{score['combination_wins']}/3",rejected_by(score)]) + " |")
    lines.extend(["", *family_observations(result), "", "冻结 S2-D 基线", "",
                  "| 本金 | 净 CAGR | Sharpe | 最大回撤 | Calmar | Y1 / Y2 / Y3 净 CAGR |",
                  "|---:|---:|---:|---:|---:|---|"])
    for capital in map(str, CAPITALS):
        seg = baselines[capital]["segments"]
        s = seg["FULL"]
        cells = [capital,pct(s["cagr"]),num(s["sharpe"]),pct(s["max_drawdown"]),num(s["calmar"]),
                 " / ".join(pct(seg[y]["cagr"]) for y in ("Y1","Y2","Y3"))]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## 2. CSCV PBO 与晋级标准", "",
                  "独立 Sharpe 至少 0.5 且三个年度中至少两个净收益为正，独立日收益与 S2-D 的 Pearson 相关低于 0.25。"
                  "组合须同时提升 Sharpe 与 Calmar，至少两个年度净收益胜出。"
                  "独立族和将两种组合合并搜索的族 PBO 都须低于 30%。"
                  "分本金记录结果，同一混合方式在两档都满足才给予统一的影子晋级。", "",
                  "对齐全部 1,103 日，CSCV 按时间顺序取前 1,100 日，等分 10 个连续块。"
                  "枚举 252 种 5 对 5 划分，按训练半样本的 Sharpe 选优，再在互补半样本对全族排序。"
                  "以升序平均名次除以候选数加一计算 logit，logit ≤ 0 的比例为 PBO。"
                  "训练并列平均分配，排序保留所有实际试过的参数列。组合统一 6% 时，部分仅改变独立死区的 70/30 路径重复。"
                  "该 CSCV 使用同一纯样本内净收益面板。"
                  f" [Bailey 等人的 CSCV 方法]({PBO_REFERENCE})", "",
                  "| 本金 | 族 | 独立列数 | 独立 PBO | 70/30 PBO | 逆波动率 PBO | 合并组合 PBO |",
                  "|---:|---|---:|---:|---:|---:|---:|"])
    for capital in map(str, CAPITALS):
        for family,row in pbo_stats[capital].items():
            lines.append("| " + " | ".join([capital,family,str(row["solo"]["columns"]),
                         *[pct(row[k]["pbo"]) for k in ("solo","70/30","IVOL","combined_modes")]]) + " |")
    lines.extend(["", "## 3. 研究设计和物理约束", "",
                  "- X1 用 7／14／28 天波动率标准化收益做截面排序，24／72 小时调仓，5%／6% 死区。"
                  "每边先选三币并按逆波动率配权。残差组用过去 60 天的 BTC beta 扣除 BTC 同期收益，"
                  "再对两边的 beta 加权均值配平。多空 beta 区间无交集时空仓。",
                  "- X2 用最近 3／7 天实测 8H 费率排名，单结算在信号端截至 ±10 bps，账本按原费率结算。"
                  "做空最高的正费率，做多最低费率，测试每侧 2／3 币及 24／72 小时调仓。"
                  "当价格高于 20 天均线且近 3 天收益超过 1.5 倍同尺度波动，测试禁止开空和空腿减半两个版本。"
                  "减半导致的总空头降幅也同比缩小多头。",
                  "- X3 用 3／5 天波动率标准化反转，每周刷新三对腿。"
                  "每根 4H 收盘检查市场平均 ADX（14 天 Wilder，阈值 18／22）和"
                  "横截面中位数的 3 天对 20 天实现波动率比（小于 1）。条件失效于下一根开盘撤掉副引擎目标，等周度窗口再入。",
                  "- 三族常规目标总敞口 60%，每边等美元名义额并按逆波动率配权，残差无可行配对及护盾减半时可能更低。"
                  "目标净额精度达到浮点零。整数步长、死区、资金上限、单腿成交和价格变动可导致实现净敞口，"
                  "表中同时给出平均净敞口绝对值，JSON 再给最坏值、单边根数和 BTC 日 beta。",
                  "- 70/30 和倒数波动率按目标权重在一个账户合流，净额轧差后才扣成本与资金费。"
                  "逆波动率使用前一日及更早的 60 个日收益，分开从同资本的独立账本估计。"
                  "两侧方差缺失或为零时用 70/30。每日核心信号更新配置比例，副引擎信号独立按其频率更新。"
                  "两种组合统一沿用现网 6% 死区。$300 路以现网 $350 规模封顶，$1,000 路按独立资金授权模拟。"
                  "保留旧风控、$150 资金底线、动态 $7 最低额和整数步长。"
                  "单边成本 10 bps Taker 费加 2.28 bps 滑点。",
                  "- 所有策略先在上一根完结 K 线上产生目标，下一根开盘执行。4H OHLC 回放没有还原分钟盘口或插针强平。"
                  "费用、实时资金账本和毛价格损益分开对账。资金费先对原持仓结算，再更新仓位。",
                  f"- 数据为 2022-06-01 至 2025-06-07 UTC，{result['method']['bars']:,} 根 4H、12 个注册币。"
                  "Binance 永续主段拼接 BingX 六月首周和五月末根。连续价格可能受交易所基差影响。"
                  "未读取旧 OOS 缓存。SUI 的 21 条六月记录为限定日期的真实 Binance 补值，原时间戳写入 JSON，"
                  "秒内发布抖动映射到 8H 格点。所有现网 8H 格点均有实际记录，非 8H 时点不结算。"
                  f" [Binance 资金费接口]({FUNDING_REFERENCE})",
                  "", "## 4. 每个候选的独立成绩与组合对照", "",
                  "资金费、价格、佣金、滑点为各段 USDT 损益。年佣金占比以该段平均净值为分母。"
                  "年换手以成交名义额除以平均净值后年化。Y1/Y2/Y3 是连续账本按 UTC 六月切段。", ""])
    for capital in map(str, CAPITALS):
        lines.extend([f"### {capital} USDT · 独立 FULL、Y1、Y2、Y3", "",
                      "| 候选 | 段 | 净 CAGR | Sharpe | 回撤 | Calmar | 年换手 | 年佣金率 | 资金费 | 价格 PnL | 佣金 | 滑点 | ρ | 平均绝对净敞口 |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for key,row in by_capital[capital].items():
            for label,m in row["solo"]["segments"].items():
                lines.append("| " + " | ".join([key,label,pct(m["cagr"]),num(m["sharpe"]),pct(m["max_drawdown"]),
                             num(m["calmar"]),num(m["annual_turnover"]),pct(m["annual_fee_share_of_mean_equity"]),
                             num(m["funding_pnl_usd"]),num(m["price_pnl_before_execution_usd"]),
                             num(m["fees_usd"]),num(m["slippage_usd"]),num(m["correlation_to_s2d"]),
                             pct(m["mean_abs_net_exposure"])]) + " |")
        lines.extend(["",f"### {capital} USDT · 组合 FULL 及年度胜场","",
                      "| 候选 | 配置 | 净 CAGR | Sharpe | ΔSharpe | 回撤 | Δ回撤 pp | Calmar | ΔCalmar | 年度胜出 | 判定 / 未过门槛 |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
        for key,row in by_capital[capital].items():
            for mode in MODES:
                m = row[mode]["segments"]["FULL"]
                v = gates[key][capital][mode]
                lines.append("| " + " | ".join([key,mode,pct(m["cagr"]),num(m["sharpe"]),diff(v["delta_sharpe"]),
                             pct(m["max_drawdown"]),diff(100*v["delta_drawdown"]),num(m["calmar"]),
                             diff(v["delta_calmar"]),f"{v['combination_wins']}/3",
                             v["verdict"]+" · "+rejected_by(v)]) + " |")
        lines.append("")
    lines.extend(["## 5. 可复现交付", "",
                  "JSON 保存 266 条完整成绩、对齐逐日收益面板、CSCV 每个划分的训练胜者与互补排名，及逐候选门槛结果。"
                  "脚本复用 QC-057 的有界缓存读取和物理成交模型。",
                  "", "命令行源码自检：python -B scripts/qc059_orthogonal_sleeve_sprint.py --self-check。"
                  "全量复跑默认独占创建新报告，也可用 --output-directory 指向一个已有的空目录。", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--output-directory", type=Path, default=ROOT/"reports")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args(argv)
    self_check()
    if args.self_check:
        return 0
    if args.workers < 1:
        parser.error("--workers must be positive")
    path = args.output_directory / f"{REPORT}.json"
    markdown = path.with_suffix(".md")
    if args.render_only:
        rendered = report(json.loads(path.read_text(encoding="utf-8")))
        with markdown.open("x", encoding="utf-8", newline="\n") as destination:
            destination.write(rendered)
        return 0
    if path.exists() or markdown.exists():
        raise FileExistsError(path)
    started = perf_counter()
    result = build(args.workers)
    rendered = report(json.loads(json.dumps(result, allow_nan=False)))
    with path.open("x", encoding="utf-8", newline="\n") as destination:
        json.dump(result, destination, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        destination.write("\n")
    with markdown.open("x", encoding="utf-8", newline="\n") as destination:
        destination.write(rendered)
    print(f"QC-059: finished {len(result['candidates'])} candidates in {perf_counter()-started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
