#!/usr/bin/env python3
"""QC-073a. Fixed second-round refinement and physical same-account netting."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd

import qc072b_lighter_high_turnover_alpha_study as first

ROOT, START, END, LAST, GRID, DAYS = first.ROOT, first.START, first.END, first.LAST, first.GRID, first.DAYS
physical, qc, active, PortfolioEngine = first.physical, first.qc, first.active, first.PortfolioEngine
COSTS, CAPITALS, SYMBOLS, BASE, EPS = first.COSTS, first.CAPITALS, first.SYMBOLS, first.BASE, first.EPS
OUT = ROOT / "reports/qc073a_lighter_high_turnover_refinement.json"
REF = ROOT / "reports/qc072b_lighter_high_turnover_alpha_study.json"
FBASE, RBASE = "FCT_BASE_8H", "RCS_BASE_3D_24H"
REFERENCE = {BASE: BASE, FBASE: "FUND_CARRY_TREND_EXTREME_8H", RBASE: "RESID_FAST_CS_3D_24H"}
BLOCK, DONORS, BURN, SHUFFLES, SEED = 42, 12, 504, 20, 73073


@dataclass(frozen=True)
class Variant:
    name: str
    group: str
    cadence: int
    deadband: float
    vol: float | None = None
    window: int = 18
    legs: int = 3
    hysteresis: bool = False


SINGLES = (
    Variant(FBASE, "FCT", 2, .06),
    Variant("FCT_8H_DB6", "FCT", 2, .06),
    Variant("FCT_12H_DB6", "FCT", 3, .06),
    Variant("FCT_8H_HYST_VT18", "FCT", 2, .06, .18, hysteresis=True),
    Variant("FCT_12H_HYST_VT18", "FCT", 3, .06, .18, hysteresis=True),
    Variant(RBASE, "RCS", 6, .06, .15),
    Variant("RCS_3D_DB10_VT18", "RCS", 6, .10, .18),
    Variant("RCS_3D_48H_DB6_VT18", "RCS", 12, .06, .18),
    Variant("RCS_4D_24H_DB10_VT18", "RCS", 6, .10, .18, window=24),
    Variant("RCS_3D_TOP4_DB8_VT18", "RCS", 6, .08, .18, legs=4),
)
ALIAS = "FCT_8H_DB6"
VARIANTS = {v.name: v for v in SINGLES}
DEFAULTS = {"FCT": "FCT_12H_HYST_VT18", "RCS": "RCS_3D_48H_DB6_VT18"}
RECIPES = {
    "NET_HT_DUO": ("FCT", "RCS"),
    "NET_S2D_FCT": (BASE, "FCT"),
    "NET_S2D_RCS": (BASE, "RCS"),
    "NET_TRIO_EQ": (BASE, "FCT", "RCS"),
    "NET_TRIO_IVOL": (BASE, "FCT", "RCS"),
}
COMBOS = {f"{family}__{route}": (family, route)
          for route in ("BASE", "WF") for family in RECIPES}


def top_sides(series, k):
    names = sorted((s for s, score in series.items() if np.isfinite(score)), key=lambda s: (series[s], s))
    return (names[-k:], names[:k]) if len(names) >= 2*k else ([], [])


def scale_for_vol(raw, returns, row, goal, gross, single):
    if not raw:
        return {}
    names = list(raw)
    sample = returns[names].iloc[row-83:row+1].to_numpy()
    if len(sample) != 84 or not np.isfinite(sample).all():
        return {}
    w = np.asarray(list(raw.values()))
    volatility = math.sqrt(max(0., float(w @ np.cov(sample, rowvar=False) @ w))*2190)
    if volatility <= EPS:
        return {}
    factor = min(goal/volatility, gross/np.abs(w).sum(), single/max(abs(w)))
    return {s: float(wt*factor) for s, wt in raw.items()}


def fct_hysteresis(score, z, holdings):
    median = score.median()
    eligible_long = [s for s in score.index if np.isfinite(score[s]) and z[s]>=-2]
    eligible_short = [s for s in score.index if np.isfinite(score[s]) and z[s]<=2]
    ordered_long = sorted(eligible_long, key=lambda s: (score[s], s))
    ordered_short = sorted(eligible_short, key=lambda s: (-score[s], s))
    long_entry = ordered_long[:3]
    short_entry = ordered_short[:3]
    held_l = [s for s in ordered_long if holdings.get(s, 0.) > 0 and score[s] < median]
    held_s = [s for s in ordered_short if holdings.get(s, 0.) < 0 and score[s] > median]
    longs = list(dict.fromkeys([*held_l, *(s for s in long_entry if score[s] < median)]))[:3]
    shorts = list(dict.fromkeys([*held_s, *(s for s in short_entry if score[s] > median)]))[:3]
    length = min(len(longs), len(shorts))
    return first.equal_dollars(longs[:length], shorts[:length])


def plans_for(data, grid=GRID):
    returns = data["ret"]
    btc = returns[first.BTC]
    residual = returns - data["beta"].mul(btc, axis=0)
    residual_std = first.prior_roll(residual, 84).std()
    resid24 = residual.rolling(24).sum().div(residual_std.where(residual_std>EPS)*math.sqrt(24))
    extreme = data["rates"][3].rank(axis=1, pct=True) + .5*data["extreme"]
    plans = {}
    for v in SINGLES:
        if v.name == ALIAS:
            plans[v.name] = plans[FBASE]
            continue
        plan = {}
        memberships = {}
        for i in range(v.cadence-1, len(grid)-1, v.cadence):
            if v.group == "FCT":
                # QC-072b used the cross-sectional rate rank on every
                # decision row; preserve the same average tie convention.
                score = extreme.iloc[i]
                z = data["ret24_z"].iloc[i]
                if v.hysteresis:
                    memberships = fct_hysteresis(score, z, memberships)
                    weights = scale_for_vol(memberships, returns, i, v.vol, .60, .45)
                else:
                    longs, shorts = first.sides(-score, set(z[z>=-2].index), set(z[z<=2].index))
                    weights = first.equal_dollars(longs, shorts) if len(longs) == 3 else {}
            else:
                series = (resid24 if v.window==24 else data["resid_score"][18]).iloc[i]
                if v.name == RBASE:
                    weights = first.risk_target(*first.sides(series), data, i)
                else:
                    longs, shorts = top_sides(series, v.legs)
                    if longs:
                        sigma = data["dv"][longs+shorts].iloc[i].to_numpy()
                        sizes = 1./sigma if (np.isfinite(sigma) & (sigma>EPS)).all() else np.zeros(len(sigma))
                        if sizes.sum() > 0:
                            a, b = np.split(sizes, 2)
                            balanced = np.r_[a/a.sum(), -b/b.sum()]*.5
                            raw = dict(zip(longs+shorts, balanced, strict=True))
                            weights = scale_for_vol(raw, returns, i, v.vol, 1.2, .45)
                        else:
                            weights = {}
                    else:
                        weights = {}
            plan[i+1] = weights  # i is the last fully closed bar; orders at next OPEN.
        plans[v.name] = plan
    return plans


@lru_cache(maxsize=24)
def donor_plan(seed):
    if seed is None:
        return None
    rng = np.random.default_rng(seed)
    distance = BLOCK*DONORS
    source = np.full(len(GRID), -1, dtype=int)
    for start in range(distance, len(GRID), distance):
        donors = np.arange(start-distance, start, BLOCK)
        # Match weekly block parity so 48H UTC rebalances stay on their
        # original phase. Every donor still predates its assigned block.
        for parity in (0,1):
            donors[parity::2] = rng.permutation(donors[parity::2])
        for j, old in enumerate(donors):
            i = start+j*BLOCK
            size = max(0, min(BLOCK, len(GRID)-i))
            source[i:i+size] = old+np.arange(size)
    if not np.all(source[BURN:] < np.arange(BURN, len(GRID))):
        raise ValueError("Noncausal placebo donor")
    return source


def route_ids(panel):
    routing = {}
    audit = {}
    for group, default in DEFAULTS.items():
        names = [v.name for v in SINGLES if v.group == group and v.name not in (FBASE, RBASE, ALIAS)]
        routing[group] = [default] * len(DAYS)
        audit[group] = [{"effective_date": DAYS[0].date().isoformat(), "name": default, "startup_default": True}]
        for i in range(180, len(DAYS), 90):
            quality = {n: first.sharpe(panel[n][i-180:i]) for n in names}
            selected = min(names, key=lambda n: (
                -(quality[n] if quality[n] is not None else -np.inf), n))
            routing[group][i:i+90] = [selected]*min(90, len(DAYS)-i)
            audit[group].append({"effective_date": DAYS[i].date().isoformat(),
                                 "train_first": DAYS[i-180].date().isoformat(),
                                 "train_last": DAYS[i-1].date().isoformat(), "name": selected, "scores": quality})
    return routing, audit


def allocation_for(streams, groups, ivol):
    if not ivol:
        return np.full((len(DAYS), len(groups)), 1./len(groups))
    data = pd.DataFrame(streams, columns=groups)
    vol = data.rolling(60, min_periods=60).std().shift(1)
    inverse = (1./vol).where(vol>EPS)
    allocation = inverse.div(inverse.sum(axis=1), axis=0)
    allocation.loc[inverse.isna().any(axis=1)] = 1./len(groups)
    return allocation.to_numpy()


def net_weights(sleeves):
    net = {}
    virtual = {}
    for slot, leg in enumerate(sleeves):
        for s,w in leg.items():
            net[s] = net.get(s,0.)+w
            virtual[f"{slot}@{s}"] = w
    return net, virtual


def combo_plan(name, plans, routing, allocations, stage, seed):
    family, version = COMBOS[name]
    groups = RECIPES[family]
    last_targets = [dict() for _ in groups]
    last_active = [None for _ in groups]
    old = [dict() for _ in groups]
    events_net, events_separate = {}, {}
    gross_deltas = net_deltas = 0.
    map_days = donor_plan(seed) if stage == "shuffle" else None
    begin = 0 if stage == "full" else BURN
    for i in range(begin, len(GRID)):
        day = i//6
        changed = i==begin or i%6==0 and family=="NET_TRIO_IVOL"
        for slot,g in enumerate(groups):
            n = g if g == BASE else (FBASE if g=="FCT" else RBASE) if version=="BASE" else routing[g][day]
            if n != last_active[slot]:
                last_targets[slot] = {}
                last_active[slot] = n
                changed = True
            donor = i if map_days is None or g==BASE else int(map_days[i])
            target = plans[n].get(donor)
            if target is not None:
                last_targets[slot] = target
                changed = True
        if not changed:
            events_net[i] = events_net[i-1]
            events_separate[i] = events_separate[i-1]
            continue
        sleeves = [{s: w*allocation for s,w in leg.items()}
                   for leg,allocation in zip(last_targets, allocations[day], strict=True)]
        nt, st = net_weights(sleeves)
        oldnet, _ = net_weights(old)
        gross_deltas += math.fsum(abs(a.get(s,0.)-b.get(s,0.)) for a,b in zip(sleeves,old,strict=True) for s in a.keys()|b.keys())
        net_deltas += math.fsum(abs(nt.get(s,0.)-oldnet.get(s,0.)) for s in nt.keys()|oldnet.keys())
        # Explicit zero for an all-flat event keeps the shared runner active.
        events_net[i] = nt or {SYMBOLS[0]: 0.}
        events_separate[i] = st or {"0@"+SYMBOLS[0]: 0.}
        old = sleeves
    if net_deltas > gross_deltas+1e-8:
        raise ValueError("Signed targets violate the triangle inequality")
    cancellation = {"gross_sleeve_weight_delta": gross_deltas, "net_weight_delta": net_deltas,
                    "theoretical_cancellation_share": 1-net_deltas/gross_deltas if gross_deltas>EPS else None}
    return events_net, events_separate, cancellation

_WORK = None


def init(bundle):
    global _WORK
    _WORK = bundle
    first.engine_window()


def raw_replay(capital, level, model, stage, seed, execution):
    spec, lots0, market, plans, routing, allocations = _WORK
    opens, closes, rates, thresholds = market
    combo = COMBOS.get(model)
    audit = None
    separate = execution == "unnetted"
    slots = len(RECIPES[combo[0]]) if combo else 0
    fee, slip = COSTS[level]
    frozen = spec["risk"]
    if combo:
        both = combo_plan(model, plans, routing, allocations[capital][level][model], stage, seed)
        events = both[1 if separate else 0]
        audit = both[2]
        gross, net_cap, single, db = 1.2, frozen.max_net_exposure, .45, .06
    else:
        v = VARIANTS.get(model)
        if v:
            gross, net_cap, single, db = (.60 if v.group=="FCT" else 1.2), (.60 if v.group=="FCT" else 1.2), .45, v.deadband
        else:
            gross, net_cap, single, db = frozen.max_gross_exposure, frozen.max_net_exposure, frozen.max_single_asset_weight, .06
        original = plans[model]
        if stage == "full":
            events = original
        elif stage == "matched":
            events = {i: row for i,row in original.items() if i>=BURN}
        else:
            map_rows = donor_plan(seed)
            events = {i: original[int(j)] for i,j in enumerate(map_rows) if j>=0 and int(j) in original}
    config = frozen.model_copy(update={
        "initial_capital_usd": capital, "min_order_notional_usd": 0., "max_gross_exposure": gross,
        "max_net_exposure": net_cap, "max_single_asset_weight": single, "rebalance_deadband_weight": db,
    })
    trial = physical.Trial(model, capital, 2, model, db, capital_cap=350. if capital==300 else None)
    if separate:
        namespace = tuple({s: f"{slot}@{s}" for s in SYMBOLS} for slot in range(slots))

        def lifted(row):
            return {labels[s]: w for labels in namespace for s,w in row.items()}

        lots = lifted(lots0)
    else:
        lots = lots0
    with TemporaryDirectory(prefix="qc073a-risk-") as work, patch.object(
        physical, "cost_components", lambda *_: (0., 0., fee/10_000, slip/10_000)
    ):
        broker = physical.ReplayBroker(spec, trial, lots)
        engine = PortfolioEngine(run_id=model, strategy=qc.PrebuiltTargets(), risk_config=config,
                                 broker=broker, workspace_root=Path(work), is_swap=True)
        kind = qc.CausalRisk if model==BASE else active.FullExitRisk
        risk = kind(config, Path(work), trial, broker, 150.)
        engine.risk_manager = risk
        cumulative = np.empty(len(GRID))
        for i,t in enumerate(GRID):
            op, cl, funding, limits = opens[i], closes[i], rates[i], thresholds[i]
            if separate:
                op, cl, funding, limits = lifted(op), lifted(cl), lifted(funding), lifted(limits)
            broker.minimums, broker.marks = limits, op
            event = events.get(i)
            risk.scheduled = event is not None
            if risk.scheduled:
                engine.pending_targets = event or {next(iter(lots)): 0.}
            engine.step_bar(bar_ts=t, open_prices=op, close_prices=cl, causal_history={},
                            funding_rates=funding, min_notional_by_symbol=limits)
            cumulative[i] = engine.ledger.total_funding_usd
    ledger = engine.ledger
    row, daily = first.summary(ledger, cumulative, capital, risk, broker)
    full = row["segments"]["FULL"]
    turnover = math.fsum(f.fill_price*f.qty for f in ledger.fills)
    paid = full["fees_usd"]+full["slippage_usd"]
    if not math.isclose(full["fees_usd"], turnover*fee/10_000, rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError(f"{model}: commission reconciliation failure")
    row["physical_execution"] = {"turnover_usd": turnover, "total_cost_usd": paid,
                                 "fee_usd": full["fees_usd"], "slippage_usd": full["slippage_usd"]}
    if stage!="full" and np.any(daily[:BURN//6] != 0.):
        raise ValueError(f"{model}: placebo or matched observation traded during burn")
    return row, daily, audit


def task(job):
    capital, level, model, stage, seed, execution = job
    row, daily, structural = raw_replay(*job)
    if structural is not None:
        row["target_delta_cancellation"] = structural
    return job, row, daily


def paired_savings(net, gross, capital):
    n, g = (r["physical_execution"] for r in (net, gross))
    turnover_delta = g["turnover_usd"] - n["turnover_usd"]
    delta_cost = g["total_cost_usd"]-n["total_cost_usd"]
    return {
        "unnetted": g, "netted": n,
        "turnover_savings_usd": turnover_delta,
        "turnover_savings_share": turnover_delta/g["turnover_usd"] if g["turnover_usd"]>EPS else None,
        "cost_savings_usd": delta_cost,
        "cost_savings_bps_of_unnetted_notional": 10_000*delta_cost/g["turnover_usd"] if g["turnover_usd"]>EPS else None,
        "cost_savings_bps_of_starting_equity": 10_000*delta_cost/capital,
        "netted_trades": net["segments"]["FULL"]["trades"],
        "unnetted_trades": gross["segments"]["FULL"]["trades"],
    }


def parity(primary, tape, old):
    notes = {}
    for c in CAPITALS:
        notes[c] = {}
        for level in COSTS:
            notes[c][level] = {}
            for n,past in REFERENCE.items():
                reference = old["results"][str(c)][level][past]["segments"]["FULL"]
                ref = np.asarray(old["daily_returns_panel"]["by_capital"][str(c)][level][past])
                row = primary[c][level][n]["segments"]["FULL"]
                delta = float(np.max(np.abs(ref - tape[c][level][n])))
                trade_delta = row["trades"]-reference["trades"]
                equity_delta = row["end_equity_usd"]-reference["end_equity_usd"]
                if delta>1e-10 or trade_delta or abs(equity_delta)>1e-7:
                    raise ValueError(f"{c}/{level}/{n} anchor divergence: {delta}, {trade_delta}, {equity_delta}")
                notes[c][level][n] = {"max_daily_absolute_error": delta, "trade_delta": trade_delta,
                                      "equity_delta_usd": equity_delta}
            if not np.array_equal(tape[c][level][ALIAS], tape[c][level][FBASE]):
                raise ValueError("FCT DB6 alias disagrees with frozen first-round parameters")
    return notes


def chronological(panel):
    report = {}
    for name,tape in panel.items():
        report[name] = []
        for lo in (0,180,360,540,720):
            mid,hi = lo+180,lo+270
            item = {"training_start": DAYS[lo].date().isoformat(),
                    "training_end": DAYS[mid-1].date().isoformat(),
                    "test_start": DAYS[mid].date().isoformat(), "test_end": DAYS[hi-1].date().isoformat(),
                    "training_sharpe": first.sharpe(tape[lo:mid]),
                    "test": first.daily_stats(tape[mid:hi],1000)}
            report[name].append(item)
    return report


def analyze(results, tapes, placebo, controls, prior):
    cscv = {}
    dailies = [first.moments(tapes[c][level][n])[0] for c in CAPITALS for level in COSTS
               for n in (*VARIANTS,*COMBOS)]
    sigma = max(float(np.std([v for v in dailies if v is not None],ddof=1)), 1/math.sqrt(len(DAYS)-1))
    main_count = len(CAPITALS)*len(COSTS)*(len(VARIANTS)+len(COMBOS)+1)
    null_count = sum(map(len,placebo.values()))
    control_count = sum(len(models) for costs in controls.values() for models in costs.values())
    n_total = prior + main_count + null_count + control_count
    for capital in CAPITALS:
        cscv[capital] = {}
        for level in COSTS:
            panel = tapes[capital][level]
            cscv[capital][level] = {
                "singles_10": first.selection_pbo({n: panel[n] for n in VARIANTS}),
                "distinct_singles_9": first.selection_pbo({n: panel[n] for n in VARIANTS if n!=ALIAS}),
                "netted_10": first.selection_pbo({n: panel[n] for n in COMBOS}),
            }
    dsr, tests, gates = {}, {}, {}
    primary = tapes[1000]["2.00"]
    for name in (*VARIANTS,*COMBOS):
        out = results[1000]["2.00"][name]
        full = out["segments"]["FULL"]
        stress = results[1000]["4.00"][name]["segments"]["FULL"]["sharpe"]
        pbo = cscv[1000]["2.00"]
        p = pbo["netted_10"]["pbo"] if name in COMBOS else max(pbo[k]["pbo"] for k in ("singles_10","distinct_singles_9"))
        actual, *null = [r["evaluation"]["sharpe"] for r in placebo[name]]
        excess = sum(v>=actual for v in null) if actual is not None and None not in null else None
        probability = (1+excess)/(1+SHUFFLES) if excess is not None else None
        tests[name] = {"matched_sharpe": actual, "shuffled_sharpes": null, "exceedances": excess,
                       "p_value": probability}
        dsr[name] = first.compute_dsr(primary[name], n_total, sigma)
        checks = {"cagr_gt25": full["cagr"]>.25,
                  "sharpe_gt1_5": full["sharpe"] is not None and full["sharpe"]>1.5,
                  "maxdd_lt18": full["max_drawdown"]<.18,
                  "calmar_gt1_5": full["calmar"] is not None and full["calmar"]>1.5,
                  "three_periods_positive": all(out["segments"][y]["net_return"]>0 for y in ("Y1","Y2","Y3")),
                  "stress_sharpe_gt1": stress is not None and stress>1.,
                  "cscv_pbo_lt20": p<.20,
                  "placebo_p_le10": probability is not None and probability<=.10}
        small = {}
        for level in COSTS:
            small_row = results[300][level][name]
            m = small_row["segments"]["FULL"]
            small[level] = {"survives": not small_row["permanent_halt"] and not small_row["capital_floor_hit"],
                            "max_drawdown": m["max_drawdown"], "cagr": m["cagr"], "trades": m["trades"]}
        gates[name] = {"passes": all(checks.values()), "checks": checks, "applicable_pbo": p,
                       "stress_sharpe": stress, "small_capital": small}
    return {"cscv_pbo": cscv, "dsr": dsr,
            "dsr_burden": {"N_total": n_total, "old_ledger_rows": prior, "primary_physical": main_count,
                           "unnetted_controls": control_count, "placebo_and_matched": null_count,
                           "null_daily_sharpe_sd": sigma,
                           "variance": "max of full cross-grid candidate daily Sharpe standard deviation and iid floor"},
            "placebo_statistics": tests, "five_fold_walk_forward": chronological(primary),
            "promotion": gates}

def empty_grid():
    return {c: {lev: {} for lev in COSTS} for c in CAPITALS}


def jobs_for(models, execution):
    return [(c,level,name,"full",None,execution)
            for c in CAPITALS for level in COSTS for name in models]


def build(workers, prior):
    old = json.loads(REF.read_text(encoding="utf-8"))
    if (pd.Timestamp(old["sample"]["start"]), pd.Timestamp(old["sample"]["end_exclusive"])) != (START,END):
        raise ValueError("QC-072b archive uses a different IS interval")
    spec,lots,frames,market,coverage,captured = first.load()
    if any(pd.DatetimeIndex(frame["timestamp"]).max()>LAST for frame in frames.values()):
        raise ValueError("A cache timestamp exceeds the IS ceiling")
    signals = plans_for(first.features(frames,market[2]))
    core = physical.compute_signals(spec["strategy"],frames,spec["risk"].rebalance_every_n_bars)
    signals[BASE] = {GRID.get_loc(t)+1: row for t,row in core.items() if t+first.BAR<END}
    print(f"QC-073a bounded {len(GRID)} bars, {len(DAYS)} days; known DB6 alias retained",flush=True)
    results, tapes, controls, control_tapes, saves = (empty_grid() for _ in range(5))
    placebo = {}

    def execute(mapped, positions):
        for (c,l,n,stage,seed,method),row,daily in mapped:
            if stage!="full":
                evaluation = first.daily_stats(daily[BURN//6:],c)
                placebo.setdefault(n,[]).append({"stage":stage,"seed":seed,"result":row,
                                                 "evaluation":evaluation,"daily_returns":daily.tolist()})
                if len(placebo[n])==SHUFFLES+1:
                    print(f"QC-073a placebo finished {n}",flush=True)
            elif method=="unnetted":
                controls[c][l][n],control_tapes[c][l][n] = row,daily
                if len(controls[c][l])==len(COMBOS):
                    print(f"QC-073a unnetted controls finished {c} @ {l}",flush=True)
            else:
                results[c][l][n],tapes[c][l][n] = row,daily
                if len(results[c][l]) == positions:
                    print(f"QC-073a primary stage finished {c} @ {l}: {positions} columns",flush=True)

    def perform(bundle, jobs, count):
        if workers==1:
            init(bundle)
            execute(map(task,jobs),count)
        else:
            with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(bundle,)) as pool:
                execute(pool.map(task,jobs,chunksize=2),count)

    perform((spec,lots,market,signals,{},{}),jobs_for((BASE,*VARIANTS),"single"),len(VARIANTS)+1)
    anchors = parity(results,tapes,old)
    print("QC-073a all first-round anchors and FCT alias verified",flush=True)
    routing, route_audit = route_ids(tapes[1000]["2.00"])
    allocations = empty_grid()
    for c in CAPITALS:
        for lev in COSTS:
            source = tapes[c][lev]
            for name,(recipe,version) in COMBOS.items():
                streams = {}
                groups = RECIPES[recipe]
                for g in groups:
                    if g==BASE:
                        streams[g] = source[g]
                    elif version=="BASE":
                        streams[g] = source[FBASE if g=="FCT" else RBASE]
                    else:
                        streams[g] = np.asarray([source[n][i] for i,n in enumerate(routing[g])])
                allocations[c][lev][name] = allocation_for(streams, groups, recipe=="NET_TRIO_IVOL")
    place_names = (*VARIANTS,*COMBOS)
    place_jobs = [job for name in place_names for job in [
        (1000,"2.00",name,"matched",None,"netted" if name in COMBOS else "single"),
        *((1000,"2.00",name,"shuffle",SEED+i,"netted" if name in COMBOS else "single")
          for i in range(SHUFFLES)),
    ]]
    bundle = spec,lots,market,signals,routing,allocations
    full_jobs = jobs_for(COMBOS,"netted")+jobs_for(COMBOS,"unnetted")
    perform(bundle,full_jobs+place_jobs,len(VARIANTS)+len(COMBOS)+1)
    for c in CAPITALS:
        for lev in COSTS:
            for n in COMBOS:
                a,b = results[c][lev][n],controls[c][lev][n]
                saves[c][lev][n] = paired_savings(a,b,c)
                if a["target_delta_cancellation"] != b["target_delta_cancellation"]:
                    raise ValueError("Control and netted rule tapes disagree")
    for mode in ("full","matched"):
        source = tapes[1000]["2.00"] if mode=="full" else {n: np.asarray(placebo[n][0]["daily_returns"]) for n in (FBASE,ALIAS)}
        if not np.array_equal(source[FBASE],source[ALIAS]):
            raise ValueError("Aliased source unexpectedly diverged")
    phases = analyze(results,tapes,placebo,controls,prior)
    return {
        "sample": old["sample"], "coverage": coverage, "contract_metadata_capture": captured,
        "frozen_s2d_fingerprint": first.FROZEN, "costs_per_side_bps": old["costs_per_side_bps"],
        "capital_usd": CAPITALS, "settings": [asdict(v) for v in SINGLES], "anchor_parity_qc072b": anchors,
        "known_alias": {ALIAS: FBASE, "reason": "QC-072b FCT extreme already used a 6% deadband; duplicate retained as preregistered control."},
        "combination_designs": RECIPES, "routing_audit": route_audit, "routing_daily": routing,
        "allocations": {c:{l:{n:a.tolist() for n,a in g.items()} for l,g in levels.items()} for c,levels in allocations.items()},
        "results": results, "unnetted_controls": controls, "netting_savings": saves,
        "placebo_trials": placebo, **phases,
        "daily_returns_panel": {
            "dates": [x.date().isoformat() for x in DAYS],
            "netted_or_single": {c:{l:{n:t.tolist() for n,t in g.items()} for l,g in ls.items()} for c,ls in tapes.items()},
            "unnetted": {c:{l:{n:t.tolist() for n,t in g.items()} for l,g in ls.items()} for c,ls in control_tapes.items()},
        },
        "method": {
            "window_and_execution": "QC-072b strictly bounded cache reader, physical lots, higher of 10 USD and existing padded venue minimum, real 8H funding only, next 4H open, frozen risk guards (USD 150 floor; USD 350 sizing cap at USD 300).",
            "hysteresis": "3/3 USD neutral rank tails for entry. Preserve eligible intended holdings until median cross or adverse momentum veto. Preserve balance by symmetric truncation. 84 completed returns for 18% volatility control, 60% gross cap and 6% band.",
            "residual": "84-bar past BTC beta, residual vol normalization, equal side notional with inverse vol, 84 closed-bar covariance sizing; max 1.2 gross and .45 per leg. 4D length is 24 bars. 48H UTC aligns from sample start.",
            "netting": "Use closed-bar causal sleeve targets without pre-quantizing or pre-applying sleeve deadbands; merge allocations by market and carry the merged target through every 4H open before one account 6% deadband, $10+ minimum, physical rounding, funding and risk. Only net-delta orders are sent by the simulation. Signed pre-trade target cancellation is diagnostic, separate from physical savings.",
            "unnetted": "Matched targets and cost/risk budget, synthetic namespaced per-sleeve positions hold gross offsets inside one virtual account, per sleeve independently passes deadband/lot/minimum, same initial pooled equity. No internal trade against netting. Own path changes subsequent sizing/risk; measured savings include those feedback effects.",
            "ivol": "Equal fallback until 60 aligned prior daily observations with nonzero std. Positive inverse daily std, refreshed at UTC day open with strict one-day exclusion; fixed scheduled 50/50 and equal thirds shown separately. WF volatility uses only pre-observed stitched constituent daily returns, not actual combo returns.",
            "wf_route": "Defaults locked to 12H FCT hysteresis and 48H RCS. After 180 days select improvements per family by past 180-day net Sharpe at 1000/2 bps, alphabetical tie break, update every 90 days. No initial ranking from future data. Same selection across capitals and costs, full audit. Frozen baseline routes independent.",
            "wf_validation": "Five fixed non-overlapping 90-day tests with preceding 180-day train slices, all IS. Portfolio paths remain continuous; no re-fit or post-test routing.",
            "placebo": "All 10 singles and 10 netted variants at 1000/2. Matched actual + 20 shuffled replays. 84-day burn, 7-day blocks of sleeve targets jointly permuted from prior epoch within 48H cadence parity. Prices, realized funding and risks unchanged; S2-D anchor and causal WF/IVOL schedule held fixed for both arms. One-sided add-one empirical p-value.",
            "pbo": "16 blocks and 12,870 train/complement splits per panel. Singles real 10 with explicit DB alias; conservative graduation uses max(10-column, distinct 9-column) PBO. Combos family uses 10 netted versions. Both are still IS.",
            "dsr": "Use all already logged trials plus every actual replay in this run as N_total, including anchors, comparison controls and placebos. Daily-return DSR with observed skew, Pearson kurtosis and conservative sigma; no DSR promotion threshold was specified.",
        },
        "placebo_design": {"shuffles": SHUFFLES, "first_seed": SEED, "block_days": BLOCK//6,
                           "burn_days": BURN//6, "first_test_day": DAYS[BURN//6].date().isoformat()},
    }


def self_check():
    assert len(VARIANTS)==10 and len(COMBOS)==10
    assert GRID[-1]<=LAST and GRID[-1]+first.BAR==END
    m = donor_plan(SEED)
    assert np.all(m[:BURN]==-1) and np.all(m[BURN:]<np.arange(BURN,len(GRID)))
    assert np.all((np.arange(BURN,len(GRID))-m[BURN:])%12==0)
    n,s = net_weights([{"s":.20,"b":.10},{"s":-.16,"z":.03}])
    assert math.isclose(n["s"],.04) and math.isclose(sum(map(abs,s.values())),.49)
    score = pd.Series({"a":0.,"b":1.,"c":2.,"d":3.,"e":4.,"f":5.})
    holdings = fct_hysteresis(score,pd.Series(0.,index=score.index),{"a":1.,"f":-1.})
    assert math.isclose(sum(holdings.values()),0.,abs_tol=EPS) and holdings["a"]>0>holdings["f"]
    x=np.arange(len(DAYS),dtype=float)
    a=allocation_for({"x":x,"y":x*2},["x","y"],True)
    np.testing.assert_allclose(a[:60],.5)
    np.testing.assert_allclose(a[60:],[ [2/3,1/3] ]*(len(DAYS)-60))
    empty = {FBASE: {}, RBASE: {}}
    eq = np.full((len(DAYS), 2), .5)
    net, virtual, _ = combo_plan("NET_HT_DUO__BASE", empty, {}, eq, "full", None)
    assert len(net) == len(virtual) == len(GRID) and GRID[-1] <= LAST
    print("QC-073a self-check PASS",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check",action="store_true")
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--prior-trial-count",type=int)
    args = parser.parse_args()
    self_check()
    if args.self_check:
        return
    if not args.prior_trial_count or args.prior_trial_count<1 or args.workers<1:
        parser.error("Use positive --prior-trial-count and --workers")
    if OUT.exists():
        raise FileExistsError(OUT)
    start=perf_counter()
    report=build(args.workers,args.prior_trial_count)
    report["elapsed_seconds"]=perf_counter()-start
    encoded=json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    with OUT.open("x",encoding="utf-8",newline="\n") as out:
        out.write(encoded+"\n")
    assert json.loads(OUT.read_text(encoding="utf-8"))["sample"]==report["sample"]
    print(f"QC-073a finished in {report['elapsed_seconds']:.1f} seconds",flush=True)


if __name__=="__main__":
    main()
