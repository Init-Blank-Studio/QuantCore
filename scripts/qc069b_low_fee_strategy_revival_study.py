#!/usr/bin/env python3
"""QC-069b offline cost-only sweep of frozen QC-063 and QC-068 prototypes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from decimal import Decimal
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

import qc057_live_utilization_and_maker_study as physical
import qc059_orthogonal_sleeve_sprint as qc
import qc061_wide_universe_x1_study as wide
import qc063_x1_causal_and_bingx_feasibility as n40
import qc068a_concentrated_highvol_trend_study as concentrated
import qc068b_active_short_horizon_study as active
from quantcore.engine.runner import PortfolioEngine

ROOT = Path(__file__).resolve().parents[1]
START, END, GRID, DAILY = qc.START, qc.END, qc.GRID, qc.DAILY
OUTPUT = ROOT / "reports/qc069b_low_fee_strategy_revival_study"
BASE = active.BASE
N40 = "N40_DB45"
FUND = "FUND_SQUEEZE"
CONCENTRATED = ("WIDE12_V40", "CONC_TOP4_V35", "CONC_TOP4_V45_4H")
ACTIVE = (FUND, "FAST_CS_3D_24H", "FAST_CS_7D_24H", "BRK_20_10_G120")
CAPITALS = (300, 1000)
REFERENCE_2X = "12.28"
MIN_CHECK = "2.00"
LOW_COST = ("3.50", "2.00")
BOOTSTRAP_REPS, BOOTSTRAP_BLOCK_DAYS, BOOTSTRAP_SEED = 2000, 7, 69069


@dataclass(frozen=True)
class Cost:
    label: str
    fee_bps: float
    slip_bps: float

    @property
    def key(self):
        return f"{self.fee_bps + self.slip_bps:.2f}"


COSTS = (
    Cost("BingX 2× historical pressure anchor", 10., 2.28),
    Cost("modeled taker", 4.5, 2.),
    Cost("modeled maker-cost equivalent", 1.5, 2.),
    Cost("zero commission, 2 bps execution friction", 0., 2.),
    Cost("zero commission, 1 bps execution friction", 0., 1.),
    Cost("zero ordinary execution cost diagnostic", 0., 0.),
)
BY_COST = {c.key: c for c in COSTS}


@contextmanager
def cost_model(cost):
    # QC-061 resets its own slippage constant inside replay. Override only
    # the explicit ordinary pricing hook, plus the QC-068a margin estimate.
    def components(_trial, _urgent=False):
        return 0., 0., cost.fee_bps / 10_000, cost.slip_bps / 10_000

    original = physical.TAKER, physical.SLIP
    try:
        with patch.object(physical, "cost_components", components), \
             patch.object(concentrated, "TAKER_FEE", cost.fee_bps), \
             patch.object(concentrated, "SLIPPAGE", cost.slip_bps):
            yield
    finally:
        physical.TAKER, physical.SLIP = original


def with_floor(market, minimum):
    if minimum is None:
        return market
    opens, closes, rates, thresholds = market
    return opens, closes, rates, [{s: max(x, minimum) for s, x in row.items()} for row in thresholds]


def core_payload():
    symbols, spec, fingerprint = wide.settings()
    if {s.split("/")[0] for s in symbols} != active.ASSETS:
        raise ValueError("Frozen symbol universe changed")
    config = yaml.safe_load((ROOT / "configs/live_canary_s2d.yaml").read_text(encoding="utf-8"))
    rules, capture = physical.load_contract_rules(ROOT, symbols)
    lots = {s: physical.Lot.from_metadata(v) for s, v in rules.items()}
    prices, legacy, coverage = physical.load_market(
        ROOT, symbols, lots, Decimal(str(config["per_symbol_min_floor_usd"])),
        Decimal(str(config["venue_min_buffer"])),
    )
    market = legacy[0], legacy[1], [dict(row) for row in legacy[2]], legacy[3]
    qc.restore_real_funding(market, coverage)
    inputs = {s: active.features(prices[s], market[2], s) for s in symbols}
    family = concentrated.SignalFamily(spec["strategy"])
    physical.compute_signals(family, prices, 1)
    weights = {s: family.schedules[s] for s in CONCENTRATED}
    frozen = family.schedules[BASE]
    anchor = {GRID.get_loc(t) + 1: row for t, row in frozen.items() if t + qc.BAR < END}
    candle_map = {
        s: {row.timestamp: (row.open, row.low, row.high) for row in f.itertuples(index=False)}
        for s, f in prices.items()
    }
    bars = [{s: candle_map[s][t] for s in opening} for t, opening in zip(GRID, market[0], strict=True)]
    return (spec, config, lots, legacy, market, bars, weights, anchor, inputs), fingerprint, capture, coverage


def build_active(spec, config, lots, market, capital, model, cost, anchor, inputs):
    base = spec["risk"]
    variant = next((v for v in active.VARIANTS if v.name == model), None)
    if variant is None and model != BASE:
        raise ValueError(model)
    if variant is None:
        gross, net, single, band = base.max_gross_exposure, base.max_net_exposure, base.max_single_asset_weight, .06
    else:
        gross, net, single, band = variant.gross, variant.gross, .45, variant.deadband
    trial = physical.Trial(model, capital, 2, model, band,
                           capital_cap=float(config["max_capital_usd"]) if capital == 300 else None)
    cfg = base.model_copy(update={
        "initial_capital_usd": capital, "min_order_notional_usd": 0.,
        "max_gross_exposure": gross, "max_net_exposure": net,
        "max_single_asset_weight": single, "rebalance_deadband_weight": band,
    })
    broker = physical.ReplayBroker(spec, trial, lots)
    signal = active.SignalBook(variant, inputs) if variant else None
    with TemporaryDirectory(prefix="qc069b-core-") as work:
        engine = PortfolioEngine(run_id=model, strategy=qc.PrebuiltTargets(), risk_config=cfg,
                                 broker=broker, workspace_root=Path(work), is_swap=True)
        risk_type = active.FullExitRisk if variant else qc.CausalRisk
        risk = risk_type(cfg, Path(work), trial, broker, float(config["min_capital_usd"]))
        engine.risk_manager = risk
        opens, closes, rates, minimums = market
        funding = np.empty(len(GRID))
        next_target = None
        for i, t in enumerate(GRID):
            broker.minimums, broker.marks = minimums[i], opens[i]
            event = next_target if signal else anchor.get(i)
            risk.scheduled = event is not None
            if risk.scheduled:
                engine.pending_targets = event
            snapshot = engine.step_bar(bar_ts=t, open_prices=opens[i], close_prices=closes[i],
                                       causal_history={}, funding_rates=rates[i],
                                       min_notional_by_symbol=minimums[i])
            funding[i] = engine.ledger.total_funding_usd
            if signal and i + 1 < len(GRID):
                positions = snapshot.positions
                entry = {s: engine.ledger.positions[s].avg_entry_price for s in positions}
                proposed = signal.after_close(i, positions, entry)
                next_target = None if proposed is None else dict.fromkeys(inputs, 0.) | proposed
    ledger = engine.ledger
    if len(ledger.snapshots) != len(GRID) or ledger.funding_estimated_settlements:
        raise ValueError("Unexpected core coverage")
    segments, daily = qc.account_metrics(ledger, funding, capital)
    normal_fees = math.fsum(f.fill_price * f.qty for f in ledger.fills) * cost.fee_bps / 10_000
    if not math.isclose(segments["FULL"]["fees_usd"], normal_fees, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Trading costs differ from the selected scenario")
    return {
        "segments": segments, "permanent_halt": risk.permanent_halt,
        "capital_floor_hit": risk.capital_floor_hit, "physical_rejections": dict(broker.rejections),
        "observed_funding_settlements": ledger.funding_observed_settlements,
        "estimated_funding_settlements": ledger.funding_estimated_settlements,
        "funding_pnl_usd": ledger.total_funding_usd,
    }, daily


def boot_indices():
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = math.ceil(len(DAILY) / BOOTSTRAP_BLOCK_DAYS)
    begins = rng.integers(0, len(DAILY), size=(BOOTSTRAP_REPS, groups))
    return ((begins[:, :, None] + np.arange(BOOTSTRAP_BLOCK_DAYS)) % len(DAILY)).reshape(
        BOOTSTRAP_REPS, -1
    )[:, :len(DAILY)]


def validated(record, daily, capital, bootstrap):
    if daily.shape != (len(DAILY),) or not np.isfinite(daily).all() or np.any(daily <= -1):
        raise ValueError("Invalid daily equity path")
    full = record["segments"]["FULL"]
    if not math.isclose(float(capital * np.prod(1. + daily)), full["end_equity_usd"],
                        rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError("Daily compounding does not reconcile to final equity")
    # Use the same circular blocks for all comparisons, with no tuning or selection.
    lower = np.quantile(np.log1p(daily)[bootstrap].mean(axis=1), .05)
    record["bootstrap_one_sided_95_cagr_lower"] = float(np.expm1(lower * 365))
    return record, daily


_CORE = None
_BOOT = None


def init_core(payload):
    global _CORE, _BOOT
    _CORE = payload
    _BOOT = boot_indices()


def run_core(job):
    capital, model, key, floor, legacy_anchor = job
    spec, config, lots, legacy, market, bars, weights, anchor, inputs = _CORE
    cost = BY_COST[key]
    source = legacy if legacy_anchor else market
    book = with_floor(source, floor)
    with cost_model(cost):
        if model in CONCENTRATED:
            arm = next(a for a in concentrated.ARMS if a.name == model)
            concentrated.init_worker(spec, lots, book, bars, config)
            _, _, row, daily = concentrated.execute((arm, capital, weights[model]))
        else:
            row, daily = build_active(spec, config, lots, book, capital, model, cost, anchor, inputs)
    if row["estimated_funding_settlements"] and not legacy_anchor:
        raise ValueError(f"{model}: synthetic funding in primary core replay")
    row, daily = validated(row, daily, capital, _BOOT)
    return job, row, daily


def n40_payload():
    archived = n40.bounded_document(n40.HIST, START, END)
    core, spec, fingerprint, pools, prices = n40.get_histories(archived)
    family, _, _ = n40.create_sleeves(prices, pools)
    sleeve = family[N40]
    market, lots, sources, coverage = n40.get_market(archived, prices, core, {N40: sleeve})
    return spec, sleeve, market, lots, fingerprint, sources, coverage


def replay_n40(payload, cost, minimum, bootstrap):
    spec, plan, market, lots, _, _, _ = payload
    if minimum is not None:
        market = [(opening, close, stale, {s: max(v, minimum) for s, v in mins.items()}, rates)
                  for opening, close, stale, mins, rates in market]
    engine_type = wide.PortfolioEngine

    class GapAwareEngine(engine_type):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            apply_fill = self.ledger.apply_fill

            def priced_fill(**fill):
                if fill["reason"] == "gap_close_proxy":
                    # Preserve the frozen terminal gap haircut. Only its explicit
                    # commission follows the cost scenario.
                    fill["fee_usd"] = fill["qty"] * fill["fill_price"] * cost.fee_bps / 10_000
                return apply_fill(**fill)

            self.ledger.apply_fill = priced_fill

    with cost_model(cost), patch.object(wide, "PortfolioEngine", GapAwareEngine):
        with TemporaryDirectory(prefix="qc069b-wide-") as work:
            row, daily, gross = n40.replay(spec, plan, market, lots, 1000, .045, Path(work))
    row["gap_haircut_fraction"] = wide.SETTLEMENT_HAIRCUT
    return validated(row, daily, 1000, bootstrap)

def references():
    paths = {
        "068a": concentrated.OUTPUT.with_suffix(".json"),
        "068b": ROOT / "reports" / f"{active.REPORT}.json",
        "063": ROOT / "reports/qc063_x1_causal_and_bingx_feasibility.json",
    }
    refs = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in paths.items()}
    for key, fields in {
        "068a": ("sample", "start_utc", "cutoff_exclusive_utc"),
        "068b": ("sample", "start_inclusive", "end_exclusive"),
        "063": ("research", "start", "end_exclusive"),
    }.items():
        group, left, right = fields
        if (pd.Timestamp(refs[key][group][left]), pd.Timestamp(refs[key][group][right])) != (START, END):
            raise ValueError(f"{key} anchor source uses a different IS window")
    return refs


def anchor_check(row, daily, previous, old_daily, label):
    diff = np.max(np.abs(daily - np.asarray(old_daily)))
    stats, expected = row["segments"]["FULL"], previous["segments"]["FULL"]
    equity_delta = stats["end_equity_usd"] - expected["end_equity_usd"]
    trades_delta = stats["trades"] - expected["trades"]
    if diff > 1e-10 or abs(equity_delta) > 1e-7 or trades_delta:
        raise ValueError(f"{label} anchor diverged: path={diff}, equity={equity_delta}, fills={trades_delta}")
    return {"max_daily_absolute_error": float(diff), "final_equity_error_usd": equity_delta,
            "trade_count_delta": trades_delta}


def frontiers(metrics, key, threshold):
    levels = sorted((float(k), row["segments"]["FULL"][key]) for k, row in metrics.items())
    passing = [cost for cost, value in levels if value is not None and value >= threshold]
    crossings = []
    for (x0, y0), (x1, y1) in zip(levels, levels[1:]):
        if y0 is None or y1 is None or (y0 >= threshold) == (y1 >= threshold):
            continue
        crossings.append({
            "bracket_bps": [x0, x1],
            "interpolation_bps": x0 + (threshold-y0) / (y1-y0) * (x1-x0),
            "direction_as_cost_rises": "pass_to_fail" if y0 >= threshold else "fail_to_pass",
        })
    maximum = max(passing, default=None)
    top = max(x for x, _ in levels)
    last_exit = next((x for x in crossings if x["direction_as_cost_rises"] == "pass_to_fail"
                      and x["bracket_bps"][0] == maximum), None)
    if maximum is None:
        status = "NO_PASS_IN_GRID"
    elif maximum == top:
        status = "AT_LEAST_TOP_GRID"
    elif last_exit is not None:
        status = "LOCAL_INTERPOLATION_ONLY"
    else:
        status = "OBSERVED_ONLY"
    return {"status": status, "highest_tested_pass_bps": maximum,
            "local_exit_interpolation": last_exit, "all_crossings": crossings,
            "observed_nonmonotonic": any(x["direction_as_cost_rises"] == "fail_to_pass" for x in crossings)}


def strong(row):
    m = row["segments"]["FULL"]
    return (
        m["cagr"] > .25 and m["sharpe"] is not None and m["sharpe"] > 1.2 and m["max_drawdown"] < .25
        and not row["permanent_halt"]
        and all(row["segments"][y]["cagr"] > 0. for y in ("Y1", "Y2", "Y3"))
    )


def compare_costs(results):
    outcome = {}
    for capital, group in results.items():
        by_model = {}
        for model, records in group.items():
            anchor = records[REFERENCE_2X]
            strict_hits = [key for key in LOW_COST if strong(records[key]) and
                           records[key]["bootstrap_one_sided_95_cagr_lower"] > .25]
            point_hits = [key for key in LOW_COST if strong(records[key])]
            m0, m1 = (records[k]["segments"]["FULL"] for k in ("0.00", "1.00"))
            busted0 = records["0.00"]["permanent_halt"] or m0["max_drawdown"] >= .40 or m0["cagr"] < 0
            busted1 = records["1.00"]["permanent_halt"] or m1["max_drawdown"] >= .40 or m1["cagr"] < 0
            label = "CLAIM_NOT_CONFIRMED"
            if strong(anchor):
                label = "ALREADY_STRONG_AT_ANCHOR"
            elif strict_hits:
                label = "STRICT_REVIVAL"
            elif point_hits:
                label = "POINT_GATE_ONLY"
            elif busted0:
                label = "FAILS_AT_ZERO"
            elif busted1:
                label = "FAILS_AT_1_BPS"
            elif anchor["segments"]["FULL"]["cagr"] > 0:
                label = "ALREADY_POSITIVE"
            by_model[model] = {
                "decision": label, "strict_costs_bps": strict_hits, "point_gate_costs_bps": point_hits,
                "fails_at_1_bps": busted1, "fails_at_zero_ordinary_cost": busted0,
                "breakeven": frontiers(records, "cagr", 0.),
                "maximum_cost_sharpe_at_least_1_2": frontiers(records, "sharpe", 1.2),
                "cagr_delta_vs_anchor": {key: records[key]["segments"]["FULL"]["cagr"] -
                                        anchor["segments"]["FULL"]["cagr"] for key in records},
            }
        outcome[capital] = by_model
    return outcome


def daily_metrics(daily, capital):
    result = {}
    for key, (a, b) in qc.SEGMENTS.items():
        lo, hi = DAILY.searchsorted([a, b])
        r = daily[lo:hi]
        before = float(capital * np.prod(1. + daily[:lo]))
        values = before * np.cumprod(1. + r)
        peak = np.maximum.accumulate(np.r_[before, values])[1:]
        vol = np.std(r, ddof=1)
        result[key] = {"cagr": float((values[-1] / before) ** (365. / len(r)) - 1.),
                       "sharpe": float(np.mean(r) / vol * math.sqrt(365)) if vol > 0 else None,
                       "max_drawdown_daily": float(np.max(1. - values / peak)),
                       "ending_equity_usd": float(values[-1])}
    return result


def explorations(results, decisions, daily):
    result = {}
    for capital, group in results.items():
        result[capital] = {}
        for level in LOW_COST:
            base = daily[capital][BASE][level]
            books = {}
            panel = {BASE: base}
            for model, rows in group.items():
                if model == BASE:
                    continue
                qualified = level in decisions[capital][model]["strict_costs_bps"]
                funding_control = model == FUND and level == MIN_CHECK and rows[level]["segments"]["FULL"]["cagr"] > 0
                pnl = daily[capital][model][level]
                correlation = qc.correlation(base, pnl)
                if not (qualified or funding_control) or correlation is None or abs(correlation) >= .5:
                    continue
                blended = (base + pnl) / 2.
                tag = BASE + "|" + model + "|50/50"
                books[model] = {
                    "reason": "strict_low_cost_gate" if qualified else "predeclared_funding_reference",
                    "correlation_to_s2d_daily": correlation,
                    "metrics": daily_metrics(blended, capital), "daily_returns": blended.tolist(),
                }
                panel[model], panel[tag] = pnl, blended
            if books:
                result[capital][level] = {
                    "books": books, "cscv_pbo": qc.pbo(panel),
                    "pbo_universe": "S2D_BASE plus included standalone sleeves and their 50/50 blends",
                }
    return result


def build(workers):
    if (START.isoformat(), END.isoformat(), len(GRID), len(DAILY)) != (
        "2022-06-01T00:00:00+00:00", "2025-06-08T00:00:00+00:00", 6618, 1103,
    ):
        raise ValueError("Unexpected IS bounds")
    refs = references()
    core, fingerprint, captured, core_coverage = core_payload()
    print("Core signals ready, starting full physical cost grid", flush=True)
    jobs = [
        (c, model, key, minimum, False)
        for c in CAPITALS for model in (BASE, *CONCENTRATED, *ACTIVE)
        for key, minimum in [(cost.key, None) for cost in COSTS] + [(MIN_CHECK, 10.)]
    ] + [(c, "WIDE12_V40", REFERENCE_2X, None, True) for c in CAPITALS]
    results = {c: {} for c in CAPITALS}
    tapes = {c: {} for c in CAPITALS}
    floor = {c: {} for c in CAPITALS}
    checks = {c: {} for c in CAPITALS}
    funding_bridge = {}

    def consume(outcomes):
        for (c, model, key, minimum, legacy_anchor), row, daily in outcomes:
            if legacy_anchor:
                checks[c]["QC068a legacy WIDE12_V40"] = anchor_check(
                    row, daily, refs["068a"]["results"][str(c)][model],
                    refs["068a"]["daily_returns_panel"][str(c)]["net_returns"][model], model,
                )
                primary = results[c][model][key]
                funding_bridge[c] = {
                    "legacy_estimated_settlements": row["estimated_funding_settlements"],
                    "primary_estimated_settlements": primary["estimated_funding_settlements"],
                    "legacy_cagr": row["segments"]["FULL"]["cagr"],
                    "primary_cagr": primary["segments"]["FULL"]["cagr"],
                    "legacy_end_equity_usd": row["segments"]["FULL"]["end_equity_usd"],
                    "primary_end_equity_usd": primary["segments"]["FULL"]["end_equity_usd"],
                }
            elif minimum is not None:
                floor[c][model] = {"result": row, "daily_returns": daily.tolist()}
                print(f"Finished {c} {model} six costs plus min10", flush=True)
            else:
                results[c].setdefault(model, {})[key] = row
                tapes[c].setdefault(model, {})[key] = daily

    if workers == 1:
        init_core(core)
        consume(map(run_core, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_core, initargs=(core,)) as pool:
            consume(pool.map(run_core, jobs, chunksize=2))
    for c in CAPITALS:
        for model in results[c]:
            row, daily = results[c][model][REFERENCE_2X], tapes[c][model][REFERENCE_2X]
            if model in (BASE, *ACTIVE):
                old = refs["068b"]["results"][str(c)][model]
                old_daily = refs["068b"]["daily_returns_panel"]["by_capital"][str(c)][model]
                checks[c][f"QC068b {model}"] = anchor_check(row, daily, old, old_daily, f"{c} {model}")
            if model in (BASE, "CONC_TOP4_V35", "CONC_TOP4_V45_4H"):
                old = refs["068a"]["results"][str(c)][model]
                old_daily = refs["068a"]["daily_returns_panel"][str(c)]["net_returns"][model]
                checks[c][f"QC068a {model}"] = anchor_check(row, daily, old, old_daily, f"{c} {model}")
    print("Core anchors verified; loading bounded N40 cache", flush=True)
    payload = n40_payload()
    if payload[4] != fingerprint:
        raise ValueError("N40 and core fingerprints differ")
    boot = boot_indices()
    results[1000][N40], tapes[1000][N40] = {}, {}
    for cost in COSTS:
        row, daily = replay_n40(payload, cost, None, boot)
        results[1000][N40][cost.key], tapes[1000][N40][cost.key] = row, daily
        print(f"Finished 1000 {N40} {cost.key} bps", flush=True)
    row, daily = replay_n40(payload, BY_COST[MIN_CHECK], 10., boot)
    floor[1000][N40] = {"result": row, "daily_returns": daily.tolist()}
    old = refs["063"]["research"]
    checks[1000]["QC063 " + N40] = anchor_check(
        results[1000][N40][REFERENCE_2X], tapes[1000][N40][REFERENCE_2X],
        old["standalone"]["1000"][N40], old["daily_returns"]["by_capital"]["1000"][N40], N40,
    )
    for capital, records in floor.items():
        for model, result in records.items():
            original = results[capital][model][MIN_CHECK]["segments"]["FULL"]
            adjusted = result["result"]["segments"]["FULL"]
            result["delta_min10_vs_original"] = {
                k: adjusted[k] - original[k] for k in ("trades", "cagr", "end_equity_usd", "avg_gross_exposure")
            }
    decisions = compare_costs(results)
    blends = explorations(results, decisions, tapes)
    return {
        "sample": {"start": START.isoformat(), "end_exclusive": END.isoformat(),
                   "last_bar_open": GRID[-1].isoformat(), "bars": len(GRID), "days": len(DAILY)},
        "frozen_s2d_fingerprint": fingerprint,
        "cost_grid": {cost.key: asdict(cost) for cost in COSTS},
        "minimum_sensitivity_cost_bps": MIN_CHECK,
        "core_contract_rule_captured_utc": captured, "core_funding_data_coverage": core_coverage,
        "n40_coverage": payload[6], "n40_lot_sources": payload[5],
        "n40_missing_funding_adverse_proxy_bps": wide.MISSING_FUNDING * 10_000,
        "anchor_checks": checks, "wide12_exact_anchor_vs_real_funding": funding_bridge,
        "bootstrap_spec": {"replicates": BOOTSTRAP_REPS, "circular_block_days": BOOTSTRAP_BLOCK_DAYS,
                           "seed": BOOTSTRAP_SEED, "one_sided_confidence": .95},
        "results": results, "frontiers_and_classification": decisions, "min10_sensitivity": floor,
        "exploratory_50_50": blends,
        "n40_gap_haircut": wide.SETTLEMENT_HAIRCUT,
        "daily_returns_panel": {"dates": [x.date().isoformat() for x in DAILY],
                                "by_capital": {c: {m: {k: d.tolist() for k, d in z.items()}
                                                   for m, z in g.items()} for c, g in tapes.items()}},
    }

LABELS = {
    "ALREADY_STRONG_AT_ANCHOR": "高成本基准即达点估计门槛",
    "STRICT_REVIVAL": "通过严格复活门槛",
    "POINT_GATE_ONLY": "仅通过点估计门槛",
    "FAILS_AT_ZERO": "零常规执行成本仍亏／停机",
    "FAILS_AT_1_BPS": "1 bps 失败，零成本另判",
    "ALREADY_POSITIVE": "基准盈利，列成本增厚",
    "CLAIM_NOT_CONFIRMED": "复活证据不足",
}


def pct(x):
    return "—" if x is None else f"{100*x:.2f}%"


def pp(x):
    return f"{100*x:+.2f} pp"


def number(x):
    return "—" if x is None else f"{x:.2f}"


def frontier_text(item):
    status = item["status"]
    if status == "NO_PASS_IN_GRID":
        return "网格内无"
    if status == "AT_LEAST_TOP_GRID":
        return f"≥{item['highest_tested_pass_bps']:.2f}"
    exact = item["local_exit_interpolation"]
    if exact:
        lo, hi = exact["bracket_bps"]
        suffix = "，另有回穿" if item["observed_nonmonotonic"] else ""
        return f"≈{exact['interpolation_bps']:.2f} [{lo:.2f}, {hi:.2f}]{suffix}"
    return f"实测 {item['highest_tested_pass_bps']:.2f}"


def render(data):
    lines = [
        "# QC-069b · 低费率策略复活与成本前缘", "",
        "纯样本内 UTC 2022-06-01 至 2025-06-07，6,618 根 4H、1,103 日。"
        "九个冻结原型，无新策略或参数搜索。N40 仅跑 1,000 USDT。", "",
        "## 结论", "",
    ]
    tested = data["frontiers_and_classification"]
    for capital, group in tested.items():
        stats = data["results"][capital]
        revive = [m for m, r in group.items() if r["decision"] == "STRICT_REVIVAL"]
        point = [m for m, r in group.items() if r["decision"] == "POINT_GATE_ONLY"]
        fail1 = [m for m, r in group.items() if r["fails_at_1_bps"]]
        fail0 = [m for m, r in group.items() if r["fails_at_zero_ordinary_cost"]]
        lines += [
            f"- **{capital:,} USDT**。严格复活 {', '.join(revive) or '无'}。"
            f"只过点估计 {', '.join(point) or '无'}。1 bps 失败 {', '.join(fail1) or '无'}。"
            f"零常规执行成本仍亏或停机 {', '.join(fail0) or '无'}。",
        ]
        for model in (BASE, FUND, N40):
            if model not in group:
                continue
            row = stats[model][MIN_CHECK]["segments"]["FULL"]
            lines.append(f"  - {model} 从 12.28 降至 2.00 bps，净 CAGR "
                         f"{pp(group[model]['cagr_delta_vs_anchor'][MIN_CHECK])}，"
                         f"达到 {pct(row['cagr'])}，Sharpe {number(row['sharpe'])}。")
    lines += [
        "", "严格复活要求高成本锚点未达点估计门槛，且 2.00 或 3.50 bps 下净 CAGR >25%、"
        "Sharpe >1.2、最大回撤 <25%、三个年度分段均盈利且无永久停机。"
        "显著性采用 2,000 次 7 日循环块自助法，单侧 95% CAGR 下界仍须 >25%。"
        "这是未作多重比较校正的样本内探索性标准。已在高成本锚点通过点估计门槛的策略单列。", "",
        "## 成本前缘", "",
        "全包 bps 为单边名义额口径。12.28 = 10 + 2.28，6.50 = 4.5 + 2，3.50 = 1.5 + 2，"
        "2.00 与 1.00 使用零佣金。0.00 是额外诊断，普通成交同时免佣金和滑点。"
        "场景只换执行成本并从起点重跑，资金费按历史路径及该次实际持仓计入。"
        "3.50 仅模拟同等成本，未给 Maker 路径假定挂单成交率。", "",
        "结果单元格为净 CAGR / Sharpe / 最大回撤。*!* 表示永久停机。"
        "门槛估计只在相邻实测点间局部插值。方括号给出夹逼区间，网格外不外推。"
        "成交截整或熔断会使路径非单调，多个穿越点见 JSON。", "",
    ]
    for capital, group in data["results"].items():
        lines += [
            f"### {capital:,} USDT", "",
            "| 原型 | 12.28 | 6.50 | 3.50 | 2.00 | 1.00 | 0.00 | 盈亏平衡 bps | Sharpe ≥ 1.2 上限 bps | 分类 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for model, records in group.items():
            items = [model]
            for cost in COSTS:
                row = records[cost.key]
                m = row["segments"]["FULL"]
                items.append(f"{pct(m['cagr'])} / {number(m['sharpe'])} / {pct(m['max_drawdown'])}"
                             + (" *!*" if row["permanent_halt"] else ""))
            decision = tested[capital][model]
            items.extend([frontier_text(decision["breakeven"]), frontier_text(decision["maximum_cost_sharpe_at_least_1_2"]),
                          LABELS[decision["decision"]]])
            lines.append("| " + " | ".join(items) + " |")
        lines += [
            "", "| 原型 | 2.00 bps Y1 / Y2 / Y3 CAGR | 单侧 95% CAGR 下界（3.50 / 2.00 bps） |",
            "| --- | --- | --- |",
        ]
        for model, records in group.items():
            annual = " / ".join(pct(records[MIN_CHECK]["segments"][y]["cagr"]) for y in ("Y1", "Y2", "Y3"))
            lower = " / ".join(pct(records[k]["bootstrap_one_sided_95_cagr_lower"]) for k in LOW_COST)
            lines.append(f"| {model} | {annual} | {lower} |")
        lines.append("")
    lines += [
        "## 10 USDT 最小单敏感性", "",
        "以 2.00 bps 为固定成本，在原有动态门槛上添加 10 USDT 下限，仍保留原合约步长、"
        "最低数量、较高的既有门槛和各原型的平仓规则。这项实验隔离最小额效应，"
        "成交笔数变化包含仓位路径反馈。", "",
        "| 本金 | 原型 | 原／加门槛 成交笔数 | 净 CAGR 变化 | 均值毛敞口 变化 |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for capital, group in data["min10_sensitivity"].items():
        for model, check in group.items():
            original = data["results"][capital][model][MIN_CHECK]["segments"]["FULL"]
            after = check["result"]["segments"]["FULL"]
            delta = check["delta_min10_vs_original"]
            lines.append(f"| {capital:,} | {model} | {original['trades']:,} / {after['trades']:,} | "
                         f"{pp(delta['cagr'])} | {pp(delta['avg_gross_exposure'])} |")
    lines += [
        "", "## 探索性 50/50", "",
        "以两本物理账的对齐净日收益等权合成，每日权重固定为 50/50。"
        "未模拟同账户净额、跨袖套调仓成本及组合风控，表中回撤为日频。"
        "严格复活原型须与 S2-D 的日收益相关绝对值 <0.5。另预设在 2.00 bps "
        "对盈利且低相关的 FUND_SQUEEZE 单列参照。"
        "组合 PBO 面板含 S2-D、入选原型独立账和对应组合，用 10 等长块、252 次 5/5 切分。", "",
    ]
    no_blends = True
    for capital, at_cost in data["exploratory_50_50"].items():
        for level, entry in at_cost.items():
            no_blends = False
            for name, book in entry["books"].items():
                m = book["metrics"]["FULL"]
                lines.append(f"- {capital:,} USDT / {level} bps / S2-D + {name}，"
                             f"相关 {number(book['correlation_to_s2d_daily'])}，净 CAGR {pct(m['cagr'])}，"
                             f"Sharpe {number(m['sharpe'])}，日频最大回撤 {pct(m['max_drawdown_daily'])}，"
                             f"面板 PBO {pct(entry['cscv_pbo']['pbo'])}。")
    if no_blends:
        lines.append("- 无组合满足预设条件。")
    lines += [
        "", "## 数据与复现边界", "",
        "- 核心 12 币沿既有 Binance 历史及 BingX 末段缓存。WIDE12_V40 在原 QC-068a "
        "锚点有 SUI 结算代理，另跑旧口径严格复现。主成本网格复用 QC-059 的 21 条实测费率补齐，"
        "对所有核心原型使用真实 8H 结算费率。框架的其他原型锚点逐日净收益、期末权益和笔数对账。", "",
    ]
    for capital, row in data["wide12_exact_anchor_vs_real_funding"].items():
        lines.append(f"  - {capital:,} USDT 的 WIDE12_V40 旧口径用了 "
                     f"{row['legacy_estimated_settlements']} 笔代理，主网格用了 "
                     f"{row['primary_estimated_settlements']} 笔。12.28 bps CAGR "
                     f"{pct(row['legacy_cagr'])} → {pct(row['primary_cagr'])}。")
    gap_rows = data["results"][1000][N40]
    lines += [
        "",
        f"- N40 原样复用 QC-063 临时缺报价标记、缺价退场和不利 "
        f"{data['n40_missing_funding_adverse_proxy_bps']:g} bps 缺失资金费标准。"
        f"锚点共 {gap_rows[REFERENCE_2X]['observed_funding_settlements']:,} 笔实测、"
        f"{gap_rows[REFERENCE_2X]['estimated_funding_settlements']} 笔明确标识的代理；"
        "其余成本点代理笔数随实际持仓变化。缺价退场的独立惩罚始终保留，包括 0.00 bps。"
        "N40 合约元数据使用已有 QC-063 来源与其历史精度代理。", "",
        "- 各策略保留原风险、执行及资金上限口径。300 USDT 档沿用 350 USDT 仓位本金上限，"
        "1,000 USDT 为研究账。未获取任何其他交易所成交或盘口，费率、"
        "滑点和 10 USDT 是情景输入。结果未验证换所后的资金费、盘口容量、逐币门槛或执行质量。", "",
    ]
    return "\n".join(lines)


def self_check():
    assert list(BY_COST) == ["12.28", "6.50", "3.50", "2.00", "1.00", "0.00"]
    market = ([], [], [], [{"A": 7., "B": 15.}])
    assert with_floor(market, 10.)[-1] == [{"A": 10., "B": 15.}]
    assert market[-1] == [{"A": 7., "B": 15.}]
    old = physical.cost_components
    for cost in COSTS:
        with cost_model(cost):
            _, _, fee, slip = physical.cost_components(None)
            np.testing.assert_allclose([fee, slip], [cost.fee_bps / 10_000, cost.slip_bps / 10_000])
    assert physical.cost_components is old
    source = {"0.00": .25, "1.00": -.25, "2.00": .25, "3.50": -.25}
    f = frontiers({k: {"segments": {"FULL": {"cagr": v}}} for k, v in source.items()}, "cagr", 0.)
    assert f["observed_nonmonotonic"] and f["local_exit_interpolation"]["interpolation_bps"] == 2.75
    b = boot_indices()
    assert b.shape == (BOOTSTRAP_REPS, 1103) and np.max(b) < 1103
    np.testing.assert_array_equal(b[:, 1], (b[:, 0] + 1) % 1103)
    print("QC-069b self-check PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    self_check()
    if args.self_check:
        return
    if args.workers < 1:
        parser.error("--workers must be positive")
    data_file, md_file = OUTPUT.with_suffix(".json"), OUTPUT.with_suffix(".md")
    if data_file.exists() or md_file.exists():
        raise FileExistsError("QC-069b reports already exist")
    started = perf_counter()
    result = build(args.workers)
    result["elapsed_seconds"] = perf_counter() - started
    json_text = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    md_text = render(result)
    with data_file.open("x", encoding="utf-8", newline="\n") as out:
        out.write(json_text + "\n")
    with md_file.open("x", encoding="utf-8", newline="\n") as out:
        out.write(md_text)
    assert json.loads(data_file.read_text(encoding="utf-8"))["sample"] == result["sample"]
    assert md_file.read_text(encoding="utf-8") == md_text
    print(f"QC-069b finished in {result['elapsed_seconds']:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
