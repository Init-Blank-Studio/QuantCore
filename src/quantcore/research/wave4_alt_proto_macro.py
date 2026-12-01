"""QC-037 bounded, offline replay of alternate signals and macro rotation."""
from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from quantcore.data.alt_signals_feed import CANDLE, CUTOFF, load
from quantcore.engine.runner import PortfolioEngine
from quantcore.research.live_readiness_1a import _run, _table
from quantcore.research.study_s2e_combo import net_targets
from quantcore.research.validate_1a import frozen_specs
from quantcore.research.wave3_oi_basis import COST_BPS, DerivativeStrategy, signals
from quantcore.research.wave3_oi_fullhist import (
    CANDIDATE, FULL_START as START, LAST_BAR as LAST, BlendedS2D, fetch_oi, load_existing,
)
from quantcore.research.wave3_oi_physical import PhysicalBroker
from quantcore.research.wave3_oi_stress import prepare
from quantcore.research.wave4_alt_ic_screen import (
    BTC, ETH, TOP12, as_signal, causal_positions, dvol_features, listing_features, read_group,
)
from quantcore.research.wave4_kelly_frontier import fill_perp_gaps, load_contract_rules
from quantcore.strategies.base import BaseStrategy

GRID = pd.date_range(START, LAST, freq=CANDLE)
ROTATION_OPENS = frozenset(GRID[::18])
CAPITALS = (300, 1000)
COSTS = (1, 2)
BOOKS = {"standalone": 0.0, "85/15": .85, "80/20": .80}
PAPER_CAPITAL = 10_000
HAC_THRESHOLD = 1.96
STANDALONE_DEADBAND = .002


def qualifying(report):
    if pd.Timestamp(report["cutoff_utc"]) != CUTOFF:
        raise ValueError("QC-035 has an unexpected cutoff")
    return [row for row in report["trial_records"]
            if row["verdict"] == "PASS" and row["gross_edge_bps"] >= 30
            and row["ic"]["t"] is not None and row["ic"]["t"] >= HAC_THRESHOLD
            and pd.Timestamp(row["latest_forward_end"]) <= CUTOFF]


def guard_bars(tables, funding=False):
    for frame in tables.values():
        stamps = pd.DatetimeIndex(frame["timestamp"])
        terminal = stamps if funding else stamps + CANDLE
        if stamps.hasnans or stamps.has_duplicates or not stamps.is_monotonic_increasing:
            raise ValueError("Invalid QC-037 timestamp ordering")
        if len(stamps) and (stamps.min() < START or terminal.max() > CUTOFF):
            raise ValueError("QC-037 cache crosses the sample boundary")


def load_market(root):
    spec = frozen_specs(root / "configs/universe.yaml")[0]["tsmom_multispeed"]
    universe = tuple(spec["symbols"])
    folder = root / "data" / "derivatives"
    if folder.resolve() != folder:
        raise ValueError("Expected the sample-in derivatives directory")
    frames = load_existing(folder, universe)
    oi, coverage = fetch_oi(folder, universe, 12, download=False)
    if any(value.get("uncached") for value in coverage.values()):
        raise ValueError("QC-029 OI reference data are missing")
    frames["oi"] = oi
    # The frozen BLEND was originally evaluated on the derivatives cache alone.
    prices, funding, features = prepare(frames, universe, LAST)
    prices = {s: f.loc[f["timestamp"].between(START, LAST)].copy() for s, f in prices.items()}
    funding = {s: f.loc[f["timestamp"].between(START, CUTOFF)].copy() for s, f in funding.items()}
    guard_bars(prices)
    guard_bars(funding, funding=True)
    # Patches are restricted to missing, already-bounded historical timestamps, for macro inputs only.
    macro, repairs = {}, {}
    for symbol in universe:
        macro[symbol], repairs[symbol] = fill_perp_gaps(root, symbol, prices[symbol])
    guard_bars(macro)
    return spec, universe, prices, funding, {s: signals(f) for s, f in features.items()}, macro, repairs


def alias(symbol):
    if not symbol.endswith("USDT"):
        raise ValueError("Expected a Binance USDT perpetual")
    return f"{symbol[:-4]}/USDT:USDT"


def inputs_for_candidates(root, report, rows, prices):
    hourly = {symbol: read_group(root, f"dvol/{symbol.split('/')[0]}") for symbol in (BTC, ETH)}
    dv = {hours: dvol_features(hourly, prices, hours) for hours in (4, 24)}
    cohort = report["listing_cohort"]["selected"] if any(r["source"] == "Listings" for r in rows) else {}
    list_prices = {s: load(root, f"listing/{s}/price.parquet") for s in cohort}
    list_funding = {s: load(root, f"listing/{s}/funding.parquet") for s in cohort}
    events = listing_features(list_prices, list_funding, cohort)
    decisions = []
    for row in rows:
        kind = row["source"]
        if kind == "DVOL":
            frequency = int(row["frequency"][:-1])
            f = as_signal(dv[frequency][row["factor"]], row["target"])
            decision = causal_positions(f, "time")
        elif kind == "Listings":
            frequency = None
            decision = causal_positions(events[row["factor"]], "listing")
            decision["symbol"] = decision["symbol"].map(alias)
        else:
            raise ValueError(f"No QC-037 strategy defined for qualifying source {kind}")
        name = f'{row["factor"]}:{row["target"]}:{row["frequency"]}:{row["horizon_hours"]}h'
        decisions.append((name, row, frequency, decision))

    extra_prices = {alias(s): f.loc[f["timestamp"].between(START, LAST)].copy() for s, f in list_prices.items()}
    extra_rates = {}
    settlement_counts = {}
    for s, f in list_funding.items():
        name = alias(s)
        f = f.loc[f["timestamp"].between(START, CUTOFF)].copy()
        # The runner settles on UTC 8h slots. Keep only the nominal slot supported by each record.
        nearest = f["timestamp"].dt.round("8h")
        valid = f["timestamp"].sub(nearest).abs().le(pd.Timedelta(minutes=2))
        slot = f.loc[valid].assign(timestamp=nearest.loc[valid]).drop_duplicates("timestamp", keep=False)
        extra_rates[name] = slot.loc[slot["timestamp"].between(START, CUTOFF)].sort_values("timestamp")
        settlement_counts[name] = {"raw": len(f), "mapped": len(extra_rates[name])}
    guard_bars(extra_prices)
    guard_bars(extra_rates, funding=True)
    return decisions, extra_prices, extra_rates, settlement_counts


def tranche_schedule(decisions, universe, available, horizon, frequency=None):
    """Fixed overlapping sleeves. New signals enter strictly after release."""
    holding = pd.Timedelta(hours=horizon)
    unit = .30 / max(1, math.ceil(horizon / frequency)) if frequency else .30
    changes = defaultdict(list)
    ordered_opens = {s: sorted(stamps) for s, stamps in available.items()}
    for event in decisions.itertuples(index=False):
        if not event.direction:
            continue
        entry = event.timestamp.floor("4h") + CANDLE
        if not START <= entry <= LAST:
            continue
        names = universe if event.symbol == TOP12 else (event.symbol,)
        if not names or any(entry not in available.get(s, ()) for s in names):
            continue  # Execution-open availability is an observable order condition.
        for symbol in names:
            weight = event.direction * unit / len(names)
            changes[entry].append((symbol, weight))
            terminal = entry + holding
            opens = ordered_opens[symbol]
            exit_idx = bisect_left(opens, terminal)
            if exit_idx < len(opens) and opens[exit_idx] <= LAST:
                changes[opens[exit_idx]].append((symbol, -weight))
    current = defaultdict(float)
    out = {}
    for stamp, deltas in sorted(changes.items()):
        for symbol, weight in deltas:
            current[symbol] += weight
        out[stamp] = {s: w for s, w in current.items() if abs(w) > 1e-12}
        current = defaultdict(float, out[stamp])
    return out


def macro_models(prices, symbols):
    close = pd.DataFrame({s: prices[s].set_index("timestamp")["close"] for s in symbols}).reindex(GRID)
    trend = close.rolling(60, min_periods=60).mean()
    ready = trend.notna() & close.notna()
    count = ready.sum(axis=1)
    breadth = close.gt(trend).where(ready).sum(axis=1).div(count.where(count.ge(8)))
    # Flat 75% exposure in the 40–60% breadth zone, linear to full at 25/75%.
    raw_scale = (.75 + (breadth.sub(.5).abs().sub(.10) / .15).clip(0, 1) * .25).fillna(1.0)
    scale = raw_scale.ewm(span=6, adjust=False).mean()
    # The frozen runner anchors its six-bar cadence on its first active decision.
    # Publish a value for every open so the observed cadence can select the right one.
    scales = dict(zip(GRID[1:], scale.iloc[:-1].astype(float), strict=True))

    alts = [s for s in symbols if s not in (BTC, ETH)]
    log_ratios = np.log(close[alts].div(close[BTC], axis=0))
    alt_signal = log_ratios.rolling(18).mean() - log_ratios.rolling(54).mean()
    eth_btc = np.log(close[ETH] / close[BTC])
    major_signal = eth_btc.rolling(18).mean() - eth_btc.rolling(54).mean()
    out, sides = {}, Counter()
    for entry in sorted(ROTATION_OPENS):
        stamp = entry - CANDLE
        if stamp not in major_signal.index:
            continue
        side = 0
        alt = alt_signal.loc[stamp].dropna()
        # Hysteresis: open or reverse beyond +/-1%; keep the previous side between them.
        if len(alt) >= 8 and pd.notna(major_signal.at[stamp]):
            score = (major_signal.at[stamp] + alt.mean()) / 2
            side = (1 if score > .01 else -1 if score < -.01
                    else sides["last_side"])
        sides["last_side"] = side
        sides[{1: "alt_long", -1: "major_long", 0: "flat"}[side]] += 1
        out[entry] = ({BTC: -.15 * side, ETH: -.15 * side,
                       **dict.fromkeys(alt.index, .30 * side / len(alt))}
                      if side else {})
    sides.pop("last_side", None)
    return scales, out, dict(sides)


class RecordingBlend(BlendedS2D):
    def __init__(self, feature_signals):
        super().__init__("BLEND-85-15", .85, DerivativeStrategy(CANDIDATE, feature_signals))
        self.schedule = {START: {}}

    def compute_targets(self, history, bar_ts):
        targets = super().compute_targets(history, bar_ts)
        if bar_ts + CANDLE <= LAST:
            self.schedule[bar_ts + CANDLE] = targets
        return targets


class Targets(BaseStrategy):
    name = "QC-037 schedule"
    backtest_history_bars = 1

    def __init__(self, schedule):
        self.schedule = schedule

    def compute_targets(self, history, bar_ts):
        return self.schedule.get(bar_ts + CANDLE, {})


class ScheduledEngine(PortfolioEngine):
    """Only rebalance on declared opens. Hard risk controls still run on every bar."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.scheduled = False
        self.risk_manager.is_rebalance_bar = lambda: self.scheduled

    def step_bar(self, *, bar_ts, **kwargs):
        self.scheduled = bar_ts in self.strategy.schedule
        return super().step_bar(bar_ts=bar_ts, **kwargs)


class VerifiedBroker(PhysicalBroker):
    def submit_order(self, intent, ledger, execution_price):
        if intent.symbol not in self.rules:
            self.attempts.append({"symbol": intent.symbol, "reason": "unverified_bingx_contract_rules"})
            return None
        return super().submit_order(intent, ledger, execution_price)


def combine(base, leg, share):
    if share == 0:
        return leg
    left, right = {}, {}
    schedule = {}
    for stamp in sorted(base.keys() | leg.keys()):
        left = base.get(stamp, left)
        right = leg.get(stamp, right)
        schedule[stamp] = net_targets(left, right, share)
    return schedule


def risk_and_cost(spec, capital, multiplier, physical, cadence, standalone=False):
    initial = spec["risk"].model_copy(update={
        "initial_capital_usd": capital, "max_gross_exposure": 1.2, "max_single_asset_weight": .30,
        "rebalance_every_n_bars": cadence,
        "rebalance_deadband_weight": (STANDALONE_DEADBAND if standalone
                                       else spec["risk"].rebalance_deadband_weight),
        "min_order_notional_usd": 0 if physical else spec["risk"].min_order_notional_usd,
    })
    costs = spec["costs"].model_copy(update={
        "taker_fee": .0005, "slippage_bps": COST_BPS, "cost_multiplier": float(multiplier),
        "funding_rate_8h_default": 0.0,
    })
    return initial, costs


def path_stats(returns):
    values = returns.to_numpy(dtype=float)
    wealth = np.r_[1.0, np.cumprod(1 + values)]
    sd = values.std()
    return {
        "return": float(wealth[-1] - 1),
        "cagr": float(wealth[-1] ** (2190 / len(values)) - 1),
        "max_drawdown": float((1 - wealth / np.maximum.accumulate(wealth)).max()),
        "annualized_volatility": float(sd * np.sqrt(2190)),
        "sharpe": float(values.mean() / sd * np.sqrt(2190)) if sd else None,
    }


def summarize(result, engine, broker, capital):
    equity = result.snapshots.set_index("timestamp")["equity_usd"]
    if not equity.index.equals(GRID) or equity.index[-1] + CANDLE > CUTOFF:
        raise ValueError("QC-037 runner coverage differs from the authorized 4H grid")
    returns = pd.Series(equity.to_numpy() / np.r_[capital, equity.to_numpy()[:-1]] - 1, index=equity.index)
    if not np.isfinite(returns).all() or returns.le(-1).any():
        raise ValueError("Nonpositive QC-037 book equity")
    ledger = result.ledger
    fills = Counter(fill.symbol for fill in ledger.fills)
    metrics = {**path_stats(returns), "2023": path_stats(returns.loc["2023"]),
               "fills": result.fills_count, "fills_by_symbol": dict(fills), "terminal_open_positions": len(ledger.positions),
               "fees_usd": ledger.total_fees_usd, "funding_usd": ledger.total_funding_usd,
               "annualized_turnover": float(ledger.total_turnover_usd / equity.mean() * 2190 / len(equity)),
               "observed_funding_settlements": ledger.funding_observed_settlements,
               "estimated_funding_settlements": ledger.funding_estimated_settlements,
               "halted_bars": int(result.snapshots["halted"].sum()),
               "permanent_halt": engine.risk_manager.permanent_halt,
               "closing_net_abs_mean": float(result.snapshots["net_exposure"].abs().mean())}
    if broker is not None:
        rejected = Counter(a["reason"] for a in broker.attempts if a["reason"] is not None)
        if len(broker.attempts) != result.fills_count + sum(rejected.values()):
            raise ValueError("QC-037 physical fills do not reconcile")
        metrics.update(physical_attempts=len(broker.attempts), skip_reasons=dict(rejected),
                       skip_fraction=sum(rejected.values()) / len(broker.attempts) if broker.attempts else None)
    return metrics, returns


def replay(prices, funding, spec, work, capital, cost, strategy, *, rules=None, recording=False,
           standalone=False):
    risk, costs = risk_and_cost(spec, capital, cost, rules is not None,
                                6 if recording else 1, standalone)
    broker = VerifiedBroker(costs, rules) if rules is not None else None
    engine = PortfolioEngine if recording else ScheduledEngine
    result, runner = _run(prices, funding, spec, costs, START, LAST, work, strategy=strategy,
                          risk=risk, engine_type=engine, broker=broker)
    return summarize(result, runner, broker, capital)


def correlations(alt, benchmark):
    def corr(a, b):
        if len(a) < 3 or a.nunique() < 2 or b.nunique() < 2:
            return None
        value = float(a.corr(b))
        return value if math.isfinite(value) else None

    ew = (1 + benchmark).cumprod()
    dd = (1 - ew / ew.cummax().clip(lower=1)).shift(1, fill_value=0)
    daily_a = (1 + alt).resample("D").prod() - 1
    daily_b = (1 + benchmark).resample("D").prod() - 1
    return {"4h": corr(alt, benchmark), "daily": corr(daily_a, daily_b),
            "dd3": corr(alt[dd >= .03], benchmark[dd >= .03]),
            "dd5": corr(alt[dd >= .05], benchmark[dd >= .05])}


def metrics_delta(book, reference):
    return {f"delta_{k}": book[k] - reference[k] for k in ("return", "cagr", "max_drawdown")}


def matching_prices(base, extra, leg):
    symbols = set().union(*(weights.keys() for weights in leg.values()))
    return {**{s: extra[s] for s in symbols if s not in base}, **base}


def run_research_books(prices, funding, spec, work, basis, leg, references, *, rules=None, capitals=(PAPER_CAPITAL,)):
    records = []
    for capital, cost in product(capitals, COSTS):
        reference, benchmark = references[capital, cost]
        for book, share in BOOKS.items():
            settings = {"rules": rules} if rules is not None else {}
            metrics, returns = replay(prices, funding, spec, work, capital, cost,
                                      Targets(combine(basis, leg, share)), standalone=(share == 0), **settings)
            records.append({"book": book, "capital": capital, "cost": cost, **metrics,
                            **metrics_delta(metrics, reference), "correlation": correlations(returns, benchmark)})
    return records


def initialize_workers(payload):
    global CONTEXT
    CONTEXT = payload


def run_job(job):
    spec, symbols, base_px, base_fund, features, extra, extra_fund, decisions = CONTEXT
    kind, identifier, payload = job
    with TemporaryDirectory(prefix="qc037-") as folder:
        work = Path(folder)
        if kind == "loo":
            subset = tuple(s for s in symbols if s != identifier)
            prices = {s: base_px[s] for s in subset}
            funding = {s: base_fund[s] for s in subset}
            basis = RecordingBlend({s: features[s] for s in subset})
            reference, _ = replay(prices, funding, spec, work, PAPER_CAPITAL, 2, basis, recording=True)
            available = {s: frozenset(f["timestamp"]) for s, f in {**extra, **prices}.items()}
            available.pop(identifier, None)
            output = {}
            for name, row, frequency, decision in decisions:
                leg = tranche_schedule(decision, subset, available, row["horizon_hours"], frequency)
                px = matching_prices(prices, extra, leg)
                rates = {**{s: extra_fund.get(s) for s in px if s not in funding}, **funding}
                metrics, _ = replay(px, rates, spec, work, PAPER_CAPITAL, 2, Targets(combine(basis.schedule, leg, .85)))
                output[name] = {**metrics, **metrics_delta(metrics, reference)}
            print(f"QC-037 LOO {identifier} complete", flush=True)
            return kind, identifier, {"reference": reference, "candidates": output}

        basis, paper, physical, rules = payload
        name, row, frequency, decision = next(item for item in decisions if item[0] == identifier)
        available = {s: frozenset(f["timestamp"]) for s, f in {**extra, **base_px}.items()}
        leg = tranche_schedule(decision, symbols, available, row["horizon_hours"], frequency)
        prices = matching_prices(base_px, extra, leg)
        funding = {**{s: extra_fund.get(s) for s in prices if s not in base_fund}, **base_fund}
        result = {
            "source": row["source"], "factor": row["factor"], "target": row["target"],
            "frequency": row["frequency"], "horizon_hours": row["horizon_hours"],
            "qc035": {k: row[k] for k in ("ic", "gross_edge_bps", "annual_ic_slope")},
            "physical_unverified_contracts": sorted(prices.keys() - rules.keys()),
            "scheduled_events": len(leg),
            "paper": run_research_books(prices, funding, spec, work, basis, leg, paper),
            "physical": run_research_books(prices, funding, spec, work, basis, leg, physical,
                                           rules=rules, capitals=CAPITALS),
        }
        print(f"QC-037 {name} complete", flush=True)
        return kind, name, result


def macro_results(prices, funding, spec, work, basis, paper, macro_prices, symbols):
    scales, rotation, sides = macro_models(macro_prices, symbols)
    r1 = {t: {s: w * scales.get(t, 1.0) for s, w in weights.items()} for t, weights in basis.items()}
    records = []
    for cost in COSTS:
        ref, baseline = paper[PAPER_CAPITAL, cost]
        for name, schedule in (("R1", r1), ("R2", rotation), ("R2+BLEND-85/15", combine(basis, rotation, .85))):
            metrics, ret = replay(prices, funding, spec, work, PAPER_CAPITAL, cost, Targets(schedule),
                                  standalone=(name == "R2"))
            records.append({"name": name, "cost": cost, **metrics, **metrics_delta(metrics, ref),
                            "delta_2023_drawdown": metrics["2023"]["max_drawdown"] - ref["2023"]["max_drawdown"],
                            "correlation": correlations(ret, baseline)})
    used_scales = [scales[t] for t, weights in basis.items() if any(weights.values())]
    return {"r1_scale_mean": float(np.mean(used_scales)) if used_scales else None,
            "r1_scaled_rebalances": sum(scale < .999 for scale in used_scales),
            "r2_decision_states": sides, "runs": records}


def study(root, workers):
    source = json.loads((root / "reports" / "wave4_alt_ic_screen.json").read_text(encoding="utf-8"))
    rows = qualifying(source)
    spec, symbols, prices, funding, features, macro_prices, repairs = load_market(root)
    rules, capture = load_contract_rules(root, symbols)
    decisions, extra, extra_funding, funding_counts = inputs_for_candidates(root, source, rows, prices)
    print(f"QC-037 bounded inputs ready; {len(rows)} survivors", flush=True)
    with TemporaryDirectory(prefix="qc037-base-") as folder:
        work = Path(folder)
        basis = RecordingBlend(features)
        paper = {(PAPER_CAPITAL, 2): replay(prices, funding, spec, work, PAPER_CAPITAL, 2, basis, recording=True)}
        paper[PAPER_CAPITAL, 1] = replay(prices, funding, spec, work, PAPER_CAPITAL, 1, Targets(basis.schedule))
        physical = {(cap, cost): replay(prices, funding, spec, work, cap, cost, Targets(basis.schedule), rules=rules)
                    for cap, cost in product(CAPITALS, COSTS)}
        macro = macro_results(prices, funding, spec, work, basis.schedule, paper, macro_prices, symbols)
    print("QC-037 baseline and macro complete", flush=True)
    candidates, loo = {}, {}
    if decisions:
        worker_data = (spec, symbols, prices, funding, features, extra, extra_funding, decisions)
        jobs = [("candidate", name, (basis.schedule, paper, physical, rules)) for name, *_ in decisions]
        jobs += [("loo", symbol, None) for symbol in symbols]
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize_workers,
                                 initargs=(worker_data,)) as pool:
            pending = [pool.submit(run_job, job) for job in jobs]
            for future in as_completed(pending):
                kind, identifier, output = future.result()
                (candidates if kind == "candidate" else loo)[identifier] = output
    trials = []
    for name in sorted(candidates):
        row = candidates[name]
        abridged = {s: loo[s]["candidates"][name] for s in symbols}
        diffs = [m["delta_cagr"] for m in abridged.values()]
        row["loo_positive_cagr"] = sum(d > 0 for d in diffs)
        row["loo_min_delta_cagr"] = min(diffs)
        for mode in ("paper", "physical"):
            trials.extend({"family": "QC035", "id": name, "mode": mode, **x} for x in row[mode])
        trials.extend({"family": "QC035", "id": name, "mode": "loo", "dropped": s, "cost": 2,
                       "book": "85/15", **m} for s, m in abridged.items())
    trials.extend({"family": "Macro", **x} for x in macro["runs"])
    return {
        "study": "QC-037", "start_utc": START.isoformat(), "cutoff_utc": CUTOFF.isoformat(),
        "final_bar_close_utc": (LAST + CANDLE).isoformat(),
        "universe": list(symbols), "candidate_count": len(candidates),
        "qc035_hac_threshold": HAC_THRESHOLD, "macro_gap_repairs": repairs,
        "standalone_deadband_weight": STANDALONE_DEADBAND,
        "blend_deadband_weight": spec["risk"].rebalance_deadband_weight,
        "physical_rules_source": "QC-031 BingX snapshot", "physical_rules_captured_utc": capture,
        "listing_funding_alignment": funding_counts,
        "reference": {"paper": {str(cost): paper[PAPER_CAPITAL, cost][0] for cost in COSTS},
                      "physical": {f"{cap}:{cost}": physical[cap, cost][0] for cap, cost in product(CAPITALS, COSTS)},
                      "loo_2x": {s: loo[s]["reference"] for s in symbols if s in loo}},
        "macro": macro, "candidates": {n: candidates[n] for n in sorted(candidates)}, "trial_records": trials,
    }


def pct(number):
    return f"{100 * number:.2f}%"


def format_corr(number):
    return "—" if number is None else f"{number:.3f}"


def render(result):
    macro = result["macro"]
    rows = [
        "# QC-037 非 K 线原型与宏观轮动",
        "",
        f'结果区间 {result["start_utc"]} 至 {result["final_bar_close_utc"]}（末根 4H 收盘）。',
        f'QC-035 共 {result["candidate_count"]} 个组合满足正向 HAC t ≥ 1.96、毛利 ≥30 bps 和衰减门槛。',
        "",
        "## 宏观轮动",
        "",
        "R1 用可用币中站上 60 根均线的比例，至少八币有完整窗口。40%–60% 广度目标仓位为 75%，"
        "达到 25%/75% 恢复满配，中间线性过渡，再用 6 根 EMA 平滑。按冻结 BLEND 的日频时钟更新。",
        f'R1 实际遇到 {macro["r1_scaled_rebalances"]} 个折减仓位的调仓时点，平均仓位系数 '
        f'{pct(macro["r1_scale_mean"])}。',
        "R2 每三天检查 ETH/BTC 和山寨币等权的相对 BTC 对数强度，取各自 18/54 根均线之差的均值。"
        "超出 ±1% 时变换方向，带内保留上期。至少八个山寨币可用，双边各 30% 目标名义。"
        "成交约束和价格漂移可能带来非零实盘净敞口，JSON 记录平均绝对敞口。",
        "",
    ]
    rows.extend(_table(["模型", "成本", "CAGR", "最大回撤", "2023 收益", "2023 回撤",
                        "2023 回撤变化", "成交数", "年化换手", "对 BLEND 日收益相关"], [
        [m["name"], f'{m["cost"]}×', pct(m["cagr"]), pct(m["max_drawdown"]), pct(m["2023"]["return"]),
         pct(m["2023"]["max_drawdown"]), pct(m["delta_2023_drawdown"]), m["fills"],
         f'{m["annualized_turnover"]:.2f}×', format_corr(m["correlation"]["daily"])] for m in macro["runs"]
    ]))
    rows.extend(["", "## QC-035 候选", ""])
    if not result["candidates"]:
        rows.append("无幸存者，跳过 Part 1。")
    else:
        results = []
        for name, row in result["candidates"].items():
            m = {x["book"]: x for x in row["paper"] if x["cost"] == 2}
            results.append([name, pct(m["standalone"]["cagr"]), pct(m["85/15"]["delta_cagr"]),
                            pct(m["85/15"]["delta_max_drawdown"]), pct(m["80/20"]["delta_cagr"]),
                            f'{row["loo_positive_cagr"]}/12', len(row["physical_unverified_contracts"])])
        rows.extend(_table(["组合", "2× 单腿 CAGR", "85/15 ΔCAGR", "85/15 ΔDD", "80/20 ΔCAGR",
                            "LOO 正 ΔCAGR", "未核实合约"], results))
    rows.extend([
        "", "## 执行与解释", "",
        "所有交易送入相同的 runner 风控与账本。冻结 BLEND 保持原始信号、日频重平衡和 1.2× 总敞口上限。"
        "融合前对目标仓位做 85/15 或 80/20 加权，同一币、同一账户收到净目标。"
        "独立非 K 线腿基准总敞口 0.30×；DVOL 将其均分给最大并发信号，新币每个事件单独使用 0.30× 信号权重，"
        "币种和账户总量仍由引擎裁决。触发方向沿用 QC-035 的历史分位规则。"
        "独立非 K 线腿和独立 R2 的调仓死区固定为 20 bps 权重，以免较小的等权目标被整边拦截；"
        "对照、R1 和合流保留冻结的 6% 死区与既有最小成交金额设置。"
        "新事件入场在发布后下一根 4H，终止在预定持有期届满后首个可成交开盘，样本终点按市值标记。",
        "回放价格与费率来自已存样本；缺失费率按冻结引擎的零值假设估算。"
        "新币费率只映射距名义 8H 时隙不超过 2 分钟的观察，真实非 8H 结算不在引擎模型范围。",
        "物理仿真复用 QC-031 BingX 合约数量步长和动态最低金额规则，按归档开盘换算门槛。"
        "只有规则已核实的币允许成交。新币理论腿使用 Binance 归档；缺少 BingX 合约规则的订单明确拒绝，"
        "混合账户仍保留已核实的 BLEND 份额。规则是已有合约元数据快照，历史变化、市场深度与实际成交均未建模。",
        "LOO 固定为 $10,000 研究账本、2× 成本、85/15 净额合流。每个 11 币宇宙重算同宇宙 BLEND 基线，"
        "单币 DVOL 目标被排除时该腿保持空仓。所有这些结果属于因子筛选同一样本内。",
        "完整成本、资本、成交与拒单、相关性、基线及逐币 LOO 见 JSON 的 trial_records。",
    ])
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    root = Path.cwd().resolve()
    results = study(root, args.workers)
    outputs = {"json": json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
               "md": render(results)}
    for suffix, content in outputs.items():
        with (root / "reports" / f"wave4_alt_proto_macro.{suffix}").open("x", encoding="utf-8") as file:
            file.write(content)
    print("QC-037 study complete", flush=True)


if __name__ == "__main__":
    main()
