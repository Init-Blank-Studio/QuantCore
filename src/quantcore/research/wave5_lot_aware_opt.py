"""QC-046 bounded, offline integer-lot research for S2-D and P3."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal, ROUND_CEILING
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from quantcore.core.types import OrderIntent, OrderSide, make_client_order_id
from quantcore.data.derivatives_feed import BAR, CUTOFF, guard_frame
from quantcore.execution.simulated import SimulatedBroker
from quantcore.research.live_readiness_1a import LotSizeBroker, _run, _table, worst_wick
from quantcore.research.small_capital_1a import symbol_min_usd
from quantcore.research.wave3_oi_basis import COST_BPS
from quantcore.research.wave3_oi_physical import PhysicalBroker, dynamic_rules
from quantcore.research.wave4_kelly_frontier import START, LAST, fill_perp_gaps, guarded_partition, load_contract_rules
from quantcore.research.wave4_portfolio_opt import CausalCovariance
from quantcore.research.validate_1a import frozen_specs
from quantcore.risk.manager import RiskDecision, RiskManager
from quantcore.engine.runner import PortfolioEngine
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_cov_rmt import TsmomCovRmtStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy

CAPITALS = (250, 300, 500, 1000)
MODELS = {"S2-D": CovVolTargetTSMOMStrategy, "P3-RMT": TsmomCovRmtStrategy}
PHYSICAL = ("BASE-MODE-A", "LOT-OPT-1", "LOT-OPT-2")
CORES = ("IDEAL-NET", *PHYSICAL)
DIAGNOSTICS = ("IDEAL-GROSS", "MIN-ONLY-GROSS", "ROUNDED-GROSS")
MAX_WEIGHT, MAX_GROSS, MAX_NET = .30, 1.20, 1.0
GAMMA = 1.0
STEPS = 32
EPS = 1e-10
GRID = pd.date_range(START, LAST, freq=BAR)
SEGMENTS = {"全期": (START, LAST),
            "2022 熊": (pd.Timestamp("2022-01-01T00:00:00Z"), pd.Timestamp("2022-12-31T23:59:59Z")),
            "2023 震荡": (pd.Timestamp("2023-01-01T00:00:00Z"), pd.Timestamp("2023-12-31T23:59:59Z")),
            "2024–2025 牛震": (pd.Timestamp("2024-01-01T00:00:00Z"), LAST)}


def minimum_lots(rule, price):
    updated = dynamic_rules(rule, price)
    step = Decimal(str(rule["step_size"]))
    quantity = max(Decimal(str(rule["min_amt"])), Decimal(str(symbol_min_usd(updated))) / Decimal(str(price)))
    return int((quantity / step).to_integral_value(rounding=ROUND_CEILING))


def lot_quantity(lots, rule):
    return float(int(lots) * Decimal(str(rule["step_size"])))


def objective(weights, target, covariance, origin, fees):
    diff = weights - target
    return float(diff @ covariance @ diff + GAMMA * (fees @ np.abs(weights - origin)))


def redistribute(target, origin, quantum, minimum, covariance):
    result = target.copy()
    deviations = target - origin
    increases = (target * deviations > 0) & (np.abs(target) > np.abs(origin) + EPS)
    dusty = increases & (np.abs(deviations) + EPS < minimum * quantum)
    sigma = np.sqrt(np.maximum(np.diag(covariance), EPS))
    corr = np.abs(covariance / np.outer(sigma, sigma))
    transferred = 0.0
    for direction in (-1, 1):
        donor = dusty & (np.sign(target) == direction) & (origin * direction >= 0)
        if not donor.any():
            continue
        budget = float(np.abs(deviations[donor]).sum())
        result[donor] = origin[donor]
        peers = np.flatnonzero((np.sign(target) == direction) & ~dusty & (np.abs(target) + EPS >= minimum * quantum))
        if not len(peers):
            continue
        concentration = corr[peers] @ np.abs(result)
        score = np.abs(target[peers]) / (1 + concentration)
        for i in peers[np.argsort(-score, kind="stable")]:
            cash = min(budget, MAX_WEIGHT - abs(result[i]), MAX_GROSS - np.abs(result).sum(),
                       MAX_NET - direction * result.sum())
            if cash > EPS:
                result[i] += direction * cash
                transferred += cash
                budget -= cash
    return result, transferred


def feasible(lots, quantum):
    abs_weight = np.abs(lots * quantum)
    return bool(abs_weight.max(initial=0.0) <= MAX_WEIGHT + EPS and abs_weight.sum() <= MAX_GROSS + EPS
                and abs((lots * quantum).sum()) <= MAX_NET + EPS)


def _limits(current, quantum, target):
    weights = current * quantum
    abs_weights = np.abs(weights)
    room = np.minimum(MAX_WEIGHT, MAX_GROSS - (abs_weights.sum() - abs_weights))
    net_other = weights.sum() - weights
    left = np.maximum(-room, -MAX_NET - net_other)
    right = np.minimum(room, MAX_NET - net_other)
    # No new exposure against the frozen directional signal. Old lots may be held or reduced.
    left = np.where(target >= 0.0, np.maximum(left, np.minimum(weights, 0.0)), left)
    right = np.where(target <= 0.0, np.minimum(right, np.maximum(weights, 0.0)), right)
    return np.ceil((left - EPS) / quantum).astype(np.int64), np.floor((right + EPS) / quantum).astype(np.int64)


def optimize_lots(target, covariance, previous, quantum, minimum, fees, *, concentrate=False):
    """Greedily take best exact feasible coordinate improvement, at most STEPS moves."""
    target, covariance, quantum, fees = (np.asarray(x, dtype=float) for x in (target, covariance, quantum, fees))
    previous, minimum = np.asarray(previous, dtype=np.int64), np.asarray(minimum, dtype=np.int64)
    if (len(previous) == 0 or not all(np.isfinite(x).all() for x in (target, covariance, quantum, fees))
            or np.any(quantum <= 0) or np.any(minimum < 1)):
        return previous.copy(), {"moves": 0, "transferred": 0.0, "infeasible_start": True}
    origin = previous * quantum
    desired, transferred = redistribute(target, origin, quantum, minimum, covariance) if concentrate else (target, 0.0)
    current = previous.copy()
    if not feasible(current, quantum):
        # Price drift can begin outside the caps. Only verifiable closes are used to restore feasibility.
        for i in np.argsort(-np.abs(origin), kind="stable"):
            if abs(current[i]) >= minimum[i]:
                current[i] = 0
                if feasible(current, quantum):
                    break
        if not feasible(current, quantum):
            return current, {"moves": 0, "transferred": 0.0, "infeasible_start": True}
    diagonal = np.diag(covariance)
    denominator = np.maximum(diagonal, EPS)
    count = 0
    for _ in range(STEPS):
        weights = current * quantum
        gradient = covariance @ (weights - desired)
        lo, hi = _limits(current, quantum, desired)
        sell_hi = np.minimum(hi, previous - minimum)
        buy_lo = np.maximum(lo, previous + minimum)
        stationary_sell = (weights - (gradient - GAMMA * fees / 2) / denominator) / quantum
        stationary_buy = (weights - (gradient + GAMMA * fees / 2) / denominator) / quantum
        sell_round = [np.clip(x, lo, sell_hi) for x in (np.floor(stationary_sell), np.ceil(stationary_sell))]
        buy_round = [np.clip(x, buy_lo, hi) for x in (np.floor(stationary_buy), np.ceil(stationary_buy))]
        candidates = np.stack([lo, sell_hi, *sell_round, buy_lo, hi, *buy_round, previous])
        # Include the no-trade point separately. Inside the execution dead zone it is the only legal point.
        valid = (candidates >= lo) & (candidates <= hi)
        valid &= (candidates == previous) | (np.abs(candidates - previous) >= minimum)
        delta = (candidates - current) * quantum
        fee_delta = GAMMA * fees * (np.abs(candidates * quantum - origin) - np.abs(weights - origin))
        change = np.where(valid, 2 * gradient * delta + diagonal * delta**2 + fee_delta, np.inf)
        candidate, idx = np.unravel_index(change.argmin(), change.shape)
        if change[candidate, idx] >= -1e-14:
            break
        current[idx] = int(candidates[candidate, idx])
        count += 1
    return current, {"moves": count, "transferred": transferred, "infeasible_start": False}


def bounded_inputs(root, symbols):
    prices, funding, repair = {}, {}, {}
    for symbol in symbols:
        for kind, destination in (("perp", prices), ("funding", funding)):
            parts = []
            for month in pd.date_range(START, LAST, freq="MS"):
                end = min(LAST, month + pd.offsets.MonthBegin() - pd.Timedelta(microseconds=1))
                frame = guarded_partition(root, kind, symbol, month, end)
                if frame is not None and not frame.empty:
                    parts.append(frame)
            if not parts:
                raise ValueError(f"No bounded QC-046 {kind} input for {symbol}")
            destination[symbol] = guard_frame(pd.concat(parts, ignore_index=True), START, LAST)
        prices[symbol], repair[symbol] = fill_perp_gaps(root, symbol, prices[symbol])
        funding[symbol] = funding[symbol].loc[funding[symbol]["timestamp"].eq(
            funding[symbol]["timestamp"].dt.floor("8h"))]
    for frame in prices.values():
        if not frame["timestamp"].between(START, LAST).all() or (frame["timestamp"] + BAR > CUTOFF).any():
            raise ValueError("QC-046 candle crosses the hard cutoff")
    return prices, funding, repair


class Recorder(BaseStrategy):
    def __init__(self, source, covariance):
        self.source = source
        self.backtest_history_bars = source.backtest_history_bars
        self.schedule = {START: {}}
        self.covariances = {}
        self.covariance = covariance

    def compute_targets(self, history, stamp):
        targets = self.source.compute_targets(history, stamp)
        execution_open = stamp + BAR
        if execution_open <= LAST:
            self.schedule[execution_open] = targets
            names, covariance = self.covariance.read(history, stamp)
            self.covariances[execution_open] = (names, covariance * 2190)
        return targets


class ReplayTargets(BaseStrategy):
    backtest_history_bars = 1

    def __init__(self, recorder, arm, rules, multiplier):
        self.schedule = recorder.schedule
        self.covariances = recorder.covariances
        self.arm = arm
        self.rules = rules
        self.cost = multiplier

    def compute_targets(self, history, stamp):
        return self.schedule.get(stamp + BAR, {})


class MinimumOnly(SimulatedBroker):
    def __init__(self, costs, rules):
        super().__init__(costs)
        self.rules = rules

    def submit_order(self, intent, ledger, execution_price):
        rule = dynamic_rules(self.rules[intent.symbol], execution_price)
        if (Decimal(str(intent.qty)) < Decimal(str(rule["min_amt"]))
                or Decimal(str(intent.qty)) * Decimal(str(execution_price)) < Decimal(str(symbol_min_usd(rule)))):
            return None
        return super().submit_order(intent, ledger, execution_price)


class RoundedGross(PhysicalBroker):
    def submit_order(self, intent, ledger, execution_price):
        # Keep mode_a quantity rules and dispatch with the zero fee broker settings.
        return LotSizeBroker.submit_order(self, intent, ledger, execution_price)


class LotRisk(RiskManager):
    def __init__(self, config, work, plan):
        super().__init__(config, workspace_root=work)
        self.plan = plan
        self.is_rebalance_bar = lambda: self.scheduled
        self.scheduled = False
        self.fresh = set()
        self.requests = {}
        self.stats = Counter()
        self.solve_times = []

    def evaluate(self, *, run_id, timestamp, raw_targets, ledger, prices, min_notional_by_symbol=None):
        decision = super().evaluate(run_id=run_id, timestamp=timestamp, raw_targets=raw_targets, ledger=ledger,
                                    prices=prices, min_notional_by_symbol=min_notional_by_symbol)
        if not self.scheduled or decision.halted or not decision.approved_weights or not raw_targets:
            return decision
        equity = ledger.equity(prices)
        if equity <= 0:
            return decision
        goal = decision.approved_weights
        for symbol in sorted(goal.keys() & self.fresh):
            mark = prices[symbol]
            rule = self.plan.rules[symbol]
            wanted = equity * goal[symbol] - ledger.position_qty(symbol) * mark
            threshold = lot_quantity(minimum_lots(rule, mark), rule) * mark
            if abs(wanted) > EPS:
                self.requests[symbol] = (wanted, threshold)
        if self.plan.arm not in ("LOT-OPT-1", "LOT-OPT-2"):
            return decision

        stamp = pd.Timestamp(timestamp)
        names, covariance = self.plan.covariances.get(stamp, ((), None))
        keep = [i for i, s in enumerate(names) if s in self.fresh]
        active = [names[i] for i in keep]
        required = {s for s, w in goal.items() if abs(w) > EPS}
        required.update(s for s in ledger.positions if abs(ledger.position_qty(s)) > EPS)
        if not active or not required.issubset(active):
            self.stats["unavailable_covariance_rebalances"] += 1
            return decision

        rules = [self.plan.rules[s] for s in active]
        fees = np.array([self.plan.cost * (rule["taker_fee"] + COST_BPS / 10_000) for rule in rules])
        # Reserve worst-case parent-account execution cost before applying exposure caps.
        available_equity = equity * (1 - 2 * MAX_GROSS * fees.max())
        quantity_steps = np.array([rule["step_size"] for rule in rules])
        prev_qty = np.array([ledger.position_qty(s) for s in active])
        prev = np.rint(prev_qty / quantity_steps).astype(np.int64)
        if not np.allclose(prev_qty, prev * quantity_steps, rtol=1e-10, atol=1e-11):
            raise ValueError("QC-046 broker position is not on the venue lot grid")
        marks = np.array([prices[s] for s in active])
        quantum = marks * quantity_steps / available_equity
        required_lots = np.array([minimum_lots(rule, mark) for rule, mark in zip(rules, marks, strict=True)])
        target = np.array([goal.get(s, 0) for s in active])
        start = perf_counter()
        target_lots, info = optimize_lots(target, covariance[np.ix_(keep, keep)], prev, quantum, required_lots, fees,
                                          concentrate=self.plan.arm == "LOT-OPT-2")
        self.solve_times.append(1000 * (perf_counter() - start))
        if info["infeasible_start"]:
            self.stats["unrepairable_risk_drift"] += 1
        self.stats["dust_budget_redistributed_usd"] += info["transferred"] * available_equity
        self.stats["solver_moves"] += info["moves"]
        self.stats["rebalance_solved"] += 1
        changes = [(int(delta), i) for i, delta in enumerate(target_lots - prev) if delta]
        # Sells precede buys as in the production risk manager. Match the broker's exact Decimal grid.
        changes.sort(key=lambda pair: pair[0] * quantum[pair[1]])
        orders = []
        for delta, i in changes:
            if abs(delta) < required_lots[i]:
                raise ValueError("QC-046 solver generated an under-minimum order")
            symbol = active[i]
            side = OrderSide.BUY if delta > 0 else OrderSide.SELL
            orders.append(OrderIntent(client_order_id=make_client_order_id(run_id, timestamp, symbol, side),
                                      timestamp=timestamp, symbol=symbol, side=side,
                                      qty=lot_quantity(abs(delta), rules[i]), decision_price=prices[symbol],
                                      reason="lot_aware_rebalance"))
        return RiskDecision(dict(zip(active, (target_lots * quantum).tolist(), strict=True)), orders, False, None)


class AttributionEngine(PortfolioEngine):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        risk = self.risk_manager
        self.risk_manager = LotRisk(risk.config, risk.workspace_root, self.strategy)

    def step_bar(self, *, bar_ts, open_prices, **kwargs):
        risk = self.risk_manager
        risk.scheduled = bar_ts in self.strategy.schedule
        risk.fresh = set(open_prices).difference(kwargs.get("unavailable_opens") or ())
        risk.requests = {}
        before = len(self.ledger.fills)
        result = super().step_bar(bar_ts=bar_ts, open_prices=open_prices, **kwargs)
        if risk.requests:
            executed = {f.symbol: f.qty * f.decision_price * (1 if f.side == OrderSide.BUY else -1)
                        for f in self.ledger.fills[before:]}
            for symbol, (want, threshold) in risk.requests.items():
                actual = executed.get(symbol, 0.0)
                hit = min(abs(want), abs(actual)) if want * actual > 0 else 0.0
                remaining = abs(want) - hit
                risk.stats["intended_notional"] += abs(want)
                risk.stats["unfilled_ideal_notional"] += remaining
                if abs(want) + EPS < threshold and hit <= EPS:
                    risk.stats["minimum_skipped_notional"] += remaining
                if 0 < hit < abs(want):
                    risk.stats["partial_intended_notional"] += remaining
        return result


def settings(spec, capital, multiplier, gross=False, native=False):
    cost = spec["costs"].model_copy(update={"taker_fee": 0.0 if gross else .0005,
                                           "slippage_bps": 0.0 if gross else COST_BPS,
                                           "cost_multiplier": float(multiplier), "funding_rate_8h_default": 0.0})
    risk = spec["risk"].model_copy(update={"initial_capital_usd": capital, "max_gross_exposure": MAX_GROSS,
                                           "max_single_asset_weight": MAX_WEIGHT, "max_net_exposure": MAX_NET,
                                           "min_order_notional_usd": 0.0, "rebalance_every_n_bars": 6 if native else 1})
    return risk, cost


def wick_check(result, candles, capital):
    peak, count, missing, audited = capital, 0, 0, 0
    worst, min_margin = 0.0, None
    for snap in result.ledger.snapshots:
        if snap.positions:
            stamp = pd.Timestamp(snap.timestamp)
            bars = {s: candles[s][stamp] for s in snap.positions if stamp in candles[s]}
            marked = worst_wick(snap.cash_usd, snap.positions, bars, peak)
            if marked is None:
                missing += 1
            else:
                audited += 1
                worst = max(worst, (marked["worst_intraday_dd_pct"] or 0) / 100)
                count += int(marked["liquidation"])
                margin = marked["min_margin_ratio"]
                if margin is not None:
                    min_margin = margin if min_margin is None else min(min_margin, margin)
        peak = max(peak, snap.equity_usd)
    return {"liquidations": count, "max_wick_dd": worst, "audited_bars": audited, "missing_held_bars": missing,
            "min_margin_ratio": min_margin}


def performance(returns):
    wealth = (1 + returns).cumprod()
    daily = (1 + returns).resample("D").prod() - 1
    risk = float(daily.std(ddof=0))
    return {"return": float(wealth.iloc[-1] - 1), "cagr": float(wealth.iloc[-1] ** (365 / len(daily)) - 1),
            "sharpe": float(daily.mean() * np.sqrt(365) / risk) if risk else None,
            "max_drawdown": float((1 - wealth / wealth.cummax().clip(lower=1)).max()),
            "annualized_volatility": risk * math.sqrt(365)}


def replay(prices, funding, spec, recorder, rules, capital, multiplier, arm, work, candles=None):
    risk, costs = settings(spec, capital, multiplier, gross=arm in DIAGNOSTICS)
    if arm == "MIN-ONLY-GROSS":
        broker = MinimumOnly(costs, rules)
    elif arm == "ROUNDED-GROSS":
        broker = RoundedGross(costs, rules)
    elif arm in PHYSICAL:
        broker = PhysicalBroker(costs, rules)
    else:
        broker = SimulatedBroker(costs)
    plan = ReplayTargets(recorder, arm, rules, multiplier)
    result, engine = _run(prices, funding, spec, costs, START, LAST, work, strategy=plan, risk=risk,
                          engine_type=AttributionEngine, broker=broker)
    snapshots = result.snapshots.set_index("timestamp")
    if not snapshots.index.equals(GRID):
        raise ValueError("QC-046 non-synchronized or invalid replay grid")
    equity = snapshots["equity_usd"]
    returns = equity / equity.shift(1, fill_value=capital) - 1
    if not np.isfinite(returns).all() or returns.le(-1).any():
        raise ValueError("QC-046 account has nonpositive equity")
    daily = (1 + returns).resample("D").prod() - 1
    ledger = result.ledger
    stats = dict(engine.risk_manager.stats)
    request = stats.get("intended_notional", 0.0)
    slippage = sum(f.qty * abs(f.fill_price - f.decision_price) for f in ledger.fills)
    timings = engine.risk_manager.solve_times
    output = {"arm": arm, "capital": capital, "cost": multiplier,
              "segments": {label: performance(returns.loc[first:last]) for label, (first, last) in SEGMENTS.items()},
              "funding_pnl_usd": ledger.total_funding_usd, "fees_usd": ledger.total_fees_usd,
              "slippage_usd": slippage, "fills": len(ledger.fills),
              "annual_turnover": 365 * ledger.total_turnover_usd / float(equity.mean()) / len(daily),
              "actual_funding_settlements": ledger.funding_observed_settlements,
              "unobserved_funding_settlements": ledger.funding_estimated_settlements,
              "weighted_minimum_skip_rate": stats.get("minimum_skipped_notional", 0) / request if request else 0.0,
              "weighted_unfilled_intent_rate": stats.get("unfilled_ideal_notional", 0) / request if request else 0.0,
              "permanent_halt": engine.risk_manager.permanent_halt, "order_attribution": stats,
              "median_solver_ms": float(np.median(timings)) if timings else None,
              "p95_solver_ms": float(np.quantile(timings, .95)) if timings else None}
    if arm in PHYSICAL:
        skips = Counter(a["reason"] for a in broker.attempts if a["reason"] is not None)
        if len(ledger.fills) + sum(skips.values()) != len(broker.attempts):
            raise ValueError("QC-046 number of lot attempts does not reconcile")
        output["broker_rejections"] = dict(skips)
        output["broker_attempts"] = len(broker.attempts)
        if candles is not None:
            output["wick"] = wick_check(result, candles, capital)
    return output, daily


def cash_match(reference, candidate):
    requested = float(candidate.std(ddof=0))
    available = float(reference.std(ddof=0))
    ratio = requested / available if available else (0.0 if requested == 0 else None)
    if ratio is None or ratio > 1 + EPS:
        return None, {"feasible": False, "required_risky_fraction": ratio}
    daily = reference * min(ratio, 1)
    return daily, {"feasible": True, "required_risky_fraction": ratio}


def decompose(activity, ideal, counterfactual, capital):
    net = activity["segments"]["全期"]["return"]
    net_ideal = ideal["segments"]["全期"]["return"]
    gross, minimum, rounded = [counterfactual[arm]["segments"]["全期"]["return"] for arm in DIAGNOSTICS]
    direct_fee = (activity["fees_usd"] + activity["slippage_usd"]) / capital
    gross_same_fills = net + direct_fee
    pieces = {"ideal_continuous_net": net_ideal, "ideal_fee_feedback_addback": gross - net_ideal,
              "minimum_order_path_effect": minimum - gross, "rounding_path_effect": rounded - minimum,
              "allocation_and_compounding_feedback": gross_same_fills - rounded,
              "actual_fees_and_slippage_effect": -direct_fee, "final_physical_net": net}
    check = sum(v for k, v in pieces.items() if k != "final_physical_net")
    if abs(check - net) > 1e-12:
        raise ValueError("QC-046 return waterfall failed to reconcile")
    return pieces


def compute_recorders(prices, funding, spec, work):
    covariance = CausalCovariance()
    models = {}
    risk, costs = settings(spec, 1000, 2, native=True)
    for model, factory in MODELS.items():
        recorder = Recorder(factory(), covariance)
        _run(prices, funding, spec, costs, START, LAST, work, strategy=recorder, risk=risk)
        models[model] = recorder
    return models


def study_case(prices, funding, spec, rules, candles, capital, costs, subset, work):
    recorders = compute_recorders(prices, funding, spec, work)
    trials, paths = [], {}
    for model, recorder in recorders.items():
        diagnostic = {}
        if subset is None:
            for arm in DIAGNOSTICS:
                stats, daily = replay(prices, funding, spec, recorder, rules, capital, 1, arm, work)
                trial_id = key_for(subset, model, capital, 0, arm)
                diagnostic[arm] = stats
                trials.append({**stats, "cost": 0, "id": trial_id, "model": model, "dropped": subset})
                paths[trial_id] = daily
        for multiplier in costs:
            all_books = {}
            for arm in CORES:
                stats, daily = replay(prices, funding, spec, recorder, rules, capital, multiplier, arm,
                                      work, candles)
                trial_id = key_for(subset, model, capital, multiplier, arm)
                stats.update(id=trial_id, model=model, dropped=subset)
                all_books[arm] = stats
                trials.append(stats)
                paths[trial_id] = daily
            ideal = all_books["IDEAL-NET"]
            for arm in PHYSICAL:
                stats = all_books[arm]
                stats["tracking_error"] = float((paths[stats["id"]] - paths[ideal["id"]]).std(ddof=0) * math.sqrt(365))
                if diagnostic:
                    stats["execution_waterfall"] = decompose(stats, ideal, diagnostic, capital)
    for stats in list(trials):
        arm, multiplier, model = (stats[k] for k in ("arm", "cost", "model"))
        if arm not in ("LOT-OPT-1", "LOT-OPT-2"):
            continue
        reference = key_for(subset, "S2-D", capital, multiplier, "IDEAL-NET")
        title = f"BASE-CASH-MATCH:{arm}"
        trial_id = key_for(subset, model, capital, multiplier, title)
        matched, comparison = cash_match(paths[reference], paths[stats["id"]])
        trial = {"id": trial_id, "model": model, "capital": capital, "cost": multiplier, "arm": title,
                 "dropped": subset, "underlying": reference, **comparison, "segments": None}
        if matched is not None:
            trial["segments"] = {label: performance(matched.loc[first.normalize():last.normalize()])
                                 for label, (first, last) in SEGMENTS.items()}
            paths[trial_id] = matched
        trials.append(trial)
    return trials, paths


def key_for(subset, model, capital, cost, arm):
    return f"{subset or 'FULL'}|{model}|{capital}|{cost}x|{arm}"


def initialize(payload):
    global CONTEXT
    CONTEXT = payload


def job(payload):
    kind, identifier = payload
    spec, prices, funding, rules, candles = CONTEXT
    if kind == "main":
        capitals, multipliers, subset = (identifier,), (1, 2), None
    else:
        subset = identifier
        capitals, multipliers, candles = (250, 300), (2,), None
        prices = {s: f for s, f in prices.items() if s != subset}
        funding = {s: f for s, f in funding.items() if s != subset}
        rules = {s: r for s, r in rules.items() if s != subset}
    rows, paths = [], {}
    with TemporaryDirectory(prefix="qc046-") as directory:
        for capital in capitals:
            new_rows, new_paths = study_case(prices, funding, spec, rules, candles, capital, multipliers,
                                            subset, Path(directory))
            rows.extend(new_rows)
            paths.update(new_paths)
    print(f"QC-046 {kind} {identifier} complete", flush=True)
    return rows, paths


def pair_wins(candidate, control):
    if not control["segments"]:
        return False
    current, base = candidate["segments"]["全期"], control["segments"]["全期"]
    return (current["sharpe"] is not None and base["sharpe"] is not None and current["sharpe"] > base["sharpe"]
            and current["return"] > base["return"])


def adjudicate(trials, symbols):
    lookup = {row["id"]: row for row in trials}
    conclusions = []
    for model in MODELS:
        for arm in PHYSICAL[1:]:
            evidence = {}
            for capital in (250, 300):
                r = lambda leg, subset=None: lookup[key_for(subset, model, capital, 2, leg)]
                actual, baseline, cash = r(arm), r("BASE-MODE-A"), r(f"BASE-CASH-MATCH:{arm}")
                loo = sum(pair_wins(r(arm, s), r("BASE-MODE-A", s))
                          and pair_wins(r(arm, s), r(f"BASE-CASH-MATCH:{arm}", s)) for s in symbols)
                gates = {"beats_mode_a_return_and_sharpe": pair_wins(actual, baseline),
                         "beats_cash_match_return_and_sharpe": pair_wins(actual, cash),
                         "lower_weighted_minimum_skip": actual["weighted_minimum_skip_rate"] < baseline["weighted_minimum_skip_rate"],
                         "lower_realized_tracking_error": actual["tracking_error"] < baseline["tracking_error"],
                         "no_wick_liquidation": actual["wick"]["liquidations"] == 0 and actual["wick"]["missing_held_bars"] == 0,
                         "loo_at_least_10": loo >= 10}
                evidence[str(capital)] = {"gates": gates, "loo_wins": loo, "loo_cases": len(symbols),
                                          "cash_match_feasible": cash["feasible"]}
            passed = all(all(v["gates"].values()) for v in evidence.values())
            conclusions.append({"model": model, "arm": arm, "verdict": "PASS" if passed else "FAIL",
                                "by_capital_2x": evidence})
    return conclusions


def study(root, workers):
    spec = frozen_specs(root / "configs/universe.yaml")[0]["tsmom_multispeed"]
    symbols = tuple(spec["symbols"])
    prices, funding, repairs = bounded_inputs(root, symbols)
    rules, capture = load_contract_rules(root, symbols)
    if {r["taker_fee"] for r in rules.values()} != {.0005}:
        raise ValueError("Continuous comparator fee differs from the BingX contract snapshot")
    candles = {s: {ts: (o, lo, hi) for ts, o, lo, hi in f[["timestamp", "open", "low", "high"]]
                   .itertuples(index=False, name=None)} for s, f in prices.items()}
    funding_coverage = {s: {"settlements": len(f), "first": f["timestamp"].iloc[0].isoformat(),
                            "last": f["timestamp"].iloc[-1].isoformat()} for s, f in funding.items()}
    print("QC-046 read-only bounded inputs ready", flush=True)
    tasks = [("main", capital) for capital in CAPITALS] + [("loo", symbol) for symbol in symbols]
    data = (spec, prices, funding, rules, candles)
    trials, paths = [], {}
    if workers == 1:
        initialize(data)
        for task in tasks:
            rows, daily = job(task)
            trials.extend(rows)
            paths.update(daily)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(data,)) as pool:
            jobs = [pool.submit(job, task) for task in tasks]
            for future in as_completed(jobs):
                rows, daily = future.result()
                trials.extend(rows)
                paths.update(daily)
    dates = pd.date_range(START.normalize(), LAST.normalize(), freq="D")
    for path in paths.values():
        if not path.index.equals(dates) or not np.isfinite(path).all():
            raise ValueError("QC-046 daily panel is not finite and exactly date-aligned")
    return {"study": "QC-046", "start_utc": START.isoformat(), "cutoff_utc": CUTOFF.isoformat(),
            "last_bar_close_utc": (LAST + BAR).isoformat(), "rules_captured_utc": capture,
            "gap_repairs": repairs, "funding_coverage": funding_coverage,
            "decisions": adjudicate(trials, symbols), "trial_records": sorted(trials, key=lambda x: x["id"]),
            "daily_returns_panel": {"dates_utc": [ts.strftime("%Y-%m-%d") for ts in dates],
                                    "series": {tag: path.tolist() for tag, path in sorted(paths.items())}}}


def pct(x):
    return "—" if x is None else f"{100 * x:.2f}%"


def num(x, n=3):
    return "—" if x is None else f"{x:.{n}f}"


def render(result):
    main = [r for r in result["trial_records"] if r["dropped"] is None]
    lines = [
        "# QC-046 小资金整数步长研究", "",
        f'样本起点 {result["start_utc"]}，最后收盘 {result["last_bar_close_utc"]}，'
        f'硬截止 {result["cutoff_utc"]}。', "",
        "在同一 4H 时钟回放冻结 S2-D 与 P3-RMT，目标仅用上一根已收盘数据。"
        "复用 BingX mode_a 动态最小单、数量步长和逐币实测费率。原 8H UTC 费率缺失时现金流为零，"
        "并单列缺档估算次数。合约参数来自样本实验已保存的规格快照，历史规格变化未建模。", "",
        "LOT-OPT-1 每次从有限可执行整数候选中精确选择目标函数降幅最大的单币步长，"
        "使用 90 根样本协方差年化及实际费率、滑点，gamma 固定为 1。最多 32 步，不承诺全局最优。"
        "LOT-OPT-2 按同向目标强度与相关性转移不足最小单的预算，再走相同求解。"
        "对成交前权益预留本轮费用，持仓价格漂移超限时先尝试可执行退出。", "",
        "## 全期收益、Sharpe、真实执行与现金对照", "",
        "现金对照用同一资本、费用、币池的连续 S2-D 净日收益按固定现金比例缩放，"
        "现金收益设为零。匹配系数依据实现波动率，仅供样本内归因。需要超过 100% S2-D 时标为不可匹配。", "",
    ]
    lines.extend(_table(["信号", "本金", "成本", "路径", "净收益", "Sharpe", "波动率", "MaxDD", "未达最小单金额率",
                         "意图未成交金额率", "年化跟踪误差", "资金费缺档", "插针强平", "现金匹配投资比例"], [
        [r["model"], r["capital"], r["cost"], r["arm"], pct(m.get("return")), num(m.get("sharpe")),
         pct(m.get("annualized_volatility")), pct(m.get("max_drawdown")), pct(r.get("weighted_minimum_skip_rate")),
         pct(r.get("weighted_unfilled_intent_rate")), pct(r.get("tracking_error")),
         r.get("unobserved_funding_settlements", "—"), r.get("wick", {}).get("liquidations", "—"),
         pct(r.get("required_risky_fraction")) if r.get("feasible", True) else "不可匹配"]
        for r in main if r["arm"] not in DIAGNOSTICS for m in ((r["segments"] or {}).get("全期", {}),)
    ]))
    lines.extend(["", "## 执行损耗与改配归因", "",
                  "从连续净收益开始，加回连续路径净成本与仓位反馈。以无摩擦连续、过最小单、再走步长三条"
                  "独立路径度量最小单损耗及取整效应。把改配和其余账本反馈单列，最后扣实际成交的手续费和滑点。"
                  "各列是可加总的最终收益百分点，不将路径差当作逐笔独立因果损益。", "",
                  "金额率使用每个臂在再平衡点的冻结目标增量作分母。低于真实最小单且没有同向成交计入最小单遗漏；"
                  "普通未成交金额率另外计入零成交与部分成交的剩余金额。跟踪误差是相对同条件连续净日收益差的年化标准差。", ""])
    order = ("ideal_continuous_net", "ideal_fee_feedback_addback", "minimum_order_path_effect", "rounding_path_effect",
             "allocation_and_compounding_feedback", "actual_fees_and_slippage_effect", "final_physical_net")
    lines.extend(_table(["信号", "本金", "成本", "路径", "连续净", "连续费及反馈加回", "最小单", "取整", "改配与复利反馈",
                         "实付费用与滑点", "物理净"], [
        [r["model"], r["capital"], r["cost"], r["arm"], *[pct(r["execution_waterfall"][key]) for key in order]]
        for r in main if "execution_waterfall" in r
    ]))
    lines.extend(["", "## 分时代", ""])
    lines.extend(_table(["信号", "本金", "成本", "路径", "时代", "净收益", "Sharpe", "最大回撤"], [
        [r["model"], r["capital"], r["cost"], r["arm"], label, pct(m["return"]), num(m["sharpe"]), pct(m["max_drawdown"])]
        for r in main if r["arm"] not in DIAGNOSTICS and r["segments"]
        for label, m in r["segments"].items() if label != "全期"
    ]))
    lines.extend(["", "## 2× 小资金裁决与留一", "",
                  "留一同时比较净收益和 Sharpe，要求同时胜过同信号 mode_a 与现金对照。"
                  "完整样本还要求最低单遗漏和跟踪误差下降，且 4H 不利 High/Low 压力下无强平、无持仓缺段。", ""])
    lines.extend(_table(["信号", "优化器", "档位", "留一双胜", "未通过门槛", "总裁决"], [
        [d["model"], d["arm"], cap, f'{v["loo_wins"]}/{v["loo_cases"]}',
         ", ".join(k for k, ok in v["gates"].items() if not ok) or "—", d["verdict"]]
        for d in result["decisions"] for cap, v in d["by_capital_2x"].items()
    ]))
    lines.extend(["", "逐币留一、分时代指标、插针、求解耗时、归因和日净收益序列存于 JSON。"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    root = Path.cwd().resolve()
    results = study(root, args.workers)
    body = render(results)
    for extension, content in (
        ("json", json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
        ("md", body),
    ):
        with (root / "reports" / f"wave5_lot_aware_opt.{extension}").open("x", encoding="utf-8") as file:
            file.write(content)
    print("QC-046 real-data study complete", flush=True)


if __name__ == "__main__":
    main()
