"""QC-042 bounded one-hour perpetual archives and frozen strategy timing replays."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from tempfile import TemporaryDirectory
import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from quantcore.data.derivatives_feed import ARCHIVE, CANDLE_COLUMNS, CUTOFF, PublicClient, _csv, _epoch
from quantcore.research.validate_1a import frozen_specs
from quantcore.core.ledger import PortfolioLedger
from quantcore.execution.simulated import SimulatedBroker
from quantcore.research.live_readiness_1a import _run, _table, worst_wick
from quantcore.research.wave3_oi_basis import COST_BPS, DerivativeStrategy
from quantcore.research.wave3_oi_fullhist import CANDIDATE, BlendedS2D
from quantcore.research.wave3_oi_physical import PhysicalBroker
from quantcore.research.wave4_alt_proto_macro import ScheduledEngine, Targets, load_market
from quantcore.research.wave4_kelly_frontier import load_contract_rules
from quantcore.risk.manager import RiskManager
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy

START = pd.Timestamp("2021-12-01T00:00:00Z")
LAST = pd.Timestamp("2025-05-31T22:00:00Z")
HOUR = pd.Timedelta(hours=1)
CACHE = Path("data/mtf_1h")
GRID = pd.date_range(START, LAST, freq=HOUR)
FIELDS = ["open", "high", "low", "close", "volume"]


def cache_path(root, symbol, month):
    base = root.resolve() / CACHE
    file = base / symbol.replace("/USDT:USDT", "USDT") / f"{month:%Y-%m}.parquet"
    if base.resolve() != base or not file.resolve().is_relative_to(base):
        raise ValueError("QC-042 cache path escaped mtf_1h")
    return file


def bounds(month):
    if not START <= month <= LAST or month != month.normalize().replace(day=1):
        raise ValueError("QC-042 invalid monthly archive request")
    return month, min(LAST, month + pd.offsets.MonthBegin() - HOUR)


def guard(table, start, end):
    timestamps = table["timestamp"]
    if (not START <= start <= end <= LAST or end + HOUR > CUTOFF
            or timestamps.isna().any() or timestamps.duplicated().any()
            or not timestamps.is_monotonic_increasing or not timestamps.between(start, end).all()
            or not timestamps.eq(timestamps.dt.floor("h")).all()):
        raise ValueError("QC-042 1H partition escaped authorized timestamps")
    prices = table[FIELDS[:4]]
    if not (np.isfinite(table[FIELDS]).all().all() and prices.gt(0).all().all()
            and table["high"].ge(prices.max(axis=1)).all() and table["low"].le(prices.min(axis=1)).all()
            and table["volume"].ge(0).all()):
        raise ValueError("QC-042 invalid OHLCV values")
    return table


def parse_hours(raw, start, end):
    values = _csv(raw, header=None, names=CANDLE_COLUMNS, dtype=str)
    numeric = pd.to_numeric(values["timestamp"], errors="coerce").notna()
    values = values.loc[numeric, ["timestamp", *FIELDS]].copy()
    values["timestamp"] = _epoch(values["timestamp"])
    # Discard the May 31 23:00 candle before parsing its OHLC values.
    values = values.loc[values["timestamp"].between(start, end)].sort_values("timestamp")
    values[FIELDS] = values[FIELDS].apply(pd.to_numeric)
    return guard(values, start, end)


def read_partition(path, month):
    start, end = bounds(month)
    return read_range(path, start, end)


def read_range(path, start, end):
    table = pd.read_parquet(path, filters=[("timestamp", ">=", start.to_pydatetime()),
                                          ("timestamp", "<=", end.to_pydatetime())])
    return guard(table, start, end)


def acquire(root, workers):
    spec = frozen_specs(root / "configs" / "universe.yaml")[0]["tsmom_multispeed"]
    symbols = tuple(spec["symbols"])
    months = pd.date_range(START, LAST, freq="MS")
    statuses = {s: Counter() for s in symbols}
    with httpx.Client(timeout=14, trust_env=False, limits=httpx.Limits(max_connections=workers)) as http:
        client = PublicClient(http, pace=.02)

        def one(symbol, month):
            path = cache_path(root, symbol, month)
            if path.exists():
                read_partition(path, month)
                return "cached"
            start, end = bounds(month)
            name = path.parent.name
            raw = client.get(ARCHIVE + f"futures/um/monthly/klines/{name}/1h/{name}-1h-{month:%Y-%m}.zip",
                             allow_missing=True)
            if raw is None:
                return "missing_archive"
            frame = parse_hours(raw, start, end)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as file:
                frame.to_parquet(file, index=False)
            return "downloaded"

        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {(pool.submit(one, s, m)): (s, m) for s in symbols for m in months}
            failures = {}
            for i, job in enumerate(as_completed(jobs), 1):
                symbol, month = jobs[job]
                try:
                    statuses[symbol][job.result()] += 1
                except (httpx.HTTPError, RuntimeError) as exc:
                    failures[symbol, month] = type(exc).__name__
                if i % 60 == 0 or i == len(jobs):
                    print(f"QC-042 1H archives {i}/{len(jobs)}", flush=True)
            for symbol, month in failures:
                statuses[symbol][one(symbol, month)] += 1
    print(json.dumps({s: dict(v) for s, v in statuses.items()}), flush=True)


def daily_path(root, symbol, day):
    base = cache_path(root, symbol, day).parent
    path = base / "daily" / f"{day:%Y-%m-%d}.parquet"
    if not path.resolve().is_relative_to(base):
        raise ValueError("QC-042 daily recovery escaped mtf_1h")
    return path


def recover_daily(root, workers):
    spec = frozen_specs(root / "configs" / "universe.yaml")[0]["tsmom_multispeed"]
    _, coverage = load_hours(root, tuple(spec["symbols"]))
    missing = [(s, day) for s, x in coverage.items()
               for day in sorted({pd.Timestamp(t).normalize() for t in x["gaps_utc"]})]
    with httpx.Client(timeout=14, trust_env=False, limits=httpx.Limits(max_connections=workers)) as http:
        client = PublicClient(http, pace=.03)

        def one(task):
            symbol, day = task
            if not START <= day <= LAST:
                raise ValueError("QC-042 daily request outside sample")
            path = daily_path(root, symbol, day)
            if path.exists():
                return "cached_daily"
            name = path.parent.parent.name
            raw = client.get(ARCHIVE + f"futures/um/daily/klines/{name}/1h/{name}-1h-{day:%Y-%m-%d}.zip",
                             allow_missing=True)
            if raw is None:
                return "missing_daily"
            frame = parse_hours(raw, day, min(LAST, day + HOUR * 23))
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as file:
                frame.to_parquet(file, index=False)
            return "downloaded_daily"

        with ThreadPoolExecutor(max_workers=workers) as pool:
            print(dict(Counter(pool.map(one, missing))), flush=True)


def load_hours(root, symbols):
    prices, coverage = {}, {}
    for symbol in symbols:
        partitions = [read_partition(path, month) for month in pd.date_range(START, LAST, freq="MS")
                      if (path := cache_path(root, symbol, month)).is_file()]
        if not partitions:
            raise ValueError(f"No bounded 1H archives for {symbol}")
        data = guard(pd.concat(partitions, ignore_index=True), START, LAST)
        initial = pd.DatetimeIndex(data["timestamp"])
        gap_days = sorted(GRID[GRID >= initial[0]].difference(initial).normalize().unique())
        patches = [read_range(path, day, min(LAST, day + HOUR * 23)) for day in gap_days
                   if (path := daily_path(root, symbol, day)).is_file()]
        if patches:
            patch = pd.concat(patches, ignore_index=True)
            patch = patch.loc[~patch["timestamp"].isin(initial)]
            data = guard(pd.concat([data, patch], ignore_index=True).sort_values("timestamp"), START, LAST)
        stamps = pd.DatetimeIndex(data["timestamp"])
        first = stamps[0]
        eligible = GRID[GRID >= first]
        missing = eligible.difference(stamps)
        coverage[symbol] = {"first_open_utc": first.isoformat(), "last_open_utc": stamps[-1].isoformat(),
                            "daily_rows_recovered": len(stamps) - len(initial),
                            "actual_1h": len(stamps), "expected_full": len(GRID),
                            "missing_full_fraction": 1 - len(stamps) / len(GRID),
                            "expected_since_first": len(eligible), "missing_since_first": len(missing),
                            "missing_since_first_fraction": len(missing) / len(eligible),
                            "gaps_utc": [t.isoformat() for t in missing]}
        prices[symbol] = data
    return prices, coverage


MODELS = ("S2-D-12", "BLEND-85-15")
ARMS = ("4H", "MTF-T1", "MTF-T2", "MTF-T3")
COSTS = (1, 2)
BAR4 = HOUR * 4
RESEARCH_CAPITAL = 10_000
MODE_A_CAPITAL = 300
SEGMENTS = {
    "全期": (START, LAST),
    "2022 熊": (pd.Timestamp("2022-01-01T00:00:00Z"), pd.Timestamp("2022-12-31T23:00:00Z")),
    "2023 震荡": (pd.Timestamp("2023-01-01T00:00:00Z"), pd.Timestamp("2023-12-31T23:00:00Z")),
    "2024–2025 牛震": (pd.Timestamp("2024-01-01T00:00:00Z"), LAST),
}


def wilder(values, span):
    output = np.full(len(values), np.nan)
    count, total, mean = 0, 0.0, np.nan
    for i, current in enumerate(values):
        if not np.isfinite(current):
            count, total, mean = 0, 0.0, np.nan
            continue
        if count < span:
            total += current
            count += 1
            if count == span:
                mean = total / span
        else:
            mean += (current - mean) / span
        output[i] = mean
    return output


def indicators(frame):
    close, high, low = (frame[s] for s in ("close", "high", "low"))
    diff = close.diff()
    gains = wilder(diff.clip(lower=0).to_numpy(), 14)
    losses = wilder((-diff).clip(lower=0).to_numpy(), 14)
    rsi = 100 * np.divide(gains, gains + losses, out=np.full(len(close), .5), where=(gains + losses) > 0)
    rsi[~(np.isfinite(gains) & np.isfinite(losses))] = np.nan
    # A missing hourly close restarts the EMA, ATR and all consecutive-move windows.
    ema = close.groupby(close.isna().cumsum()).transform(lambda x: x.ewm(span=12, adjust=False, min_periods=12).mean())
    ranges = pd.concat((high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()), axis=1)
    atr = pd.Series(wilder(ranges.max(axis=1).to_numpy(), 24), index=frame.index)
    long_shock = pd.Series(0, index=frame.index)
    short_shock = long_shock.copy()
    for window in (1, 2, 3):
        difference = close - close.shift(window)
        complete = close.rolling(window + 1).count().eq(window + 1)
        longs = complete & difference.lt(-2.5 * atr.shift(window))
        shorts = complete & difference.gt(2.5 * atr.shift(window))
        long_shock = long_shock.mask(longs & long_shock.eq(0), window)
        short_shock = short_shock.mask(shorts & short_shock.eq(0), window)
    # An order at open t may use only the completed bar at t minus one hour.
    return pd.DataFrame({"rsi": rsi, "on_ema": close.gt(ema).where(ema.notna()),
                         "under_ema": close.lt(ema).where(ema.notna()), "long_shock": long_shock,
                         "short_shock": short_shock}, index=frame.index).shift(1)


class FrozenRecorder(BaseStrategy):
    """Capture target times from the production 4H strategy under its frozen cadence."""
    def __init__(self, source):
        self.source = source
        self.backtest_history_bars = source.backtest_history_bars
        self.schedule = {START: {}}

    def compute_targets(self, history, bar_ts):
        target = self.source.compute_targets(history, bar_ts)
        if bar_ts + BAR4 <= LAST:
            self.schedule[bar_ts + BAR4] = target
        return target


def source_model(model, signals):
    if model == "S2-D-12":
        return CovVolTargetTSMOMStrategy()
    return BlendedS2D(model, .85, DerivativeStrategy(CANDIDATE, signals))


def settings(spec, capital, multiplier, physical):
    risk = spec["risk"].model_copy(update={
        "initial_capital_usd": capital, "max_gross_exposure": 1.20, "max_single_asset_weight": .30,
        "rebalance_every_n_bars": 6,
        "min_order_notional_usd": 0 if physical else spec["risk"].min_order_notional_usd,
    })
    costs = spec["costs"].model_copy(update={
        "taker_fee": .0005, "slippage_bps": COST_BPS, "cost_multiplier": float(multiplier),
        "funding_rate_8h_default": 0.0,
    })
    return risk, costs


def record_reference(prices, funding, spec, signals, model, capital, cost, work):
    risk, costs = settings(spec, capital, cost, False)
    model = FrozenRecorder(source_model(model, signals))
    result, _ = _run(prices, funding, spec, costs, START, LAST.floor("4h") - BAR4, work,
                     strategy=model, risk=risk)
    return model.schedule, result


def build_market(hours, funding):
    symbols = tuple(hours)
    panel = {s: hours[s].set_index("timestamp").reindex(GRID) for s in symbols}
    flags = {s: indicators(panel[s]) for s in symbols}
    row_map = []
    opens = np.column_stack([panel[s]["open"].to_numpy() for s in symbols])
    closes = np.column_stack([panel[s]["close"].to_numpy() for s in symbols])
    highs = np.column_stack([panel[s]["high"].to_numpy() for s in symbols])
    lows = np.column_stack([panel[s]["low"].to_numpy() for s in symbols])
    valid = np.isfinite(opens)
    # Carry the last observed close for stale valuation only. It is never a fill or a signal input.
    marks = pd.DataFrame(closes).ffill().to_numpy()
    rates = {s: funding[s].set_index("timestamp")["funding_rate"].to_dict() for s in symbols}
    packed_flags = {s: flags[s].to_dict("list") for s in symbols}
    for i, ts in enumerate(GRID):
        fresh = {s: float(opens[i, j]) for j, s in enumerate(symbols) if valid[i, j]}
        close = {s: float(marks[i, j]) for j, s in enumerate(symbols) if np.isfinite(marks[i, j])}
        low_high = {s: (fresh[s], float(lows[i, j]), float(highs[i, j])) for j, s in enumerate(symbols)
                    if valid[i, j]}
        applicable = {s: float(rates[s][ts]) for s in fresh if ts in rates[s]} if ts.hour % 8 == 0 else None
        row_map.append((ts, fresh, close, low_high, applicable))
    return row_map, packed_flags


@dataclass
class Delayed:
    symbol: str
    direction: int
    original_open: float
    notional: float
    start: pd.Timestamp
    target: float


def entry_test(arm, side, i, flags, previously_held):
    if arm == "MTF-T1":
        rsi = flags["rsi"][i]
        return bool(np.isfinite(rsi) and (35 <= rsi <= 65 if previously_held
                                         else rsi <= 70 if side > 0 else rsi >= 30))
    same = flags["on_ema" if side > 0 else "under_ema"][i]
    return same is True or isinstance(same, np.bool_) and bool(same)


def target_action(current, target):
    """Separate the entry component from any same-open mandatory reduction."""
    if abs(target) <= 1e-12:
        return 0, None
    if current and current * target < 0:
        return (1 if target > 0 else -1), 0.0
    if abs(target) > abs(current) + 1e-12:
        return (1 if target > 0 else -1), None
    return 0, None


def timing_summary(records):
    filled = [r for r in records if r["resolution"] == "released"]
    turned = [r for r in records if r["resolution"] != "released"]
    improved = [r for r in filled if r["relative_improvement_bps"] > 0]
    worsened = [r for r in filled if r["relative_improvement_bps"] < 0]
    missed = [r for r in records if r["relative_improvement_bps"] is not None
              and r["relative_improvement_bps"] < 0]
    canceled_favorable = [r for r in turned if r["relative_improvement_bps"] is not None
                          and r["relative_improvement_bps"] < 0]
    return {"deferred": len(records), "released": len(filled), "canceled_or_not_filled": len(turned),
            "improved_entry_count": len(improved), "worse_entry_count": len(worsened),
            "mean_improvement_bps": float(np.mean([r["relative_improvement_bps"] for r in filled])) if filled else None,
            "mean_improved_entries_bps": float(np.mean([r["relative_improvement_bps"] for r in improved]))
            if improved else None,
            "estimated_saved_usd_on_better_entries": sum(r["notional"] * r["relative_improvement_bps"] / 1e4 for r in improved),
            "favorable_move_missed_count": len(missed), "canceled_during_favorable_move": len(canceled_favorable),
            "estimated_favorable_move_missed_usd": -sum(r["notional"] * r["relative_improvement_bps"] / 1e4
                                                       for r in missed),
            "missed_at_least_100bps_count": sum(r["relative_improvement_bps"] <= -100 for r in missed),
            "resolution_counts": dict(Counter(r["resolution"] for r in records))}


class HourBook:
    def __init__(self, risk, costs, rules, arm, schedule, work):
        self.ledger = PortfolioLedger(risk.initial_capital_usd)
        self.risk = RiskManager(risk, workspace_root=work)
        self.risk.is_rebalance_bar = lambda: self.rebalance
        self.broker = PhysicalBroker(costs, rules) if rules is not None else SimulatedBroker(costs)
        self.arm, self.schedule = arm, schedule
        self.rebalance = False
        self.raw = {}
        self.pending = {}
        self.records = []
        self.trimmed = set()
        self.open_index = {}
        self.last_close = {}
        self.counts = Counter()
        self.wick = {"liquidations": 0, "missing_held_hours": 0, "audited_hours": 0,
                     "max_wick_dd_fraction": 0.0, "min_margin_ratio": None}
        self.hour_peak = risk.initial_capital_usd

    def close_pending(self, symbol, stamp, price, reason):
        event = self.pending.pop(symbol)
        bps = event.direction * (event.original_open - price) / event.original_open * 1e4 if price else None
        self.records.append({"symbol": symbol, "direction": event.direction, "original_open_utc": event.start.isoformat(),
                             "resolution_open_utc": stamp.isoformat(), "wait_hours": (stamp - event.start) / HOUR,
                             "original_open_price": event.original_open, "resolution_price": price,
                             "notional": event.notional, "relative_improvement_bps": bps, "resolution": reason})

    def specific_order(self, symbol, target, weights, equity, stamp, fresh, reason, *, force=False):
        # A T3 trim can follow a frozen reduction in the same symbol, side and open.
        # Keep distinct idempotency keys for these separately intended orders.
        orders = self.risk._build_orders(run_id=f"qc042-{reason}", timestamp=stamp.to_pydatetime(), approved={symbol: target},
                                         current_weights=weights, equity=equity, prices=fresh,
                                         min_notional_by_symbol=None, force_flatten=force, reason=reason)
        return orders[0] if orders else None

    def record_shock(self, prices):
        quantities = {s: p.qty for s, p in self.ledger.positions.items() if abs(p.qty) > 1e-12}
        if not quantities:
            return
        stats = worst_wick(self.ledger.cash_usd, quantities, prices, self.hour_peak)
        if stats is None:
            self.wick["missing_held_hours"] += 1
            return
        self.wick["audited_hours"] += 1
        self.wick["liquidations"] += int(stats["liquidation"])
        self.wick["max_wick_dd_fraction"] = max(self.wick["max_wick_dd_fraction"],
                                               (stats["worst_intraday_dd_pct"] or 0) / 100)
        margin = stats["min_margin_ratio"]
        prev = self.wick["min_margin_ratio"]
        if margin is not None:
            self.wick["min_margin_ratio"] = margin if prev is None else min(prev, margin)

    def entries(self, decision, index, stamp, fresh, opening, flags):
        original = {order.symbol: order for order in decision.orders if order.symbol in fresh}
        if self.arm not in ("MTF-T1", "MTF-T2"):
            return list(original.values())
        weights = self.ledger.current_weights(opening)
        eq = self.ledger.equity(opening)
        for symbol in self.pending.keys() - original.keys():
            goal = decision.approved_weights.get(symbol, 0)
            side, _ = target_action(weights.get(symbol, 0), goal)
            if side != self.pending[symbol].direction:
                self.close_pending(symbol, stamp, fresh.get(symbol), "target_retracted")
            elif symbol not in fresh:
                self.pending[symbol].target = goal
            else:
                self.close_pending(symbol, stamp, fresh[symbol], "below_frozen_order_threshold")
        orders = []
        for symbol, order in original.items():
            current = weights.get(symbol, 0.0)
            goal = decision.approved_weights[symbol]
            side, mandatory = target_action(current, goal)
            pending = self.pending.get(symbol)
            if pending is not None and pending.direction != side:
                self.close_pending(symbol, stamp, fresh[symbol], "target_replaced")
                pending = None
            if not side or (self.arm == "MTF-T2" and current * goal > 0 and pending is None):
                orders.append(order)
                continue
            if entry_test(self.arm, side, index, flags[symbol], pending is not None):
                orders.append(order)
                continue
            if pending is None:
                exposure_add = abs(goal - current) if mandatory is None else abs(goal)
                self.pending[symbol] = Delayed(symbol, side, fresh[symbol], exposure_add * eq, stamp, goal)
            else:
                pending.target = goal
            if mandatory is not None:
                reduce = self.specific_order(symbol, mandatory, weights, eq, stamp, fresh, "mtf_immediate_reversal_exit")
                if reduce is not None:
                    orders.append(reduce)
        return orders

    def step(self, index, row, flags, physical):
        stamp, fresh, close, wicks, rates = row
        opening = {**self.last_close, **fresh}
        pre = {s: p.qty for s, p in self.ledger.positions.items()}
        if rates is not None and pre:
            self.counts["funding_missing_held_slots"] += len(pre.keys() - rates.keys())
            self.ledger.apply_funding(fresh, rates)
        self.rebalance = stamp in self.schedule
        if self.rebalance:
            self.raw = self.schedule[stamp]
            self.trimmed.clear()
        submitted = set()
        if stamp.hour % 4 == 0 and (self.raw or pre or self.risk.halted or self.risk.permanent_halt):
            decision = self.risk.evaluate(run_id="qc042", timestamp=stamp.to_pydatetime(),
                                          raw_targets=self.raw, ledger=self.ledger, prices=opening)
            if decision.halted:
                for s in list(self.pending):
                    self.close_pending(s, stamp, fresh.get(s), "risk_halt")
                orders = [order for order in decision.orders if order.symbol in fresh]
            elif self.rebalance:
                orders = self.entries(decision, index, stamp, fresh, opening, flags)
            else:
                orders = []
            for order in orders:
                submitted.add(order.symbol)
                fill = self.broker.submit_order(order, self.ledger, fresh[order.symbol])
                if fill is not None and order.symbol in self.pending and order.reason != "mtf_immediate_reversal_exit":
                    self.close_pending(order.symbol, stamp, fill.decision_price, "released")
        if self.pending and not self.risk.halted:
            eq = self.ledger.equity(opening)
            weights = self.ledger.current_weights(opening)
            for s, pend in list(self.pending.items()):
                if s not in fresh or s in submitted or not entry_test(self.arm, pend.direction, index, flags[s], True):
                    continue
                side, mandatory = target_action(weights.get(s, 0), pend.target)
                if mandatory is not None:
                    continue
                if side != pend.direction:
                    self.close_pending(s, stamp, fresh[s], "target_already_met")
                    continue
                cfg = self.risk.config
                current = weights.get(s, 0)
                cushion = min(cfg.max_gross_exposure - sum(abs(w) for w in weights.values()),
                              cfg.max_net_exposure - side * sum(weights.values()),
                              cfg.max_single_asset_weight - abs(current))
                goal = current + side * max(0.0, min(cushion, abs(pend.target - current)))
                if abs(goal - current) <= 1e-12:
                    continue
                order = self.specific_order(s, goal, weights, eq, stamp, fresh, "mtf_delayed_entry")
                if order is not None:
                    fill = self.broker.submit_order(order, self.ledger, fresh[s])
                    if fill is not None:
                        self.close_pending(s, stamp, fill.decision_price, "released")
                        eq = self.ledger.equity(opening)
                        weights = self.ledger.current_weights(opening)
        if self.arm == "MTF-T3" and pre and not self.risk.halted:
            candidates = pre.keys() & fresh.keys() - self.trimmed
            cuts = []
            for symbol in sorted(candidates):
                previous = pre[symbol]
                now = self.ledger.position_qty(symbol)
                flag = flags[symbol]["long_shock" if previous > 0 else "short_shock"][index]
                if previous * now > 0 and np.isfinite(flag) and flag > 0 and index - self.open_index.get(symbol, index) >= flag:
                    cuts.append(symbol)
            if cuts:
                weights = self.ledger.current_weights(opening)
                equity = self.ledger.equity(opening)
                for s in cuts:
                    order = self.specific_order(s, weights[s] * .50, weights, equity, stamp, fresh, "mtf_atr_half",
                                                force=True)
                    if order is not None:
                        fill = self.broker.submit_order(order, self.ledger, fresh[s])
                        if fill is not None:
                            self.trimmed.add(s)
                            self.counts["atr_halves_filled"] += 1
        if self.arm == "MTF-T3":
            for sym, p in self.ledger.positions.items():
                if p.qty * pre.get(sym, 0.0) <= 0:
                    self.open_index[sym] = index
        if physical:
            self.record_shock(wicks)
        eq = self.ledger.equity(close)
        self.hour_peak = max(self.hour_peak, eq)
        # Match the canonical 4H risk peak and cooldown clock. The report still marks to market each hour.
        if stamp.hour % 4 == 3:
            self.ledger.peak_equity_usd = max(self.ledger.peak_equity_usd, eq)
        self.last_close = close
        self.counts["halted_hours"] += self.risk.halted
        return eq


def segment_metrics(equity, ledger, capital):
    returns = equity / equity.shift(1, fill_value=capital) - 1
    index = pd.DatetimeIndex([pd.Timestamp(f.timestamp) for f in ledger.fills], tz="UTC")
    notional = pd.Series([f.qty * f.fill_price for f in ledger.fills], index=index, dtype=float)
    metrics = {}
    for label, (first, last) in SEGMENTS.items():
        path = returns.loc[first:last]
        starting = equity.loc[:path.index[0]].iloc[-2] if path.index[0] > equity.index[0] else capital
        wealth = (1 + path).cumprod()
        daily = (1 + path).resample("D").prod() - 1
        volatility = daily.std(ddof=0)
        flow = notional.loc[first:last]
        metrics[label] = {"return": float(wealth.iloc[-1] - 1),
                          "cagr": float(wealth.iloc[-1] ** (8760 / len(wealth)) - 1),
                          "sharpe": float(daily.mean() * np.sqrt(365) / volatility) if volatility > 0 else None,
                          "max_drawdown": float((1 - wealth / wealth.cummax().clip(lower=1)).max()),
                          "annualized_turnover": float(flow.sum() * 8760 / (len(path) * starting * wealth.mean())),
                          "fills": len(flow)}
    return metrics


def run_hour(rows, flags, schedule, arm, cost, capital, spec, work, rules=None, details=False):
    risk, costs = settings(spec, capital, cost, rules is not None)
    book = HourBook(risk, costs, rules, arm, schedule, work)
    equity = pd.Series([book.step(i, row, flags, rules is not None) for i, row in enumerate(rows)], index=GRID)
    for symbol in list(book.pending):
        book.close_pending(symbol, LAST, book.last_close.get(symbol), "sample_end")
    if not np.isfinite(equity).all() or equity.le(0).any():
        raise ValueError(f"QC-042 {arm} equity not positive")
    ledger = book.ledger
    report = {"arm": arm, "cost": cost, "capital": capital, "segments": segment_metrics(equity, ledger, capital),
              "counts": dict(book.counts), "funding_pnl_usd": ledger.total_funding_usd,
              "funding_observed_settlements": ledger.funding_observed_settlements,
              "fees_usd": ledger.total_fees_usd, "permanent_halt": book.risk.permanent_halt,
              "timing": timing_summary(book.records) if arm in ("MTF-T1", "MTF-T2") else None}
    if details and book.records:
        report["delay_events"] = book.records
    if rules is not None:
        reasons = Counter(a["reason"] for a in book.broker.attempts if a["reason"] is not None)
        if len(book.broker.attempts) != len(ledger.fills) + sum(reasons.values()):
            raise ValueError(f"QC-042 {arm} cost {cost} physical attempts do not reconcile: "
                             f"{len(book.broker.attempts)} attempts, {len(ledger.fills)} fills, {dict(reasons)}")
        report.update(wick=book.wick, attempts=len(book.broker.attempts), skip_reasons=dict(reasons))
    return report, equity, ledger.fills


def alignment_report(frozen, hourly):
    report = {}
    for symbol, frame in frozen.items():
        grid = pd.DatetimeIndex(frame["timestamp"])
        hour = hourly[symbol].set_index("timestamp")
        open_values = hour["open"].reindex(grid).to_numpy()
        close_values = hour["close"].reindex(grid + HOUR * 3).to_numpy()
        report[symbol] = {"frozen_4h_bars": len(grid),
                          "missing_1h_boundary_open": int(np.isnan(open_values).sum()),
                          "missing_1h_boundary_close": int(np.isnan(close_values).sum()),
                          "different_joint_opens": int((np.isfinite(open_values)
                                                         & ~np.isclose(open_values, frame["open"].to_numpy(),
                                                                       rtol=1e-10, atol=1e-12)).sum()),
                          "different_joint_closes": int((np.isfinite(close_values)
                                                          & ~np.isclose(close_values, frame["close"].to_numpy(),
                                                                        rtol=1e-10, atol=1e-12)).sum())}
    return report


def four_hour_tape(hourly):
    """Independent 4H-engine control on the exact same observed market tape."""
    output = {}
    for symbol, frame in hourly.items():
        marks = frame.set_index("timestamp")
        chunks = marks.groupby(marks.index.floor("4h"))
        bars = chunks.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        output[symbol] = bars.loc[chunks.size().eq(4)].rename_axis("timestamp").reset_index()
    return output


def same_tape_reference(tape, funding, spec, work, schedule, cost):
    risk, costs = settings(spec, RESEARCH_CAPITAL, cost, False)
    risk = risk.model_copy(update={"rebalance_every_n_bars": 1})
    result, _ = _run(tape, funding, spec, costs, START, LAST.floor("4h") - BAR4, work,
                     strategy=Targets(schedule), risk=risk, engine_type=ScheduledEngine)
    return result


def calibration(result, equity, fills):
    marks = result.snapshots.set_index("timestamp")["equity_usd"]
    projected = equity.reindex(marks.index + HOUR * 3)
    latest_open = marks.index[-1]
    core_fills = [f for f in fills if f.timestamp <= latest_open]
    original = result.ledger.fills
    match = (len(core_fills) == len(original) and all(
        a.timestamp == b.timestamp and a.symbol == b.symbol and a.side == b.side
        and np.isclose(a.qty, b.qty, rtol=1e-9, atol=1e-11)
        and np.isclose(a.fill_price, b.fill_price, rtol=1e-10, atol=1e-12)
        for a, b in zip(core_fills, original, strict=True)))
    distance = np.abs(projected.to_numpy() - marks.to_numpy())
    return {"frozen_bars_matched": len(projected), "max_equity_difference_usd": float(distance.max()),
            "end_equity_difference_usd": float(projected.iloc[-1] - marks.iloc[-1]),
            "projected_fills": len(core_fills), "native_fills": len(original), "fills_match": bool(match),
            "certified": bool(match and distance.max() <= 1e-6)}


def initialize(payload):
    global CONTEXT
    CONTEXT = payload


def without(rows, symbol):
    result = []
    for stamp, fresh, close, wicks, rates in rows:
        rem = lambda d: {k: v for k, v in d.items() if k != symbol}
        result.append((stamp, rem(fresh), rem(close), rem(wicks), rem(rates) if rates is not None else None))
    return result


def job(payload):
    kind, identifier = payload
    spec, frozen, funding, signals, rows, flags, rules, tape = CONTEXT
    jobs = []
    if kind == "main":
        model, cost = identifier
        jobs.append((model, cost))
    else:
        omitted = identifier
        frozen = {s: f for s, f in frozen.items() if s != omitted}
        funding = {s: f for s, f in funding.items() if s != omitted}
        signals = {s: f for s, f in signals.items() if s != omitted}
        tape = {s: f for s, f in tape.items() if s != omitted}
        rows = without(rows, omitted)
        jobs.extend((model, 2) for model in MODELS)
    output = []
    with TemporaryDirectory(prefix="qc042-") as directory:
        work = Path(directory)
        for model, cost in jobs:
            schedule, result = record_reference(frozen, funding, spec, signals, model, RESEARCH_CAPITAL, cost, work)
            for arm in ARMS:
                report, path, fills = run_hour(rows, flags, schedule, arm, cost, RESEARCH_CAPITAL, spec, work,
                                               details=(kind == "main"))
                record = {"model": model, "mode": "theory" if kind == "main" else "loo", **report}
                if arm == "4H":
                    same_tape = same_tape_reference(tape, funding, spec, work, schedule, cost)
                    record["calibration"] = {"original_archive": calibration(result, path, fills),
                                             "common_tape": calibration(same_tape, path, fills)}
                if kind == "loo":
                    record["dropped"] = identifier
                output.append(record)
            if kind == "main":
                for arm in ARMS:
                    report, _, _ = run_hour(rows, flags, schedule, arm, cost, MODE_A_CAPITAL, spec, work, rules=rules)
                    output.append({"model": model, "mode": "mode_a", **report})
    print(f"QC-042 {kind} {identifier} complete", flush=True)
    return output


def compare(model, arm, trials):
    def one(mode, strategy, dropped=None):
        return next(r for r in trials if r["model"] == model and r["arm"] == strategy and r["mode"] == mode
                    and r["cost"] == 2 and r.get("dropped") == dropped)

    def changes(v, base):
        diff = {}
        for key in ("return", "sharpe", "max_drawdown"):
            x, y = v["segments"]["全期"][key], base["segments"]["全期"][key]
            diff[key] = x - y if x is not None and y is not None else None
        return diff

    base = one("theory", "4H")
    main = changes(one("theory", arm), base)
    physical = one("mode_a", arm)
    live = changes(physical, one("mode_a", "4H"))
    omitted = sorted({t["dropped"] for t in trials if t["mode"] == "loo"})
    stability = {s: changes(one("loo", arm, s), one("loo", "4H", s)) for s in omitted}
    pair_wins = sum(x["sharpe"] is not None and x["sharpe"] > 0 and x["max_drawdown"] < 0
                    for x in stability.values())
    failed = []
    if not base["calibration"]["common_tape"]["certified"]:
        failed.append("common_tape_baseline_alignment_failed")
    if main["sharpe"] is None or main["sharpe"] < .05:
        failed.append("2x_sharpe_gain_below_0.05")
    if main["max_drawdown"] > 1e-12:
        failed.append("2x_max_drawdown_worse")
    if pair_wins < 10:
        failed.append("loo_joint_improvement_below_10")
    if live["sharpe"] is None or live["sharpe"] <= 0 or live["return"] <= 0 or live["max_drawdown"] > 1e-12:
        failed.append("mode_a_not_ahead")
    if physical["wick"]["liquidations"]:
        failed.append("mode_a_wick_liquidation")
    return {"model": model, "arm": arm, "verdict": "FAIL" if failed else "PASS", "failed_gates": failed,
            "2x_theory_delta": main, "2x_mode_a_delta": live, "loo_passes": pair_wins, "loo_cases": len(stability),
            "loo_deltas": stability}


def study(root, workers):
    spec, symbols, frozen, funding, signals, _, _ = load_market(root)
    hours, coverage = load_hours(root, symbols)
    rules, rule_date = load_contract_rules(root, symbols)
    aligned = alignment_report(frozen, hours)
    market, flags = build_market(hours, funding)
    print("QC-042 hourly inputs ready", flush=True)
    jobs = [("main", (model, cost)) for model in MODELS for cost in COSTS] + [("loo", s) for s in symbols]
    data = (spec, frozen, funding, signals, market, flags, rules, four_hour_tape(hours))
    trials = []
    if workers == 1:
        initialize(data)
        for current in jobs:
            trials.extend(job(current))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(data,)) as pool:
            jobs = [pool.submit(job, current) for current in jobs]
            for future in as_completed(jobs):
                trials.extend(future.result())
    trials.sort(key=lambda t: (t["mode"], t["model"], t["cost"], t.get("dropped", ""), t["arm"]))
    decisions = [compare(model, arm, trials) for model in MODELS for arm in ARMS[1:]]
    return {"study": "QC-042", "start_utc": START.isoformat(), "cutoff_utc": CUTOFF.isoformat(),
            "last_1h_open_utc": LAST.isoformat(), "last_1h_close_utc": (LAST + HOUR).isoformat(),
            "archive_1h_rows": len(GRID), "coverage": coverage, "4h_1h_quote_alignment": aligned,
            "bingx_rules_snapshot_utc": rule_date, "trial_records": trials, "decisions": decisions}


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def fnum(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def render(result):
    stages = result["trial_records"]
    rows = ["# QC-042 多周期 1H 拐点择时", "",
            f'样本从 {result["start_utc"]} 至 {result["last_1h_close_utc"]}。'
            f'最后 1H 开盘 {result["last_1h_open_utc"]}。硬截止 {result["cutoff_utc"]}。', "",
            "## 1H 数据与冻结信号对齐", "",
            "原 4H 信号、实际调仓时点与风控峰值采样沿用冻结回放。4H 在整四小时边界完成收盘，"
            "该边界的下一根 1H 开盘是首个可成交时刻。三套原型只调整执行。"
            "资金费在 00/08/16 UTC 开盘订单前按现有真实观测结算，缺失单列。"
            "缺 K 线期间只用最后已知收盘估值，持仓不能在该开盘成交。", "",
            "[Binance Vision USD-M 公开归档](https://github.com/binance/binance-public-data#data-information)", ""]
    rows.extend(_table(["币", "1H 行数", "日包补齐", "全样本缺失", "上市后缺失", "对齐 4H 开盘缺失/不同", "对齐 4H 收盘缺失/不同"], [
        [s, c["actual_1h"], c["daily_rows_recovered"], pct(c["missing_full_fraction"]), pct(c["missing_since_first_fraction"]),
         f'{a["missing_1h_boundary_open"]}/{a["different_joint_opens"]}',
         f'{a["missing_1h_boundary_close"]}/{a["different_joint_closes"]}']
        for s, c in result["coverage"].items() for a in (result["4h_1h_quote_alignment"][s],)
    ]))
    rows.extend(["", "## 冻结 4H 与 1H 基线核对", "",
                 "同源对照把同一批已观测 1H 价格汇总给独立的原 4H 引擎，并执行冻结目标。"
                 "另列原存 4H 归档对照，便于区分报价源差异和时钟差异。", ""])
    rows.extend(_table(["策略", "成本", "对照来源", "4H 点", "原/映射成交", "逐笔一致", "最大权益误差美元", "末笔误差美元"],
        [[r["model"], r["cost"], label, a["frozen_bars_matched"], f'{a["native_fills"]}/{a["projected_fills"]}',
          a["fills_match"], fnum(a["max_equity_difference_usd"], 8), fnum(a["end_equity_difference_usd"], 8)]
         for r in stages if r["mode"] == "theory" and r["arm"] == "4H" for label, a in r["calibration"].items()]))
    rows.extend(["", "## 研究账本表现", "", "以每日收益计算 Sharpe，最大回撤基于 1H 收盘。"
                 "年换手用成交名义除区间平均权益并年化。", ""])
    rows.extend(_table(["冻结腿", "原型", "成本", "时代", "收益", "CAGR", "Sharpe", "MaxDD", "年换手", "成交"],
        [[r["model"], r["arm"], r["cost"], era, pct(m["return"]), pct(m["cagr"]),
          fnum(m["sharpe"]), pct(m["max_drawdown"]), fnum(m["annualized_turnover"], 2), m["fills"]]
         for r in stages if r["mode"] == "theory" for era, m in r["segments"].items()]))
    rows.extend(["", "## 延迟进场拆账", "",
                 "原订单首次被阻挡的真实开盘与随后成交或取消时刻的价格比较。"
                 "正值为更好的入场价，负值为等待时的有利方向走势。美元按原拟入场名义估算，"
                 "用于度量错失走势，未计作实现损益。", ""])
    rows.extend(_table(["冻结腿", "原型", "成本", "暂缓", "成交", "入场改善次数", "恶化次数", "成交平均改善 bps",
                        "错失走势次数", "错失至少 100 bps", "改善估值 USD", "错失估值 USD"],
        [[r["model"], r["arm"], r["cost"], m["deferred"], m["released"], m["improved_entry_count"],
          m["worse_entry_count"], fnum(m["mean_improvement_bps"], 1), m["favorable_move_missed_count"],
          m["missed_at_least_100bps_count"], fnum(m["estimated_saved_usd_on_better_entries"], 1),
          fnum(m["estimated_favorable_move_missed_usd"], 1)]
         for r in stages if r["mode"] == "theory" and r["timing"] for m in (r["timing"],)]))
    rows.extend(["", "## 300 美元 BingX mode_a 与逐币留一", "",
                 "mode_a 复用 BingX 数量步长与动态最小名义。1H High/Low 假设持仓同时走向不利极值，"
                 "沿用维护保证金代理，缺持仓 K 线时单列，结果并非历史逐笔强平事实。"
                 "T3 以最近完成的最长三小时内连续收盘变动触发，用该段开始前的 ATR。"
                 "只减已有持仓的一半，同币在原冻结再平衡前最多减一次。", ""])
    rows.extend(_table(["冻结腿", "原型", "成本", "收益", "Sharpe", "MaxDD", "拒单", "插针最大回撤", "强平柱",
                        "缺持仓柱", "T3 成交减半数"], [
        [r["model"], r["arm"], r["cost"], pct(m["return"]), fnum(m["sharpe"]), pct(m["max_drawdown"]),
         sum(r["skip_reasons"].values()), pct(w["max_wick_dd_fraction"]), w["liquidations"], w["missing_held_hours"],
         r["counts"].get("atr_halves_filled", 0)]
        for r in stages if r["mode"] == "mode_a" for m, w in ((r["segments"]["全期"], r["wick"]),)]))
    rows.extend(["", "过关要求为 2× Sharpe 至少提高 0.05、MaxDD 不恶化、至少 10/12 留一同时改善两项。"
                 "$300 mode_a 要求收益及 Sharpe 领先、MaxDD 不恶化且无模拟强平。", ""])
    rows.extend(_table(["冻结腿", "原型", "2× ΔSharpe", "2× ΔMaxDD", "LOO 双赢", "mode_a ΔSharpe", "裁决"], [
        [d["model"], d["arm"], fnum(d["2x_theory_delta"]["sharpe"]), pct(d["2x_theory_delta"]["max_drawdown"]),
         f'{d["loo_passes"]}/{d["loo_cases"]}', fnum(d["2x_mode_a_delta"]["sharpe"]), d["verdict"]]
        for d in result["decisions"]]))
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--recover-daily", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    root = Path.cwd().resolve()
    if args.collect:
        acquire(root, args.workers)
        return
    if args.recover_daily:
        recover_daily(root, args.workers)
        return
    results = study(root, args.workers)
    body = render(results)
    for extension, content in (
        ("json", json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
        ("md", body),
    ):
        with (root / "reports" / f"wave4_mtf_1h_timing.{extension}").open("x", encoding="utf-8") as file:
            file.write(content)
    print("QC-042 real replay complete", flush=True)


if __name__ == "__main__":
    main()
