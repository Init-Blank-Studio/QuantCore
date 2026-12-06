#!/usr/bin/env python3
"""QC-057 sample-in replay. Market data and production configuration are read-only."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from quantcore.core.types import OrderSide
from quantcore.data.derivatives_feed import BAR, cache_path
from quantcore.engine.runner import PortfolioEngine, _CausalSlice
from quantcore.execution.simulated import SimulatedBroker
from quantcore.ops.live_canary import CANARY_TARGETS
from quantcore.research.tier_comparison import S2D_TIER, build_paper_tier_specs, tier_configuration
from quantcore.research.wave4_kelly_frontier import load_contract_rules
from quantcore.risk.manager import RiskManager
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_cov_rmt import RMT_TIER
from quantcore.analytics.metrics import configuration_hash


ROOT = Path(__file__).resolve().parents[1]
START = pd.Timestamp("2022-06-01T00:00:00Z")
END = pd.Timestamp("2025-06-08T00:00:00Z")
SEAM = pd.Timestamp("2025-06-01T00:00:00Z")
GRID = pd.date_range(START, END - BAR, freq=BAR)
SEGMENTS = {
    "全期": (START, END),
    "2022-06 至 2023-05": (START, pd.Timestamp("2023-06-01T00:00:00Z")),
    "2023-06 至 2024-05": (pd.Timestamp("2023-06-01T00:00:00Z"), pd.Timestamp("2024-06-01T00:00:00Z")),
    "2024-06 至 2025-06-07": (pd.Timestamp("2024-06-01T00:00:00Z"), END),
}
MODELS = {"S2-D": S2D_TIER, "P3-RMT": RMT_TIER}
PRICES = ("timestamp", "open", "high", "low", "close", "volume")
FUNDING = ("timestamp", "funding_rate")
TAKER, SLIP, MAKER = 5., 2.28, 2.
EPS = 1e-12
REPORT = "qc057_live_utilization_and_maker_study"


@dataclass(frozen=True)
class Lot:
    step: Decimal
    min_qty: Decimal
    min_cost: Decimal

    @classmethod
    def from_metadata(cls, rule):
        return cls(*(Decimal(str(rule[key])) for key in ("step_size", "min_amt", "min_cost_usd")))

    def minimum(self, price, floor, buffer):
        return float(max(floor, max(self.min_cost, self.min_qty * Decimal(str(price))) * buffer))

    def quantity(self, wanted, *, full_flatten=False):
        amount = Decimal(str(wanted))
        if full_flatten:
            nearest = (amount / self.step).to_integral_value(rounding=ROUND_HALF_UP) * self.step
            if abs(nearest - amount) <= Decimal(str(4 * math.ulp(wanted))):
                return nearest
        return (amount / self.step).to_integral_value(rounding=ROUND_DOWN) * self.step

    def passes(self, quantity, price, minimum):
        return quantity >= self.min_qty and quantity * Decimal(str(price)) >= max(
            self.min_cost, Decimal(str(minimum))
        )


@dataclass(frozen=True)
class Trial:
    model: str
    capital: int
    cost: int
    arm: str
    threshold: float
    exemption: str = "none"
    maker_fill: float = 0.
    chase_bps: float = 0.
    capital_cap: float | None = None

    @property
    def key(self):
        return f"{self.model}|{self.capital}|{self.cost}x|{self.arm}"


def read_bounded(root, path, columns, first, end, *, required=False):
    if not START <= first < end <= END:
        raise ValueError("QC-057 out-of-sample read rejected")
    if path.resolve() != path or not path.is_relative_to(root / "data"):
        raise ValueError("QC-057 requires a regular local sample cache")
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return pd.DataFrame(columns=columns)
    frame = pd.read_parquet(path, columns=list(columns), filters=[
        ("timestamp", ">=", first.to_pydatetime()), ("timestamp", "<", end.to_pydatetime()),
    ])
    ts = pd.to_datetime(frame["timestamp"], utc=True)
    if ts.isna().any() or not (ts.ge(first) & ts.lt(end)).all() or ts.duplicated().any():
        raise ValueError(f"QC-057 invalid timestamps in {path.name}")
    if not np.isfinite(frame[list(columns[1:])].to_numpy(dtype=float)).all():
        raise ValueError(f"QC-057 non-finite data in {path.name}")
    return frame.assign(timestamp=ts).sort_values("timestamp").reset_index(drop=True)


def combine(chunks):
    return pd.concat([frame for frame in chunks if len(frame)], ignore_index=True).sort_values("timestamp")


def load_market(root, symbols, lots, floor, buffer):
    prices, settlements, coverage = {}, {}, {}
    archive = root / "data/derivatives"
    for symbol in symbols:
        name = symbol.replace("/", "_").replace(":", "__")
        binance = {}
        for kind, columns in (("perp", PRICES), ("funding", FUNDING)):
            chunks = []
            for first in pd.date_range(START, SEAM - BAR, freq="MS"):
                end = min(first + pd.offsets.MonthBegin(), SEAM)
                chunks.append(read_bounded(root, cache_path(archive, kind, symbol, first), columns, first, end))
            binance[kind] = combine(chunks)
        backup = read_bounded(root, root / f"data/binance_hist/ohlcv/binance/swap/{name}_4h.parquet",
                              PRICES, START, SEAM, required=True)
        if binance["perp"].empty:
            raise ValueError(f"No historical perpetual sample for {symbol}")
        prev = binance["perp"]
        patch = backup[backup.timestamp.ge(prev.timestamp.min()) & ~backup.timestamp.isin(prev.timestamp)]
        # Keep the entire last week in June inside the authorized interval, using the available BingX cache.
        path = root / f"data/ohlcv/bingx/swap/{name}_4h.parquet"
        tail = read_bounded(root, path, PRICES, SEAM - BAR, END, required=True)
        # Fill the missing terminal May candle with the best same-venue data before trying BingX.
        extra = tail[~tail.timestamp.isin(pd.concat([prev.timestamp, patch.timestamp]))]
        data = combine([prev, patch, extra])
        ts = pd.DatetimeIndex(data["timestamp"])
        if not ts.equals(GRID[GRID >= ts.min()]) or (ts + BAR > END).any():
            raise ValueError(f"Missing, duplicate, or over-cutoff candle for {symbol}")
        if (data[list(PRICES[1:5])] <= 0).any().any() or (
            (data.high < data[["open", "close", "low"]].max(axis=1))
            | (data.low > data[["open", "close", "high"]].min(axis=1)) | (data.volume < 0)
        ).any():
            raise ValueError(f"Invalid perpetual candle for {symbol}")
        f_path = root / f"data/funding/bingx/{name}_funding.parquet"
        f_tail = read_bounded(root, f_path, FUNDING, SEAM, END, required=True)
        rates = combine([binance["funding"], f_tail])
        aligned = rates.timestamp.eq(rates.timestamp.dt.floor("8h"))
        prices[symbol] = data.reset_index(drop=True)
        settlements[symbol] = dict(zip(rates.loc[aligned, "timestamp"], rates.loc[aligned, "funding_rate"]))
        coverage[symbol] = {
            "first_open": ts.min().isoformat(), "last_open": ts.max().isoformat(),
            "binance_archive_bars": len(prev), "binance_repaired_bars": len(patch),
            "bingx_bars": len(extra), "funding_8h_rows": int(aligned.sum()),
            "bingx_funding_rows": len(f_tail), "off_8h_funding_rows": int((~aligned).sum()),
            "missing_8h_funding_rows": len(pd.date_range(ts.min().ceil("8h"), END - BAR, freq="8h")
                                           .difference(pd.DatetimeIndex(settlements[symbol]))),
        }
    candles = {s: f.set_index("timestamp").reindex(GRID) for s, f in prices.items()}
    opens, closes, rates, thresholds = [], [], [], []
    indexed = {s: (candles[s].open.to_numpy(), candles[s].close.to_numpy()) for s in symbols}
    for i, t in enumerate(GRID):
        opening = {s: float(o[i]) for s, (o, _) in indexed.items() if not np.isnan(o[i])}
        closing = {s: float(c[i]) for s, (_, c) in indexed.items() if s in opening}
        rates.append({s: settlements[s][t] for s in opening if t in settlements[s]})
        thresholds.append({s: lots[s].minimum(p, floor, buffer) for s, p in opening.items()})
        opens.append(opening)
        closes.append(closing)
    return prices, (opens, closes, rates, thresholds), coverage


def compute_signals(strategy, prices, cadence):
    arrays = {}
    for symbol, frame in prices.items():
        arrays[symbol] = {key: frame[key].to_numpy(dtype="datetime64[ns]" if key == "timestamp" else float)
                          for key in PRICES}
    values = {}
    for stamp in GRID[::cadence]:
        cutoff = stamp.to_datetime64()
        history = {}
        for symbol, columns in arrays.items():
            stop = int(np.searchsorted(columns["timestamp"], cutoff, side="right"))
            if stop:
                first = max(0, stop - strategy.backtest_history_bars)
                history[symbol] = _CausalSlice({name: col[first:stop] for name, col in columns.items()})
        values[stamp] = strategy.compute_targets(history, stamp)
        if not values[stamp] or not all(math.isfinite(x) for x in values[stamp].values()):
            raise ValueError("Target schedule changed or invalid")
    return values


def cost_components(trial, urgent=False):
    """Cash cost at decision mid, with exact fill-notional fee base handled by the broker."""
    fill = 0. if urgent else trial.maker_fill
    chase = 0. if urgent else trial.chase_bps
    return fill, MAKER * trial.cost / 1e4, TAKER * trial.cost / 1e4, (SLIP + chase) * trial.cost / 1e4


def venue_quantity(lot, intent, held, price, minimum):
    sign = 1 if intent.side == OrderSide.BUY else -1
    opposite = held * sign < 0
    forced = intent.reason != "rebalance"
    reduce = forced or (opposite and intent.qty <= abs(held) + EPS)
    wanted = min(intent.qty, abs(held)) if reduce and opposite else 0. if reduce else intent.qty
    quantity = lot.quantity(wanted, full_flatten=forced and wanted > 0 and wanted == abs(held))
    if not quantity or (not reduce and not lot.passes(quantity, price, minimum)):
        return 0., reduce
    return float(quantity), reduce


class ReplayBroker(SimulatedBroker):
    def __init__(self, spec, trial, lots):
        super().__init__(spec["costs"])
        self.trial, self.lots = trial, lots
        self.minimums, self.marks, self.cap = {}, {}, None
        self.rejections = Counter()
        self.normal_fills = 0
        self.urgent_fills = 0

    def submit_order(self, intent, ledger, execution_price):
        s = intent.symbol
        held = ledger.position_qty(s)
        sign = 1 if intent.side == OrderSide.BUY else -1
        qty, reduce = venue_quantity(self.lots[s], intent, held, execution_price, self.minimums.get(s, 0.))
        if not qty:
            self.rejections["physical"] += 1
            return None
        if self.cap is not None and not reduce:
            gross = sum(abs(p.qty) * self.marks[sym] for sym, p in ledger.positions.items())
            after = gross + (abs(held + sign * qty) - abs(held)) * execution_price
            if after > self.cap + 1e-10:
                self.rejections["capital_cap"] += 1
                return None
        urgent = intent.reason != "rebalance"
        p, maker_fee, taker_fee, fallback_slip = cost_components(self.trial, urgent)
        fallback_price = execution_price * (1 + sign * fallback_slip)
        price = p * execution_price + (1 - p) * fallback_price
        fee = qty * (p * execution_price * maker_fee + (1 - p) * fallback_price * taker_fee)
        if intent.client_order_id in self._executed_cids:
            raise ValueError("Duplicate replay order")
        self._executed_cids.add(intent.client_order_id)
        self._seq += 1
        self.urgent_fills += int(urgent)
        self.normal_fills += int(not urgent)
        return ledger.apply_fill(
            client_order_id=intent.client_order_id, venue_order_id=f"qc057-{self._seq}", timestamp=intent.timestamp,
            symbol=s, side=intent.side, qty=qty, decision_price=intent.decision_price, fill_price=price,
            fee_usd=fee, reason=intent.reason,
        )


class Playback(BaseStrategy):
    backtest_history_bars = 1

    def __init__(self, weights):
        self.weights = weights

    def compute_targets(self, history, bar_ts):
        return self.weights[bar_ts]


class StudyRisk(RiskManager):
    def __init__(self, config, work, trial, broker, capital_floor):
        super().__init__(config, workspace_root=work)
        self.trial, self.broker, self.capital_floor = trial, broker, capital_floor
        self.fresh_candidates = 0
        self.cap_bars = 0
        self.capital_floor_hit = False

    def evaluate(self, *, ledger, prices, raw_targets, **kwargs):
        config = self.config
        equity = ledger.equity(prices)
        cap = self.trial.capital_cap
        self.broker.cap = None
        if equity < self.capital_floor:
            self.capital_floor_hit = True
            self.permanent_halt = True
        if cap is not None and equity > cap:
            scale = cap / equity
            raw_targets = {s: w * scale for s, w in raw_targets.items()}
            self.config = config.model_copy(update={
                "max_single_asset_weight": config.max_single_asset_weight * scale,
                "max_gross_exposure": config.max_gross_exposure * scale,
                "max_net_exposure": config.max_net_exposure * scale,
            })
            self.broker.cap = cap * config.max_gross_exposure
            self.cap_bars += 1
        self.has_filled = bool(ledger.fills)
        try:
            return super().evaluate(ledger=ledger, prices=prices, raw_targets=raw_targets, **kwargs)
        finally:
            self.config = config

    def _build_orders(self, *, approved, current_weights, force_flatten, min_notional_by_symbol, **kwargs):
        params = dict(current_weights=current_weights, force_flatten=force_flatten,
                      min_notional_by_symbol=None if force_flatten else min_notional_by_symbol, **kwargs)
        orders = super()._build_orders(approved=approved, **params)
        mode = self.trial.exemption
        if force_flatten or mode == "none" or (mode == "first_batch" and self.has_filled):
            return orders
        equity = kwargs["equity"]
        prices = kwargs["prices"]
        candidates = {}
        for s, weight in approved.items():
            mark = prices.get(s, 0.)
            if (abs(current_weights.get(s, 0.)) > EPS or not mark
                    or not EPS < abs(weight) < self.config.rebalance_deadband_weight):
                continue
            notional = abs(weight) * equity
            minimum = min_notional_by_symbol[s]
            lot = self.broker.lots[s]
            if notional >= minimum and lot.passes(lot.quantity(notional / mark), mark, minimum):
                candidates[s] = weight
        if not candidates:
            return orders
        original = self.config
        self.config = original.model_copy(update={"rebalance_deadband_weight": 0.})
        try:
            extra = super()._build_orders(approved=candidates, **params)
        finally:
            self.config = original
        self.fresh_candidates += len(extra)
        return sorted([*orders, *extra], key=lambda order: (
            order.qty * (-1 if order.side == OrderSide.SELL else 1) * order.decision_price, order.symbol
        ))


def metrics(ledger, selection, first_equity):
    times = pd.DatetimeIndex([snap.timestamp for snap in selection])
    equity = pd.Series([snap.equity_usd for snap in selection], index=times)
    if equity.empty or (equity <= 0).any() or not np.isfinite(equity).all():
        raise ValueError("Invalid QC-057 equity path")
    daily = equity.resample("D").last()
    returns = daily / daily.shift(1, fill_value=first_equity) - 1
    std = float(returns.std(ddof=1))
    peak = equity.cummax().clip(lower=first_equity)
    drawdown = float((1 - equity / peak).max())
    cagr = float((equity.iloc[-1] / first_equity) ** (365 / len(daily)) - 1)
    fill = [f for f in ledger.fills if times[0] <= f.timestamp <= times[-1]]
    fees = math.fsum(f.fee_usd for f in fill)
    turnover = math.fsum(f.qty * f.fill_price for f in fill)
    slip_cost = math.fsum(f.qty * abs(f.fill_price - f.decision_price) for f in fill)
    gross = float(np.mean([snap.gross_exposure for snap in selection]))
    gross_dollars = float(np.mean([snap.gross_exposure * snap.equity_usd for snap in selection]))
    return {
        "cagr": cagr, "sharpe": float(returns.mean()) / std * math.sqrt(365) if std else None,
        "max_drawdown": drawdown, "calmar": cagr / drawdown if drawdown else None,
        "avg_gross_exposure": gross, "avg_gross_usd": gross_dollars, "avg_initial_margin_proxy": gross / 2,
        "avg_legs": float(np.mean([len(s.positions) for s in selection])),
        "avg_equity_usd": float(equity.mean()),
        "annual_turnover": turnover / float(equity.mean()) * 365 / len(daily),
        "trades": len(fill), "fees_usd": fees, "slippage_usd": slip_cost,
        "fee_rate_of_turnover": fees / turnover if turnover else 0.,
        "annual_fee_share_of_mean_equity": fees / float(equity.mean()) * 365 / len(daily),
        "halted_bars": sum(s.halted for s in selection), "days": len(daily),
        "start_equity_usd": first_equity, "end_equity_usd": float(equity.iloc[-1]),
    }


def replay(payload, trial, work):
    specs, weights, lots, market, floor = payload
    spec = specs[trial.model]
    config = spec["risk"].model_copy(update={
        "initial_capital_usd": trial.capital, "min_order_notional_usd": 0.,
        "rebalance_deadband_weight": trial.threshold,
    })
    broker = ReplayBroker(spec, trial, lots)
    default_rate = spec["costs"].funding_rate_8h_default
    engine = PortfolioEngine(run_id="qc057", strategy=Playback(weights[trial.model]), risk_config=config,
                             broker=broker, workspace_root=work, is_swap=True,
                             default_funding_rate_8h=default_rate)
    risk = StudyRisk(config, work, trial, broker, floor)
    engine.risk_manager = risk
    opens, closes, rates, thresholds = market
    for i, stamp in enumerate(GRID):
        broker.minimums, broker.marks = thresholds[i], opens[i]
        funding, estimated = {}, set()
        if stamp.hour % 8 == 0:
            estimated = opens[i].keys() - rates[i].keys()
            funding = rates[i] | dict.fromkeys(estimated, default_rate)
        engine.step_bar(bar_ts=stamp, open_prices=opens[i], close_prices=closes[i], causal_history={},
                        funding_rates=funding, estimated_funding_symbols=estimated, min_notional_by_symbol=thresholds[i])
    ledger = engine.ledger
    if len(ledger.snapshots) != len(GRID):
        raise ValueError("QC-057 replay does not cover the expected sample")
    rows = {}
    first_entries = {}
    for label, (a, b) in SEGMENTS.items():
        left, right = GRID.searchsorted([a, b])
        start_equity = ledger.snapshots[left-1].equity_usd if left else trial.capital
        rows[label] = metrics(ledger, ledger.snapshots[left:right], start_equity)
    if ledger.fills:
        first_ts = ledger.fills[0].timestamp
        first_entries = {"utc": first_ts.isoformat(), "legs": sum(f.timestamp == first_ts for f in ledger.fills)}
    eligible_ref = math.fsum(f.qty * f.decision_price for f in ledger.fills if f.reason == "rebalance")
    return {
        "model": trial.model, "capital": trial.capital, "cost": trial.cost, "arm": trial.arm,
        "threshold": trial.threshold, "exemption": trial.exemption, "maker_fill": trial.maker_fill,
        "chase_bps": trial.chase_bps, "capital_cap": trial.capital_cap, "segments": rows,
        "funding_usd": ledger.total_funding_usd, "observed_funding_settlements": ledger.funding_observed_settlements,
        "estimated_funding_settlements": ledger.funding_estimated_settlements,
        "physical_rejections": dict(broker.rejections), "exempt_intents": risk.fresh_candidates,
        "capital_cap_bars": risk.cap_bars, "permanent_halt": risk.permanent_halt,
        "capital_floor_hit": risk.capital_floor_hit, "normal_fills": broker.normal_fills,
        "urgent_fills": broker.urgent_fills, "maker_eligible_decision_notional": eligible_ref,
        "first_entries": first_entries,
    }


class CaptureRisk(RiskManager):
    def _build_orders(self, *, approved, **kwargs):
        self.approved = approved
        return super()._build_orders(approved=approved, **kwargs)


def cold_diagnostic(spec, plan, market, lots, capital, threshold, work):
    """Reset an empty $300/$1,000 account at every causal rebalance opportunity."""
    from quantcore.core.ledger import PortfolioLedger

    risk_config = spec["risk"].model_copy(update={"initial_capital_usd": capital, "min_order_notional_usd": 0.,
                                                  "rebalance_deadband_weight": threshold})
    gate = CaptureRisk(risk_config, workspace_root=work)
    opens, _, _, minimums = market
    groups = {label: {"counts": Counter(), "target_usd": Counter(), "events": 0, "legs": Counter()}
              for label in SEGMENTS}
    per_symbol = {symbol: Counter() for symbol in lots}
    bands = Counter()
    band_samples = 0
    physical_minimums = {s: [] for s in lots}
    for t, signal in plan.items():
        at = t + BAR
        if at >= END or not any(abs(w) > EPS for w in signal.values()):
            continue
        i = GRID.get_loc(at)
        gate.load_state_dict({})
        gate.approved = {}
        decision = gate.evaluate(run_id="cold", timestamp=at.to_pydatetime(), raw_targets=signal,
                                 ledger=PortfolioLedger(capital), prices=opens[i], min_notional_by_symbol=minimums[i])
        before_rounding = {intent.symbol for intent in decision.orders}
        counts = Counter()
        dollars = Counter()
        for s, weight in gate.approved.items():
            if abs(weight) <= EPS:
                continue
            notional = abs(weight) * capital
            price, minimum = opens[i][s], minimums[i][s]
            physical_minimums[s].append(minimum)
            db = abs(weight) < threshold
            small = notional < minimum
            rounded = lots[s].passes(lots[s].quantity(notional / price), price, minimum)
            group = ("both" if db and small else "deadband_only" if db and rounded
                     else "deadband_and_rounding" if db else "minimum_only" if small
                     else "passes" if rounded else "rounding_only")
            if (s in before_rounding) != (not db and not small):
                raise ValueError("Cold gate attribution differs from real RiskManager")
            counts[group] += 1
            dollars[group] += notional
            per_symbol[s][group] += 1
            if .025 <= abs(weight) < .05:
                band_samples += 1
                bands[group] += 1
        for label, (first, end) in SEGMENTS.items():
            if first <= at < end:
                stats = groups[label]
                stats["events"] += 1
                stats["counts"].update(counts)
                stats["target_usd"].update(dollars)
                stats["legs"][counts["passes"]] += 1
    return {
        "capital": capital, "threshold": threshold, "segments": groups, "symbol_counts": per_symbol,
        "weight_band_2_5_to_5_percent": {"count": band_samples, "counts": bands},
        "dynamic_minimums_usd": {s: dict(zip(("min", "median", "max"), map(float, np.quantile(v, [0, .5, 1]))))
                                 for s, v in physical_minimums.items() if v},
    }


_WORKER = None


def init_worker(payload):
    global _WORKER
    _WORKER = payload


def execute(trial):
    with TemporaryDirectory(prefix="qc057-risk-") as work:
        return trial.key, replay(_WORKER, trial, Path(work))


def make_trials(deadband, cap):
    trials = []
    for model in MODELS:
        for capital in (300, 1000):
            cap_value = cap if capital == 300 else None
            for cost in (1, 2):
                trials.append(Trial(model, capital, cost, "A-冻结", deadband, capital_cap=cap_value))
                for fill in (.60, .75, .85):
                    for chase in (2, 3, 4):
                        arm = f"M{int(fill*100)}-{chase}bps"
                        trials.append(Trial(model, capital, cost, arm, deadband, maker_fill=fill,
                                            chase_bps=chase, capital_cap=cap_value))
            if model == "S2-D":
                for threshold in (.025, .030, .035, .040, .050):
                    trials.append(Trial(model, capital, 2, f"C-{100*threshold:g}%", threshold, capital_cap=cap_value))
                for anchor, threshold in (("冻结", deadband), ("5%", .05)):
                    for label, exemption in (("单币", "per_asset"), ("首批", "first_batch")):
                        trials.append(Trial(model, capital, 2, f"B-{label}-{anchor}", threshold, exemption,
                                            capital_cap=cap_value))
    trials.extend(Trial(model, 1000, 2, "A-$350封顶", deadband, capital_cap=cap) for model in MODELS)
    if len({s.key for s in trials}) != len(trials):
        raise ValueError("Duplicate QC-057 scenario IDs")
    return trials


def build(root, workers):
    universe = yaml.safe_load((root / "configs/universe.yaml").read_text(encoding="utf-8"))
    symbols = universe["top12_swap"]
    all_specs = build_paper_tier_specs(universe["top4_spot"], universe["top12_spot"], symbols)
    specs = {label: next(s for s in all_specs if s["id"] == tier) for label, tier in MODELS.items()}
    config = yaml.safe_load((root / "configs/live_canary_s2d.yaml").read_text(encoding="utf-8"))
    fp = configuration_hash(tier_configuration(specs["S2-D"]))
    if fp != config["strategy_fingerprint"] or fp != CANARY_TARGETS[S2D_TIER][0]:
        raise ValueError("Frozen S2-D fingerprint mismatch")
    risk = specs["S2-D"]["risk"]
    deadband, cap = risk.rebalance_deadband_weight, config["max_capital_usd"]
    if risk.rebalance_every_n_bars != 6 or not 0 < deadband < 1:
        raise ValueError("Unexpected frozen risk cadence/deadband")
    if config["execution_mode"] != "mode_a_per_symbol_min" or config["default_leverage"] != 2:
        raise ValueError("Unexpected live operation parameters")
    raw_lots, captured = load_contract_rules(root, symbols)
    lots = {s: Lot.from_metadata(row) for s, row in raw_lots.items()}
    min_floor = Decimal(str(config["per_symbol_min_floor_usd"]))
    buffer = Decimal(str(config["venue_min_buffer"]))
    prices, market, coverage = load_market(root, symbols, lots, min_floor, buffer)
    weights = {model: compute_signals(spec["strategy"], prices, risk.rebalance_every_n_bars)
               for model, spec in specs.items()}
    print(f"QC-057: {len(GRID)} bars, {len(symbols)} symbols, {len(weights['S2-D'])} signal timestamps", flush=True)
    task_list = make_trials(deadband, cap)
    with TemporaryDirectory(prefix="qc057-cold-") as temp:
        cold = {
            f"{model}|{capital}|{threshold:g}": cold_diagnostic(
                spec, weights[model], market, lots, capital, threshold, Path(temp))
            for model, spec in specs.items() for capital in (300, 1000)
            for threshold in ((deadband, .05) if model == "S2-D" else (deadband,))
        }
    payload = (specs, weights, lots, market, config["min_capital_usd"])
    if workers == 1:
        init_worker(payload)
        results = dict(map(execute, task_list))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(payload,)) as pool:
            results = dict(pool.map(execute, task_list))
    return {
        "window": {"start_inclusive": START.isoformat(), "end_exclusive": END.isoformat(),
                   "last_bar_open": GRID[-1].isoformat(), "last_bar_close_boundary": END.isoformat(),
                   "price_splice": SEAM.isoformat(), "bars": len(GRID)},
        "frozen": {"strategy_fingerprint": fp, "deadband": deadband, "cadence_bars": risk.rebalance_every_n_bars,
                   "single_cap": risk.max_single_asset_weight, "gross_cap": risk.max_gross_exposure,
                   "net_cap": risk.max_net_exposure, "daily_fuse": risk.max_daily_loss_pct,
                   "soft_dd": risk.max_trailing_drawdown_pct, "hard_dd": risk.max_hard_drawdown_pct,
                   "min_capital": config["min_capital_usd"], "cap_usd": cap, "minimum_usd": float(min_floor),
                   "minimum_buffer": float(buffer), "fallback_funding_rate": specs["S2-D"]["costs"].funding_rate_8h_default},
        "fee_scenario_bps_1x": {"taker": TAKER, "maker": MAKER, "taker_slippage": SLIP},
        "market_rules_captured_utc": captured, "contracts": raw_lots,
        "coverage": coverage, "cold_diagnostics": cold, "trials": results,
    }


def maker_results(data):
    trials = data["trials"]
    pairs = {}
    for model in MODELS:
        for capital in (300, 1000):
            for cost in (1, 2):
                anchor = trials[f"{model}|{capital}|{cost}x|A-冻结"]
                observed = anchor["segments"]["全期"]
                rows = {}
                for fill in (60, 75, 85):
                    for chase in (2, 3, 4):
                        arm = f"M{fill}-{chase}bps"
                        result = trials[f"{model}|{capital}|{cost}x|{arm}"]
                        actual = result["segments"]["全期"]
                        savings = cost * ((TAKER + SLIP) - (fill / 100 * MAKER
                                      + (1 - fill / 100) * (TAKER + SLIP + chase)))
                        rows[arm] = {
                            "cagr_delta_pp": (actual["cagr"] - observed["cagr"]) * 100,
                            "sharpe_delta": (actual["sharpe"] - observed["sharpe"]
                                             if actual["sharpe"] is not None and observed["sharpe"] is not None else None),
                            "segment_cagr_delta_pp": {
                                key: (value["cagr"] - anchor["segments"][key]["cagr"]) * 100
                                for key, value in result["segments"].items() if key != "全期"
                            },
                            "trade_count_delta": actual["trades"] - observed["trades"],
                            "expected_savings_bps": savings,
                            "fixed_tape_annual_saving_pp_of_mean_equity": (
                                savings / 100 * anchor["maker_eligible_decision_notional"]
                                / observed["avg_equity_usd"] * 365 / observed["days"]
                            ),
                        }
                pairs[f"{model}|{capital}|{cost}x"] = rows
    return pairs


def self_check():
    lot = Lot(Decimal("0.01"), Decimal("0.01"), Decimal("2"))
    assert lot.minimum(1500, Decimal("7"), Decimal("1.10")) == 16.5
    assert not lot.passes(lot.quantity(16.5 / 1500), 1500, 16.5)
    assert lot.passes(lot.quantity(.02), 1500, 16.5)
    assert GRID[0] == START and GRID[-1] + BAR == END and len(GRID) == 6618
    for mult in (1, 2):
        test = Trial("S2-D", 300, mult, "check", .06, maker_fill=.75, chase_bps=3.)
        p, maker, taker, fallback = cost_components(test)
        assert math.isclose((p * maker + (1 - p) * (taker + fallback)) * 1e4, mult * 4.07)
        p, _, taker, slip = cost_components(test, urgent=True)
        assert p == 0 and math.isclose((taker + slip) * 1e4, mult * 7.28)
    try:
        read_bounded(ROOT, ROOT / "data/a.parquet", ("timestamp",), START, END + BAR)
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-sample bound unexpectedly accepted")
    assert len(make_trials(.06, 350)) == 100
    print("QC-057 self-check PASS")



def rate(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def num(value):
    return "—" if value is None else f"{value:.2f}"


def pp(value):
    return f"{100 * value:+.2f}"


def outcome(data, key):
    return data["trials"][key]["segments"]["全期"]


def decision_text(data):
    base = outcome(data, "S2-D|300|2x|A-冻结")
    p3 = outcome(data, "P3-RMT|300|2x|A-冻结")
    batch = outcome(data, "S2-D|300|2x|B-首批-冻结")
    fresh = outcome(data, "S2-D|300|2x|B-单币-冻结")
    scan = [(key, trial) for key, trial in data["trials"].items() if key.startswith("S2-D|300|2x|C-")]
    highest_key, highest = max(scan, key=lambda row: row[1]["segments"]["全期"]["cagr"])
    base_segments = data["trials"]["S2-D|300|2x|A-冻结"]["segments"]
    winners = sum(highest["segments"][s]["cagr"] > base_segments[s]["cagr"] for s in SEGMENTS if s != "全期")
    ranges = []
    for cost in (1, 2):
        maker = data["maker_comparison"][f"S2-D|300|{cost}x"]
        gains = [r["cagr_delta_pp"] for r in maker.values()]
        ranges.append(f"{cost}× {min(gains):+.2f} 至 {max(gains):+.2f} pp")
    mid = [data["maker_comparison"][f"S2-D|300|{cost}x"]["M75-3bps"] for cost in (1, 2)]
    p3_wins = sum(data["trials"]["P3-RMT|300|2x|A-冻结"]["segments"][s]["cagr"] > base_segments[s]["cagr"]
                  for s in SEGMENTS if s != "全期")
    return [
        f"- $300 S2-D 冻结基线净 CAGR {rate(base['cagr'])}、平均敞口 {rate(base['avg_gross_exposure'])}。"
        f"单币首建豁免使净 CAGR {pp(fresh['cagr']-base['cagr'])} pp、平均敞口 "
        f"{pp(fresh['avg_gross_exposure']-base['avg_gross_exposure'])} pp、累计成交 {fresh['trades']-base['trades']:+d} 笔。"
        f"仅账户首批豁免对应 {pp(batch['cagr']-base['cagr'])} pp 和 {batch['trades']-base['trades']:+d} 笔。",
        f"- 扫描的全期最高档是 {highest['arm']}（{rate(outcome(data, highest_key)['cagr'])}），"
        f"分年胜出 {winners}/3。P3-RMT 敞口 {rate(p3['avg_gross_exposure'])}、年换手 {p3['annual_turnover']:.2f}×、"
        f"净 CAGR {rate(p3['cagr'])}、Calmar {num(p3['calmar'])}，分年胜出 {p3_wins}/3。",
        "- 保留 6% 死区与 S2-D 实盘。降低全局死区或给每次清零后重新建仓免死区，均不进入下一轮上线候选。"
        "仅首批豁免使冷启动腿数增加，适合先做影子对照。其全期净收益差距不足以列为收益改进。",
        f"- QC-058 优先实测 Maker-First 的成交率、追单成本与撤单确认。$300 S2-D 情景净 CAGR 增量为"
        f" {'，'.join(ranges)}。75%／3 bps 时，冻结 Taker 原成交带的直接节省约占每年均值净值 " 
        f"{mid[0]['fixed_tape_annual_saving_pp_of_mean_equity']:.2f}／"
        f"{mid[1]['fixed_tape_annual_saving_pp_of_mean_equity']:.2f} 个百分点。保持市价风险退出路径。",
    ]


def write_report(data):
    trials, frozen, coverage = data["trials"], data["frozen"], data["coverage"]
    lines = [
        "# QC-057 · 资金利用率与 Maker-First 执行研究", "",
        "回放窗口为 UTC 2022-06-01 至 2025-06-07，最后一笔有效行情归属 6 月 7 日，"
        "最后一根 K 线于 6 月 8 日 00:00 UTC 闭合。没有使用 6 月 8 日开盘、结算或更晚的观测。"
        "三段年度数据沿用同一条连续路径，段初以上一段末值为基准。", "",
        "## 结论", "",
        *decision_text(data), "",
        "## 1. 空仓首建的三道门", "",
        f"冻结指纹复核一致。现网配置实际使用 **{rate(frozen['deadband'])}** 单币死区，任务中提及的 5% "
        "单列对照。RiskManager 先以权重差判断死区，再判动态最低额，BingX 路径最后向下截整并重验最小量及最低额。"
        "$7 除以 $300 为 2.33%，实际可成交下界依币价及步长而变。", "",
        "每次有非零因果信号的调仓机会重置空仓与本金。分母为经过风险权重限制的非零目标腿数。"
        "“仅死区”表示通过动态最低额和截整后物理检查。", "",
        "| 策略 / 本金 / 死区 | 调仓机会 | 非零腿 | 实际可开 | 仅死区 | 仅最低额 | 死区＋最低额 | 仅截整 | 死区＋截整 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    gates = ("passes", "deadband_only", "minimum_only", "both", "rounding_only", "deadband_and_rounding")
    for diagnostic_key, diagnostic in data["cold_diagnostics"].items():
        stats = diagnostic["segments"]["全期"]
        counts = stats["counts"]
        n = sum(counts.values())
        cells = [f"{counts.get(g, 0)} ({rate(counts.get(g, 0) / n)})" for g in gates]
        model = diagnostic_key.split("|")[0]
        descriptor = f"{model} / {diagnostic['capital']} / {rate(diagnostic['threshold'])}"
        lines.append("| " + " | ".join([descriptor, str(stats["events"]), str(n), *cells]) + " |")
    q = data["cold_diagnostics"][f"S2-D|300|{frozen['deadband']:g}"]
    nband = q["weight_band_2_5_to_5_percent"]["count"]
    legs = q["weight_band_2_5_to_5_percent"]["counts"]
    yes = legs.get("deadband_only", 0)
    eth = q["dynamic_minimums_usd"]["ETH/USDT:USDT"]
    stats = q["segments"]["全期"]
    total, blocked = sum(stats["counts"].values()), sum(stats["counts"].values()) - stats["counts"]["passes"]
    deadband_first = sum(stats["counts"].get(g, 0) for g in ("deadband_only", "both", "deadband_and_rounding"))
    minimum_first = stats["counts"].get("minimum_only", 0)
    round_first = stats["counts"].get("rounding_only", 0)
    notionals = stats["target_usd"]
    notional = sum(notionals.values())
    lines.extend(["",
                  f"$300／冻结基线共拦 {blocked:,}/{total:,} 腿。按实际顺序，死区首拦 {deadband_first:,}"
                  f"（被拦腿的 {rate(deadband_first/blocked)}），最低额首拦 {minimum_first:,}（{rate(minimum_first/blocked)}），"
                  f"截整首拦 {round_first:,}（{rate(round_first/blocked)}）。"
                  f"只放宽死区可恢复的物理可成交腿占全部目标 {rate(stats['counts'].get('deadband_only', 0)/total)}，"
                  f"占全部目标名义额 {rate(notionals.get('deadband_only', 0)/notional)}。",
                  f"在 2.5% 至低于 5% 的 {nband:,} 腿中，{yes:,} 腿（{rate(yes/nband)}）只被死区挡住，"
                  "其余去掉死区后仍达不到最低额或数量截整后物理门槛。"
                  f"ETH 动态最低额的最小／中位／最大为 {eth['min']:.2f}／{eth['median']:.2f}／{eth['max']:.2f} USDT。",
                  "首轮实盘 1 腿、纸盘 4 腿来自任务单背景。逐腿实盘目标、下单时盘口和拒绝原因未参与研究，"
                  "这些样本内归因比例无法判定首轮另外三腿的各自原因。", "",
                  "## 2. 曝险、阈值与 P3-RMT（2× 成本）", "",
                  "平均敞口是 4H 收盘总名义额除以净值。2× 杠杆时保证金占净值的近似值为该比例的一半。"
                  "年换手以单边成交名义额除以平均净值后年化。两档本金沿用软硬回撤、日损、权重和资金底线。"
                  "$300 路保留现网 $350 规模封顶。$1,000 主表模拟提高可用资金授权，另列保持 $350 封顶的结果。"
                  "首批豁免只开放至第一次成交，单币豁免可在每次平仓后重新出现。", ""])
    for capital in (300, 1000):
        lines.extend([f"### {capital:,} USDT", "",
                      "| 策略 / 档 | 净 CAGR | Sharpe | 最大回撤 | Calmar | 平均敞口 | 平均腿数 | 年换手 | 成交 | 佣金／成交额 | 年佣金／净值 | 三段 CAGR |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
        for trial in trials.values():
            if trial["capital"] != capital or trial["cost"] != 2 or trial["arm"].startswith("M"):
                continue
            t = trial["segments"]["全期"]
            record = [f"{trial['model']} / {trial['arm']}", rate(t["cagr"]), num(t["sharpe"]),
                      rate(t["max_drawdown"]), num(t["calmar"]), rate(t["avg_gross_exposure"]),
                      num(t["avg_legs"]), f"{t['annual_turnover']:.2f}×", str(t["trades"]),
                      f"{t['fee_rate_of_turnover']*1e4:.2f} bps", rate(t["annual_fee_share_of_mean_equity"]),
                      " / ".join(rate(trial["segments"][s]["cagr"]) for s in SEGMENTS if s != "全期")]
            lines.append("| " + " | ".join(record) + " |")
        lines.append("")
    lines.extend(["## 3. Maker-First 全矩阵", "",
                  "Taker 单边 5 bps 佣金加 2.28 bps 滑点。Maker 成交按决策中间价和 2 bps 佣金，"
                  "没有计入盘口价差收益。未成交按 Taker 成本再加 2／3／4 bps 的追单损失。"
                  "2× 对照将费用、滑点和追单损失一并倍增。急平仓全量走 Taker。"
                  "每笔按给定 Maker 比例计期望费用与加权均价，在同一 4H 决策点完成全额。"
                  "模型没有排队、部分成交时序、事故相关的成交率和盘口容量。"
                  "所有情景重放截整及风控，成本变化可能让后续仓位跨过门槛。"
                  "JSON 另保留固定基线成交带的年化直接省费。该值为一阶成本估计，以平均净值计，和重放 CAGR 增量口径不同。"
                  " [BingX 永续费率与订单类型](https://bingx.com/en/support/articles/40029373147289)", "",
                  "仅按手续费和滑点计算，追单 2／3／4 bps 所需的 Maker 盈亏平衡成交率分别为 "
                  + "／".join(rate(c / (TAKER + SLIP + c - MAKER)) for c in (2, 3, 4)) + "。", "",
                  "每格为年化净 CAGR 增量（百分点）／Sharpe 增量。比较同一模型、同一本金、同一倍成本的 Taker。",
                  "",
                  "| 模型 / 本金 / 成本 | 60%＋2bps | 60%＋3bps | 60%＋4bps | 75%＋2bps | 75%＋3bps | 75%＋4bps | 85%＋2bps | 85%＋3bps | 85%＋4bps |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for label, rows in data["maker_comparison"].items():
        values = [f"{r['cagr_delta_pp']:+.2f} / {r['sharpe_delta']:+.3f}" if r["sharpe_delta"] is not None
                  else f"{r['cagr_delta_pp']:+.2f} / —" for r in rows.values()]
        lines.append("| " + " | ".join([label.replace("|", " / "), *values]) + " |")
    lines.extend(["", "S2-D 的 $1,000／1× 仍有小幅负增益情景，P3-RMT 的部分情景分年表现转负。"
                  "影子执行应同时记录决策中间价、排队期限、实际 Maker 成交名义额、撤单确认、余量 Taker 成本和风险退出延迟。",
                  "", "## 4. 数据口径与复跑", "",
                  f"- {data['window']['bars']:,} 根对齐 4H K 线，12 个注册币。SUI 从 {coverage['SUI/USDT:USDT']['first_open']} "
                  "起上市可用，最早策略预热也仅用样本内历史。上一根完整 K 线生成目标，下一根开盘价代理执行。"
                  "日调仓、4H 风控保留原始节拍。",
                  f"- 价格使用 {sum(c['binance_archive_bars'] for c in coverage.values()):,} 条 Binance 永续缓存，"
                  f"以同源补 {sum(c['binance_repaired_bars'] for c in coverage.values()):,} 行，"
                  f"另接 {sum(c['bingx_bars'] for c in coverage.values()):,} 行 BingX 覆盖五月末尾缺口和六月首周。"
                  "交易所切换可能带来价格基差。资金费使用同阶段可获得的记录，仅按现网 8H 格点结算。"
                  f"缺失以冻结值 {rate(frozen['fallback_funding_rate'])}/8H 代入，分币的补值与跳过计数见 JSON。"
                  " [Binance 公开数据格式](https://github.com/binance/binance-public-data/blob/master/README.md)",
                  f"- 数量步长及交易所最小额使用 QC-031 于 {data['market_rules_captured_utc']} 归档的合约元数据，"
                  "按现网规则回放而无历史逐时规则。4H OHLC 无法还原 21:01 的盘口、挂单命中率或盘中插针清算。"
                  "Maker 数字是条件测算，须经影子订单实测。",
                  "- python -B scripts/qc057_live_utilization_and_maker_study.py --self-check 验证边界与成本公式。",
                  "- python -B scripts/qc057_live_utilization_and_maker_study.py --workers 4 重算全矩阵。"
                  "脚本以独占新建模式写报告，复跑可用 --output-directory 指向已有的空目录。",
                  ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--output-directory", type=Path, default=ROOT / "reports")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--render-only", action="store_true", help="Render an existing QC-057 JSON result")
    args = parser.parse_args(argv)
    self_check()
    if args.self_check:
        return 0
    if args.workers < 1:
        parser.error("--workers must be positive")
    path = args.output_directory.resolve() / f"{REPORT}.json"
    markdown = path.with_suffix(".md")
    if args.render_only:
        result = json.loads(path.read_text(encoding="utf-8"))
        result["maker_comparison"] = maker_results(result)
        report_text = write_report(result)
        with markdown.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(report_text)
        return 0
    if path.exists() or markdown.exists():
        raise FileExistsError("QC-057 report file already exists")
    started = perf_counter()
    result = build(ROOT.resolve(), args.workers)
    result["maker_comparison"] = maker_results(result)
    json_text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    report_text = write_report(result)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json_text)
    with markdown.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(report_text)
    print(f"QC-057: {len(result['trials'])} trials and {len(result['cold_diagnostics'])} cold diagnostics in "
          f"{perf_counter() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
