"""QC-028: cross-era Binance sample-in validation using BingX execution assumptions."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quantcore.analytics.metrics import configuration_hash
from quantcore.engine.runner import _CausalSlice
from quantcore.research.live_readiness_1a import HIST_WINDOWS, _cost_cases, _daily_equity, _json_file, _run, _table
from quantcore.research.small_capital_1a import _execution_metrics
from quantcore.research.wave3_universe24 import (
    DynamicCovariance, ExchangeMinimumBroker, NeutralFactor, public_rules,
)
from quantcore.research.study_s2e_combo import cancel_turnover, net_targets
from quantcore.strategies.base import BaseStrategy

from quantcore.data.store import ParquetStore, validate_ohlcv
from quantcore.research.strategy2_bakeoff import BEAR, CHOP, Era
from quantcore.research.validate_1a import BAR, BTC, CANDIDATE, attribute_engine_run, frozen_specs


HARD_CUTOFF = pd.Timestamp("2025-05-31T23:59:59Z")
ERA_A = Era("binance", pd.Timestamp("2023-01-01T00:00Z"), pd.Timestamp("2023-07-01T00:00Z"),
            pd.Timestamp("2025-05-31T16:00Z"))
ERA_B = Era("binance", pd.Timestamp("2020-02-15T00:00Z"), pd.Timestamp("2020-08-01T00:00Z"),
            pd.Timestamp("2023-06-30T16:00Z"))
A_FUNDING = "binance_qc028_era_a"
B_REPAIR = frozenset(f"{name}/USDT:USDT" for name in ("SOL", "DOGE", "AVAX", "SUI"))
COST_NAMES = ("taker_1x", "taker_2x")
API = "https://fapi.binance.com/fapi/v1/"
CANDLE_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")


def check_era(era):
    if (era.venue != "binance" or not era.warmup <= era.start <= era.end <= ERA_A.end
            or era.end + BAR > HARD_CUTOFF):
        raise ValueError("QC-028 window exceeds the sample-in cutoff or final complete 4H bar")


def _request(endpoint, params):
    url = API + endpoint + "?" + urlencode(params)
    for attempt in range(3):
        try:
            with urlopen(url, timeout=14) as response:
                rows = json.load(response)
            if not isinstance(rows, list):
                raise ValueError("Unexpected public Binance response")
            return rows
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def _fetch_window(endpoint, market, era, end, *, stride, stamp, **kwargs):
    check_era(era)
    if not era.warmup <= end <= min(HARD_CUTOFF, era.end + pd.Timedelta(seconds=59)):
        raise ValueError("QC-028 refuses a download outside the bounded era")
    cursor, last = (t.value // 1_000_000 for t in (era.warmup, end))
    records = {}
    while cursor <= last:
        boundary = min(last, cursor + stride * 999)
        page = _request(endpoint, {"symbol": market, "startTime": cursor, "endTime": boundary,
                                   "limit": 1000, **kwargs})
        timestamps = [int(stamp(row)) for row in page]
        if any(not cursor <= value <= boundary for value in timestamps):
            raise ValueError("QC-028 public response escaped the request window")
        records.update(zip(timestamps, page, strict=True))
        cursor = max(timestamps) + 1 if len(page) == 1000 else boundary + 1
    return dict(sorted(records.items()))


def _fetch_prices(symbol, era):
    market = symbol.split("/")[0] + "USDT"
    raw = _fetch_window("klines", market, era, era.end, stride=14_400_000, stamp=lambda p: p[0], interval="4h")
    frame = pd.DataFrame([row[:6] for row in raw.values()], columns=CANDLE_COLUMNS)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    for field in CANDLE_COLUMNS[1:]:
        frame[field] = frame[field].astype(float)
    return frame


def _fetch_funding(symbol, era):
    market = symbol.split("/")[0] + "USDT"
    raw = _fetch_window("fundingRate", market, era, era.end + pd.Timedelta(seconds=59),
                        stride=28_800_000, stamp=lambda row: row["fundingTime"])
    return pd.DataFrame({
        "timestamp": pd.to_datetime(list(raw), unit="ms", utc=True),
        "funding_rate": [float(row["fundingRate"]) for row in raw.values()],
    })


def _read_bounded(path, era, *, funding=False):
    check_era(era)
    end = era.end + pd.Timedelta(seconds=59) if funding else era.end
    frame = pq.read_table(path, filters=[
        ("timestamp", ">=", era.warmup.to_pydatetime()), ("timestamp", "<=", end.to_pydatetime()),
    ]).to_pandas()
    stamps = pd.to_datetime(frame["timestamp"], utc=True)
    if stamps.isna().any() or not stamps.between(era.warmup, end).all() or stamps.duplicated().any():
        raise ValueError("QC-028 cached timestamps escaped the sample-in window or repeat")
    return frame.assign(timestamp=stamps).sort_values("timestamp").reset_index(drop=True)


def _normalize_funding(frame):
    # Only match observations near scheduled 8H marks; never invent a settlement.
    if not np.isfinite(frame["funding_rate"].astype(float)).all():
        raise ValueError("QC-028 invalid observed funding")
    aligned = frame["timestamp"].dt.round("8h")
    valid = (aligned - frame["timestamp"]).abs() <= pd.Timedelta(seconds=59)
    usable = frame.loc[valid].assign(timestamp=aligned[valid])
    if usable["timestamp"].duplicated().any():
        raise ValueError("QC-028 multiple real observations match the same 8H mark")
    return usable, int((~valid).sum())


def prepare(root, scratch, symbols):
    root, scratch = root.resolve(), scratch.resolve()
    if scratch.is_relative_to(root):
        raise ValueError("QC-028 transient Era A OHLCV must stay outside the repository")
    cold = ParquetStore(root / "data/binance_hist")
    temporary = ParquetStore(scratch)

    def prepare_symbol(symbol):
        a_price = temporary.ohlcv_path("binance", symbol, "4h")
        if not a_price.is_file():
            prices = _fetch_prices(symbol, ERA_A)
            if not prices.empty:
                temporary.save_ohlcv("binance", symbol, "4h", prices)
        a_funding = cold.funding_path(A_FUNDING, symbol)
        if not a_funding.is_file():
            charges = _fetch_funding(symbol, ERA_A)
            if not charges.empty:
                cold.save_funding(A_FUNDING, symbol, charges)
        if symbol in B_REPAIR:
            b_price = cold.ohlcv_path("binance", symbol, "4h")
            if not b_price.is_file():
                prices = _fetch_prices(symbol, ERA_B)
                if not prices.empty:
                    cold.save_ohlcv("binance", symbol, "4h", prices)
            b_funding = cold.funding_path("binance", symbol)
            if not b_funding.is_file():
                charges = _fetch_funding(symbol, ERA_B)
                if not charges.empty:
                    cold.save_funding("binance", symbol, charges)
        print(f"QC-028 checked public sample-in cache for {symbol}", flush=True)

    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(prepare_symbol, symbols))


def load(root, scratch, era, symbols, *, modern):
    check_era(era)
    cold = ParquetStore(root / "data/binance_hist")
    candle_store = ParquetStore(scratch) if modern else cold
    funding_venue = A_FUNDING if modern else "binance"
    prices, funding, coverage = {}, {}, {}
    for symbol in symbols:
        cache = candle_store.ohlcv_path("binance", symbol, "4h")
        rates = cold.funding_path(funding_venue, symbol)
        missing = None
        if cache.is_file():
            frame = _read_bounded(cache, era)
            if not frame.empty:
                validate_ohlcv(frame, "4h")
                if not frame["timestamp"].eq(frame["timestamp"].dt.floor("4h")).all():
                    raise ValueError(f"QC-028 off-grid price cache: {symbol}")
                prices[symbol] = frame
        if symbol not in prices:
            missing = "no_bounded_ohlcv"
        excluded = 0
        if rates.is_file():
            funding[symbol], excluded = _normalize_funding(_read_bounded(rates, era, funding=True))
        actual = pd.DatetimeIndex(funding[symbol]["timestamp"]) if symbol in funding else pd.DatetimeIndex([], tz="UTC")
        stamps = pd.DatetimeIndex(prices[symbol]["timestamp"]) if symbol in prices else pd.DatetimeIndex([], tz="UTC")
        seen = stamps[stamps >= era.start]
        scheduled = seen[seen == seen.floor("8h")]
        observed = len(scheduled.intersection(actual))
        coverage[symbol] = {
            "first_cached_bar_utc": stamps[0].isoformat() if len(stamps) else None,
            "price_bars": len(seen), "expected_8h_on_observed_bars": len(scheduled),
            "observed_8h": observed, "missing_8h": len(scheduled) - observed,
            "off_schedule_raw_funding_rows": excluded, "missing_price_reason": missing,
        }
    if BTC not in prices:
        raise ValueError("QC-028 requires local Binance BTC history in each era")
    return prices, funding, coverage

REFERENCE = "S2-D-12"
A_BANDS = {"S3-A-6pp": 0.06, "S3-A-4.5pp": 0.045, "S3-A-3pp": 0.03}
C_MODELS = {"S3-C1-15": (18, 1), "S3-C1-15-slow": (36, 6)}
CAPITALS = (300, 500, 1000, 3000)
SHARES = (0.80, 0.70, 0.60)


def windows(era, key):
    result = {"Full": (era.start, era.end)}
    if key == "B":
        result.update({label: (start, min(end, era.end)) for label, (start, end) in HIST_WINDOWS.items()
                       if label in {BEAR, CHOP}})
    return result


class Signals(BaseStrategy):
    """Reuse the same causal forecasts across costs, capital sizes and netted tests."""

    backtest_history_bars = 362

    def __init__(self, core=None, tape=None):
        self.core = core
        self.tape = tape if tape is not None else {}

    def compute_targets(self, history, ts):
        if ts not in self.tape:
            if self.core is None:
                raise ValueError("Neutral signal tape lacks a closed bar")
            self.tape[ts] = self.core.compute_targets(history, ts)
        return self.tape[ts]


class NetBook(BaseStrategy):
    backtest_history_bars = 362

    def __init__(self, core, sleeve, share, core_cadence, sleeve_cadence):
        self.core, self.sleeve = core, sleeve
        self.share = share
        self.core_cadence, self.sleeve_cadence = core_cadence, sleeve_cadence
        self.first = None
        self.core_target, self.sleeve_target = {}, {}
        self.previous = ({}, {})
        self.cancellations = []

    def compute_targets(self, history, ts):
        if self.first is None:
            self.first = ts
        elapsed = (ts - self.first) // BAR
        if elapsed % self.core_cadence == 0:
            self.core_target = self.core.compute_targets(history, ts)
        if elapsed % self.sleeve_cadence == 0:
            self.sleeve_target = self.sleeve.compute_targets(history, ts)
        legs = (
            {key: self.share * value for key, value in self.core_target.items()},
            {key: (1 - self.share) * value for key, value in self.sleeve_target.items()},
        )
        self.cancellations.append(cancel_turnover(self.previous, legs))
        self.previous = legs
        return net_targets(self.core_target, self.sleeve_target, self.share)


def neutral_tapes(prices, funding, era, labels):
    """Advance EMA on every closed 4H bar, independent of the execution cadence."""
    check_era(era)
    streams = {name: {
        "timestamp": frame["timestamp"].to_numpy(dtype="datetime64[ns]"),
        "close": frame["close"].to_numpy(dtype=float),
    } for name, frame in prices.items()}
    grid = pd.DatetimeIndex(prices[BTC]["timestamp"])
    grid = grid[(grid >= era.start) & (grid <= era.end)]
    # The portfolio engine uses the union of available marks. Include non-BTC dates too.
    for frame in prices.values():
        stamps = pd.DatetimeIndex(frame["timestamp"])
        grid = grid.union(stamps[(stamps >= era.start) & (stamps <= era.end)])
    models = {label: NeutralFactor(1, 0.15, funding) for label in labels}
    for label, model in models.items():
        model.smooth = 2 / (C_MODELS[label][0] + 1)
    tapes = {label: {} for label in labels}
    for ts in grid:
        history = {}
        for symbol, arrays in streams.items():
            pos = arrays["timestamp"].searchsorted(ts.to_datetime64(), side="right")
            if pos:
                history[symbol] = _CausalSlice({key: a[max(0, pos - 362):pos] for key, a in arrays.items()})
        for label, model in models.items():
            tapes[label][ts] = model.compute_targets(history, ts)
    return {label: Signals(tape=tape) for label, tape in tapes.items()}


def risk_for(spec, label, *, capital=None, physical=False, combo_cadence=None):
    updates = {"max_single_asset_weight": 0.30, "max_gross_exposure": 1.20}
    if label == REFERENCE or label in A_BANDS:
        updates["rebalance_deadband_weight"] = A_BANDS.get(label, 0.06)
    elif label in C_MODELS:
        updates.update(rebalance_deadband_weight=0.02, rebalance_every_n_bars=C_MODELS[label][1])
    elif combo_cadence:
        updates.update(rebalance_deadband_weight=0.02, rebalance_every_n_bars=combo_cadence)
    else:
        raise ValueError(f"QC-028 unknown risk preset: {label}")
    if capital is not None:
        updates["initial_capital_usd"] = capital
    if physical:
        updates["min_order_notional_usd"] = 0
    return spec["risk"].model_copy(update=updates)


def replay(panel, funding, spec, era, key, work, strategy, risk, cost, broker=None):
    check_era(era)
    output, engine = _run(panel, funding, spec, cost, era.start, era.end, work,
                          strategy=strategy, risk=risk, broker=broker)
    audit = attribute_engine_run(output, engine, panel, funding, {**spec, "risk": risk}, cost, era.start)
    if (int(audit.bars["observed"].sum()) != output.ledger.funding_observed_settlements
            or int(audit.bars["fallback"].sum()) != output.ledger.funding_estimated_settlements):
        raise AssertionError("QC-028 funding counts differ from the ledger")
    _, daily = _daily_equity(output, risk.initial_capital_usd)
    result = {}
    for label, (start, end) in windows(era, key).items():
        observed = audit.summary(start, end)
        actual = observed["observed_held_settlements"]
        total = actual + observed["fallback_held_settlements"]
        result[label] = {
            **observed, "held_funding_coverage_pct": 100 * actual / total if total else None,
            "annualized_volatility_pct": 100 * float(daily.loc[start:end].std(ddof=0)) * np.sqrt(365),
        }
    return result, output, daily


def costs_for(spec):
    return _cost_cases({**spec, "costs": spec["costs"].model_copy(update={"funding_rate_8h_default": 0.0})})


def metadata_for(label, top, symbols):
    if label in C_MODELS:
        span, cadence = C_MODELS[label]
        return {"universe": list(symbols), "factor": "70% trend + 30% negative funding",
                "annual_volatility_target": 0.15, "ema_span_4h": span, "cadence_4h": cadence, "band": 0.02}
    return {"universe": list(top if label == REFERENCE else symbols), "model": "frozen S2-D",
            "annual_volatility_target": 0.25, "covariance_lookback": 90, "diagonal_weight": 0.30,
            "band": A_BANDS.get(label, 0.06)}


def trial(trials, key, era, label, risk, cost, tier, parameters, metrics, **extras):
    meta = {"study": "QC-028", "split": "is_qc028_wave3_gold", "strategy": label, "era": key,
            "venue": "binance", "start_utc": era.start.isoformat(), "end_utc": era.end.isoformat(),
            "cost_tier": tier, "risk": risk.model_dump(mode="json"), "costs": cost.model_dump(mode="json"),
            "parameters": parameters, **extras}
    trials.append({"config_hash": configuration_hash(meta), "metadata": meta, "metrics": metrics})


def _standalone(root, scratch, key, era, top, symbols, spec):
    prices, funding, coverage = load(root, scratch, era, symbols, modern=key == "A")
    cov = {"top": Signals(DynamicCovariance(top)), "all": Signals(DynamicCovariance(symbols))}
    neutral = neutral_tapes(prices, funding, era, C_MODELS)
    results, daily_curves, trials = {}, {}, []
    with TemporaryDirectory() as workspace:
        work = Path(workspace)
        for label, model in ((REFERENCE, cov["top"]), *((label, cov["all"]) for label in A_BANDS), *neutral.items()):
            results[label], daily_curves[label] = {}, {}
            for tier, cost in costs_for(spec).items():
                risk = risk_for(spec, label)
                outcome, _, daily = replay(prices, funding, spec, era, key, work, model, risk, cost)
                results[label][tier], daily_curves[label][tier] = outcome, daily
                trial(trials, key, era, label, risk, cost, tier, metadata_for(label, top, symbols), outcome["Full"])
    return {"coverage": coverage, "window": [era.start.isoformat(), era.end.isoformat()],
            "standalone": results, "daily_curves": daily_curves, "trial_records": trials}


def select_models(standalone_b):
    """Choose one A band and one C leg by Era B's 2x full-period Sharpe only."""
    def choose(labels):
        return min(labels, key=lambda label: (-standalone_b[label]["taker_2x"]["Full"]["sharpe"], label))

    return choose(A_BANDS), choose(C_MODELS)


def _combo_key(core, share):
    return f"{core}+C1 {int(round(100*share))}/{100-int(round(100*share))}"


def _combo(core, cov, sleeve, neutral, share):
    return NetBook(cov[core], neutral, share, 6, C_MODELS[sleeve][1])


def _same_improvement(row, base):
    return row["sharpe"] > base["sharpe"] and row["max_drawdown_pct"] < base["max_drawdown_pct"]


def _portfolio_and_loo(root, scratch, key, era, top, symbols, spec, best_a, best_c):
    prices, funding, _ = load(root, scratch, era, symbols, modern=key == "A")
    cov = {REFERENCE: Signals(DynamicCovariance(top)), best_a: Signals(DynamicCovariance(symbols))}
    sleeve = neutral_tapes(prices, funding, era, (best_c,))[best_c]
    costs = costs_for(spec)
    combos, loo, trials = {}, {}, []
    with TemporaryDirectory() as directory:
        work = Path(directory)
        for core in (REFERENCE, best_a):
            for share in SHARES:
                label = _combo_key(core, share)
                combos[label] = {}
                for tier, cost in costs.items():
                    model = _combo(core, cov, best_c, sleeve, share)
                    risk = risk_for(spec, label, combo_cadence=min(6, model.sleeve_cadence))
                    metrics, _, _ = replay(prices, funding, spec, era, key, work, model, risk, cost)
                    gross, net = (sum(col) for col in zip(*model.cancellations, strict=True)) if model.cancellations else (0, 0)
                    metrics["Full"]["cancelled_target_turnover_pct"] = 100 * (1 - net / gross) if gross else None
                    combos[label][tier] = metrics
                    trial(trials, key, era, label, risk, cost, tier,
                          {"core": metadata_for(core, top, symbols), "sleeve": metadata_for(best_c, top, symbols),
                           "core_share": share}, metrics["Full"])
        # Fix LOO to the selected band, and record the remaining universe for every omitted coin.
        # Under the same engine rules 1x is the predeclared LOO cost, independent of sample outcomes.
        cost = costs["taker_1x"]
        for omitted in symbols:
            remaining = tuple(symbol for symbol in symbols if symbol != omitted)
            model = DynamicCovariance(remaining)
            risk = risk_for(spec, best_a)
            reduced = {s: frame for s, frame in prices.items() if s != omitted}
            metrics, _, _ = replay(reduced, funding, spec, era, key, work, model, risk, cost)
            loo[omitted] = {"had_price_cache": omitted in prices, "metrics": metrics}
            trial(trials, key, era, best_a, risk, cost, "taker_1x", metadata_for(best_a, top, remaining),
                  metrics["Full"], variant="leave_one_out", excluded_symbol=omitted)
    return {"combinations": combos, "leave_one_out": loo, "trial_records": trials}


def physical(root, scratch, top, symbols, spec, best_a, best_c):
    prices, funding, _ = load(root, scratch, ERA_A, symbols, modern=True)
    rules = public_rules(symbols)
    if missing := sorted(set(prices) - set(rules)):
        return {"missing_rules": missing, "results": {}, "trial_records": []}
    cov = {REFERENCE: Signals(DynamicCovariance(top)), best_a: Signals(DynamicCovariance(symbols))}
    sleeve = neutral_tapes(prices, funding, ERA_A, (best_c,))[best_c]
    cost = costs_for(spec)["taker_1x"]
    rows, trials = {}, []
    with TemporaryDirectory() as directory:
        work = Path(directory)
        _, _, benchmark = replay(prices, funding, spec, ERA_A, "A", work, cov[REFERENCE],
                                 risk_for(spec, REFERENCE), cost)
        for capital in CAPITALS:
            rows[str(capital)] = {}
            for core in (REFERENCE, best_a):
                for share in (1.0, *SHARES):
                    label = core if share == 1 else _combo_key(core, share)
                    model = cov[core] if share == 1 else _combo(core, cov, best_c, sleeve, share)
                    cadence = None if share == 1 else min(6, model.sleeve_cadence)
                    risk = risk_for(spec, label, capital=capital, physical=True, combo_cadence=cadence)
                    broker = ExchangeMinimumBroker(cost, rules, dynamic=True, use_l2=False)
                    metrics, account, _ = replay(prices, funding, spec, ERA_A, "A", work, model, risk, cost, broker)
                    summary = {**_execution_metrics(account, broker, capital, benchmark), **metrics["Full"]}
                    rows[str(capital)][label] = summary
                    params = metadata_for(core, top, symbols) if share == 1 else {
                        "core": metadata_for(core, top, symbols), "sleeve": metadata_for(best_c, top, symbols),
                        "core_share": share,
                    }
                    trial(trials, "A", ERA_A, label, risk, cost, "taker_1x", params, summary,
                          variant="mode_a_per_symbol_min", capital_usd=capital)
    advantages = {}
    for label in rows[str(CAPITALS[0])]:
        if label != REFERENCE:
            advantages[label] = next((size for size in CAPITALS if (
                rows[str(size)][label]["return_pct"] > rows[str(size)][REFERENCE]["return_pct"]
                and _same_improvement(rows[str(size)][label], rows[str(size)][REFERENCE])
            )), None)
    return {"results": rows, "first_strict_advantage_usd": advantages, "missing_rules": [], "trial_records": trials}


def _correlations(daily, reference, span):
    def correlation(x, y):
        if len(x) < 3 or min(x.std(ddof=0), y.std(ddof=0)) <= 1e-12:
            return None
        score = x.corr(y)
        return float(score) if np.isfinite(score) else None

    matched = pd.concat({"candidate": daily, "base": reference}, axis=1).dropna()
    level = (1 + matched["base"]).cumprod()
    drawdown = level < level.cummax()
    period = matched.loc[span[0]:span[1]]
    below = period.loc[drawdown.loc[period.index]]
    return {"full": correlation(period["candidate"], period["base"]),
            "reference_drawdown": correlation(below["candidate"], below["base"]),
            "days": len(period), "drawdown_days": len(below)}


def summarize_correlations(eras, selected_a):
    for key, section in eras.items():
        curves = section.pop("daily_curves")
        era = ERA_A if key == "A" else ERA_B
        section["correlations"] = {
            candidate: {
                ref: {tier: {name: _correlations(curves[candidate][tier], curves[ref][tier], span)
                             for name, span in windows(era, key).items()} for tier in COST_NAMES}
                for ref in (REFERENCE, selected_a)
            }
            for candidate in C_MODELS
        }


def score(eras, best_a):
    cards = {}
    for label in (*A_BANDS, *C_MODELS):
        two = [era["standalone"][label]["taker_2x"]["Full"] for era in eras.values()]
        cover = [row["held_funding_coverage_pct"] for row in two]
        gates = {
            "positive_2x_both_eras": all(row["sharpe"] > 0 for row in two),
            "observed_held_8h_both_eras": all(x is not None and x >= (100 if label in C_MODELS else 99)
                                               for x in cover),
        }
        if label in A_BANDS:
            gates["improves_2x_sharpe_and_maxdd_both"] = all(
                _same_improvement(era["standalone"][label]["taker_2x"]["Full"],
                                  era["standalone"][REFERENCE]["taker_2x"]["Full"]) for era in eras.values()
            )
            if label == best_a:
                gates["all_loo_positive"] = all(
                    len(era["leave_one_out"]) == 24
                    and all(row["had_price_cache"] and row["metrics"]["Full"]["sharpe"] > 0
                            for row in era["leave_one_out"].values()) for era in eras.values()
                )
        else:
            gates["funding_exceeds_execution_cost_both"] = all(row["funding_usd"] > row["execution_cost_usd"] for row in two)
            values = [row[metric] for era in eras.values() for ref in (REFERENCE, best_a)
                      for row in (era["correlations"][label][ref]["taker_2x"]["Full"],)
                      for metric in ("full", "reference_drawdown")]
            gates["absolute_correlation_lt_025_both_benchmarks"] = all(x is not None and abs(x) < 0.25 for x in values)
        cards[label] = {**gates, "status": "PASS" if all(gates.values()) else "FAIL"}
    for core in (REFERENCE, best_a):
        for share in SHARES:
            key = _combo_key(core, share)
            rows = [era["combinations"][key]["taker_2x"]["Full"] for era in eras.values()]
            gates = {
                "improves_2x_sharpe_and_maxdd_both": all(
                    _same_improvement(era["combinations"][key]["taker_2x"]["Full"],
                                      era["standalone"][core]["taker_2x"]["Full"]) for era in eras.values()
                ),
                "observed_held_8h_both_eras": all(row["held_funding_coverage_pct"] == 100 for row in rows),
            }
            cards[key] = {**gates, "status": "PASS" if all(gates.values()) else "FAIL"}
    return cards


def render(report):
    lines = ["# QC-028 Wave-3 real funding verification", "",
             f"Hard cutoff {report['cutoff_utc']}. Last eligible A open {report['last_era_a_open_utc']}.", "",
             *["- " + item for item in report["methodology"]]]
    for key, era in report["eras"].items():
        lines.extend(["", f"## Era {key}", "", "### Observed coverage", ""])
        lines.extend(_table(["Symbol", "Earliest cached", "4H bars", "True 8H", "Missing 8H", "Off-schedule raw"], [
            [symbol, row["first_cached_bar_utc"], row["price_bars"], row["observed_8h"], row["missing_8h"],
             row["off_schedule_raw_funding_rows"]] for symbol, row in era["coverage"].items()
        ]))
        measures = ("return_pct", "sharpe", "max_drawdown_pct", "annualized_volatility_pct",
                    "long_price_pnl_usd", "short_price_pnl_usd", "funding_usd", "execution_cost_usd",
                    "ann_turnover_x", "held_funding_coverage_pct")
        lines.extend(["", "### Standalone and netted accounts", ""])
        lines.extend(_table(["Model", "Cost", "Window", "Return %", "Sharpe", "MaxDD %", "Ann vol %",
                             "Long $", "Short $", "Funding $", "Fee/slip $", "Turnover x", "Held 8H %",
                             "Target cancellation %"], [
            [model, tier, window, *(row[k] for k in measures), row.get("cancelled_target_turnover_pct")]
            for model, costs in (era["standalone"] | era["combinations"]).items()
            for tier, windows_ in costs.items() for window, row in windows_.items()
        ]))
        lines.extend(["", "### Dollar-neutral daily and drawdown correlation", ""])
        lines.extend(_table(["Model", "Reference", "Cost", "Window", "Daily", "Drawdown days corr", "Drawdown days"], [
            [c, ref, tier, window, row["full"], row["reference_drawdown"], row["drawdown_days"]]
            for c, refs in era["correlations"].items() for ref, tiers in refs.items()
            for tier, windows_ in tiers.items() for window, row in windows_.items()
        ]))
        lines.extend(["", "### Selected S3-A leave-one-out, 1x", ""])
        lines.extend(_table(["Excluded", "Original bar cache", "Full return %", "Full Sharpe", "Full MaxDD %"], [
            [symbol, row["had_price_cache"], row["metrics"]["Full"]["return_pct"], row["metrics"]["Full"]["sharpe"],
             row["metrics"]["Full"]["max_drawdown_pct"]] for symbol, row in era["leave_one_out"].items()
        ]))
    lines.extend(["", "## Mode A capitalization, Era A only", ""])
    physical_ = report["physical"]
    if physical_["missing_rules"]:
        lines.append("Missing contract specs: " + ", ".join(physical_["missing_rules"]))
    else:
        lines.extend(_table(["Capital", "Model", "Return %", "Sharpe", "MaxDD %", "Skipped %", "Held 8H %"], [
            [capital, model, row["return_pct"], row["sharpe"], row["max_drawdown_pct"], row["total_skipped_pct"],
             row["held_funding_coverage_pct"]] for capital, models in physical_["results"].items()
            for model, row in models.items()
        ]))
        lines.extend([f"- First stricter advantage vs 12-name reference: {model} = {capital}"
                      for model, capital in physical_["first_strict_advantage_usd"].items()])
    lines.extend(["", "## PASS / FAIL", ""])
    lines.extend(f"- {key} **{row['status']}** · " + ", ".join(f"{k}={v}" for k, v in row.items() if k != "status")
                 for key, row in report["scorecard"].items())
    return "\n".join(lines) + "\n"


def run_study(root, scratch):
    spec, alternate = frozen_specs(root / "configs/universe.yaml")
    spec = spec[CANDIDATE]
    top = tuple(spec["symbols"])
    symbols = top + alternate
    with ProcessPoolExecutor(max_workers=2) as pool:
        eras = {"A": ERA_A, "B": ERA_B}
        pending = {key: pool.submit(_standalone, root, scratch, key, era, top, symbols, spec) for key, era in eras.items()}
        results = {key: task.result() for key, task in pending.items()}
        selected_a, selected_c = select_models(results["B"]["standalone"])
        print(f"QC-028 standalone complete. Era B selections: {selected_a}, {selected_c}", flush=True)
        pending = {key: pool.submit(_portfolio_and_loo, root, scratch, key, era, top, symbols, spec, selected_a, selected_c)
                   for key, era in eras.items()}
        for key, task in pending.items():
            more = task.result()
            results[key]["trial_records"].extend(more.pop("trial_records"))
            results[key].update(more)
            print(f"QC-028 Era {key} netting and LOO complete", flush=True)
    summarize_correlations(results, selected_a)
    capacity = physical(root, scratch, top, symbols, spec, selected_a, selected_c)
    trials = [trial for era in results.values() for trial in era.pop("trial_records")] + capacity.pop("trial_records")
    if len({row["config_hash"] for row in trials}) != len(trials):
        raise AssertionError("QC-028 duplicate trial identity")
    report = {
        "study": "QC-028", "cutoff_utc": HARD_CUTOFF.isoformat(), "last_era_a_open_utc": ERA_A.end.isoformat(),
        "selected_using_era_b_2x_only": {"s3_a": selected_a, "s3_c1": selected_c},
        "methodology": [
            "Both eras use actual Binance USD-M candles and observed scheduled Binance 8H funding. Era A candles are "
            "temporary; its funding occupies a separate cache namespace. Dynamic entries require causal history.",
            "Only exchange observations within 59s of a scheduled 8H mark are aligned; off-schedule rates are "
            "counted and excluded. Any missing held settlement is recorded with zero cashflow, never represented "
            "as exchange-observed. C1 requires real funding for every held settlement to pass.",
            "Shared next-open engine. 5 bps fee and 2.5 bps slippage per fill at 1x; both double at 2x. "
            "Common symbol/gross caps are 30%/120%. C1 targets are dollar-neutral but order filters can create held drift.",
            "S3-A varies only the absolute band, with 1x leave-one-out for the Era B-selected band in both eras. "
            "C1 slow updates EMA every 4H and trades every sixth bar. Selection uses Era B 2x Sharpe only.",
            "Netted tests mix target legs before orders reach one account. 2x passes only when both eras show "
            "higher Sharpe and lower MaxDD than their core alone with complete held funding. Standalone A uses "
            "99% held coverage; C1 requires full coverage, positive 2x, funding above costs and |rho| < 0.25.",
            "Capital replay uses current public BingX lot steps and minimums on Era A Binance history with fixed "
            "Taker slip, not historical depth. It tests both solo cores and all six preset combinations. Its first-advantage comparator requires strictly better return, "
            "Sharpe and MaxDD; it is diagnostic rather than an execution recommendation.",
        ],
        "eras": results, "physical": capacity, "scorecard": score(results, selected_a), "trial_records": trials,
    }
    path = root / "reports/wave3_gold_verify"
    _json_file(path.with_suffix(".json"), report)
    path.with_suffix(".md").write_text(render(report), encoding="utf-8")
    print(json.dumps(report["scorecard"], ensure_ascii=True), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, help="Optional repository-external directory for temporary Era A OHLCV")
    args = parser.parse_args()
    root = Path.cwd()
    specs, secondary = frozen_specs(root / "configs/universe.yaml")
    symbols = tuple(specs[CANDIDATE]["symbols"]) + secondary
    if args.scratch is not None:
        prepare(root, args.scratch, symbols)
        run_study(root, args.scratch)
    else:
        with TemporaryDirectory(prefix="qc028-") as directory:
            scratch = Path(directory)
            prepare(root, scratch, symbols)
            run_study(root, scratch)


if __name__ == "__main__":
    main()
