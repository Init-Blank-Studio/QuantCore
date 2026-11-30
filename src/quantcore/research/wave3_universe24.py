"""QC-026 bounded Wave-3 universe and neutral-sleeve research."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quantcore.analytics.metrics import configuration_hash
from quantcore.data.store import ParquetStore, validate_ohlcv
from quantcore.research.live_readiness_1a import HIST_WINDOWS, _cost_cases, _json_file, _run, _table, quantize_order
from quantcore.research.small_capital_1a import SmallCapitalBroker, _execution_metrics, symbol_min_usd
from quantcore.research.strategy2_bakeoff import BEAR, CHOP, ERA_A, ERA_B, Era
from quantcore.research.study_s2e_combo import cancel_turnover, net_targets
from quantcore.research.validate_1a import BAR, BTC, CANDIDATE, _performance, attribute_engine_run, frozen_specs
from quantcore.strategies._strategy2_weights import causal_frame, recent_bars
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.funding_carry_xsec import SettledFunding
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy


CUTOFF = pd.Timestamp("2025-05-31T23:59:59Z")
SECOND_CUTOFF = pd.Timestamp("2023-06-30T23:59:59Z")
REFERENCE = "S2-D-12"
CAPITALS = (300, 1000, 3000)
MAX_WEIGHT, MAX_GROSS = 0.30, 1.20
ANNUAL_BARS = 6 * 365
BANDS = {"S3-A1-015": 0.015, "S3-A1-025": 0.025}
NEUTRAL = {f"S3-C{k}-{pct}": (k, pct / 100) for k in (1, 2) for pct in (15, 20)}
CONFIGS = (REFERENCE, "S3-A0", *BANDS, *NEUTRAL)
CONTRACTS_URL = "https://open-api.bingx.com/openApi/swap/v2/quote/contracts"


def guard_era(era: Era) -> None:
    limits = {"bingx": CUTOFF, "binance": SECOND_CUTOFF}
    if era.venue not in limits or not era.warmup <= era.start <= era.end <= limits[era.venue]:
        raise ValueError("QC-026 rejected a window outside the sample-in cutoff")


def read_bounded(path: Path, era: Era) -> pd.DataFrame:
    guard_era(era)
    frame = pq.read_table(path, filters=[
        ("timestamp", ">=", era.warmup.to_pydatetime()), ("timestamp", "<=", era.end.to_pydatetime()),
    ]).to_pandas()
    ts = pd.to_datetime(frame["timestamp"], utc=True)
    if ts.isna().any() or not ts.between(era.warmup, era.end).all() or ts.duplicated().any():
        raise ValueError(f"QC-026 cache rows escaped the cutoff or repeat a timestamp: {path.name}")
    return frame.assign(timestamp=ts).sort_values("timestamp").reset_index(drop=True)


def load_era(data: Path, era: Era, symbols: tuple[str, ...]):
    guard_era(era)
    store = ParquetStore(data if era.venue == "bingx" else data / "binance_hist")
    prices, funding, coverage = {}, {}, {}
    grid = pd.date_range(era.start, era.end.floor("4h"), freq=BAR)
    settlements = pd.date_range(era.start.ceil("8h"), era.end.floor("8h"), freq="8h")
    for symbol in symbols:
        path = store.ohlcv_path(era.venue, symbol, "4h")
        candles = read_bounded(path, era) if path.is_file() else None
        stamps = pd.DatetimeIndex([], tz="UTC")
        if candles is not None and not candles.empty:
            validate_ohlcv(candles, "4h")
            stamps = pd.DatetimeIndex(candles["timestamp"])
            if not stamps.equals(stamps.floor("4h")):
                raise ValueError(f"QC-026 off-grid candle: {symbol}")
            prices[symbol] = candles
        path = store.funding_path(era.venue, symbol)
        rates = read_bounded(path, era) if path.is_file() else None
        observed = 0
        if rates is not None and not rates.empty:
            rates["funding_rate"] = rates["funding_rate"].astype(float)
            if not np.isfinite(rates["funding_rate"]).all():
                raise ValueError(f"QC-026 invalid market funding: {symbol}")
            # Binance archives already normalize offsets; BingX settlement must match the engine's 8H grid.
            rates = rates.loc[rates["timestamp"].eq(rates["timestamp"].dt.floor("8h"))].copy()
            observed = len(settlements.intersection(rates["timestamp"]))
            funding[symbol] = rates
        first_seen = stamps[0] if len(stamps) else None
        active_end = stamps.intersection(grid)
        listed_grid = grid[grid >= first_seen] if first_seen is not None else grid[:0]
        funding_grid = settlements[settlements >= first_seen] if first_seen is not None else settlements[:0]
        observed_while_listed = (len(funding_grid.intersection(funding[symbol]["timestamp"]))
                                 if symbol in funding else 0)
        available_after = (first_seen + 361 * BAR) if first_seen is not None else None
        coverage[symbol] = {
            "first_observed_4h_utc": first_seen.isoformat() if first_seen is not None else None,
            "listing_left_censored": bool(first_seen is not None and first_seen <= era.warmup.ceil("4h")),
            "earliest_possible_362_bar_entry_utc": available_after.isoformat() if available_after else None,
            "price_rows": len(active_end), "window_4h_bars": len(grid),
            "expected_4h_after_first_seen": len(listed_grid),
            "missing_4h_after_first_seen": len(listed_grid) - len(active_end),
            "observed_8h_rows": observed,
            "missing_8h_after_first_seen": len(funding_grid) - observed_while_listed,
        }
    if BTC not in prices or len(grid.difference(prices[BTC]["timestamp"])):
        raise ValueError("QC-026 requires continuous evaluation bars for the BTC market factor")
    return prices, funding, coverage


class DynamicCovariance(BaseStrategy):
    """Feed the frozen S2-D only aligned, fully warmed contracts."""

    backtest_history_bars = CovVolTargetTSMOMStrategy.backtest_history_bars

    def __init__(self, symbols):
        self.symbols = tuple(symbols)
        self.base = CovVolTargetTSMOMStrategy()

    def compute_targets(self, history, bar_ts):
        eligible = {s: history[s] for s in self.symbols if s in history
                    and recent_bars(history[s], bar_ts, self.backtest_history_bars, "close") is not None}
        return self.base.compute_targets(eligible, bar_ts)


def neutral_weights(score, returns, annual_target, beta=None):
    """Orthogonally remove dollar and optional BTC-beta exposure, then scale as one vector."""
    weights = score - np.mean(score)
    if beta is not None:
        centered = beta - np.mean(beta)
        b2 = float(centered @ centered)
        if b2 > 1e-12:
            weights -= centered * (weights @ centered / b2)
    size = float(np.abs(weights).sum())
    if size <= 1e-12:
        return np.zeros_like(score)
    largest = float(np.abs(weights).max())
    volatility = float(np.std(weights @ returns, ddof=1) * math.sqrt(ANNUAL_BARS))
    scale = min(MAX_WEIGHT / largest, MAX_GROSS / size)
    if volatility > 1e-12:
        scale = min(scale, annual_target / volatility)
    return weights * scale


def ranks(values):
    return pd.Series(values, dtype=float).rank(method="average", pct=True).to_numpy() - 0.5


class NeutralFactor(BaseStrategy):
    backtest_history_bars = MultiSpeedTSMOMStrategy.backtest_history_bars
    smooth = 2 / (18 + 1)

    def __init__(self, kind, target, funding):
        self.kind, self.target = kind, target
        self.trend = MultiSpeedTSMOMStrategy() if kind == 1 else None
        self.funding = SettledFunding(funding) if kind == 1 else None
        self.ema = {}
        self.last_diagnostics = None
        self.max_abs_target_net = self.max_abs_target_beta = 0.0

    def compute_targets(self, history, bar_ts):
        window = self.backtest_history_bars if self.kind == 1 else 91
        series = {s: bars[0] for s in sorted(history) if
                  (bars := recent_bars(history[s], bar_ts, window, "close")) is not None}
        names = list(series)
        if len(names) < 4 or (self.kind == 2 and BTC not in series):
            self.ema = {}
            self.last_diagnostics = None
            return {}
        prices = np.array([series[s][-91:] for s in names])
        returns = prices[:, 1:] / prices[:, :-1] - 1
        beta = None
        if self.kind == 1:
            # Use 1A's frozen multi-speed trend votes and risk scaling as the price factor.
            trend = self.trend.compute_targets({s: causal_frame(history[s], bar_ts) for s in names}, bar_ts)
            rates = self.funding.annualized_before(bar_ts)
            carry = {s: -rates[s] for s in names if s in rates}
            carry_rank = {s: r for s, r in zip(carry, ranks(list(carry.values())), strict=True)}
            score = 0.70 * ranks([trend[s] for s in names]) + 0.30 * np.array(
                [carry_rank.get(s, 0.0) for s in names],
            )
        else:
            x = returns[names.index(BTC)]
            x = x - x.mean()
            denominator = float(x @ x)
            if denominator <= 1e-12:
                self.ema = {}
                self.last_diagnostics = None
                return {}
            demeaned = returns - returns.mean(axis=1, keepdims=True)
            beta = demeaned @ x / denominator
            residual = demeaned - beta[:, None] * x
            score = 0.80 * ranks(residual[:, -36:].sum(axis=1)) + 0.20 * ranks(-returns.std(axis=1, ddof=1))
        self.ema = {s: self.smooth * value + (1 - self.smooth) * self.ema.get(s, 0.0)
                    for s, value in zip(names, score, strict=True)}
        result = neutral_weights(np.array(list(self.ema.values())), returns, self.target, beta)
        self.last_diagnostics = {
            "target_net": float(result.sum()), "target_beta": float(result @ beta) if beta is not None else None,
            "estimated_beta_by_symbol": dict(zip(names, map(float, beta), strict=True)) if beta is not None else {},
        }
        self.max_abs_target_net = max(self.max_abs_target_net, abs(self.last_diagnostics["target_net"]))
        if beta is not None:
            self.max_abs_target_beta = max(self.max_abs_target_beta, abs(self.last_diagnostics["target_beta"]))
        return {s: float(w) for s, w in zip(names, result, strict=True)}


class Combined(BaseStrategy):
    """Make one weighted book before orders reach the existing shared risk manager."""

    backtest_history_bars = DynamicCovariance.backtest_history_bars

    def __init__(self, core, neutral, core_share, cadence):
        self.core, self.neutral, self.core_share, self.cadence = core, neutral, core_share, cadence
        self.first = None
        self.core_targets = {}
        self.previous = ({}, {})
        self.cancellations = []

    def compute_targets(self, history, bar_ts):
        if self.first is None:
            self.first = bar_ts
        if ((bar_ts - self.first) // BAR) % self.cadence == 0:
            self.core_targets = self.core.compute_targets(history, bar_ts)
        slow = self.neutral.compute_targets(history, bar_ts)
        legs = (
            {s: self.core_share * w for s, w in self.core_targets.items()},
            {s: (1 - self.core_share) * w for s, w in slow.items()},
        )
        self.cancellations.append((bar_ts, *cancel_turnover(self.previous, legs)))
        self.previous = legs
        return net_targets(self.core_targets, slow, self.core_share)


class ExchangeMinimumBroker(SmallCapitalBroker):
    """Apply observed contract steps and policy minimums against each historical mark."""

    def _prepare_order(self, intent, execution_price):
        rule = self.rules[intent.symbol]
        effective = max(rule["min_cost_usd"], rule["min_amt"] * execution_price)
        at_open = {**rule, "eff_min_notional_usd": effective}
        return quantize_order(intent.qty, execution_price, at_open, symbol_min_usd(at_open))


def public_rules(symbols):
    # Public contract metadata only. No tickers, candles, funding, keys or OOS returns are requested.
    with urlopen(CONTRACTS_URL, timeout=12) as response:
        payload = json.load(response)
    if payload["code"] != 0:
        raise ValueError("BingX public contract metadata unavailable")
    by_market = {r["symbol"]: r for r in payload["data"]}
    output = {}
    for symbol in symbols:
        market = by_market.get(symbol.split("/")[0] + "-USDT")
        if market:
            step = 10.0 ** -int(market["quantityPrecision"])
            minimum, cost = float(market["tradeMinQuantity"]), float(market["tradeMinUSDT"])
            if all(math.isfinite(x) and x > 0 for x in (step, minimum, cost)):
                output[symbol] = {"step_size": step, "min_amt": minimum, "min_cost_usd": cost}
    return output


def risk_config(risk, label, *, capital=None, physical=False):
    updates = {"max_gross_exposure": MAX_GROSS, "max_single_asset_weight": MAX_WEIGHT}
    if label in BANDS:
        updates["rebalance_deadband_weight"] = risk.rebalance_deadband_weight + BANDS[label]
    if label.startswith(("S3-C", "COMBO")):
        updates.update(rebalance_deadband_weight=0.02, rebalance_every_n_bars=1)
    if capital is not None:
        updates["initial_capital_usd"] = capital
    if physical:
        updates["min_order_notional_usd"] = 0
    return risk.model_copy(update=updates)


def replay(prices, funding, spec, era, work, strategy, risk, costs, broker=None):
    guard_era(era)
    result, engine = _run(prices, funding, spec, costs, era.start, era.end, work,
                          strategy=strategy, risk=risk, broker=broker)
    evaluation = attribute_engine_run(
        result, engine, prices, funding, {**spec, "risk": risk}, costs, era.start,
    )
    return result, evaluation


def correlations(reference, candidate, start, end):
    levels = pd.concat({"base": reference.bars["equity"], "strategy": candidate.bars["equity"]}, axis=1)

    def calculate(freq):
        series = levels if freq == "4h" else levels.resample("1D").last().dropna()
        gains = series.pct_change(fill_method=None).loc[start:end].dropna()
        drawdown = (series["base"] < series["base"].cummax()).loc[gains.index]
        values = {}
        for name, sample in (("full", gains), ("reference_drawdown", gains.loc[drawdown])):
            corr = sample["base"].corr(sample["strategy"]) if len(sample) >= 3 and sample.std().min() > 1e-12 else None
            values[name] = {"observations": len(sample),
                            "correlation": float(corr) if corr is not None and math.isfinite(corr) else None}
        return values

    return {freq: calculate(freq) for freq in ("4h", "daily")}


def add_trial(trials, era, coverage, label, cost_name, model, risk, costs, metrics, **extra):
    metadata = {
        "study": "QC-026", "split": "is_qc026_wave3_universe24", "era": "A" if era.venue == "bingx" else "B", "venue": era.venue,
        "start_utc": era.start.isoformat(), "end_utc": era.end.isoformat(), "strategy": label,
        "cost_tier": cost_name, "risk": risk.model_dump(mode="json"), "costs": costs.model_dump(mode="json"),
        "symbols_with_cached_prices": sorted(s for s, row in coverage.items() if row["price_rows"]),
        "parameters": model, **extra,
    }
    trials.append({"config_hash": configuration_hash(metadata), "metadata": metadata, "metrics": metrics})


def strategy_for(label, top, all_symbols, funding):
    if label in NEUTRAL:
        return NeutralFactor(*NEUTRAL[label], funding)
    return DynamicCovariance(top if label == REFERENCE else all_symbols)


def params_for(label, top, symbols):
    if label in NEUTRAL:
        kind, target = NEUTRAL[label]
        return {"factor": kind, "annual_target": target, "ema_span": 18, "weight_deadband": 0.02}
    return {"annual_target": 0.25, "covariance_bars": 90, "diagonal_shrinkage": 0.30,
            "universe": list(top if label == REFERENCE else symbols), "extra_rebalance_band": BANDS.get(label, 0.0)}


def _trade_exposure(result, era):
    rows = result.snapshots.set_index("timestamp").loc[era.start:era.end]
    return {"mean_abs_held_net_weight": float(rows["net_exposure"].abs().mean()),
            "max_abs_held_net_weight": float(rows["net_exposure"].abs().max())}


def _run_grid(prices, funding, coverage, spec, era, top, symbols, windows, work):
    costs = _cost_cases({**spec, "costs": spec["costs"].model_copy(update={"funding_rate_8h_default": 0.0})})
    rows, combos, trials = {}, {}, []
    references, daily_reference = {}, None
    for label in CONFIGS:
        rows[label] = {}
        for name, cost in costs.items():
            model = strategy_for(label, top, symbols, funding)
            risk = risk_config(spec["risk"], label)
            result, audit = replay(prices, funding, spec, era, work, model, risk, cost)
            if label == REFERENCE:
                references[name] = audit
                if name == "taker_1x":
                    daily_reference = audit.bars["equity"].resample("1D").last().pct_change(
                        fill_method=None,
                    ).fillna(audit.bars["equity"].resample("1D").last().iloc[0] / audit.initial_equity - 1)
            measures = {window: {**audit.summary(start, end),
                                 "correlation_vs_s2d": correlations(references[name], audit, start, end)}
                        for window, (start, end) in windows.items()}
            measures["Full"].update(_trade_exposure(result, era))
            if isinstance(model, NeutralFactor):
                measures["Full"]["target_constraints"] = {
                    "max_abs_dollar_weight": model.max_abs_target_net,
                    "max_abs_estimated_btc_beta": model.max_abs_target_beta if model.kind == 2 else None,
                }
            rows[label][name] = measures
            add_trial(trials, era, coverage, label, name, params_for(label, top, symbols), risk, cost, measures["Full"])
    for neutral in NEUTRAL:
        for share in (0.70, 0.50):
            label = f"COMBO-{neutral}-{int(share*100)}-{100-int(share*100)}"
            combos[label] = {}
            for name, cost in costs.items():
                model = Combined(DynamicCovariance(top), strategy_for(neutral, top, symbols, funding),
                                 share, spec["risk"].rebalance_every_n_bars)
                risk = risk_config(spec["risk"], label)
                _, audit = replay(prices, funding, spec, era, work, model, risk, cost)
                metrics = {window: audit.summary(start, end) for window, (start, end) in windows.items()}
                changes = pd.DataFrame(model.cancellations, columns=["ts", "isolated_l1", "net_l1"]).set_index("ts")
                for window, (start, end) in windows.items():
                    sums = changes.loc[start:end].sum()
                    raw, net = float(sums["isolated_l1"]), float(sums["net_l1"])
                    metrics[window]["cancelled_target_turnover_pct"] = 100 * (1 - net / raw) if raw else None
                    metrics[window]["correlation_vs_s2d"] = correlations(references[name], audit, start, end)
                combos[label][name] = metrics
                add_trial(trials, era, coverage, label, name, {"core_share": share, "neutral": neutral,
                          **params_for(neutral, top, symbols)}, risk, cost, metrics["Full"])
    return rows, combos, trials, costs["taker_1x"], daily_reference


def _physical(prices, funding, coverage, spec, era, top, symbols, work, rules, cost, benchmark, trials):
    missing = sorted(set(prices) - rules.keys())
    if missing:
        return {"missing_rules": missing, "results": {}, "first_advantage_usd": {}}
    rows = {}
    for capital in CAPITALS:
        rows[str(capital)] = {}
        for label in (REFERENCE, "S3-A0", *BANDS):
            risk = risk_config(spec["risk"], label, capital=capital, physical=True)
            broker = ExchangeMinimumBroker(cost, rules, dynamic=True, use_l2=False)
            result, audit = replay(prices, funding, spec, era, work, strategy_for(label, top, symbols, funding),
                                   risk, cost, broker)
            metrics = {**_execution_metrics(result, broker, capital, benchmark), **audit.summary(era.start, era.end)}
            rows[str(capital)][label] = metrics
            add_trial(trials, era, coverage, label, "taker_1x", params_for(label, top, symbols),
                      risk, cost, metrics, execution_mode="mode_a_per_symbol_min", capital_usd=capital)
    advantages = {}
    for label in ("S3-A0", *BANDS):
        advantages[label] = next((amount for amount in CAPITALS
                                  if beats(rows[str(amount)][label], rows[str(amount)][REFERENCE])), None)
    return {"missing_rules": [], "results": rows, "first_advantage_usd": advantages}


def beats(candidate, reference):
    return candidate["return_pct"] > reference["return_pct"] and candidate["sharpe"] > reference["sharpe"]


def _run_era(key, era, top, symbols, spec, data, rules):
    prices, funding, coverage = load_era(data, era, symbols)
    windows = {"Full": (era.start, era.end)} if key == "A" else {
        label: HIST_WINDOWS[label] for label in ("Full", BEAR, CHOP)
    }
    with TemporaryDirectory() as temp:
        work = Path(temp)
        rows, combos, trials, cost, benchmark = _run_grid(
            prices, funding, coverage, spec, era, top, symbols, windows, work,
        )
        physical = _physical(prices, funding, coverage, spec, era, top, symbols, work, rules, cost, benchmark, trials
                             ) if key == "A" else None
    return {"window": [era.start.isoformat(), era.end.isoformat()], "coverage": coverage, "standalone": rows,
            "combinations": combos, "physical": physical, "trial_records": trials}


def score(eras):
    cards = {}
    for label in CONFIGS[1:]:
        results = {e: data["standalone"][label] for e, data in eras.items()}
        checks = {
            "observed_funding_evidence_in_both_eras": all(
                cases["taker_1x"]["Full"]["observed_held_settlements"] > 0 for cases in results.values()
            ),
            "positive_2x_both_eras": all(cases["taker_2x"]["Full"]["sharpe"] > 0 for cases in results.values()),
        }
        if label.startswith("S3-A"):
            checks["beats_s2d_both_eras_1x"] = all(
                beats(cases["taker_1x"]["Full"], eras[e]["standalone"][REFERENCE]["taker_1x"]["Full"])
                for e, cases in results.items()
            )
            if label in BANDS:
                checks["lowers_turnover_both_eras"] = all(
                    cases["taker_1x"]["Full"]["ann_turnover_x"] < eras[e]["standalone"]["S3-A0"]["taker_1x"]["Full"]["ann_turnover_x"]
                    for e, cases in results.items()
                )
        else:
            corrs = [case["taker_1x"]["Full"]["correlation_vs_s2d"]["daily"]["full"]["correlation"]
                     for case in results.values()]
            checks["abs_daily_correlation_le_035"] = all(value is not None and abs(value) <= 0.35 for value in corrs)
            checks["same_combo_beats_s2d_both_eras_1x"] = any(
                all(beats(era["combinations"][combo]["taker_1x"]["Full"],
                          era["standalone"][REFERENCE]["taker_1x"]["Full"]) for era in eras.values())
                for combo in eras["A"]["combinations"] if combo.startswith(f"COMBO-{label}-")
            )
        cards[label] = {**checks, "status": "PASS" if all(checks.values()) else "FAIL"}
    return cards


def main(root: Path = Path(".")):
    specs, secondary = frozen_specs(root / "configs/universe.yaml")
    spec = specs[CANDIDATE]
    top = tuple(spec["symbols"])
    universe = top + secondary
    rules = public_rules(universe)
    print(f"QC-026 BingX execution metadata: {len(rules)}/{len(universe)}", flush=True)
    eras = {}
    with ProcessPoolExecutor(max_workers=2) as workers:
        pending = {key: workers.submit(_run_era, key, era, top, universe, spec, root / "data", rules)
                   for key, era in (("A", ERA_A), ("B", ERA_B))}
        for key, future in pending.items():
            eras[key] = future.result()
            print(f"QC-026 Era {key} complete", flush=True)
    trials = [row for era in eras.values() for row in era.pop("trial_records")]
    if len({row["config_hash"] for row in trials}) != len(trials):
        raise AssertionError("QC-026 duplicated a normalized trial")
    report = {
        "study": "QC-026", "cutoff_utc": CUTOFF.isoformat(), "universe": universe,
        "methodology": {
            "dates": "First observed candle with a left-censor flag, not an exchange listing date when cache starts later. "
                     "S2-D and C1 require 362 aligned 4H bars; C2 requires 91. "
                     "The configured 24 names are a retrospective cohort.",
            "funding": "BingX observed unmodified in Era A, Binance observed in Era B. "
                       "Missing 8H settlements have zero cashflow and are counted, never filled with a proxy. "
                       "C1 assigns the neutral carry score to missing signals. Only prior settled rates enter the factor.",
            "signals": "C1 70% ranked frozen 1A trend, 30% ranked negative last-24h funding. C2 fits a 90-bar BTC regression "
                       "and ranks the last 36 residuals (80%) and lower total volatility (20%). Both apply 18-bar EMA to "
                       "scores before projection, use a 2pp order band and target zero dollar exposure. C2 also projects "
                       "out estimated BTC beta. Current-mark held exposure may drift with gaps, risk and partial execution.",
            "band": "A1 adds 1.5pp or 2.5pp to the frozen 6pp S2-D order band. A0 and baseline use the same caps and band.",
            "correlation": "Measured on common 4H and UTC daily returns. Drawdown subsample uses the reference below its "
                           "running peak. No correlation is reported for insufficient samples or constant returns.",
            "combination": "One account, 12-name S2-D weights refresh every six bars. The neutral sleeve refreshes every 4H. "
                           "Weight changes net before orders; cancellation is measured on target changes before execution.",
            "physical": "Era A only. Current public BingX contract step/minimums and mode_a; historical price replay with "
                        "the same taker costs. This tests lot and minimum constraints, with no historical order-book depth.",
            "gates": "Observed held funding and positive Taker 2x Sharpe in both eras. A must beat reference return and Sharpe at 1x in both eras; "
                     "A1 must also lower turnover in both. C must have absolute daily correlation <=0.35 in both eras "
                     "and one common netted allocation must beat reference return and Sharpe at 1x in both.",
        },
        "rules": rules, "eras": eras, "scorecard": score(eras), "trial_records": trials,
    }
    reports = root / "reports"
    _json_file(reports / "wave3_universe24.json", report)
    (reports / "wave3_universe24.md").write_text(render(report), encoding="utf-8")
    print(json.dumps(report["scorecard"], ensure_ascii=True), flush=True)


def render(report):
    lines = ["# QC-026 Wave-3 universe and neutral sleeves", "", f"Hard cutoff {report['cutoff_utc']}", "",
             *["- " + value for value in report["methodology"].values()]]
    for era, data in report["eras"].items():
        lines.extend(["", f"## Era {era}", "", "### Data coverage", ""])
        lines.extend(_table(["Symbol", "First observed UTC", "Left censored", "Earliest 362 bars", "4H seen/window",
                             "4H missing since first seen", "8H observed", "8H missing since first seen"], [
            [s, r["first_observed_4h_utc"], r["listing_left_censored"], r["earliest_possible_362_bar_entry_utc"],
             f"{r['price_rows']}/{r['window_4h_bars']}", r["missing_4h_after_first_seen"],
             r["observed_8h_rows"], r["missing_8h_after_first_seen"]] for s, r in data["coverage"].items()
        ]))
        lines.extend(["", "### Results and accounting", ""])
        fields = ("return_pct", "sharpe", "max_drawdown_pct", "long_price_pnl_usd", "short_price_pnl_usd",
                  "funding_usd", "execution_cost_usd", "ann_turnover_x", "fallback_held_settlements")
        for label, group in (("Standalone", data["standalone"]), ("Single-account netted", data["combinations"])):
            lines.extend(["", f"#### {label}", ""])
            lines.extend(_table(["Model", "Cost", "Window", "Return %", "Sharpe", "MaxDD %", "Long $", "Short $",
                                 "Funding $", "Cost $", "Turnover x", "Missing funding", "4H corr", "Daily corr",
                                 "4H drawdown corr", "Daily drawdown corr", "Cancelled target %"], [
                [name, cost, window, *(r[k] for k in fields),
                 *(r["correlation_vs_s2d"][period][mask]["correlation"] for mask in ("full", "reference_drawdown")
                   for period in ("4h", "daily")), r.get("cancelled_target_turnover_pct")]
                for name, cases in group.items() for cost, slices in cases.items() for window, r in slices.items()
            ]))
        if physical := data["physical"]:
            lines.extend(["", "### Mode A physical execution", ""])
            if physical["missing_rules"]:
                lines.append("Missing verified rules: " + ", ".join(physical["missing_rules"]))
            else:
                lines.extend(_table(["Capital USD", "Model", "Return %", "Sharpe", "Skipped %", "Fills"], [
                    [capital, model, row["return_pct"], row["sharpe"], row["total_skipped_pct"], row["fills"]]
                    for capital, models in physical["results"].items() for model, row in models.items()
                ]))
                lines.extend(["", "First tested capital beating both reference return and Sharpe:",
                              *[f"- {label} · {amount if amount is not None else 'none'}"
                                for label, amount in physical["first_advantage_usd"].items()]])
    lines.extend(["", "## PASS / FAIL", ""])
    lines.extend(f"- {label} **{row['status']}** · " + ", ".join(f"{k}={v}" for k, v in row.items() if k != "status")
                 for label, row in report["scorecard"].items())
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
