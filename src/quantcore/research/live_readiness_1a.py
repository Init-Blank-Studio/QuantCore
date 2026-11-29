"""QC-012 preregistered historical, robustness and execution stress diagnostics."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from decimal import Decimal, ROUND_DOWN
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import ccxt
import pandas as pd
import pyarrow.parquet as pq
import yaml

from quantcore.core.types import OrderSide
from quantcore.data.store import ParquetStore, validate_ohlcv
from quantcore.engine.runner import PortfolioEngine
from quantcore.execution.simulated import SimulatedBroker
from quantcore.research.validate_1a import (
    BAR, BTC, CANDIDATE, FINGERPRINT, _benchmarks, _performance, _sharpe,
    assert_no_warmup_fills, attribute_engine_run, frozen_specs,
)
from quantcore.risk.manager import RiskManager
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy

HIST_START = pd.Timestamp("2020-02-15", tz="UTC")
HIST_TRADE = pd.Timestamp("2020-08-01", tz="UTC")
HIST_END = pd.Timestamp("2023-06-30T23:59:59Z")
IS_WARMUP = pd.Timestamp("2023-01-01", tz="UTC")
IS_START = pd.Timestamp("2023-07-01", tz="UTC")
IS_HARD_CUTOFF = pd.Timestamp("2025-05-31T23:59:59Z")
IS_END = IS_HARD_CUTOFF
FULL_END = pd.Timestamp("2026-11-28T23:59:59Z")
HIST_WINDOWS = {
    "Full": (HIST_TRADE, HIST_END),
    "2021 Bull": (HIST_TRADE, pd.Timestamp("2021-12-31T23:59:59Z")),
    "2022 Nuclear Bear": (pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2022-12-31T23:59:59Z")),
    "2023 H1 Chop": (pd.Timestamp("2023-01-01", tz="UTC"), HIST_END),
}
TOP6 = tuple(f"{base}/USDT:USDT" for base in ("BTC", "ETH", "SOL", "BNB", "XRP", "DOGE"))
LOOKBACKS = {0.75: (9, 27, 54, 126, 270), 1.0: (12, 36, 72, 168, 360), 1.25: (15, 45, 90, 210, 450)}
CAPITALS = (200, 500, 1000)
MICROSTRUCTURE_FILE = "bingx_live_microstructure_1a.json"
MAINTENANCE = 0.02
MS = pd.Timedelta(milliseconds=1)


def _registered_config(universe_path, freeze_path):
    specs, _ = frozen_specs(universe_path)
    entries = yaml.safe_load(freeze_path.read_text(encoding="utf-8"))["one_shot_evaluations"]
    registered = next((entry for entry in entries if entry["id"] == "QC-012"), {})
    if registered.get("config_fingerprint") != FINGERPRINT:
        raise ValueError("QC-012 preregistered fingerprint mismatch")
    historical = tuple(registered["historical_2020_universe"])
    if len(historical) != 11 or len(set(historical)) != 11 or BTC not in historical:
        raise ValueError("QC-012 requires 11 distinct preregistered Binance historical contracts including BTC")
    return specs[CANDIDATE], historical


def _public_retry(call, *args, **kwargs):
    for attempt in range(4):
        try:
            return call(*args, **kwargs)
        except ccxt.NetworkError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def _historical_pages(fetch, timestamp, start, end, step, limit, page_cap=100):
    cursor, end_ms = start.value // 1_000_000, end.value // 1_000_000
    width = int(step / MS) * limit
    rows = {}
    for _ in range(page_cap):
        if cursor > end_ms:
            return dict(sorted(rows.items()))
        stop = min(end_ms, cursor + width - 1)
        page = _public_retry(fetch, cursor, stop, limit)
        if not page:
            cursor = stop + 1
            continue
        usable = {timestamp(row): row for row in page if cursor <= timestamp(row) <= stop}
        if not usable:
            raise RuntimeError("Binance history pagination did not advance within the requested window")
        rows.update(usable)
        cursor = max(usable) + 1
        if stop == end_ms and len(page) < limit:
            return dict(sorted(rows.items()))
    if cursor <= end_ms:
        raise RuntimeError("Binance history exceeded its page cap")
    return dict(sorted(rows.items()))


def download_binance_history(symbols, root: Path) -> None:
    """Download only public USD-M data into a separate ParquetStore."""
    store = ParquetStore(root)
    exchange = ccxt.binanceusdm({"enableRateLimit": True})
    for symbol in symbols:
        candles = _historical_pages(
            lambda start, stop, limit: exchange.fetch_ohlcv(
                symbol, "4h", since=start, limit=limit, params={"endTime": stop},
            ),
            lambda row: int(row[0]), HIST_START, HIST_END, BAR, 1000,
        )
        rates = _historical_pages(
            lambda start, stop, limit: exchange.fetch_funding_rate_history(
                symbol, since=start, limit=limit, params={"endTime": stop},
            ),
            lambda row: int(row["timestamp"]), HIST_START, HIST_END, pd.Timedelta(hours=8), 1000,
        )
        candle_frame = pd.DataFrame(
            list(candles.values()), columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        candle_frame["timestamp"] = pd.to_datetime(candle_frame["timestamp"], unit="ms", utc=True)
        funding = pd.DataFrame({
            "timestamp": pd.to_datetime(list(rates), unit="ms", utc=True).floor("s"),
            "funding_rate": [float(row["fundingRate"]) for row in rates.values()],
        })
        funding = funding[funding["timestamp"] == funding["timestamp"].dt.floor("8h")]
        if candle_frame.empty or funding.empty:
            raise ValueError(f"Binance history is missing 4H candles or 8H settlements for {symbol}")
        store.save_ohlcv("binance", symbol, "4h", candle_frame)
        store.save_funding("binance", symbol, funding)


def _read_parquet(path, first, end):
    return pq.read_table(path, filters=[
        ("timestamp", ">=", first.to_pydatetime()),
        ("timestamp", "<=", end.to_pydatetime()),
    ]).to_pandas()


def _bounded_frames(panel, first, end):
    clean = {}
    for symbol, frame in panel.items():
        frame = frame.copy()
        stamps = pd.to_datetime(frame["timestamp"], utc=True)
        if stamps.isna().any() or not stamps.between(first, end).all() or stamps.duplicated().any():
            raise ValueError(f"{symbol}: observation outside the requested window or duplicate timestamp")
        frame["timestamp"] = stamps
        clean[symbol] = frame.sort_values("timestamp").reset_index(drop=True)
    return clean


def _load_panel(store, venue, symbols, first, start, end, *, warmup_bars, allow_late_warmup=False):
    price_paths = {symbol: store.ohlcv_path(venue, symbol, "4h") for symbol in symbols}
    funding_paths = {symbol: store.funding_path(venue, symbol) for symbol in symbols}
    panel = _bounded_frames({s: _read_parquet(p, first, end) for s, p in price_paths.items()}, first, end)
    funding = _bounded_frames({
        s: _read_parquet(p, first, end) for s, p in funding_paths.items() if p.is_file()
    }, first, end)
    for symbol, frame in panel.items():
        validate_ohlcv(frame, "4h")
        stamps = pd.DatetimeIndex(frame["timestamp"])
        warmup = pd.date_range(start - warmup_bars * BAR, start - BAR, freq=BAR)
        if allow_late_warmup and len(stamps):
            warmup = warmup[warmup >= stamps[0]]
        if (not stamps.equals(stamps.floor("4h")) or start not in stamps or end.floor("4h") not in stamps
                or len(warmup.difference(stamps))):
            raise ValueError(f"{venue} {symbol}: incomplete study endpoints or {warmup_bars}-bar warmup")
    for symbol, frame in funding.items():
        if not frame["funding_rate"].map(math.isfinite).all():
            raise ValueError(f"{venue} {symbol}: non-finite funding rate")
    return panel, funding


def _g2_inputs(panel, funding):
    if not IS_WARMUP <= IS_START <= IS_END <= IS_HARD_CUTOFF:
        raise ValueError("G2 requested dates exceed the frozen in-sample cutoff")
    return _bounded_frames(panel, IS_WARMUP, IS_END), _bounded_frames(funding, IS_WARMUP, IS_END)


def _run(panel, funding, spec, costs, start, end, work, *, strategy=None, risk=None, engine_type=PortfolioEngine, broker=None):
    engine = engine_type(
        run_id=spec["id"], strategy=strategy or MultiSpeedTSMOMStrategy(), risk_config=risk or spec["risk"],
        broker=broker or SimulatedBroker(costs), is_swap=True, workspace_root=work,
        default_funding_rate_8h=costs.funding_rate_8h_default,
    )
    result = engine.run_backtest(
        panel, start_utc=start.isoformat(), end_utc=end.isoformat(),
        funding_data=funding, fresh_opens_only=True,
    )
    assert_no_warmup_fills(result.ledger.fills, start)
    return result, engine


def _daily_equity(result, initial):
    equity = result.snapshots.set_index("timestamp")["equity_usd"]
    daily = equity.resample("1D").last().dropna()
    return equity, daily / daily.shift(1, fill_value=initial) - 1


def _cost_cases(spec):
    base = spec["costs"]
    return {"taker_1x": base, "taker_2x": base.model_copy(update={"cost_multiplier": 2.0})}


class _DelayedRisk(RiskManager):
    def is_rebalance_bar(self):
        return self.bar_counter >= 2 and (self.bar_counter - 2) % self.config.rebalance_every_n_bars == 0


class DelayedEngine(PortfolioEngine):
    """Shift regular targets and their execution gate one bar; emergency orders stay immediate."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.risk_manager = _DelayedRisk(self.risk_manager.config, workspace_root=kwargs["workspace_root"])
        self._older_targets = {}

    def step_bar(self, **kwargs):
        newly_available = self.pending_targets
        active_targets = self._older_targets or dict.fromkeys(newly_available, 0.0)
        self._older_targets = newly_available
        self.pending_targets = active_targets
        snapshot = super().step_bar(**kwargs)
        if self.pending_targets is active_targets:
            self.pending_targets = newly_available
        return snapshot


def _g1(panel, funding, spec, workspace):
    cases = {}
    for name, costs in _cost_cases(spec).items():
        result, engine = _run(panel, funding, spec, costs, HIST_TRADE, HIST_END, workspace)
        evaluated = attribute_engine_run(result, engine, panel, funding, spec, costs, HIST_TRADE)
        cases[name] = {window: evaluated.summary(first, last) for window, (first, last) in HIST_WINDOWS.items()}
        if name == "taker_1x":
            audited = result
    return {
        "cases": cases,
        "benchmarks": {
            "benchmark_btc_bh": _benchmarks({BTC: panel[BTC]}, HIST_TRADE, HIST_WINDOWS),
            "benchmark_hist11_ew": _benchmarks(panel, HIST_TRADE, HIST_WINDOWS),
        },
    }, audited


def _g2(panel, funding, spec, workspace):
    panel, funding = _g2_inputs(panel, funding)
    cases = _cost_cases(spec)
    capital = spec["risk"].initial_capital_usd
    grid = []
    regular = {}
    for scale, deadband, cadence in product(LOOKBACKS, (0.04, 0.06, 0.08), (4, 6, 12)):
        risk = spec["risk"].model_copy(update={
            "rebalance_deadband_weight": deadband, "rebalance_every_n_bars": cadence,
        })
        row = {"lookback_scale": scale, "lookbacks": list(LOOKBACKS[scale]), "deadband": deadband, "cadence_bars": cadence}
        for case, costs in cases.items():
            strategy = MultiSpeedTSMOMStrategy()
            strategy.lookbacks = LOOKBACKS[scale]
            strategy.backtest_history_bars = max(strategy.lookbacks) + 2
            result, _ = _run(panel, funding, spec, costs, IS_START, IS_END, workspace, strategy=strategy, risk=risk)
            equity, daily = _daily_equity(result, capital)
            row[case] = _sharpe(daily)
            if (scale, deadband, cadence) == (1.0, spec["risk"].rebalance_deadband_weight, spec["risk"].rebalance_every_n_bars):
                regular[case] = _performance(daily, equity, capital)
        grid.append(row)
    delayed = {}
    for case, costs in cases.items():
        result, _ = _run(panel, funding, spec, costs, IS_START, IS_END, workspace, engine_type=DelayedEngine)
        equity, daily = _daily_equity(result, capital)
        delayed[case] = _performance(daily, equity, capital)
    distribution = {}
    for case in cases:
        values = pd.Series([row[case] for row in grid])
        distribution[case] = {
            "min": float(values.min()), "median": float(values.median()), "max": float(values.max()),
            "positive_pct": 100 * float((values > 0).mean()),
        }
    return {"grid": grid, "distribution": distribution, "lag": {"0_bar": regular, "1_bar": delayed}}


def worst_wick(cash, positions, candles, peak_equity):
    """Use post-fill quantities at simultaneous adverse wick marks."""
    if any(symbol not in candles for symbol in positions):
        return None
    worst_marks = {
        symbol: candles[symbol][1] if qty > 0 else candles[symbol][2]
        for symbol, qty in positions.items()
    }
    opening_equity = cash + sum(qty * candles[symbol][0] for symbol, qty in positions.items())
    peak = max(peak_equity, opening_equity)
    equity = cash + sum(qty * worst_marks[symbol] for symbol, qty in positions.items())
    gross = sum(abs(qty) * worst_marks[symbol] for symbol, qty in positions.items())
    margin = equity / gross if gross else None
    return {
        "worst_intraday_equity_usd": equity,
        "worst_intraday_dd_pct": 100 * max(0.0, 1 - equity / peak) if peak > 0 else None,
        "gross_notional_usd": gross,
        "min_margin_ratio": margin,
        "liquidation": margin is not None and margin <= MAINTENANCE,
    }


def _wick_audit(result, panel, initial):
    prices = {
        symbol: {ts: (opening, low, high) for ts, opening, low, high in
                 frame[["timestamp", "open", "low", "high"]].itertuples(index=False, name=None)}
        for symbol, frame in panel.items()
    }
    peak = initial
    missing = exposed = liquidations = 0
    rows = []
    for snap in result.ledger.snapshots:
        ts = pd.Timestamp(snap.timestamp)
        candles = {s: prices[s][ts] for s in snap.positions if ts in prices[s]}
        wick = worst_wick(snap.cash_usd, snap.positions, candles, peak)
        if snap.positions:
            if wick is None:
                missing += 1
            else:
                exposed += 1
                liquidations += wick["liquidation"]
                rows.append({"timestamp_utc": ts.isoformat(), **wick})
        peak = max(peak, snap.equity_usd)
    ranked = sorted(rows, key=lambda row: (row["min_margin_ratio"], row["timestamp_utc"]))
    drawdowns = [row["worst_intraday_dd_pct"] for row in rows if row["worst_intraday_dd_pct"] is not None]
    return {
        "audited_position_bars": exposed, "missing_position_bars": missing,
        "simulated_liquidation_count": liquidations,
        "min_margin_ratio": ranked[0]["min_margin_ratio"] if ranked else None,
        "worst_intraday_dd_pct": max(drawdowns, default=None),
        "worst_wicks": ranked[:5],
    }


def _g3(historical, history, modern, spec):
    capital = spec["risk"].initial_capital_usd
    audits = {
        "binance_historical": _wick_audit(historical, history, capital),
        "bingx_modern": _wick_audit(modern[0], modern[1], capital),
    }
    extremes = sorted(
        ({**row, "segment": segment} for segment, audit in audits.items() for row in audit["worst_wicks"]),
        key=lambda row: (row["min_margin_ratio"], row["timestamp_utc"]),
    )
    return {
        "maintenance_margin_ratio": MAINTENANCE,
        "segments": audits,
        "simulated_liquidation_count": sum(a["simulated_liquidation_count"] for a in audits.values()),
        "missing_position_bars": sum(a["missing_position_bars"] for a in audits.values()),
        "min_margin_ratio": extremes[0]["min_margin_ratio"] if extremes else None,
        "worst_intraday_dd_pct": max(
            (a["worst_intraday_dd_pct"] for a in audits.values() if a["worst_intraday_dd_pct"] is not None),
            default=None,
        ),
        "worst_wicks": extremes[:5],
    }


def _l2_impact(levels, mid, notional, side):
    """Return full slippage from mid in bps, including half-spread; None for insufficient depth."""
    remaining = notional / mid
    total = 0.0
    for price, available in levels[:5]:
        quantity = min(remaining, available)
        total += quantity * price
        remaining -= quantity
        if remaining <= 1e-12 * notional / mid:
            direction = 1 if side == "buy" else -1
            return max(0.0, direction * (total / notional - 1) * 10_000)
    return None


def probe_bingx_microstructure(symbols):
    exchange = ccxt.bingx({"enableRateLimit": True, "options": {"defaultType": "swap"}})
    markets = _public_retry(exchange.load_markets)
    tickers = _public_retry(exchange.fetch_tickers, list(symbols))
    output = {}
    for symbol in symbols:
        market = markets[symbol]
        if not market.get("linear") or exchange.precisionMode != ccxt.TICK_SIZE:
            raise ValueError(f"{symbol}: expected a linear perpetual with explicit CCXT tick-size precision")
        info = market.get("info", {})
        contract = float(market["contractSize"])
        raw_step = float(info.get("stepSize") or market["precision"]["amount"])
        raw_min = float(market["limits"]["amount"]["min"])
        raw_cost = market["limits"]["cost"].get("min")
        minimum_cost = float(raw_cost) if raw_cost is not None else None
        if (not all(math.isfinite(x) and x > 0 for x in (contract, raw_step, raw_min))
                or minimum_cost is not None and (not math.isfinite(minimum_cost) or minimum_cost < 0)):
            raise ValueError(f"{symbol}: missing or invalid BingX amount constraints")
        book = _public_retry(exchange.fetch_order_book, symbol, limit=20)
        bids = [[float(level[0]), float(level[1]) * contract] for level in book["bids"][:5]]
        asks = [[float(level[0]), float(level[1]) * contract] for level in book["asks"][:5]]
        if (not bids or not asks or bids[0][0] > asks[0][0]
                or any(not math.isfinite(v) or v <= 0 for levels in (bids, asks) for pair in levels for v in pair)):
            raise ValueError(f"{symbol}: unusable BingX L2 snapshot")
        mid = (bids[0][0] + asks[0][0]) / 2
        half_spread = (asks[0][0] - bids[0][0]) / (2 * mid) * 10_000
        impacts = {}
        for amount in (100, 300):
            impacts[str(amount)] = {}
            for side, levels in (("buy", asks), ("sell", bids)):
                impact = _l2_impact(levels, mid, amount, side)
                impacts[str(amount)][side] = {
                    "slippage_bps": impact,
                    "depth_only_bps": max(0.0, impact - half_spread) if impact is not None else None,
                }
        min_base = float(Decimal(str(raw_min)) * Decimal(str(contract)))
        step_base = float(Decimal(str(raw_step)) * Decimal(str(contract)))
        output[symbol] = {
            "book_timestamp_ms": book.get("timestamp"), "mid": mid, "contract_size": contract,
            "min_amt_contracts": raw_min, "step_size_contracts": raw_step,
            "min_amt": min_base, "step_size": step_base,
            "min_cost_usd": minimum_cost, "eff_min_notional_usd": max(minimum_cost or 0, min_base * mid),
            "half_spread_bps": half_spread, "l2_impact_bps": impacts,
            "bids_base": bids, "asks_base": asks, "ticker_last": (tickers.get(symbol) or {}).get("last"),
        }
    return {"captured_at_utc": pd.Timestamp.now(tz="UTC").isoformat(), "quantity_units": "base_asset", "symbols": output}


def quantize_order(qty, price, rules, strategy_min):
    """Round down in base units and reject orders below either venue or strategy minimum."""
    quantity = Decimal(str(qty))
    step = Decimal(str(rules["step_size"]))
    opening = Decimal(str(price))
    if step <= 0 or quantity < 0 or opening <= 0:
        raise ValueError("Amount step, price, or requested quantity is invalid")
    strategy_floor = Decimal(str(strategy_min))
    venue_floor = Decimal(str(max(rules["min_cost_usd"] or 0, rules["eff_min_notional_usd"])))
    amount_floor = Decimal(str(rules["min_amt"]))
    rounded = (quantity / step).to_integral_value(rounding=ROUND_DOWN) * step
    if quantity * opening < strategy_floor:
        return 0.0, "strategy_min_notional"
    if not rounded or rounded < amount_floor or rounded * opening < venue_floor:
        return 0.0, "venue_min_or_step"
    if rounded * opening < strategy_floor:
        return 0.0, "strategy_min_after_rounding"
    return float(rounded), None


class LotSizeBroker(SimulatedBroker):
    def __init__(self, costs, rules, minimum, *, use_l2):
        super().__init__(costs)
        self.rules = rules
        self.minimum = minimum
        self.use_l2 = use_l2
        self.attempts = []
        self.slippage_dollars = 0.0
        self.executed_notional = 0.0

    def _prepare_order(self, intent, execution_price):
        return quantize_order(intent.qty, execution_price, self.rules[intent.symbol], self.minimum)

    def submit_order(self, intent, ledger, execution_price):
        quantity, reason = self._prepare_order(intent, execution_price)
        costs = self.costs
        if reason is None and self.use_l2:
            rules = self.rules[intent.symbol]
            side = intent.side.value
            levels = rules["asks_base"] if intent.side == OrderSide.BUY else rules["bids_base"]
            bps = _l2_impact(levels, rules["mid"], quantity * execution_price, side)
            if bps is None:
                reason = "insufficient_l2_depth"
            else:
                self.costs = costs.model_copy(update={"slippage_bps": bps / costs.cost_multiplier})
        self.attempts.append({
            "timestamp": intent.timestamp, "symbol": intent.symbol, "reason": reason,
            "weight_delta_usd": (intent.qty - (quantity if reason is None else 0)) * execution_price,
        })
        if reason is not None:
            return None
        try:
            fill = super().submit_order(intent.model_copy(update={"qty": quantity}), ledger, execution_price)
        finally:
            self.costs = costs
        if fill is not None:
            self.slippage_dollars += quantity * abs(fill.fill_price - execution_price)
            self.executed_notional += quantity * execution_price
        return fill


def _g4_case(panel, funding, spec, costs, workspace, capital, benchmark, rules, use_l2):
    original_risk = spec["risk"]
    minimum = original_risk.min_order_notional_usd
    # Evaluate all otherwise eligible intents at the broker to count the min-notional skips.
    risk = original_risk.model_copy(update={"initial_capital_usd": capital, "min_order_notional_usd": 0})
    broker = LotSizeBroker(costs, rules, minimum, use_l2=use_l2)
    result, _ = _run(panel, funding, spec, costs, IS_START, IS_END, workspace, risk=risk, broker=broker)
    equity, daily = _daily_equity(result, capital)
    reasons = defaultdict(int)
    deviations = defaultdict(list)
    for attempt in broker.attempts:
        reason = attempt["reason"]
        if reason is not None:
            reasons[reason] += 1
        if reason != "strategy_min_notional":
            ts = pd.Timestamp(attempt["timestamp"])
            if equity.at[ts] > 0:
                deviations[attempt["symbol"]].append(100 * attempt["weight_delta_usd"] / equity.at[ts])
    sides = {fill.side for fill in result.ledger.fills}
    attempts = len(broker.attempts)
    venue_blocked = sum(value for name, value in reasons.items() if name != "strategy_min_notional")
    tracking = (daily - benchmark).dropna()
    equity_metrics = _performance(daily, equity, capital)
    return {
        "return_pct": equity_metrics["return_pct"], "sharpe": equity_metrics["sharpe"],
        "tracking_error_pct_annual": float(tracking.std() * math.sqrt(365) * 100) if len(tracking) > 1 else None,
        "attempted_orders": attempts, "fills": result.fills_count, "skipped_orders_by_reason": dict(reasons),
        "skipped_orders_pct": 100 * sum(reasons.values()) / attempts if attempts else None,
        "venue_or_rounding_skips": venue_blocked,
        "mean_order_weight_deviation_pp": {
            name: sum(deviations[symbol]) / len(deviations[symbol]) if deviations[symbol] else None
            for name, symbol in (("BTC", BTC), ("ETH", "ETH/USDT:USDT"))
        },
        "execution_cost_usd": result.ledger.total_fees_usd + broker.slippage_dollars,
        "realized_slippage_bps": (10_000 * broker.slippage_dollars / broker.executed_notional
                                  if broker.executed_notional > 0 else None),
        "mechanically_executable": venue_blocked == 0 and {OrderSide.BUY, OrderSide.SELL}.issubset(sides),
    }


def _g4(panel, funding, spec, workspace, microstructure):
    costs = spec["costs"]
    results = {}
    rules = microstructure["symbols"]
    if set(panel) - rules.keys():
        raise ValueError("BingX microstructure cache does not cover the frozen Top-12")
    for name, symbols in (("Top-12", tuple(panel)), ("Top-6", TOP6)):
        data = {s: panel[s] for s in symbols}
        base_risk = spec["risk"].model_copy(update={"initial_capital_usd": 1000})
        ideal, _ = _run(data, funding, spec, costs, IS_START, IS_END, workspace, risk=base_risk)
        ideal_equity, benchmark = _daily_equity(ideal, 1000)
        rows = {}
        for capital in CAPITALS:
            rows[str(capital)] = {
                "frozen_slippage": _g4_case(data, funding, spec, costs, workspace, capital, benchmark, rules, False),
                "bingx_l2": _g4_case(data, funding, spec, costs, workspace, capital, benchmark, rules, True),
            }
        minimum = next((c for c in CAPITALS if rows[str(c)]["bingx_l2"]["mechanically_executable"]), None)
        results[name] = {
            "ideal_float_1000": _performance(benchmark, ideal_equity, 1000),
            "capital_cases": rows,
            "minimum_mechanically_executable_usd": minimum,
            "symbols_with_unreported_min_cost": [symbol for symbol in symbols if rules[symbol]["min_cost_usd"] is None],
        }
    return {
        "qualification": "至少有买卖两侧成交，且对达到策略下单门槛的委托没有交易所或取整拒绝。",
        "caveat": "单次 L2 快照静态回放，不代表历史盘口、真实成交资格或可承受跟踪误差。",
        "captured_at_utc": microstructure.get("captured_at_utc"),
        "universes": results,
        "market_rules": rules,
    }


def score_readiness(g1, g2, g3):
    cases = g1["cases"]
    costs = ("taker_1x", "taker_2x")
    g1_pass = all(cases[case]["Full"]["sharpe"] > 0 for case in costs) and (
        cases["taker_1x"]["2022 Nuclear Bear"]["short_price_pnl_usd"] > 0
    )
    g2_pass = g2["distribution"]["taker_2x"]["positive_pct"] >= 80 and all(
        g2["lag"]["1_bar"][case]["sharpe"] > 0 for case in costs
    )
    g3_status = "FAIL" if g3["simulated_liquidation_count"] else (
        "ADVISORY" if g3["missing_position_bars"] or g3["min_margin_ratio"] is None else "PASS"
    )
    return {
        "G1": {"status": "PASS" if g1_pass else "FAIL", "criterion": "历史全段两档 Sharpe > 0，且 2022 年空头价格盈亏 > 0"},
        "G2": {"status": "PASS" if g2_pass else "FAIL", "criterion": "2x 邻域正 Sharpe 占比 ≥ 80%，且延迟两档 Sharpe > 0"},
        "G3": {"status": g3_status, "criterion": "同时不利的盘中插针下，保证金率 ≤ 2% 的事件为零"},
        "G4": {"status": "ADVISORY", "criterion": "按真实步长与 L2 快照量化三档本金的执行约束"},
    }


def _cell(value):
    if value is None:
        return "—"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def _table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *["| " + " | ".join(_cell(cell) for cell in row) + " |" for row in rows],
    ]


def _readiness_markdown(report):
    g1, g2, g3, g4 = (report[key] for key in ("G1", "G2", "G3", "G4"))
    metrics = (
        ("净收益 %", "return_pct"), ("CAGR %", "cagr_pct"), ("Sharpe", "sharpe"), ("回撤 %", "max_drawdown_pct"),
        ("净盈亏 USD", "net_pnl_usd"), ("资金费 USD", "funding_usd"), ("价格盈亏 USD", "price_pnl_usd"),
        ("执行成本 USD", "execution_cost_usd"), ("多头价格 USD", "long_price_pnl_usd"),
        ("空头价格 USD", "short_price_pnl_usd"), ("实测结算", "observed_held_settlements"),
        ("费率回退结算", "fallback_held_settlements"), ("回退 %", "funding_fallback_pct"),
    )
    output = [
        "# QC-012｜冻结 1A 实盘准入体检", "", "## G1–G4 预登记准入评分卡", "",
        *[f"- **{gate} {item['status']}** · {item['criterion']}" for gate, item in report["scorecard"].items()],
        "", "## G1｜Binance USD-M 历史体制", "",
        "资金费使用历史 8H 实测值，缺口按冻结默认费率计入。基准仅按价格收益计算。",
        "",
        *_table(("成本", "窗口", *(title for title, _ in metrics)), (
            (case, window, *(row.get(key) for _, key in metrics))
            for case, slices in g1["cases"].items() for window, row in slices.items()
        )),
        "",
        *_table(("基准", "窗口", "净收益 %", "Sharpe", "最大回撤 %"), (
            (name, window, row["return_pct"], row["sharpe"], row["max_drawdown_pct"])
            for name, cases in g1["benchmarks"].items() for window, row in cases.items()
        )),
        "", "## G2｜样本内参数高原和 4H 延迟", "",
        "范围 2023-07-01 至 2025-05-31。最近上市合约达到各自历史长度要求后才开始产生信号。",
        "",
        *_table(("成本", "最小 Sharpe", "中位", "最大", "正 Sharpe %"), (
            (case, row["min"], row["median"], row["max"], row["positive_pct"])
            for case, row in g2["distribution"].items()
        )),
        "",
        *_table(("延迟", "成本", "净收益 %", "Sharpe"), (
            (lag, case, row["return_pct"], row["sharpe"])
            for lag, costs in g2["lag"].items() for case, row in costs.items()
        )),
        "",
        *_table(("周期倍数", "死区", "调仓间隔", "Taker 1x Sharpe", "Taker 2x Sharpe"), (
            (row["lookback_scale"], row["deadband"], row["cadence_bars"], row["taker_1x"], row["taker_2x"])
            for row in g2["grid"]
        )),
        "", "## G3｜盘中最坏插针审计", "",
        f"- 模拟触线次数 {g3['simulated_liquidation_count']} · 缺盘中价的持仓 bar {g3['missing_position_bars']}",
        f"- 最低保证金率（比例）{_cell(g3['min_margin_ratio'])} · 最坏盘中回撤 % {_cell(g3['worst_intraday_dd_pct'])}",
        "- 采用统一 2% 维持保证金率和同时不利的极值，未建模真实交易所梯级与强平撮合。",
        "",
        *_table(("市场段", "开盘 UTC", "最坏净值 USD", "回撤 %", "最坏名义额 USD", "保证金率（比例）"), (
            (row["segment"], row["timestamp_utc"], row["worst_intraday_equity_usd"],
             row["worst_intraday_dd_pct"], row["gross_notional_usd"], row["min_margin_ratio"])
            for row in g3["worst_wicks"]
        )),
        "", "## G4｜Top-12 / Top-6 小资金模拟", "",
        f"- 盘口采样时间 {g4['captured_at_utc']}。",
        f"- 机械可执行条件：{g4['qualification']} {g4['caveat']}",
        "- 订单权重偏差按同 bar 收盘净值归一，单位为百分点。",
        "",
        *_table(("币池", "本金", "滑点口径", "净收益 %", "Sharpe", "年化跟踪误差 %", "跳单 %",
                 "BTC 权重偏差 pp", "ETH 权重偏差 pp", "执行成本 USD", "实付滑点 bps", "机械可执行"), (
            (universe, capital, mode, row["return_pct"], row["sharpe"], row["tracking_error_pct_annual"],
             row["skipped_orders_pct"], row["mean_order_weight_deviation_pp"]["BTC"],
             row["mean_order_weight_deviation_pp"]["ETH"], row["execution_cost_usd"],
             row["realized_slippage_bps"], "是" if row["mechanically_executable"] else "否")
            for universe, details in g4["universes"].items()
            for capital, cases in details["capital_cases"].items() for mode, row in cases.items()
        )),
        "",
    ]
    for universe, details in g4["universes"].items():
        floor = details["minimum_mechanically_executable_usd"]
        ideal = details["ideal_float_1000"]
        verdict = f"{floor} USD" if floor is not None else "三档内未确认"
        output.append(f"- {universe} 测得的机械底线 **{verdict}**。理想浮点 1,000 USD 参考净收益 "
                      f"{_cell(ideal['return_pct'])}%，Sharpe {_cell(ideal['sharpe'])}。")
    output.extend(["", "盘口原始规则、100/300 USD 买卖冲击和跳单分类见 JSON。", ""])
    return "\n".join(output)


def _json_file(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with TemporaryDirectory(dir=path.parent, prefix=".qc012-") as pending:
        temporary = Path(pending) / path.name
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(path)


def run_live_readiness_1a(
    *,
    download_history: bool = False,
    probe_bingx_live: bool = False,
    universe_path: Path = Path("configs/universe.yaml"),
    freeze_path: Path = Path("configs/research_freeze.yaml"),
    data_dir: Path = Path("data"),
    report_dir: Path = Path("reports"),
    microstructure: dict[str, Any] | None = None,
) -> dict:
    """Default to frozen local caches; public network access requires explicit flags."""
    spec, historical = _registered_config(universe_path, freeze_path)
    _g2_inputs({}, {})  # Check dates before materializing any BingX IS data.
    top = tuple(spec["symbols"])
    hist_root = data_dir / "binance_hist"
    if download_history:
        download_binance_history(historical, hist_root)
    if probe_bingx_live:
        microstructure = probe_bingx_microstructure(top)
        _json_file(report_dir / MICROSTRUCTURE_FILE, microstructure)
    elif microstructure is None:
        snapshot_path = report_dir / MICROSTRUCTURE_FILE
        if not snapshot_path.is_file():
            raise FileNotFoundError(f"Missing BingX microstructure cache {snapshot_path}; use --probe-bingx-live")
        microstructure = json.loads(snapshot_path.read_text(encoding="utf-8"))

    history, hist_funding = _load_panel(
        ParquetStore(hist_root), "binance", historical, HIST_START, HIST_TRADE, HIST_END, warmup_bars=362,
    )
    absent_rates = [s for s in historical if s not in hist_funding or not hist_funding[s]["timestamp"]
                    .between(HIST_TRADE, HIST_END).any()]
    if absent_rates:
        raise ValueError(f"Historical Binance settlement cache missing for {absent_rates}")

    bingx = ParquetStore(data_dir)
    sample, sample_funding = _load_panel(
        bingx, "bingx", top, IS_WARMUP, IS_START, IS_END, warmup_bars=452, allow_late_warmup=True,
    )
    with TemporaryDirectory() as directory:
        work = Path(directory)
        g1, historical_run = _g1(history, hist_funding, spec, work)
        g2 = _g2(sample, sample_funding, spec, work)
        g4 = _g4(sample, sample_funding, spec, work, microstructure)
        # The full/OOS cache is read only after all G2 grid and delay runs are complete.
        modern, modern_funding = _load_panel(
            bingx, "bingx", top, IS_WARMUP, IS_START, FULL_END, warmup_bars=362, allow_late_warmup=True,
        )
        modern_run, _ = _run(modern, modern_funding, spec, spec["costs"], IS_START, FULL_END, work)
        g3 = _g3(historical_run, history, (modern_run, modern), spec)

    report = {
        "scorecard": score_readiness(g1, g2, g3), "fingerprint": FINGERPRINT,
        "G1": g1, "G2": g2, "G3": g3, "G4": g4,
    }
    _json_file(report_dir / "live_readiness_1a.json", report)
    (report_dir / "live_readiness_1a.md").write_text(_readiness_markdown(report), encoding="utf-8")
    return report
