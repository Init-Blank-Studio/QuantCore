"""QC-040 independent Binance listing cohort and event-driven stress replay."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import xml.etree.ElementTree as ET

import httpx
import numpy as np
import pandas as pd

from quantcore.data.alt_signals_feed import (
    CANDLE, CUTOFF, START, _csv, _epoch, market_names,
)
from quantcore.data.derivatives_feed import ARCHIVE, BUCKET, PublicClient, parse_funding, parse_klines
from quantcore.research.live_readiness_1a import _table
from quantcore.research.wave4_alt_ic_screen import causal_positions, label_returns, rank_ic
from quantcore.research.wave4_alt_proto_macro import PAPER_CAPITAL, RecordingBlend, load_market, replay

END_LISTING = pd.Timestamp("2025-05-01T23:59:59Z")
LAST = pd.Timestamp("2025-05-31T16:00:00Z")
HOLD = pd.Timedelta(days=7)
FUND_WINDOW = pd.Timedelta(days=7)
CACHE = Path("data/alt_signals/newlist_full")
FAPI = "https://fapi.binance.com/fapi/v1/exchangeInfo"
BINGX = "https://open-api.bingx.com"
FUTURE = "data/futures/um/monthly/klines/"
CAP = 250
FAILURES = (httpx.HTTPError, ValueError, KeyError, RuntimeError, TypeError, ET.ParseError)


def cache_file(root, name):
    base = root.resolve() / CACHE
    path = base / name
    if base.resolve() != base or not path.resolve().is_relative_to(base):
        raise ValueError("QC-040 cache path escaped newlist_full")
    return path


def json_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def parquet_new(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        frame.to_parquet(file, index=False)


def read_cache(root, name, kind):
    path = cache_file(root, f"markets/{name}/{kind}.parquet")
    end = LAST if kind == "price" else CUTOFF
    table = pd.read_parquet(path, filters=[("timestamp", ">=", START.to_pydatetime()),
                                          ("timestamp", "<=", end.to_pydatetime())])
    if (table["timestamp"].isna().any() or table["timestamp"].duplicated().any()
            or not table["timestamp"].is_monotonic_increasing
            or not table["timestamp"].between(START, end).all()):
        raise ValueError(f"QC-040 invalid cached timestamps for {name} {kind}")
    return table


def archive_months(client, symbol, part):
    prefix = f"{FUTURE}{symbol}/4h/{symbol}-4h-"
    xml = ET.fromstring(client.get(BUCKET, params={"list-type": 2, "prefix": prefix + part, "max-keys": 100}))
    values = []
    for node in xml.findall(".//{*}Key"):
        key = node.text or ""
        date = key.removeprefix(prefix).removesuffix(".zip")
        if key.endswith(".zip") and re.fullmatch(r"20\d\d-(0[1-9]|1[0-2])", date):
            stamp = pd.Timestamp(date + "-01", tz="UTC")
            if stamp <= CUTOFF:
                values.append(stamp)
    return sorted(set(values))


def discover(client, symbol):
    parts = ("2019", "2020", "2021", "2022", "2023", "2024",
             "2025-01", "2025-02", "2025-03", "2025-04", "2025-05")
    for idx, part in enumerate(parts):
        months = archive_months(client, symbol, part)
        if months:
            return months[0] if idx >= 2 else None
    return None


def zip_url(symbol, kind, stamp):
    if not START <= stamp <= CUTOFF:
        raise ValueError("QC-040 archive parameter outside the sample")
    base = ARCHIVE + "futures/um/"
    if kind == "minute":
        return base + f"daily/klines/{symbol}/1m/{symbol}-1m-{stamp:%Y-%m-%d}.zip"
    if kind == "price":
        return base + f"monthly/klines/{symbol}/4h/{symbol}-4h-{stamp:%Y-%m}.zip"
    return base + f"monthly/fundingRate/{symbol}/{symbol}-fundingRate-{stamp:%Y-%m}.zip"


def month_end(stamp):
    return min(CUTOFF, stamp + pd.offsets.MonthBegin() - pd.Timedelta(seconds=1))


def initial_minute(client, symbol, first_bar):
    day = first_bar.floor("D")
    raw = client.get(zip_url(symbol, "minute", day), allow_missing=True)
    if raw is None:
        return None
    rows = _csv(raw, header=None, dtype=str, usecols=[0, 5])
    traded = rows.loc[pd.to_numeric(rows[0], errors="coerce").notna()
                      & pd.to_numeric(rows[5], errors="coerce").gt(0), 0]
    if traded.empty:
        return None
    minute = _epoch(traded).min()
    if not START <= minute <= END_LISTING or minute.floor("4h") != first_bar:
        return None
    return minute


def obtain(client, symbol, month):
    first_zip = client.get(zip_url(symbol, "price", month), allow_missing=True)
    if first_zip is None:
        return None, "launch_month_zip_missing"
    first_prices = parse_klines(first_zip, month, month_end(month))
    traded = first_prices.loc[first_prices["volume"].gt(0)]
    if traded.empty or traded["timestamp"].iloc[0].floor("D") > END_LISTING:
        return None, "launch_outside_window_or_empty"
    launch = initial_minute(client, symbol, traded["timestamp"].iloc[0])
    if launch is None:
        return None, "first_trade_minute_not_verified"
    first = launch.floor("4h") + CANDLE
    end = min(first + pd.Timedelta(days=22), LAST)
    prices, rates = [first_prices], []
    for i, stamp in enumerate(pd.date_range(month, end, freq="MS")):
        if i:
            raw = client.get(zip_url(symbol, "price", stamp), allow_missing=True)
            if raw is not None:
                prices.append(parse_klines(raw, stamp, month_end(stamp)))
        raw = client.get(zip_url(symbol, "funding", stamp), allow_missing=True)
        if raw is not None:
            rates.append(parse_funding(raw, stamp, month_end(stamp)))
    px = pd.concat(prices, ignore_index=True)
    px = px.loc[px["timestamp"].between(first, end)].reset_index(drop=True)
    rate = (pd.concat(rates, ignore_index=True) if rates else pd.DataFrame(
        {"timestamp": pd.DatetimeIndex([], tz="UTC"), "funding_rate": pd.Series(dtype=float)},
    ))
    rate = rate.loc[rate["timestamp"].between(first, min(CUTOFF, end + CANDLE))].reset_index(drop=True)
    return (launch, first, px, rate), None


def old_archive_end(client, symbol, first_month):
    for part in ("2025-05", "2025-04", "2025-03", "2025-02", "2025-01", "2024", "2023", "2022", "2021"):
        months = archive_months(client, symbol, part)
        if months:
            month = months[-1]
            raw = client.get(zip_url(symbol, "price", month), allow_missing=True)
            if raw is not None:
                bars = parse_klines(raw, month, month_end(month))
                traded = bars.loc[bars["volume"].gt(0), "timestamp"]
                if not traded.empty:
                    return traded.max().isoformat()
        if part < str(first_month.year):
            break
    return None


def hash_name(symbol):
    return hashlib.sha256(f"QC-040-frozen:{symbol}".encode()).hexdigest()


def selection_order(months, active):
    # Retirees are enumerated first, followed by the latest month for the BingX audit.
    retired = [s for s in months if active is not None and s not in active]
    current = set(months) - set(retired)
    newest = sorted((s for s in current if months[s] >= pd.Timestamp("2025-03-01T00:00:00Z")),
                    key=lambda s: (-months[s].value, hash_name(s)))
    main = sorted(current - set(newest), key=hash_name)
    return sorted(retired, key=hash_name) + newest + main


def collect(root, workers):
    manifest = cache_file(root, "manifest.json")
    if manifest.exists():
        raise FileExistsError(manifest)
    inventory = cache_file(root, "archive_inventory.json")
    with httpx.Client(timeout=14, trust_env=False, limits=httpx.Limits(max_connections=workers)) as http:
        archive = PublicClient(http, pace=.014)
        if inventory.is_file():
            known = json.loads(inventory.read_text(encoding="utf-8"))
            months = {s: pd.Timestamp(m) for s, m in known["first_months"].items()}
        else:
            names = market_names(archive)
            errors, months = {}, {}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                tasks = {pool.submit(discover, archive, s): s for s in names}
                for i, task in enumerate(as_completed(tasks), 1):
                    name = tasks[task]
                    try:
                        month = task.result()
                        if month is not None:
                            months[name] = month
                    except FAILURES as exc:
                        errors[name] = type(exc).__name__
                    if i % 100 == 0 or i == len(names):
                        print(f"QC-040 archive namespaces {i}/{len(names)}, eligible months {len(months)}", flush=True)
                for name in tuple(errors):
                    try:
                        month = discover(archive, name)
                        if month is not None:
                            months[name] = month
                        errors.pop(name)
                    except FAILURES:
                        pass
            known = {"archive_names": len(names), "first_months": {s: m.isoformat() for s, m in months.items()},
                     "unresolved": errors}
            json_new(inventory, known)

        try:
            packet = json.loads(archive.get(FAPI))
            records = {r["symbol"]: r for r in packet["symbols"] if r.get("quoteAsset") == "USDT"
                       and r.get("contractType") in ("PERPETUAL", "PERPETUAL_DELIVERING")}
            active = {s for s, r in records.items() if r["status"] == "TRADING"}
        except FAILURES:
            records, active = {}, None
        order = selection_order(months, active)
        selected, rejected = {}, {}
        next_batch = 0

        def execute(symbol):
            info = cache_file(root, f"markets/{symbol}/meta.json")
            if info.is_file():
                return json.loads(info.read_text(encoding="utf-8")), None
            try:
                obs, reason = obtain(archive, symbol, months[symbol])
                if obs is None:
                    return None, reason
                launch, first, price, rates = obs
                current_status = (None if active is None else records.get(symbol, {}).get("status", "ABSENT"))
                end_archive = None
                if current_status not in (None, "TRADING"):
                    try:
                        end_archive = old_archive_end(archive, symbol, months[symbol])
                    except FAILURES:
                        pass
                end_mark = pd.Timestamp(end_archive) if end_archive else None
                state = ("archive_ceased_before_cutoff" if end_mark is not None
                         and end_mark < CUTOFF - pd.Timedelta(days=7) else
                         "not_currently_trading" if current_status not in (None, "TRADING") else
                         "trading" if current_status == "TRADING" else "unknown")
                details = {"first_trade_minute_utc": launch.isoformat(),
                           "first_full_4h_open_utc": first.isoformat(), "rows_4h": len(price),
                           "funding_rows": len(rates), "current_binance_status": current_status,
                           "bounded_last_trade_bar_utc": end_archive, "retirement_evidence": state}
                for kind, frame in (("price", price), ("funding", rates)):
                    target = cache_file(root, f"markets/{symbol}/{kind}.parquet")
                    if not target.is_file():
                        parquet_new(target, frame)
                json_new(info, details)
                return details, None
            except FAILURES as exc:
                return None, type(exc).__name__

        with ThreadPoolExecutor(max_workers=workers) as pool:
            while next_batch < len(order) and len(selected) < CAP:
                stop = min(len(order), next_batch + min(32, CAP - len(selected)))
                batch = order[next_batch:stop]
                for symbol, (value, reason) in zip(batch, pool.map(execute, batch), strict=True):
                    if value is not None:
                        selected[symbol] = value
                    else:
                        rejected[symbol] = reason
                next_batch = stop
                print(f"QC-040 launch verification {len(selected)}/{CAP}, attempted {next_batch}", flush=True)
        json_new(manifest, {"cutoff_utc": CUTOFF.isoformat(), "latest_eligible_first_minute": END_LISTING.isoformat(),
                            "archive_names": known["archive_names"], "eligible_first_month_symbols": len(months),
                            "discovery_errors": known["unresolved"],
                            "retired_priority_pool_count": len(set(months) - active) if active is not None else None,
                            "unverified": rejected, "selected": selected, "uninspected_eligible_count": len(order)-next_batch})
    print(f"QC-040 cohort captured: {len(selected)}", flush=True)


# The hypotheses and trading settings are fixed before evaluating the expanded cohort.
PRIMARY = "listing_day1_peak_giveback"
SECONDARY = "listing_week1_funding_extreme"
COSTS = {"taker_1x": (.0001, .0005), "strict_2x": (.0010, .0005), "slippage_100bps": (.0050, .0005)}
LEVERAGE = 2.0
MARGIN_SHARE = .18
MAX_OPEN = 3
STOP_DISTANCE = .20
MAINTENANCE = .005
MIN_NOTIONAL = 10.0
PORT_START = pd.Timestamp("2021-12-01T00:00:00Z")


@dataclass
class Trade:
    symbol: str
    direction: int
    qty: float
    entry: float
    gain_anchor: float
    opened: pd.Timestamp
    due: pd.Timestamp
    fee: float
    stop: float
    cashflow: float = 0.0
    funding_count: int = 0
    raw_adverse_frac: float = 0.0
    protected_adverse_frac: float = 0.0
    gaps: int = 0
    trigger_2x_maintenance: bool = False

    def pnl(self, mark):
        return self.direction * self.qty * (mark - self.entry)


def hit_stop(trade, mark):
    return trade.direction * (mark - trade.stop) <= 0


def risk_prices(trade, bar):
    """Return adverse tape extreme and adverse executable mark under first-hit stop ordering."""
    extreme = bar.low if trade.direction > 0 else bar.high
    if not hit_stop(trade, extreme):
        return extreme, extreme
    return extreme, bar.open if hit_stop(trade, bar.open) else trade.stop


def performance(returns):
    if not len(returns):
        raise ValueError("Empty QC-040 return history")
    wealth = (1 + returns).cumprod()
    if not np.isfinite(wealth).all() or wealth.lt(0).any():
        raise ValueError("Invalid QC-040 equity curve")
    peak = wealth.cummax().clip(lower=1)
    daily = (1 + returns).resample("D").prod() - 1
    vol = float(daily.std(ddof=0))
    return {"total_return": float(wealth.iloc[-1] - 1),
            "cagr": float(wealth.iloc[-1] ** (365 / len(daily)) - 1),
            "max_drawdown": float((1 - wealth / peak).max()),
            "sharpe": float(daily.mean() * math.sqrt(365) / vol) if vol else None}


def score_signal(factors, prices, metadata):
    quotes = {s: f.loc[f["volume"].gt(0)].set_index("timestamp")["open"] for s, f in prices.items()}
    joined = label_returns(factors, quotes, 168)
    valid = joined.loc[joined["forward"].notna()].copy()
    valid["year"] = valid["timestamp"].dt.year
    calc = lambda frame: rank_ic(frame, "listing", 168)
    annual = {str(y): calc(valid.loc[valid["year"].eq(y)]) for y in range(2021, 2026)}
    grouped = {label: calc(valid.loc[valid["year"].isin(years)]) for label, years in
               (("2021–2022", (2021, 2022)), ("2023", (2023,)), ("2024–2025", (2024, 2025)))}
    subgroups = {
        label: calc(valid.loc[valid["symbol"].map(lambda s: metadata[s]["retirement_evidence"] in
                                                 ("archive_ceased_before_cutoff", "not_currently_trading")).eq(retired)])
        for label, retired in (("current_or_unknown", False), ("nontrading_now", True))
    }
    prior, latest = grouped["2021–2022"]["ic"], grouped["2024–2025"]["ic"]
    collapse = ((latest is None or latest <= max(0.0, .20 * prior)) if prior is not None and prior > 0
                else latest is None or latest <= 0)
    annual_pairs = [(int(y), v["ic"]) for y, v in annual.items() if v["ic"] is not None]
    slope = float(np.polyfit(*zip(*annual_pairs, strict=True), 1)[0]) if len(annual_pairs) >= 2 else None
    directions = causal_positions(factors, "listing")
    labeled_positions = valid.merge(directions[["timestamp", "symbol", "direction"]], on=["timestamp", "symbol"])
    oriented = labeled_positions.loc[labeled_positions["direction"].ne(0)]
    gross = float((oriented["direction"] * oriented["forward"]).mean() * 1e4) if not oriented.empty else None
    return {"ic": calc(valid), "annual_ic": annual, "era_ic": grouped, "subgroup_ic": subgroups,
            "annual_ic_slope": slope, "terminal_alpha_decay": bool(collapse),
            "available_features": len(factors), "valid_forward_pairs": len(valid),
            "frozen_gross_bps": gross, "frozen_trigger_count_with_forward": len(oriented),
            "latest_forward_open": valid["terminal"].max().isoformat() if not valid.empty else None}, directions


class EventBook:
    def __init__(self, capital, costs):
        self.initial = self.cash = self.peak = capital
        self.slip, self.fee = costs
        self.positions = {}
        self.trades = []
        self.marks = {}
        self.counts = Counter()
        self.wick_drawdown = 0.0
        self.raw_wick_drawdown = 0.0
        self.max_positions = 0
        self.cash_destroyed = False

    def equity(self, prices):
        return self.cash + sum(t.pnl(prices[s]) for s, t in self.positions.items())

    def cross_breach(self, prices):
        if not self.positions:
            return False
        gross = sum(t.qty * prices[s] for s, t in self.positions.items())
        return self.equity(prices) <= MAINTENANCE * gross

    def funding(self, symbol, rate, mark, *, adverse_only=False):
        trade = self.positions.get(symbol)
        if trade is None:
            return
        cf = -trade.direction * rate * mark * trade.qty
        if adverse_only and cf > 0:
            self.counts["ambiguous_credit_omitted"] += 1
            return
        trade.cashflow += cf
        trade.funding_count += 1
        self.cash += cf

    def enter(self, symbol, side, stamp, price):
        equity = self.equity(self.marks)
        if self.cash_destroyed or equity <= 0:
            self.counts["account_halted"] += 1
            return
        if len(self.positions) >= MAX_OPEN:
            self.counts["capacity_skips"] += 1
            return
        gross = sum(t.qty * self.marks[s] for s, t in self.positions.items())
        notional = min(equity * MARGIN_SHARE * LEVERAGE,
                       max(0.0, LEVERAGE * equity - gross))
        if notional < MIN_NOTIONAL:
            self.counts["minimum_notional_skips"] += 1
            return
        fill = price * (1 + side * self.slip)
        fee = notional * self.fee
        qty = notional / fill
        self.cash -= fee
        self.positions[symbol] = Trade(
            symbol, side, qty, fill, equity, stamp, stamp + HOLD, fee, fill * (1 - STOP_DISTANCE * side),
        )
        self.marks[symbol] = price
        self.max_positions = max(self.max_positions, len(self.positions))

    def close(self, symbol, stamp, raw, reason):
        trade = self.positions.pop(symbol)
        fill = raw * (1 - trade.direction * self.slip)
        fee = trade.qty * fill * self.fee
        proceeds = trade.pnl(fill) - fee
        self.cash += proceeds
        net = proceeds - trade.fee + trade.cashflow
        self.trades.append({
            "symbol": symbol, "side": "long" if trade.direction > 0 else "short",
            "entry_utc": trade.opened.isoformat(), "exit_utc": stamp.isoformat(),
            "scheduled_exit_utc": trade.due.isoformat(), "exit_reason": reason,
            "net_pnl_usd": net, "net_pct_entry_equity": net / trade.gain_anchor,
            "net_pct_entry_notional": net / (trade.qty * trade.entry), "funding_pnl_usd": trade.cashflow,
            "funding_observations": trade.funding_count, "raw_adverse_price_fraction": trade.raw_adverse_frac,
            "protected_adverse_price_fraction": trade.protected_adverse_frac, "bars_missing_while_held": trade.gaps,
            "raw_2x_trade_margin_breach": trade.trigger_2x_maintenance,
        })
        self.counts[reason] += 1

    def mark_wick(self, raw, protected):
        for symbol, trade in self.positions.items():
            adverse = max(0.0, -trade.direction * (raw[symbol] / trade.entry - 1))
            safe_adverse = max(0.0, -trade.direction * (protected[symbol] / trade.entry - 1))
            trade.raw_adverse_frac = max(trade.raw_adverse_frac, adverse)
            trade.protected_adverse_frac = max(trade.protected_adverse_frac, safe_adverse)
            margin_left = trade.entry / LEVERAGE + trade.direction * (raw[symbol] - trade.entry)
            if margin_left <= MAINTENANCE * raw[symbol]:
                trade.trigger_2x_maintenance = True
        self.raw_wick_drawdown = max(self.raw_wick_drawdown, 1 - self.equity(raw) / self.peak)
        self.wick_drawdown = max(self.wick_drawdown, 1 - self.equity(protected) / self.peak)
        if self.cross_breach(raw):
            self.counts["raw_cross_margin_breach_bars"] += 1

    def liquidate(self, stamp, marks, reason):
        self.counts["cross_liquidations"] += 1
        for symbol in list(self.positions):
            self.close(symbol, stamp, marks[symbol], reason)
        self.cash_destroyed = True
        if self.cash < 0:
            self.counts["cross_margin_deficit"] += 1
            self.cash = 0.0

    def step(self, stamp, bars, settlements, signals):
        opening = {s: bars[s].open if s in bars else self.marks[s] for s in self.positions}
        self.marks.update(opening)
        for symbol, time, rate in settlements:
            if time == stamp and symbol in opening:
                self.funding(symbol, rate, opening[symbol])
        if self.cross_breach(opening):
            self.mark_wick(opening, opening)
            self.liquidate(stamp, opening, "gap_cross_liquidation")
        for symbol, trade in list(self.positions.items()):
            bar = bars.get(symbol)
            if bar is None:
                trade.gaps += 1
                continue
            if hit_stop(trade, bar.open):
                opening_marks = {s: self.marks[s] for s in self.positions}
                self.mark_wick(opening_marks, opening_marks)
                self.close(symbol, stamp, bar.open, "gap_stop")
            elif stamp >= trade.due:
                self.close(symbol, stamp, bar.open, "time_exit" if stamp == trade.due else "late_time_exit")
        for symbol, side, _ in signals:
            if symbol not in bars:
                self.counts["no_entry_bar"] += 1
            elif symbol not in self.positions:
                self.enter(symbol, side, stamp, bars[symbol].open)
        raw, protected, stopping = {}, {}, []
        for symbol, trade in self.positions.items():
            bar = bars.get(symbol)
            if bar is None:
                raw[symbol] = protected[symbol] = self.marks[symbol]
                continue
            raw[symbol], protected[symbol] = risk_prices(trade, bar)
            if hit_stop(trade, raw[symbol]):
                stopping.append(symbol)
        stopping = set(stopping)
        for symbol, time, rate in settlements:
            if time > stamp and symbol in self.positions:
                self.funding(symbol, rate, self.marks[symbol], adverse_only=symbol in stopping)
        self.mark_wick(raw, protected)
        if self.cross_breach(protected):
            self.liquidate(stamp + CANDLE - pd.Timedelta(seconds=1), protected, "wick_cross_liquidation")
        for symbol in sorted(stopping & self.positions.keys()):
            # The exact intra-bar time is unavailable. Use the bounded end-of-bar label.
            self.close(symbol, stamp + CANDLE - pd.Timedelta(seconds=1), protected[symbol], "wick_stop")
        self.marks.update({s: bars[s].close for s in self.positions if s in bars})
        equity = self.equity(self.marks)
        self.peak = max(equity, self.peak)
        return equity


def event_inputs(directions, prices, funding):
    eligible = directions.loc[directions["direction"].ne(0)].copy()
    scheduled = defaultdict(list)
    for event in eligible.itertuples(index=False):
        stamp = event.timestamp.floor("4h") + CANDLE
        if stamp + HOLD <= LAST:
            scheduled[stamp].append((event.symbol, int(event.direction), float(event.score)))
    for entries in scheduled.values():
        entries.sort(key=lambda x: (-abs(x[2]), x[0]))
    market, settlements = defaultdict(dict), defaultdict(list)
    needed = set(eligible["symbol"])
    for symbol in needed:
        table = prices[symbol]
        for bar in table.loc[table["volume"].gt(0)].itertuples(index=False):
            market[bar.timestamp][symbol] = bar
        for row in funding[symbol].itertuples(index=False):
            settlements[row.timestamp.floor("4h")].append((symbol, row.timestamp, row.funding_rate))
    return scheduled, market, settlements


def run_events(inputs, capital, cost_name, start=START, last=LAST):
    if not START <= start <= last <= LAST or last + CANDLE > CUTOFF:
        raise ValueError("QC-040 replay outside the hard sample boundary")
    schedule, market, settlements = inputs
    book = EventBook(capital, COSTS[cost_name])
    grid = pd.date_range(start, last, freq=CANDLE)
    values = np.asarray([book.step(t, market.get(t, {}), settlements.get(t, ()), schedule.get(t, ()))
                         for t in grid], dtype=float)
    previous = np.r_[capital, values[:-1]]
    ratio = np.divide(values, previous, out=np.ones_like(values), where=previous > 0)
    returns = pd.Series(ratio - 1, index=grid)
    annual = {str(y): performance(year) for y, year in returns.groupby(returns.index.year)}
    rows = book.trades
    result = {
        **performance(returns), "annual": annual, "capital": capital, "cost": cost_name,
        "roundtrip_slippage_bps": COSTS[cost_name][0] * 2e4,
        "roundtrip_friction_bps": sum(COSTS[cost_name]) * 2e4,
        "trades": len(rows), "funding_observations": sum(t["funding_observations"] for t in rows),
        "funding_pnl_usd": sum(t["funding_pnl_usd"] for t in rows),
        "max_concurrent_positions": book.max_positions, "counts": dict(book.counts),
        "raw_wick_max_dd": book.raw_wick_drawdown, "with_stop_wick_max_dd": book.wick_drawdown,
        "raw_2x_trade_margin_breaches": sum(t["raw_2x_trade_margin_breach"] for t in rows),
        "trades_with_missing_bars": sum(t["bars_missing_while_held"] > 0 for t in rows),
        "unresolved_open_positions": sorted(book.positions), "trades_detail": rows,
        "top5_losers": sorted([t for t in rows if t["net_pnl_usd"] < 0],
                              key=lambda t: t["net_pct_entry_equity"])[:5],
        "last_recorded_exit_utc": max((t["exit_utc"] for t in rows), default=None),
    }
    if result["last_recorded_exit_utc"] and pd.Timestamp(result["last_recorded_exit_utc"]) > CUTOFF:
        raise ValueError("QC-040 exit crossed the cutoff")
    return result, returns


def fixed_factors(prices, funding, cohort):
    records = {PRIMARY: [], SECONDARY: []}
    for symbol, meta in cohort.items():
        first = pd.Timestamp(meta["first_full_4h_open_utc"])
        bars = prices[symbol].set_index("timestamp")
        rates = funding[symbol].set_index("timestamp")["funding_rate"]
        day1, week = first + pd.Timedelta(days=1), first + FUND_WINDOW
        first_bars = bars.reindex(pd.date_range(first, day1 - CANDLE, freq=CANDLE))
        if day1 <= CUTOFF and first_bars[["open", "high", "close"]].notna().all().all():
            retracement = (first_bars["high"].max() - first_bars["close"].iloc[-1]) / first_bars["open"].iloc[0]
            records[PRIMARY].append((day1, symbol, -retracement))
        expected = pd.date_range(first.ceil("8h"), (week - pd.Timedelta(seconds=1)).floor("8h"), freq="8h")
        settled = rates.reindex(expected)
        if week <= CUTOFF and len(settled) and settled.notna().all():
            records[SECONDARY].append((week, symbol, -settled.loc[settled.abs().idxmax()]))
    return {k: pd.DataFrame(v, columns=["timestamp", "symbol", "score"]).astype(
            {"timestamp": "datetime64[ns, UTC]"}) for k, v in records.items()}


def cohort_audit(cohort, prices, funding, features):
    rows = {}
    ready = defaultdict(set)
    for name, frame in features.items():
        for symbol in frame["symbol"]:
            ready[name].add(symbol)
    for symbol, meta in cohort.items():
        launch = pd.Timestamp(meta["first_trade_minute_utc"])
        first = pd.Timestamp(meta["first_full_4h_open_utc"])
        if not START <= launch <= END_LISTING or first != launch.floor("4h") + CANDLE:
            raise ValueError(f"QC-040 invalid real listing bounds for {symbol}")
        bar = prices[symbol]
        active = pd.DatetimeIndex(bar.loc[bar["volume"].gt(0), "timestamp"])
        day = first + pd.Timedelta(days=1)
        entry = day + CANDLE
        eligible = pd.date_range(entry, entry + HOLD, freq=CANDLE)
        scheduled = pd.date_range(entry.ceil("8h"), entry + HOLD, freq="8h")
        rates = pd.DatetimeIndex(funding[symbol]["timestamp"])
        rows[symbol] = {"year": launch.year, "retirement_evidence": meta["retirement_evidence"],
                        "first_day_signal": symbol in ready[PRIMARY], "fund_signal_first_week": symbol in ready[SECONDARY],
                        "entry_and_exit_opens": entry in active and entry + HOLD in active,
                        "all_hold_window_4h": bool(eligible.isin(active).all()),
                        "matched_exact_8h_funding_slots": int(scheduled.isin(rates).sum()),
                        "expected_8h_funding_slots": len(scheduled)}
    by_year = {}
    for year in range(2021, 2026):
        group = [r for r in rows.values() if r["year"] == year]
        by_year[str(year)] = {"listings": len(group),
                             "archive_ceased_before_cutoff": sum(r["retirement_evidence"] == "archive_ceased_before_cutoff"
                                                                 for r in group),
                             "binance_not_currently_trading": sum(r["retirement_evidence"] in
                                                                 ("archive_ceased_before_cutoff", "not_currently_trading")
                                                                 for r in group),
                             "retirement_unknown": sum(r["retirement_evidence"] == "unknown" for r in group),
                             **{key: sum(r[key] for r in group) for key in
                                ("first_day_signal", "fund_signal_first_week", "entry_and_exit_opens",
                                 "all_hold_window_4h", "matched_exact_8h_funding_slots", "expected_8h_funding_slots")}}
    return rows, by_year


def api_request(client, endpoint, params=None):
    data = client.get(BINGX + endpoint, params=params, bingx=True)
    if not isinstance(data, dict):
        raise ValueError("Unexpected BingX response")
    if str(data.get("code")) != "0":
        raise ValueError(f"BingX public result code {data.get('code')}")
    return data["data"]


def book_depth(data):
    bids = sorted((float(p), float(q)) for p, q in data["bidsCoin"] if float(p) > 0 and float(q) > 0)
    asks = sorted((float(p), float(q)) for p, q in data["asksCoin"] if float(p) > 0 and float(q) > 0)
    if not bids or not asks or bids[-1][0] >= asks[0][0]:
        raise ValueError("Empty or crossed BingX book")
    mid = (bids[-1][0] + asks[0][0]) / 2
    return {"spread_bps": (asks[0][0] - bids[-1][0]) / mid * 1e4,
            "bids_within_50bps_usd": sum(p * q for p, q in bids if p >= mid * .995),
            "asks_within_50bps_usd": sum(p * q for p, q in asks if p <= mid * 1.005),
            "count_bid_levels": len(bids), "count_ask_levels": len(asks)}


def bingx_bars(client, symbol, start, end):
    if not START <= start <= end <= CUTOFF:
        raise ValueError("QC-040 BingX historical query crossed cutoff")
    data = api_request(client, "/openApi/swap/v3/quote/klines", {
        "symbol": symbol, "interval": "4h", "limit": 96,
        "startTime": start.value // 1_000_000, "endTime": end.value // 1_000_000,
    })
    timestamps = [pd.to_datetime(int(row["time"]), unit="ms", utc=True) for row in data]
    if any(t < start.floor("4h") or t > end for t in timestamps):
        raise ValueError("BingX returned out-of-request timestamps")
    valid = [t for t, row in zip(timestamps, data, strict=True) if t + CANDLE <= end and float(row["volume"]) > 0]
    return min(valid) if valid else None


def audit_bingx(cohort):
    latest = sorted(cohort, key=lambda s: cohort[s]["first_trade_minute_utc"], reverse=True)[:20]
    with httpx.Client(timeout=12, trust_env=False) as http:
        client = PublicClient(http, pace=.12, attempts=3)
        try:
            records = {r["symbol"]: r for r in api_request(client, "/openApi/swap/v2/quote/contracts")}
            status_error = None
        except FAILURES as exc:
            records, status_error = {}, type(exc).__name__

        def one(name):
            launch = pd.Timestamp(cohort[name]["first_trade_minute_utc"])
            symbol = name[:-4] + "-USDT"
            record = records.get(symbol) or {}
            current = (int(record.get("status", 0)) == 1 and str(record.get("apiStateOpen", "")).lower() == "true"
                       if status_error is None else None)
            v = record.get("launchTime")
            venue_launch = pd.to_datetime(int(v), unit="ms", utc=True) if v and int(v) > 0 else None
            published = venue_launch if venue_launch is not None and START <= venue_launch <= CUTOFF else None
            left = max(START, (published or launch) - pd.Timedelta(days=1)).floor("4h")
            right = min(CUTOFF, (published or launch) + pd.Timedelta(days=10)).floor("4h")
            try:
                first = bingx_bars(client, symbol, left, right)
                error = None
            except FAILURES as exc:
                first, error = None, str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            book, book_error = None, None
            if current:
                try:
                    book = book_depth(api_request(client, "/openApi/swap/v2/quote/depth", {"symbol": symbol, "limit": 20}))
                except FAILURES as exc:
                    book_error = type(exc).__name__
            delay = None if published is None else (published - launch).total_seconds() / 3600
            return {"binance_symbol": name, "bingx_symbol": symbol, "binance_launch_utc": launch.isoformat(),
                    "bingx_active_currently": current, "bingx_launch_in_sample_utc": published.isoformat() if published else None,
                    "bingx_launch_delay_hours": delay,
                    "first_bounded_4h_observation_utc": first.isoformat() if first is not None else None,
                    "bingx_historical_candles_confirmed": first is not None, "history_error": error,
                    "available_by_primary_entry_by_metadata_and_candle": bool(published is not None and first is not None
                        and max(published, first + CANDLE) <= pd.Timestamp(cohort[name]["first_full_4h_open_utc"])
                        + pd.Timedelta(hours=28)),
                    "orderbook_statistics": book, "book_error": book_error}

        with ThreadPoolExecutor(max_workers=5) as pool:
            rows = list(pool.map(one, latest))
    delays = [r["bingx_launch_delay_hours"] for r in rows if r["bingx_launch_delay_hours"] is not None]
    depths = [r["orderbook_statistics"] for r in rows if r["orderbook_statistics"] is not None]
    capture = {"count": len(latest), "current_active_count": sum(r["bingx_active_currently"] is True for r in rows),
               "in_sample_launch_metadata_count": len(delays),
               "bounded_historical_bars_count": sum(r["bingx_historical_candles_confirmed"] for r in rows),
               "historically_ready_by_primary_entry_count": sum(
                   r["available_by_primary_entry_by_metadata_and_candle"] for r in rows),
               "book_count": len(depths), "contract_endpoint_error": status_error,
               "delay_hours": {"median": float(np.median(delays)), "min": min(delays), "max": max(delays)} if delays else None,
               "orderbook_medians": {key: float(np.median([r[key] for r in depths])) for key in
                                     ("spread_bps", "bids_within_50bps_usd", "asks_within_50bps_usd")} if depths else None,
               "rows": rows}
    return capture


def portfolios(root, inputs):
    spec, _, prices, funding, features, _, _ = load_market(root)
    with TemporaryDirectory(prefix="qc040-blend-") as directory:
        _, base = replay(prices, funding, spec, Path(directory), PAPER_CAPITAL, 2, RecordingBlend(features), recording=True)
    if not base.index.equals(pd.date_range(PORT_START, LAST, freq=CANDLE)):
        raise ValueError("QC-040 BLEND input grid differs from satellite grid")
    def daily(returns):
        return (1 + returns).resample("D").prod() - 1
    base = daily(base)
    reference = performance(base)
    rows = []
    for weight in (.10, .20):
        for stress in ("strict_2x", "slippage_100bps"):
            metrics, ret = run_events(inputs, PAPER_CAPITAL * weight, stress, start=PORT_START)
            satellite = daily(ret)
            mixed = base * (1 - weight) + satellite * weight
            m = performance(mixed)
            rows.append({"strategy": "S4-NEWLIST+BLEND-85-15", "satellite_weight": weight, "satellite_cost": stress,
                         "baseline_cost": "2x", "satellite_trades": metrics["trades"], "satellite_cagr": metrics["cagr"],
                         "daily_return_correlation": float(satellite.corr(base)) if satellite.nunique() > 1 else None,
                         **m, **{f"delta_{k}": m[k] - reference[k] if m[k] is not None and reference[k] is not None else None
                                for k in ("cagr", "max_drawdown", "sharpe")}})
    return reference, rows


def verdict(stats, hell, bingx, count, portfolio_rows):
    reasons = []
    ic = stats["ic"]
    t = ic["t"]
    if count < 120:
        reasons.append("cohort_below_120")
    if ic["ic"] is None or ic["ic"] <= 0 or t is None or t < 1.96:
        reasons.append("primary_positive_ic_not_significant")
    if stats["terminal_alpha_decay"]:
        reasons.append("terminal_alpha_decay")
    if any(m["cagr"] <= 0 for m in hell):
        reasons.append("nonpositive_100bps_cagr")
    if any(m["counts"].get("cross_liquidations") or m["unresolved_open_positions"]
           or m["trades_with_missing_bars"] for m in hell):
        reasons.append("cross_margin_or_stop_execution_hazard")
    if not any(row["satellite_cost"] == "slippage_100bps" and row["delta_sharpe"] is not None
               and row["delta_sharpe"] > 0 and row["delta_cagr"] > 0 for row in portfolio_rows):
        reasons.append("no_100bps_gain_in_cagr_and_sharpe_on_blend")
    return {"result": "FAIL" if reasons else "PASS_RESEARCH_ONLY", "reasons": reasons,
            "historical_bingx_window_confirmed": bingx["historically_ready_by_primary_entry_count"],
            "bingx_sample_size": bingx["count"]}


def study(root, *, skip_probe=False):
    inventory = json.loads(cache_file(root, "manifest.json").read_text(encoding="utf-8"))
    if pd.Timestamp(inventory["cutoff_utc"]) != CUTOFF:
        raise ValueError("Wrong launch inventory cutoff")
    cohort = inventory["selected"]
    prices = {s: read_cache(root, s, "price") for s in cohort}
    funding = {s: read_cache(root, s, "funding") for s in cohort}
    factors = fixed_factors(prices, funding, cohort)
    coverage, by_year = cohort_audit(cohort, prices, funding, factors)
    statistics, trades, inputs = {}, {}, {}
    trials = []
    for name, signal in factors.items():
        stats, directions = score_signal(signal, prices, cohort)
        statistics[name] = stats
        trials.append({"kind": "signal", "factor": name, **stats})
        inputs[name] = event_inputs(directions, prices, funding)
        trades[name] = []
        for capital in (300, 1000):
            for cost in COSTS:
                result, _ = run_events(inputs[name], capital, cost)
                trials.append({"kind": "event_simulation", "factor": name, **result})
                trades[name].append(result)
    print("QC-040 factor IC and event simulation complete", flush=True)
    bingx = ({"count": 0, "historically_ready_by_primary_entry_count": 0,
              "contract_endpoint_error": "skipped", "rows": []} if skip_probe else audit_bingx(cohort))
    print("QC-040 BingX read-only audit complete", flush=True)
    base, combos = portfolios(root, inputs[PRIMARY])
    trials.extend({"kind": "portfolio", **row} for row in combos)
    hell = [row for row in trades[PRIMARY] if row["cost"] == "slippage_100bps"]
    return {"study": "QC-040", "cutoff_utc": CUTOFF.isoformat(), "new_listing_end_utc": END_LISTING.isoformat(),
            "sampling": {k: v for k, v in inventory.items() if k != "selected"}, "cohort": cohort, "coverage": coverage,
            "coverage_by_year": by_year, "settings": {"hold_days": 7, "leverage": LEVERAGE,
                "margin_per_trade": MARGIN_SHARE, "max_concurrent_trades": MAX_OPEN, "stop_price_distance": STOP_DISTANCE,
                "maintenance_proxy": MAINTENANCE, "assumed_minimum_notional_usd": MIN_NOTIONAL},
            "factors": statistics, "event_stress": trades, "bingx_recent_20": bingx, "blend_reference_2x": base,
            "portfolio_satellites": combos, "adjudication": verdict(statistics[PRIMARY], hell, bingx, len(cohort), combos),
            "trial_records": trials}


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def num(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def render(result):
    cohort = result["cohort"]
    audit = result["bingx_recent_20"]
    verdict_row = result["adjudication"]
    parts = [
        "# QC-040 新上 USDT 永续事件研究", "",
        f'**裁决：{verdict_row["result"]}**。样本 {len(cohort)} 个首笔分钟已核实的归档合约。',
        f'硬截止 {result["cutoff_utc"]}，候选首笔最晚 {result["new_listing_end_utc"]}。', "",
        "## 样本与退市覆盖", "",
        "扫描 Binance Vision 历史归档命名空间，逐年查询有界月键，再用首根有量 4H 和首笔有量分钟交叉确认。"
        "候选排序先纳入现已不在 Binance 交易的名称，再纳入最近一批，其余用固定哈希排序。"
        "入样不以未来七天完整为条件。截止日前停止归档且当前非交易作为历史退市证据，确切退市日没有外推。"
        "退市优先后的占比不能外推为全市场退市率。仍可能漏掉未归档、改名或后来重开的市场。"
        "2025 行包括 5 月 1 日之前及当日上市。", "",
        "[Binance Vision 公开归档](https://github.com/binance/binance-public-data#data-information) · "
        "[Binance USD-M exchangeInfo](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Exchange-Information)", "",
    ]
    parts.extend(_table(["上市年", "首笔已核实", "截点前归档已停止", "当前非交易", "当前非交易占比", "首日信号",
                         "首周费率信号", "进出盘覆盖", "持有窗完整", "精确 8H 费率覆盖"], [
        [y, a["listings"], a["archive_ceased_before_cutoff"], a["binance_not_currently_trading"],
         pct(a["binance_not_currently_trading"] / a["listings"]) if a["listings"] else "—", a["first_day_signal"],
         a["fund_signal_first_week"], pct(a["entry_and_exit_opens"] / a["listings"]) if a["listings"] else "—",
         a["all_hold_window_4h"], pct(a["matched_exact_8h_funding_slots"] / a["expected_8h_funding_slots"])
         if a["expected_8h_funding_slots"] else "—"] for y, a in result["coverage_by_year"].items()
    ]))
    parts.extend(["", "## 冻结特征的 7 日 IC", "",
                  "首日回吐和首周绝对极值费率均沿用 QC-035 方向，高分做多、低分做空。"
                  "每次只用至少 12 个此前事件形成的前后五分位，信号发布后下一根 4H 才进场。"
                  "IC 以两个可成交开盘的七日收益为标签，HAC 按 4H 聚类并覆盖七天的重叠。", ""])
    parts.extend(_table(["因子", "IC 样本", "Rank IC", "HAC t", "年度斜率", "衰减", "触发数", "触发平均毛利 bps"], [
        [name, s["valid_forward_pairs"], num(s["ic"]["ic"]), num(s["ic"]["t"]), num(s["annual_ic_slope"]),
         s["terminal_alpha_decay"], s["frozen_trigger_count_with_forward"], num(s["frozen_gross_bps"], 1)]
        for name, s in result["factors"].items()
    ]))
    parts.extend(_table(["因子", "窗口", "样本数", "IC", "HAC t"], [
        [factor, key, row["n"], num(row["ic"]), num(row["t"])]
        for factor, stats in result["factors"].items()
        for key, row in {**stats["annual_ic"], **stats["era_ic"], **stats["subgroup_ic"]}.items()
    ]))
    parts.extend(["", "## 交易压力与盘中插针", "",
                  "每笔占权益 18% 保证金、2× 开仓名义，最多三笔同时持有；名义低于 $10 不下单。"
                  "同一开盘先按绝对分数排序，再用标识固定打破平手。七天到期在开盘平仓，"
                  "遇到 20% 硬止损先退。开盘跳空穿越止损时用实际开盘，盘中连续路径按首触价并扣压力滑点。"
                  "2× 对照双边 30 bps，地狱档叠加双边 100 bps 滑点和双边 10 bps Taker。", "",
                  "用不利方向 High/Low 做同步极端压力。维护保证金假设为总名义的 0.5%，"
                  "按交易 K 线代替交易所标记价。"
                  "资金费按归档真实结算时点入账，包括非 8H 结算，以该柱开盘作估算结算标记。"
                  "盘中先后无法辨别时，止损柱只计不利资金费。缺失报价不得成交，所有延期及期末未平另报。", ""])
    parts.extend(_table(["因子", "本金", "档位", "笔数", "CAGR", "Sharpe", "收盘回撤", "止损后插针回撤", "原始插针回撤",
                         "止损次数", "原始逐笔 2× 触线", "全仓强平"], [
        [name, m["capital"], m["cost"], m["trades"], pct(m["cagr"]), num(m["sharpe"]),
         pct(m["max_drawdown"]), pct(m["with_stop_wick_max_dd"]), pct(m["raw_wick_max_dd"]),
         m["counts"].get("wick_stop", 0) + m["counts"].get("gap_stop", 0), m["raw_2x_trade_margin_breaches"],
         m["counts"].get("cross_liquidations", 0)] for name, positions in result["event_stress"].items() for m in positions
    ]))
    hell = next(m for m in result["event_stress"][PRIMARY] if m["capital"] == 300 and m["cost"] == "slippage_100bps")
    parts.extend(["", "### $300 主信号在 100 bps 滑点下的五笔最大净亏", ""])
    parts.extend(_table(["合约", "方向", "退出", "账户亏损", "原始不利变动", "止损后不利变动", "资金费美元"], [
        [r["symbol"], r["side"], r["exit_reason"], pct(r["net_pct_entry_equity"]), pct(r["raw_adverse_price_fraction"]),
         pct(r["protected_adverse_price_fraction"]), num(r["funding_pnl_usd"], 2)] for r in hell["top5_losers"]
    ]))
    parts.extend(["", "## BingX 最近 20 币只读核查", ""])
    if audit["count"]:
        parts.append(f'当前可开仓 {audit["current_active_count"]}/{audit["count"]}，有截点前 launchTime '
                     f'{audit["in_sample_launch_metadata_count"]}，有日期有界 K 线 {audit["bounded_historical_bars_count"]}，'
                     f'主信号目标入场前两项证据都满足 {audit["historically_ready_by_primary_entry_count"]}。'
                     f'盘口统计覆盖 {audit["book_count"]} 个币。')
        if audit["orderbook_medians"]:
            d = audit["orderbook_medians"]
            parts.append(f'当前价差中位数 {num(d["spread_bps"], 2)} bps，距中价 50 bps 内两边 '
                         f'20 档返还深度中位数分别为买侧 {num(d["bids_within_50bps_usd"], 0)} / 卖侧 '
                         f'{num(d["asks_within_50bps_usd"], 0)} 美元。只保留统计，未用于历史成交。')
        parts.append("上市延迟为 BingX 公布时间减 Binance 首笔分钟。负数表示 BingX 更早。"
                     "没有可验证上市时间的情况保留为空，当前挂牌不能补替历史挂牌。")
        parts.extend(_table(["币", "历史上市延迟小时", "有界历史 K 线", "按时可交易双证据", "当前可开", "当前价差 bps"], [
            [r["binance_symbol"], num(r["bingx_launch_delay_hours"], 2), r["bingx_historical_candles_confirmed"],
             r["available_by_primary_entry_by_metadata_and_candle"], r["bingx_active_currently"],
             num((r["orderbook_statistics"] or {}).get("spread_bps"), 2)] for r in audit["rows"]
        ]))
    parts.extend(["", "[BingX 公共市况端点](https://bingx.com/en/support/articles/31103871611289-bingx-api-rate-limitini-y%C3%BCkseltiyor)", "",
                  "## 2021-12 至 2025-05 与 BLEND-85-15 卫星组合", "",
                  "$10,000 研究账户拆成固定比例的两袖，以同步日收益聚合。"
                  "BLEND 固定为 2×，新币袖单独以 2× 和 100 bps 滑点回放，各袖费用已计。"
                  "日权重归位用现金划拨代理，未估算跨账户资金摩擦，Binance 新币路径仍需 BingX 历史验证。", ""])
    base = result["blend_reference_2x"]
    parts.extend(_table(["账户", "新币仓位", "新币档位", "CAGR", "Sharpe", "MaxDD", "对 BLEND 日相关"], [
        ["BLEND-85-15", "0%", "—", pct(base["cagr"]), num(base["sharpe"]), pct(base["max_drawdown"]), "—"],
        *[["组合", pct(row["satellite_weight"]), row["satellite_cost"], pct(row["cagr"]), num(row["sharpe"]),
           pct(row["max_drawdown"]), num(row["daily_return_correlation"])] for row in result["portfolio_satellites"]]
    ]))
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="Only cache the dated Binance archive cohort")
    parser.add_argument("--skip-bingx", action="store_true", help="Reproduce the backtest with no BingX API calls")
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    root = Path.cwd().resolve()
    if args.collect:
        collect(root, args.workers)
        return
    report = study(root, skip_probe=args.skip_bingx)
    body = render(report)
    json_new(root / "reports" / "wave4_newlist_full.json", report)
    with (root / "reports" / "wave4_newlist_full.md").open("x", encoding="utf-8") as file:
        file.write(body)
    print("QC-040 real-data study complete", flush=True)


if __name__ == "__main__":
    main()
