"""QC-052 isolated public-rule audit, no writes to the original market caches."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile

import httpx
import numpy as np
import pandas as pd

from quantcore.data.derivatives_feed import ARCHIVE, CANDLE_COLUMNS, PublicClient, _csv, _epoch
from quantcore.research.live_readiness_1a import _run, _table
from quantcore.research.validate_1a import frozen_specs
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy

WARM = pd.Timestamp("2022-03-01T00:00:00Z")
START = pd.Timestamp("2022-06-01T00:00:00Z")
SPLIT = pd.Timestamp("2025-06-08T00:00:00Z")
END = pd.Timestamp("2026-11-29T00:00:00Z")  # exclusive
PERIODS = {"FULL": (START, END), "IS": (START, SPLIT), "OOS": (SPLIT, END)}
BAR = {name: pd.Timedelta(name) for name in ("15m", "1h", "4h")}
BASES = ("BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "LINK", "SUI", "LTC", "TRX")
BOLL = ("BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "TRX", "XLM", "LTC", "UNI", "DOT", "POL")
STAB = ("BNB", "SOL", "GALA", "ZEC")
REQUESTS = {"1h": BOLL + ("NEAR",), "15m": ("NEAR",), "4h": tuple(dict.fromkeys((*BASES, *STAB)))}
OHLC = ["open", "high", "low", "close", "volume"]
FAPI = "https://fapi.binance.com/fapi/v1/fundingRate"
CAPITAL = 10_000.0
COST = {1: (.0005, 0.0), 2: (.0010, .000228)}
MONTHS = pd.date_range(WARM, END, freq="MS")
START_HINTS = {"SUI": pd.Timestamp("2023-05-03T00:00:00Z"), "POL": pd.Timestamp("2024-09-01T00:00:00Z")}


def scratch_guard(path, root):
    path = path.resolve()
    if not path.is_relative_to(Path(tempfile.gettempdir()).resolve()) or path.is_relative_to(root.resolve()):
        raise ValueError("QC-052 requires an isolated temporary cache outside QuantCore")
    return path


def grid_guard(frame, left, right, bar=None):
    utc = pd.to_datetime(frame["timestamp"], utc=True)
    time = utc + bar if bar is not None else utc
    if utc.isna().any() or utc.duplicated().any() or not utc.ge(left).all() or (
        not time.le(right).all() if bar is not None else not time.lt(right).all()
    ):
        raise ValueError("QC-052 timestamps outside bounds or duplicate")
    if bar is not None:
        p = frame[OHLC]
        if (not utc.eq(utc.dt.floor(bar)).all() or not np.isfinite(p).all().all()
                or not p[OHLC[:4]].gt(0).all().all() or not p.volume.ge(0).all()
                or not p.high.ge(p[["open", "close"]].max(axis=1)).all()
                or not p.low.le(p[["open", "close"]].min(axis=1)).all()):
            raise ValueError("QC-052 bad OHLC geometry")
    elif not np.isfinite(frame["funding_rate"]).all():
        raise ValueError("QC-052 nonfinite funding rate")
    return frame.assign(timestamp=utc).sort_values("timestamp").reset_index(drop=True)


def bounded_read(path, root, bar=None):
    if not path.is_file():
        return None
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("QC-052 cache path escaped workspace")
    fields = OHLC if bar is not None else ["funding_rate"]
    end = END - bar if bar is not None else END - pd.Timedelta(microseconds=1)
    frame = pd.read_parquet(path, columns=["timestamp", *fields],
                            filters=[("timestamp", ">=", WARM.to_pydatetime()),
                                     ("timestamp", "<=", end.to_pydatetime())])
    return grid_guard(frame, WARM, END, bar)


def merge(parts, columns):
    seen = [x for x in parts if x is not None and not x.empty]
    if not seen:
        return pd.DataFrame({"timestamp": pd.DatetimeIndex([], tz="UTC"), **{c: pd.Series(dtype=float) for c in columns}})
    return pd.concat(seen, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def existing(root, coin, kind):
    data = root / "data"
    bare = coin + "USDT"
    key = coin + "_USDT__USDT"
    if kind == "1h":
        folder = data / "mtf_1h" / bare
        files = sorted(folder.glob("*.parquet")) + sorted((folder / "daily").glob("*.parquet"))
    elif kind in ("4h", "funding"):
        family = "perp" if kind == "4h" else "funding"
        files = [p for d in ("derivatives", "derivatives_oos") for p in
                 sorted((data / d / family / bare).glob("*.parquet"))]
        fallback = (data / "binance_hist" / "ohlcv/binance/swap" / f"{key}_4h.parquet" if kind == "4h"
                    else data / "binance_hist/funding/binance" / f"{key}_funding.parquet")
        files.append(fallback)
    else:
        files = []
    fields = OHLC if kind in BAR else ["funding_rate"]
    return merge([bounded_read(p, data, BAR.get(kind)) for p in files], fields)


def archive_frame(client, coin, kind, day, daily=False):
    if not WARM <= day < END:
        raise ValueError("QC-052 request outside permitted research dates")
    if not daily and day.year == END.year and day.month == END.month:
        raise ValueError("QC-052 terminal month downloads must be date-bounded")
    name = coin + "USDT"
    date = day.strftime("%Y-%m-%d" if daily else "%Y-%m")
    right = min(END, day + (pd.Timedelta(days=1) if daily else pd.offsets.MonthBegin()))
    if kind == "funding":
        if daily:
            right = END
            raw = json.loads(client.get(FAPI, params={"symbol": name, "limit": 1000,
                "startTime": day.value // 1_000_000, "endTime": (right.value - 1) // 1_000_000}))
            if not isinstance(raw, list) or not all(x["symbol"] == name for x in raw):
                raise ValueError("Unexpected funding response")
            frame = pd.DataFrame({"timestamp": pd.to_datetime([x["fundingTime"] for x in raw], unit="ms", utc=True),
                                  "funding_rate": [float(x["fundingRate"]) for x in raw]})
        else:
            raw = client.get(ARCHIVE + f"futures/um/monthly/fundingRate/{name}/{name}-fundingRate-{date}.zip",
                             allow_missing=True)
            if raw is None:
                return None
            src = _csv(raw)
            frame = pd.DataFrame({"timestamp": _epoch(src["calc_time"]),
                                  "funding_rate": pd.to_numeric(src["last_funding_rate"], errors="raise")})
        return grid_guard(frame, day, right)
    location = "daily" if daily else "monthly"
    raw = client.get(ARCHIVE + f"futures/um/{location}/klines/{name}/{kind}/{name}-{kind}-{date}.zip",
                     allow_missing=True)
    if raw is None:
        return None
    csv = _csv(raw, header=None, names=CANDLE_COLUMNS, dtype=str)
    csv = csv.loc[pd.to_numeric(csv["timestamp"], errors="coerce").notna(), ["timestamp", *OHLC]].copy()
    csv["timestamp"] = _epoch(csv["timestamp"])
    csv = csv.loc[csv["timestamp"].ge(day) & (csv["timestamp"] + BAR[kind]).le(right)]
    csv[OHLC] = csv[OHLC].apply(pd.to_numeric)
    return grid_guard(csv, day, right, BAR[kind])


def prepare_one(root, scratch, client, coin, kind):
    path = scratch / f"{coin}_{kind}.parquet"
    if path.exists():
        return f"{coin} {kind} cached"
    local = existing(root, coin, kind)
    known = pd.DatetimeIndex(local["timestamp"])
    blocks = []
    start = START_HINTS.get(coin, WARM)
    errors = []
    for month in MONTHS:
        right = min(END, month + pd.offsets.MonthBegin())
        if right <= start:
            continue
        terminal = right == END
        try:
            if kind in BAR:
                expected = pd.date_range(max(month, start), right - BAR[kind], freq=BAR[kind])
                missing = expected.difference(known)
                if missing.empty:
                    continue
                supplement = None if terminal else archive_frame(client, coin, kind, month)
                blocks.append(supplement)
                present = known if supplement is None else known.union(pd.DatetimeIndex(supplement["timestamp"]))
                left_over = missing.difference(present)
                # Daily repair for partial outages and for the bounded terminal month.
                if terminal or (supplement is not None and len(left_over) < len(expected) / 2):
                    for day in left_over.normalize().unique():
                        try:
                            blocks.append(archive_frame(client, coin, kind, day, daily=True))
                        except (httpx.HTTPError, RuntimeError) as exc:
                            errors.append(f"{day.date()}:{type(exc).__name__}")
            else:
                observed = int(((known >= month) & (known < right)).sum())
                expected = (right - max(month, start)) / pd.Timedelta(hours=8)
                if observed < max(0, expected - 3):
                    blocks.append(archive_frame(client, coin, kind, month, daily=terminal))
        except (httpx.HTTPError, RuntimeError) as exc:
            errors.append(f"{month.date()}:{type(exc).__name__}")
    merged = merge([local, *blocks], OHLC if kind in BAR else ["funding_rate"])
    if merged.empty and kind in BAR:
        raise ValueError(f"No {coin} {kind} prices")
    grid_guard(merged, WARM, END, BAR.get(kind)).to_parquet(path, index=False)
    return {"coin": coin, "kind": kind, "cached_rows": len(local), "total_rows": len(merged), "errors": errors}


def prepare(root, scratch, workers):
    scratch.mkdir(parents=True, exist_ok=True)
    jobs = [(s, f) for f, coins in REQUESTS.items() for s in coins]
    universe = tuple(sorted({s for s, _ in jobs}))
    jobs.extend((s, "funding") for s in universe)
    with httpx.Client(timeout=14, trust_env=False, limits=httpx.Limits(max_connections=workers)) as http:
        client = PublicClient(http, pace=.018)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = []
            for n, result in enumerate(pool.map(lambda p: prepare_one(root, scratch, client, *p), jobs), 1):
                rows.append(result)
                print(f"QC-052 data {n}/{len(jobs)} {result}", flush=True)
    (scratch / "coverage.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def repair_terminal_funding(scratch):
    manifest = scratch / "coverage.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    month = END.normalize().replace(day=1)
    with httpx.Client(timeout=14, trust_env=False) as http:
        client = PublicClient(http, pace=.06)
        for info in rows:
            if info["kind"] != "funding":
                continue
            path = scratch / f'{info["coin"]}_funding.parquet'
            source = pd.read_parquet(path)
            last = source["timestamp"].max()
            if last >= END - pd.Timedelta(hours=12):
                continue
            supplement = archive_frame(client, info["coin"], "funding", month, daily=True)
            merged = merge([source, supplement], ["funding_rate"])
            grid_guard(merged, WARM, END).to_parquet(path, index=False)
            info["terminal_funding_rows_recovered"] = len(merged)-len(source)
            info["total_rows"] = len(merged)
    manifest.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def wilder(series, period=14):
    out = np.full(len(series), np.nan)
    value = total = 0.0
    count = 0
    for i, current in enumerate(series):
        if not math.isfinite(current):
            value = total = 0.0
            count = 0
            continue
        if count < period:
            total += current
            count += 1
            if count == period:
                value = total / period
                out[i] = value
        else:
            value = (value * (period - 1) + current) / period
            out[i] = value
    return pd.Series(out, index=series.index)


def indicators(frame, model, look=5):
    close, high, low = (frame[s] for s in ("close", "high", "low"))
    diff = close.diff()
    gains = wilder(diff.clip(lower=0))
    losses = wilder(-diff.clip(upper=0))
    rsi = (100 * gains / (gains + losses)).mask((gains == 0) & (losses == 0), 50)
    tr = pd.concat([high-low, (high-close.shift()).abs(), (low-close.shift()).abs()], axis=1).max(axis=1)
    atr = wilder(tr)
    plus, minus = high.diff(), -low.diff()
    dp = wilder(plus.where((plus > minus) & (plus > 0), 0).where(close.notna())) / atr * 100
    dn = wilder(minus.where((minus > plus) & (minus > 0), 0).where(close.notna())) / atr * 100
    dx = (100 * (dp - dn).abs() / (dp + dn)).mask((dp == 0) & (dn == 0), 0)
    adx = wilder(dx)
    ema = lambda n: close.groupby(close.isna().cumsum()).transform(
        lambda p: p.ewm(span=n, min_periods=n, adjust=False).mean())
    cross, exit_signal = pd.Series(0, index=close.index), pd.Series(False, index=close.index)
    tp = stop_long = stop_short = pd.Series(np.nan, index=close.index)
    if model == "A":
        middle = close.rolling(20).mean()
        width = 2 * close.rolling(20).std(ddof=0)
        lower, upper = middle - width, middle + width
        trend = ema(200)
        long = (adx < 25) & (close > trend) & (close.shift() < lower.shift()) & (rsi.shift() < 30) & (
            close > lower) & (close < middle)
        short = (adx < 25) & (close < trend) & (close.shift() > upper.shift()) & (rsi.shift() > 70) & (
            close < upper) & (close > middle)
        tp, stop_long, stop_short = middle, low - 2.5 * atr, high + 2.5 * atr
    elif model == "B":
        spread = ema(20) - ema(60)
        long, short = (spread > 0) & (spread.shift() <= 0), pd.Series(False, index=close.index)
        exit_signal = (spread < 0) & (spread.shift() >= 0)
    elif model == "C":
        trend = ema(200)
        fast = ema(50)
        slope = trend / trend.shift(look) - 1
        long = (fast > trend) & (close > trend) & (rsi < 50) & (slope > .0005)
        short = (fast < trend) & (close < trend) & (rsi > 50) & (slope < -.0005)
    else:
        spread = ema(21) - ema(50)
        cross = pd.Series(np.select([(spread > 0) & (spread.shift() <= 0),
                                     (spread < 0) & (spread.shift() >= 0)], [1, -1], default=0), index=close.index)
        trend = ema(200)
        long = (close > trend) & (adx > 20) & (dp > dn)
        short = (close < trend) & (adx > 20) & (dn > dp)
    return pd.DataFrame({"side": np.select([long, short], [1, -1], default=0), "cross": cross,
                         "exit": exit_signal.astype(int), "atr": atr, "tp": tp,
                         "stop_long": stop_long, "stop_short": stop_short}, index=frame.index).shift(1)


def tape(scratch, symbols, timeframe, model, look=5):
    step = BAR[timeframe]
    grid = pd.date_range(WARM, END-step, freq=step)
    price, sig, rates, intrabar_rates, audit = [], [], [], [], {}
    for coin in symbols:
        px = pd.read_parquet(scratch / f"{coin}_{timeframe}.parquet")
        f = grid_guard(px, WARM, END, step).set_index("timestamp")
        marks = f.reindex(grid)
        iv = indicators(marks, model, look)
        fee = grid_guard(pd.read_parquet(scratch / f"{coin}_funding.parquet"), WARM, END)
        ts = fee["timestamp"]
        rounded = ts.dt.round("min")
        # Actual funding settles at the applicable bar boundary, small timestamp jitter is removed.
        observed = ts.sub(rounded).abs().le(pd.Timedelta(seconds=5)) & rounded.lt(END)
        normalized = fee.loc[observed].assign(timestamp=rounded.loc[observed])
        if normalized.groupby("timestamp")["funding_rate"].agg(lambda v: v.max() - v.min()).gt(1e-10).any():
            raise ValueError(f"QC-052 conflicting observations at the same funding settlement for {coin}")
        used = normalized.drop_duplicates("timestamp").set_index("timestamp")["funding_rate"]
        aligned = used.reindex(grid)
        intrabar = used.loc[~used.index.isin(grid)]
        intrabar_rates.append(intrabar.groupby(intrabar.index.floor(step)).sum().reindex(grid).to_numpy())
        price.append(marks[OHLC[:4]].to_numpy())
        sig.append(iv.to_numpy(dtype=float))
        rates.append(aligned.to_numpy())
        first = max(START, f.index[0])
        last = f.index[-1]
        audit[coin] = {"first_open": first.isoformat(), "last_close": (last+step).isoformat(),
                       "missing_after_listing": int(len(pd.date_range(first, END-step, freq=step).difference(f.index))),
                       "funding_rules_observed": len(used), "funding_intrabar_settlements": len(intrabar),
                       "funding_duplicates_reconciled": len(normalized) - len(used),
                       "funding_rows_off_grid": int(len(fee) - len(normalized))}
    return grid, np.stack(price, axis=1), np.stack(sig, axis=1), (np.column_stack(rates), np.column_stack(intrabar_rates)), audit


@dataclass
class Trade:
    side: int
    qty: float
    entry: float
    stop: float
    take: float
    extreme: float
    fee: float
    funding: float = 0.0


def bracket(trade, bar):
    opening, high, low, _ = bar
    if trade.side > 0:
        if low <= trade.stop:
            return min(opening, trade.stop), "stop"
        if high >= trade.take:
            return trade.take, "take"
    else:
        if high >= trade.stop:
            return max(opening, trade.stop), "stop"
        if low <= trade.take:
            return trade.take, "take"
    return None


def account_metrics(equity, daily, trades, fees, slip, funding, breach, open_orders):
    values = np.asarray(equity, dtype=float)
    wealth = values / CAPITAL
    maxdd = float(np.max(1 - wealth / np.maximum.accumulate(np.r_[1.0, wealth])[1:]))
    years = len(daily) / 365.25
    cagr = max(wealth[-1], 0.)**(1 / years) - 1
    std = float(daily.std(ddof=0))
    gain = [p for p in trades if p > 0]
    loss = [p for p in trades if p < 0]
    return {"cagr": float(cagr), "return": float(wealth[-1] - 1), "sharpe": float(daily.mean() * np.sqrt(365) / std) if std else None,
            "max_drawdown": maxdd, "calmar": float(cagr / maxdd) if maxdd else None,
            "win_rate": len(gain) / len(trades) if trades else None,
            "payoff_ratio": float(np.mean(gain) / -np.mean(loss)) if gain and loss else None,
            "profit_factor": float(sum(gain) / -sum(loss)) if loss else None, "trades": len(trades),
            "fees_usd": fees, "slippage_usd": slip, "funding_usd": funding,
            "blown_up": bool(breach or maxdd >= .80), "open_orders_at_end": open_orders}


def daily_from_marks(marks, dates):
    level = pd.Series(marks, index=dates).resample("D").last()
    previous = level.shift(1, fill_value=CAPITAL)
    return (level / previous - 1).where(previous > 0, 0.)


def simulate(prepared, symbols, model, safe, cost, bounds):
    grid, prices, signals, (rates, intrabar_rates), _ = prepared
    left, right = bounds
    start, end = grid.searchsorted(left), grid.searchsorted(right)
    cash = peak = CAPITAL
    positions, realized = {}, []
    funding_total = fees_total = slip_total = 0.
    breach = halted = False
    flags = Counter()
    marks = np.full(len(symbols), np.nan)
    if start:
        previous = prices[:start, :, 3]
        for j in range(len(symbols)):
            valid = np.flatnonzero(np.isfinite(previous[:, j]))
            marks[j] = previous[valid[-1], j] if len(valid) else np.nan
    last_hi = np.full(len(symbols), np.nan)
    last_low = last_hi.copy()
    window = np.zeros(len(symbols), dtype=int)
    expiration = np.zeros(len(symbols), dtype=int)
    cooldown = np.zeros(len(symbols), dtype=int)
    streak = np.zeros(len(symbols), dtype=int)
    equity = []
    fee, slippage = COST[cost]
    portfolio_cap = (.50 if safe else 2.50) if model == "B" else 1.0 if model == "C" else 2.0 if safe else 4.75

    def exit_trade(j, reference, reason, i):
        nonlocal cash, fees_total, slip_total
        trade = positions.pop(j)
        execution = reference * (1 - trade.side * slippage)
        commission = trade.qty * execution * fee
        cash += trade.side * trade.qty * execution - commission
        fees_total += commission
        slip_total += trade.qty * abs(reference - execution)
        pnl = trade.side * trade.qty * (execution - trade.entry) - trade.fee - commission + trade.funding
        realized.append(float(pnl))
        flags[reason] += 1
        if model == "D":
            window[j] = 0
        if model == "C":
            streak[j] = streak[j] + 1 if pnl < 0 else 0
            if streak[j] >= 2:
                cooldown[j] = i + 11
                streak[j] = 0

    for i in range(start, end):
        raw = prices[i]
        sig = signals[i]
        fresh = np.flatnonzero(np.isfinite(raw[:, 0]))
        open_marks = marks.copy()
        open_marks[fresh] = raw[fresh, 0]
        if halted:
            equity.append(max(cash, 0.))
            continue
        for j, t in list(positions.items()):
            if np.isfinite(rates[i, j]) and np.isfinite(open_marks[j]):
                movement = -t.qty * t.side * open_marks[j] * rates[i, j]
                cash += movement
                t.funding += movement
                funding_total += movement
                flags["funding_settlements"] += 1
        opening_equity = cash + sum(t.qty * t.side * open_marks[j] for j, t in positions.items())
        if opening_equity <= 0:
            breach = halted = True
            for j in list(positions):
                exit_trade(j, open_marks[j], "equity_halt", i)
            equity.append(max(cash, 0.))
            continue
        breach |= opening_equity <= .20 * peak
        closed_here = set()
        for j in fresh:
            if model == "D" and sig[j, 1] in (-1, 1):
                window[j] = int(sig[j, 1])
                expiration[j] = i + 4
            if j not in positions:
                continue
            trade = positions[j]
            atr = sig[j, 3]
            if model == "B":
                if sig[j, 2] == 1:
                    exit_trade(j, raw[j, 0], "ema_exit", i)
                    closed_here.add(j)
                    continue
                if np.isfinite(atr) and np.isfinite(last_hi[j]):
                    trade.extreme = max(trade.extreme, last_hi[j])
                    trade.stop = max(trade.stop, trade.extreme - 3 * atr)
            if model == "C" and np.isfinite(atr):
                if trade.side > 0 and np.isfinite(last_hi[j]):
                    trade.extreme = max(trade.extreme, last_hi[j])
                    trade.stop = max(trade.stop, trade.extreme - 2 * atr)
                elif trade.side < 0 and np.isfinite(last_low[j]):
                    trade.extreme = min(trade.extreme, last_low[j])
                    trade.stop = min(trade.stop, trade.extreme + 2 * atr)
                trade.take = trade.entry + trade.side * 1.5 * atr
            # Only opening gaps are decided before admitting other orders at that same open.
            px = raw[j, 0]
            if trade.side * (px - trade.stop) <= 0:
                exit_trade(j, px, "gap_stop", i)
                closed_here.add(j)
            elif trade.side * (px - trade.take) >= 0:
                exit_trade(j, trade.take, "gap_take", i)
                closed_here.add(j)

        opening_equity = cash + sum(t.qty * t.side * open_marks[j] for j, t in positions.items())
        gross = sum(t.qty * open_marks[j] for j, t in positions.items())
        for j in fresh:
            side, _, _, atr, signal_tp, long_stop, short_stop = sig[j]
            if j in positions or j in closed_here or i < cooldown[j] or not side or not np.isfinite(side + atr) or atr <= 0:
                continue
            if model == "D" and (side != window[j] or i > expiration[j]):
                continue
            side = int(side)
            reference = raw[j, 0]
            entry = reference * (1 + side * slippage)
            if model == "A":
                stop, take = (long_stop if side > 0 else short_stop), signal_tp
            elif model == "B":
                stop, take = entry - 3 * atr, np.inf
            elif model == "C":
                stop, take = entry * (1 - .025 * side), entry + side * 1.5 * atr
            else:
                stop, take = entry - side * 2.5 * atr, entry + side * 5 * atr
            distance = (entry - stop) * side
            if distance <= 0 or side * (take - entry) <= 0:
                flags["gap_invalid_bracket"] += 1
                continue
            if model == "B":
                wanted = opening_equity * portfolio_cap
            elif model == "C":
                wanted = opening_equity / len(symbols) * (.40 if safe else 1.)
            else:
                risk = .01 if safe else .05 if model == "A" else .04
                wanted = opening_equity * risk / distance * entry
            allowed = min(wanted, max(0., opening_equity * portfolio_cap - gross))
            if allowed <= 1e-8:
                flags["capital_slot_skips"] += 1
                continue
            size = allowed / entry
            commission = allowed * fee
            cash -= side * allowed + commission
            fees_total += commission
            slip_total += size * abs(reference-entry)
            positions[j] = Trade(side, size, entry, stop, take, entry, commission)
            gross += allowed
            flags["entries"] += 1

        for j, t in positions.items():
            if np.isfinite(intrabar_rates[i, j]) and np.isfinite(open_marks[j]):
                movement = -t.qty * t.side * open_marks[j] * intrabar_rates[i, j]
                if movement > 0 and np.isfinite(raw[j, 0]) and bracket(t, raw[j]) is not None:
                    flags["ambiguous_funding_credit_omitted"] += 1
                    continue
                cash += movement
                t.funding += movement
                funding_total += movement
                flags["funding_intrabar_slots"] += 1

        # Stress the adverse excursion only until the protected stop. Stop wins an ambiguous OCO bar.
        adverse = {}
        for j, t in positions.items():
            if not np.isfinite(raw[j, 0]):
                adverse[j] = open_marks[j]
                flags["held_missing_price_bars"] += 1
            elif t.side > 0:
                adverse[j] = min(raw[j, 0], max(raw[j, 2], t.stop))
            else:
                adverse[j] = max(raw[j, 0], min(raw[j, 1], t.stop))
        stress = cash + sum(t.qty * t.side * adverse[j] for j, t in positions.items())
        breach |= stress <= .20 * peak
        if stress <= 0:
            for j in list(positions):
                exit_trade(j, adverse[j], "equity_halt", i)
            halted = True
            equity.append(max(cash, 0.))
            continue
        for j in fresh:
            if j in positions:
                trigger = bracket(positions[j], raw[j])
                if trigger is not None:
                    exit_trade(j, trigger[0], trigger[1], i)
            last_hi[j], last_low[j] = raw[j, 1], raw[j, 2]
            marks[j] = raw[j, 3]
        value = cash + sum(t.qty * t.side * marks[j] for j, t in positions.items())
        peak = max(peak, value)
        equity.append(max(value, 0.))
    daily = daily_from_marks(equity, grid[start:end])
    stats = account_metrics(equity, daily, realized, fees_total, slip_total, funding_total, breach, len(positions))
    stats["events"] = dict(flags)
    return stats, daily


def episodes(fills):
    quantities = defaultdict(float)
    trade = defaultdict(float)
    completed = []
    for fill in fills:
        symbol = fill.symbol
        prev = quantities[symbol]
        diff = fill.qty if fill.side.value == "buy" else -fill.qty
        now = prev + diff
        reversal = prev * now < -1e-20
        if reversal:
            entering_fee = fill.fee_usd * abs(now) / fill.qty
            completed.append(trade[symbol] + fill.realized_pnl_usd + entering_fee)
            trade[symbol] = -entering_fee
        else:
            trade[symbol] += fill.realized_pnl_usd
            if abs(now) < 1e-12 and abs(prev) >= 1e-12:
                completed.append(trade.pop(symbol))
                now = 0.
        quantities[symbol] = now
    return completed


def engine_baseline(root, scratch):
    spec = frozen_specs(root / "configs/universe.yaml")[0]["tsmom_multispeed"]
    if set(spec["symbols"]) != {f"{s}/USDT:USDT" for s in BASES}:
        raise ValueError("QC-052 Top12 population differs from frozen S2-D")
    prices, funding = {}, {}
    for symbol in spec["symbols"]:
        coin = symbol.split("/")[0]
        prices[symbol] = grid_guard(pd.read_parquet(scratch / f"{coin}_4h.parquet"), WARM, END, BAR["4h"])
        rates = grid_guard(pd.read_parquet(scratch / f"{coin}_funding.parquet"), WARM, END)
        rounded = rates["timestamp"].dt.round("min")
        valid = rates["timestamp"].sub(rounded).abs().le(pd.Timedelta(seconds=5)) & rounded.lt(END)
        rates = rates.loc[valid].assign(timestamp=rounded.loc[valid]).drop_duplicates("timestamp")
        funding[symbol] = rates.loc[rates["timestamp"].eq(rates["timestamp"].dt.floor("8h"))]
    risk = spec["risk"].model_copy(update={"initial_capital_usd": CAPITAL, "max_gross_exposure": 1.2,
                                           "max_single_asset_weight": .30, "rebalance_every_n_bars": 6})
    rows, paths = [], {}
    with tempfile.TemporaryDirectory(prefix="qc052-runner-") as work:
        for period, (first, right) in PERIODS.items():
            for cost, (fee, slip) in COST.items():
                execution = spec["costs"].model_copy(update={"taker_fee": fee, "slippage_bps": slip * 10_000,
                                                             "cost_multiplier": 1., "funding_rate_8h_default": 0.})
                model = CovVolTargetTSMOMStrategy()
                result, _ = _run(prices, funding, spec, execution, first, right-BAR["4h"], Path(work),
                                 strategy=model, risk=risk)
                stamps = pd.DatetimeIndex(result.snapshots["timestamp"])
                if not stamps.equals(pd.date_range(first, right-BAR["4h"], freq=BAR["4h"])):
                    raise ValueError("QC-052 S2-D did not cover full UTC evaluation grid")
                values = result.snapshots["equity_usd"].to_numpy()
                daily = daily_from_marks(values, stamps)
                fills = result.ledger.fills
                slippage = sum(f.qty * abs(f.fill_price-f.decision_price) for f in fills)
                stats = account_metrics(values, daily, episodes(fills), result.ledger.total_fees_usd,
                                        slippage, result.ledger.total_funding_usd, bool((values <= 0).any()),
                                        len(result.ledger.positions))
                stats["fills"] = len(fills)
                stats["funding_observed"] = result.ledger.funding_observed_settlements
                stats["funding_missing"] = result.ledger.funding_estimated_settlements
                rows.append({"strategy": "S2-D", "variant": "Top12_4h", "sizing": "frozen",
                             "cost": cost, "period": period, **stats})
                paths[period, cost] = daily
    return rows, paths


VARIANTS = (
    ("A", "Bollinger_13_1h", tuple(sorted(BOLL)), "1h", 5),
    ("B", "NEAR_15m", ("NEAR",), "15m", 5),
    ("B", "NEAR_1h", ("NEAR",), "1h", 5),
    ("C", "XRP_4h_slope5", ("XRP",), "4h", 5),
    ("C", "XRP_4h_slope10", ("XRP",), "4h", 10),
    ("C", "Top12_4h_slope5", tuple(sorted(BASES)), "4h", 5),
    ("C", "Top12_4h_slope10", tuple(sorted(BASES)), "4h", 10),
    ("D", "Top12_4h", tuple(sorted(BASES)), "4h", 5),
    ("D", "Original_subset_4h", tuple(sorted(STAB)), "4h", 5),
)
LABELS = {"A": "#10605", "B": "#18938", "C": "#112", "D": "#16806"}


def blend_metrics(daily):
    wealth = (1 + daily).cumprod()
    stats = account_metrics(wealth.to_numpy() * CAPITAL, daily, (), 0., 0., 0., False, 0)
    return {key: stats[key] for key in ("cagr", "return", "sharpe", "max_drawdown", "calmar")}


def compare(daily, reference):
    if not daily.index.equals(reference.index):
        raise ValueError("QC-052 daily comparison must be date aligned")
    corr = float(daily.corr(reference)) if daily.std() > 0 and reference.std() > 0 else None
    combined = blend_metrics(.80 * reference + .20 * daily)
    benchmark = blend_metrics(reference)
    delta = {key: (combined[key] - benchmark[key]) if combined[key] is not None and benchmark[key] is not None else None
             for key in combined}
    return {"correlation": corr, "allocation": "80% S2-D + 20% candidate, reweighted each UTC day",
            "aligned_days": len(daily), "combined": combined, "s2d_daily": benchmark, "delta": delta}


def rating(lookup, mixes):
    grading = {}
    primary = {"A": "Bollinger_13_1h", "B": "NEAR_15m", "C": "XRP_4h_slope5", "D": "Original_subset_4h"}
    for model, variant in primary.items():
        is_ = lookup[variant, "safe", 2, "IS"]
        oos = lookup[variant, "safe", 2, "OOS"]
        mix = mixes[variant, "safe", 2, "OOS"]
        if oos["blown_up"] or ((oos["sharpe"] or 0.) <= 0 and (mix["delta"]["sharpe"] or 0.) <= 0):
            grade = "淘汰"
        elif ((is_["sharpe"] or 0) > 0 and (oos["sharpe"] or 0) >= .5 and oos["return"] > 0
              and (mix["delta"]["sharpe"] or 0.) > 0 and mix["delta"]["max_drawdown"] <= 0):
            grade = "值得深入研究"
        else:
            grade = "仅观察"
        grading[model] = {"id": LABELS[model], "primary_variant": variant, "rating": grade}
    return grading


def study(root, scratch):
    baseline, ref = engine_baseline(root, scratch)
    print("QC-052 native S2-D comparison complete", flush=True)
    records, mixes, data, paths = {}, {}, {}, {}
    for model, name, symbols, timeframe, lookback in VARIANTS:
        market = tape(scratch, symbols, timeframe, model, lookback)
        data[name] = {"period": timeframe, "coins": list(symbols), "slope_lookback": lookback if model == "C" else None,
                      "coverage": market[4]}
        for sizing in ("original", "safe"):
            for cost in COST:
                for window, bounds in PERIODS.items():
                    result, daily = simulate(market, symbols, model, sizing == "safe", cost, bounds)
                    key = (name, sizing, cost, window)
                    records[key] = {"strategy": LABELS[model], "variant": name, "sizing": sizing,
                                    "cost": cost, "period": window, **result}
                    diag = compare(daily, ref[window, cost])
                    records[key]["correlation_vs_s2d_daily"] = diag["correlation"]
                    if sizing == "safe":
                        mixes[key] = {"strategy": LABELS[model], "variant": name, "sizing": sizing, "cost": cost,
                                     "period": window, **diag}
                    paths["|".join(map(str, key))] = dict(zip(daily.index.strftime("%Y-%m-%d"), daily.tolist(), strict=True))
        print(f"QC-052 {name} full matrix complete", flush=True)
    for (period, cost), daily in ref.items():
        paths[f"S2-D|frozen|{cost}|{period}"] = dict(zip(daily.index.strftime("%Y-%m-%d"), daily.tolist(), strict=True))
    return {"study": "QC-052", "cutoff_exclusive_utc": END.isoformat(),
            "intervals": {k: [t.isoformat() for t in bounds] for k, bounds in PERIODS.items()},
            "sources": json.loads((scratch / "coverage.json").read_text(encoding="utf-8")),
            "universe_and_coverage": data, "ratings": rating(records, mixes),
            "trial_records": baseline + list(records.values()), "safe_80_20": list(mixes.values()),
            "daily_returns": paths}


def pct(v):
    return "—" if v is None else f"{100 * v:.2f}%"


def num(v, n=3):
    return "—" if v is None else f"{v:.{n}f}"


def render(result):
    rows = ["# QC-052 BingX 广场四策略四年回放", "",
            "全期 2022-06-01 至 2026-11-28 UTC。IS 截止 2025-06-07，OOS 始于 2025-06-08。"
            "三段分别从现金开始，用此前已观测数据预热，参数保持原样。任何末段未平仓只按市值标记。", "",
            "策略逻辑以研制单提供的详情页转录为依据。行情和结算率取 Binance USD-M，"
            "作为 BingX 策略的跨场所执行代理。1× 单边 5 bps 手续费、零滑点。"
            "2× 单边 10 bps 手续费加 2.28 bps 滑点。盈亏含归档可对齐的资金费，缺档保持未知且不填收益。"
            "候选保留实际结算时点，重复的毫秒偏移记录合并。"
            "4H 柱内结算按开盘价格估算，无法判断止损与结算先后时省略有利资金费。"
            "S2-D 保留原引擎 8H 结算时钟。", "",
            "[Binance 官方数据归档](https://github.com/binance/binance-public-data#data-information)", "",
            "候选预热从 2022-03 开始。ADX、ATR 与 RSI 采用 Wilder，Bollinger 使用总体标准差。"
            "次根开盘执行，固定括弧同柱止损优先。追踪止损及 C 的动态 TP 只用此前已收线的高低与 ATR。"
            "B 安全仓保留 50% 保证金份额并降为 1×，即 0.5× 名义。"
            "C 原版各币名义 1/N，安全版把 2.5% 硬止损折为每币子预算 1% 风险，各币名义 0.4/N。"
            "A/D 安全档为 1% 单笔风险且组合总名义不超过 2×，原版总名义 4.75×。"
            "同一时钟多个入场时按币名排序分配剩余购买力。", "",
            "候选交易统计以净额已闭仓单为单位，S2-D 使用原 runner 并按闭合持仓段计算胜率及盈亏比，"
            "原引擎的累计资金费进入权益但未分摊至每笔持仓段。"
            "爆仓标志为权益归零或回撤达 80%，候选也检查保护性止损前的最差可达权益。"
            "该标志是账户压力口径，不代表复刻 BingX 强平规则。", "",
            "HYPE 没有纳入原版子集。Binance HYPEUSDT 永续于 2025-05-30 上市，缺少此前的长期样本。"
            "主 4H 子集使用 BNB、SOL、GALA、ZEC。"
            "POL 与 SUI 按首个真实交易月/日开始，未把前身或未上市期间填成历史行情。", "",
            "[Binance HYPEUSDT 上市公告](https://www.binance.com/en-NG/support/announcement/detail/9166fe6f7b8a4b438262df3a040b007b)", "",
            "## 评级", "",
            "评级只取指定主版本的 2× 安全仓。OOS 独立 Sharpe 至少 0.5 且有正收益、IS Sharpe 为正、"
            "OOS 组合提高 Sharpe 且回撤不恶化，方列为值得深入研究。OOS 爆仓或独立与组合 Sharpe 同时无改善则淘汰。", ""]
    rows.extend(_table(["策略", "主版本", "评级"], [[r["id"], r["primary_variant"], r["rating"]]
                                                 for r in result["ratings"].values()]))
    rows.extend(["", "## 覆盖", ""])
    rows.extend(_table(["版本", "币池", "上市后缺 K 线", "柱内结算记录", "无法对齐的资金费记录"], [
        [label, ", ".join(x["coins"]), sum(c["missing_after_listing"] for c in x["coverage"].values()),
         sum(c["funding_intrabar_settlements"] for c in x["coverage"].values()),
         sum(c["funding_rows_off_grid"] for c in x["coverage"].values())]
        for label, x in result["universe_and_coverage"].items()]))
    rows.extend(["", "## 全部成本、仓位与时段", ""])
    rows.extend(_table(["策略", "版本", "仓位", "成本", "样本", "CAGR", "Sharpe", "MaxDD", "Calmar", "胜率", "均盈/均亏",
                        "闭仓", "手续费", "滑点", "资金费", "爆仓", "日收益相关"], [
        [r["strategy"], r["variant"], r["sizing"], r["cost"], r["period"], pct(r["cagr"]), num(r["sharpe"]),
         pct(r["max_drawdown"]), num(r["calmar"]), pct(r["win_rate"]), num(r["payoff_ratio"]),
         r["trades"], num(r["fees_usd"], 2), num(r["slippage_usd"], 2), num(r["funding_usd"], 2),
         r["blown_up"], num(r.get("correlation_vs_s2d_daily"))] for r in result["trial_records"]
    ]))
    rows.extend(["", "## 80/20 组合与 S2-D 的差值", "",
                 "安全仓收益与同成本同日历 S2-D 对齐后按日固定 80/20 混合，转划现金摩擦未另估。"
                 "差值回撤使用日收盘，两条路径在同一时间分辨率可比。", ""])
    rows.extend(_table(["策略", "版本", "成本", "样本", "相关", "组合 CAGR", "组合 Sharpe", "组合 MaxDD",
                        "Δ CAGR", "Δ Sharpe", "Δ MaxDD", "Δ Calmar"], [
        [r["strategy"], r["variant"], r["cost"], r["period"], num(r["correlation"]),
         pct(r["combined"]["cagr"]), num(r["combined"]["sharpe"]), pct(r["combined"]["max_drawdown"]),
         pct(r["delta"]["cagr"]), num(r["delta"]["sharpe"]), pct(r["delta"]["max_drawdown"]), num(r["delta"]["calmar"])]
        for r in result["safe_80_20"]
    ]))
    return "\n".join(rows) + "\n"


def self_test():
    assert bracket(Trade(1, 1, 100, 95, 105, 100, 0), (100, 106, 94, 103)) == (95, "stop")
    assert bracket(Trade(-1, 1, 100, 105, 95, 100, 0), (110, 115, 93, 100)) == (110, "stop")
    dates = pd.date_range(START, periods=400, freq="1h")
    close = 100 + np.sin(np.arange(len(dates))/6)
    frame = pd.DataFrame({"close": close, "high": close+1, "low": close-1}, index=dates)
    for model in LABELS:
        left = indicators(frame, model)
        frame2 = frame.copy()
        frame2.iloc[310:] *= 30
        pd.testing.assert_frame_equal(left.iloc[:311], indicators(frame2, model).iloc[:311])
    invalid = pd.DataFrame({"timestamp": [END], "funding_rate": [0.0]})
    try:
        grid_guard(invalid, WARM, END)
    except ValueError:
        pass
    else:
        raise AssertionError("Terminal funding admitted")
    assert PERIODS["IS"][1] == PERIODS["OOS"][0]
    print("QC-052 offline invariant checks PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--repair-terminal-funding", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--workers", type=int, default=14)
    options = parser.parse_args()
    if options.self_test:
        self_test()
        return
    root = Path.cwd().resolve()
    if options.scratch is None:
        parser.error("--scratch is required")
    scratch = scratch_guard(options.scratch, root)
    if options.prepare:
        prepare(root, scratch, options.workers)
        return
    if options.repair_terminal_funding:
        repair_terminal_funding(scratch)
        return
    report = study(root, scratch)
    files = {"json": json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "md": render(report)}
    for suffix, content in files.items():
        with (root / "reports" / f"qc052_bingx_square_audit.{suffix}").open("x", encoding="utf-8") as file:
            file.write(content)
    print("QC-052 all research arms complete", flush=True)


if __name__ == "__main__":
    main()
