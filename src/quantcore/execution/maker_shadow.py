"""Read-only public-quote Maker-first counterfactuals. No order I/O."""

from __future__ import annotations

import math
import re
import shutil
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import httpx

POST_ONLY_LIMIT = "POST_ONLY_LIMIT"
DIRECT_TAKER = "DIRECT_TAKER"
BOOK_TICKER = "https://open-api.bingx.com/openApi/swap/v2/quote/bookTicker"
MAKER_FEE_BPS = 2.0
TAKER_FEE_BPS = 5.0
QC057_BREAK_EVEN = (.275, .431)
BOOK_TABLE = "bingx_perp_snapshots"
SNAPSHOT_SECONDS = 900
DEFAULT_PROBE_SYMBOLS = ("BTC", "ETH", "TRX")
_SYMBOL = re.compile(r"([A-Z0-9]{2,20})(?:/USDT(?::USDT)?|-USDT)?")
_FIELDS = ("ts_utc", "best_bid", "best_ask", "spread_bps", "bid_depth5_usd", "ask_depth5_usd")


def _number(value, *, minimum=None):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) and (minimum is None or result >= minimum) else None


def _positive(value):
    result = _number(value)
    return result if result is not None and result > 0 else None


def parse_symbols(symbols):
    if isinstance(symbols, str):
        symbols = symbols.split(",")
    parsed = []
    for symbol in symbols:
        match = _SYMBOL.fullmatch(symbol.strip().upper())
        if match is None:
            raise ValueError("Use base assets or BingX USDT perpetual symbols")
        parsed.append(match[1])
    if not parsed:
        raise ValueError("At least one symbol is required")
    return tuple(dict.fromkeys(parsed))


@dataclass(frozen=True)
class MakerOrderPlan:
    route: str
    timeout_sec: float
    fallback_route: str | None
    reason: str


def evaluate_maker_decision(
    spread_bps: float | None, timeout_sec: float = 60.0, *,
    emergency: bool = False, reduce_only: bool = False, circuit_breaker: bool = False,
) -> MakerOrderPlan:
    """Choose a hypothetical route before any exchange-facing integration."""
    if emergency or reduce_only or circuit_breaker:
        return MakerOrderPlan(DIRECT_TAKER, 0.0, None, "urgent_or_reduce_only")
    spread, timeout = _positive(spread_bps), _positive(timeout_sec)
    if spread is None or timeout is None:
        return MakerOrderPlan(DIRECT_TAKER, 0.0, None, "invalid_spread_or_timeout")
    return MakerOrderPlan(POST_ONLY_LIMIT, timeout, DIRECT_TAKER, "rest_then_take")


@dataclass(frozen=True)
class _Book:
    bid: float
    ask: float

    @property
    def mid(self):
        return self.bid + (self.ask - self.bid) / 2

    @property
    def spread_bps(self):
        return (self.ask - self.bid) / self.mid * 10_000


def _book(bid, ask):
    bid, ask = _positive(bid), _positive(ask)
    return _Book(bid, ask) if bid is not None and ask is not None and bid <= ask else None


def _touch(side, limit, book):
    if side == "buy":
        strict = book.ask <= limit
        return strict, strict or book.bid < limit
    strict = book.bid >= limit
    return strict, strict or book.ask > limit


def _execution(side, initial, strict, fallback):
    mid = initial.mid
    buy = side == "buy"
    limit = initial.bid if buy else initial.ask
    arrival_market = initial.ask if buy else initial.bid
    direction = 1 if buy else -1
    immediate = TAKER_FEE_BPS + direction * (arrival_market / mid - 1) * 10_000
    chase = None
    if strict:
        cost = MAKER_FEE_BPS + direction * (limit / mid - 1) * 10_000
        route = POST_ONLY_LIMIT
    elif fallback is not None:
        executable = fallback.ask if buy else fallback.bid
        chase = _number(direction * (executable / mid - 1) * 10_000)
        cost = TAKER_FEE_BPS + chase if chase is not None else None
        route = DIRECT_TAKER
    else:
        cost, route = None, None
    return {
        "execution_route": route, "adverse_chase_bps": chase,
        "incremental_chase_bps": chase - (immediate - TAKER_FEE_BPS) if chase is not None else None,
        "direct_taker_cost_bps": immediate, "maker_first_cost_bps": cost,
        "net_saving_bps": immediate - cost if cost is not None else None,
    }


def _percentile(samples, fraction):
    if not samples:
        return None
    values = sorted(samples)
    rank = (len(values) - 1) * fraction
    lower = int(rank)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (rank - lower)


def _distribution(samples):
    return {"samples": len(samples), "median": _percentile(samples, .5), "p90": _percentile(samples, .9)}


def _verdict(strict_rate, net):
    if strict_rate is None or net is None:
        return "INSUFFICIENT_DATA"
    if strict_rate >= QC057_BREAK_EVEN[1] and net > 0:
        return "RECOMMEND_MAKER_FIRST"
    return "DO_NOT_ENABLE"


def _file_id(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def _readonly_collector_db(path):
    """Use a stable local copy when WAL contains data; never open a writer on source."""
    original = Path(path)
    path = original.resolve()
    for candidate in (original, path):
        parts = {piece.casefold() for piece in candidate.parts}
        if (any(piece == ".env" or piece.startswith(".env.") for piece in parts)
                or {"notes", "claude"} <= parts or candidate.name.casefold().startswith(("quantcore_paper", "quantcore_live"))):
            raise ValueError("Only a collector database is allowed")
    if path.suffix.casefold() not in {".db", ".sqlite", ".sqlite3"}:
        raise ValueError("Expected a SQLite collector file")
    wal, journal = Path(f"{path}-wal"), Path(f"{path}-journal")
    initial = _file_id(path), _file_id(wal), _file_id(journal)
    if initial[0] is None or not path.is_file():
        raise FileNotFoundError("Collector database is absent")
    if initial[2] is not None:
        raise RuntimeError("Collector database has a rollback journal; retry with a stable backup")

    def snapshot(conn):
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA trusted_schema=OFF")
        return conn

    if initial[1] is None or initial[1][2] == 0:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
            yield snapshot(conn)
        if initial != (_file_id(path), _file_id(wal), _file_id(journal)):
            raise RuntimeError("Collector database changed during replay; retry with a stable backup")
        return
    with TemporaryDirectory(prefix="qc058-book-") as directory:
        copy = Path(directory) / "microstructure.db"
        shutil.copyfile(path, copy)
        shutil.copyfile(wal, Path(f"{copy}-wal"))
        if initial != (_file_id(path), _file_id(wal), _file_id(journal)):
            raise RuntimeError("Collector database changed during snapshot; retry with a stable backup")
        with closing(sqlite3.connect(copy.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            yield snapshot(conn)


def _timestamp(value):
    try:
        stamp = datetime.fromisoformat(value)
        return stamp.astimezone(timezone.utc) if stamp.utcoffset() is not None else None
    except (TypeError, ValueError, OverflowError):
        return None


def _average(values):
    return mean(values) if values else None


def _observe_symbol(rows, notionals):
    spreads, bid_depths, ask_depths = [], [], []
    paired = strict_count = loose_count = total = 0
    chases, baseline, maker_cost, savings = [], [], [], []
    previous = None
    first = last = None

    for row in rows:
        total += 1
        stamp = _timestamp(row["ts_utc"])
        if stamp is not None:
            first = min(first, stamp) if first is not None else stamp
            last = max(last, stamp) if last is not None else stamp
        quote = _book(row["best_bid"], row["best_ask"])
        spread = _number(row["spread_bps"], minimum=0)
        if spread is None and quote is not None:
            spread = quote.spread_bps
        if spread is not None:
            spreads.append(spread)
        for key, samples in (("bid_depth5_usd", bid_depths), ("ask_depth5_usd", ask_depths)):
            amount = _number(row[key], minimum=0)
            if amount is not None:
                samples.append(amount)

        if previous is not None and stamp is not None and quote is not None:
            earlier, initial = previous
            if (stamp - earlier).total_seconds() == SNAPSHOT_SECONDS and initial.ask > initial.bid:
                paired += 1
                for side, limit in (("buy", initial.bid), ("sell", initial.ask)):
                    strict, loose = _touch(side, limit, quote)
                    strict_count += strict
                    loose_count += loose
                    result = _execution(side, initial, strict, quote)
                    if result["maker_first_cost_bps"] is not None:
                        baseline.append(result["direct_taker_cost_bps"])
                        maker_cost.append(result["maker_first_cost_bps"])
                        savings.append(result["net_saving_bps"])
                    if result["adverse_chase_bps"] is not None:
                        chases.append(result["adverse_chase_bps"])
        previous = (stamp, quote) if stamp is not None and quote is not None else None

    bid, ask = _distribution(bid_depths), _distribution(ask_depths)
    multiples = {
        str(notional): {
            side: _number(summary["median"] / notional) if summary["median"] is not None else None
            for side, summary in (("bid", bid), ("ask", ask))
        }
        for notional in notionals
    }
    legs = paired * 2
    strict_rate = strict_count / legs if legs else None
    net = _average(savings)
    return {
        "snapshots": total, "first_utc": first.isoformat() if first else None,
        "last_utc": last.isoformat() if last else None,
        "spread_bps": _distribution(spreads), "bid_depth5_usd": bid, "ask_depth5_usd": ask,
        "median_depth_multiple_by_notional": multiples, "paired_windows": paired, "eligible_legs": legs,
        "strict_touches": strict_count, "loose_touches": loose_count,
        "strict_touch_rate": strict_rate, "loose_touch_rate": loose_count / legs if legs else None,
        "adverse_chase_bps": _average(chases), "chase_samples": len(chases),
        "direct_taker_cost_bps": _average(baseline), "maker_first_cost_bps": _average(maker_cost),
        "net_saving_bps": net, "verdict": _verdict(strict_rate, net),
    }


def analyze_microstructure_db(db_path, order_notional_usd=30.0):
    """Analyze the QC-054 SQLite's adjacent 15-minute observations."""
    notional = _positive(order_notional_usd)
    if notional is None:
        raise ValueError("Order notional must be positive and finite")
    notionals = tuple(dict.fromkeys((30.0, 100.0, 300.0, notional)))
    rows_by_symbol, warnings = {}, []
    with _readonly_collector_db(db_path) as conn:
        columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({BOOK_TABLE})")}
        table = conn.execute("SELECT type FROM sqlite_schema WHERE name=?", (BOOK_TABLE,)).fetchone()
        if table is None or table["type"] != "table":
            warnings.append("missing_book_table")
        elif "symbol" not in columns:
            warnings.append("missing_fields:symbol")
        else:
            missing = set(_FIELDS) - columns
            if missing:
                warnings.append("missing_fields:" + ",".join(sorted(missing)))
            selected = ", ".join(field if field in columns else f"NULL AS {field}" for field in _FIELDS)
            cursor = conn.execute(f"SELECT symbol, {selected} FROM {BOOK_TABLE} ORDER BY symbol, ts_utc")
            for symbol, rows in groupby(cursor, key=lambda row: row["symbol"]):
                if isinstance(symbol, str) and _SYMBOL.fullmatch(symbol):
                    rows_by_symbol[symbol] = _observe_symbol(rows, notionals)

    observed = [record for record in rows_by_symbol.values() if record["eligible_legs"]]
    portfolio = {"symbols_with_paired_windows": len(observed),
                 "eligible_legs": sum(row["eligible_legs"] for row in observed)}
    for field in ("strict_touch_rate", "loose_touch_rate", "adverse_chase_bps",
                  "direct_taker_cost_bps", "maker_first_cost_bps", "net_saving_bps"):
        portfolio[field] = _average([row[field] for row in observed if row[field] is not None])
    portfolio["verdict"] = _verdict(portfolio["strict_touch_rate"], portfolio["net_saving_bps"])
    return {
        "mode": "replay", "order_notional_usd": notional, "snapshot_seconds": SNAPSHOT_SECONDS,
        "account_fees_bps": {"maker": MAKER_FEE_BPS, "taker": TAKER_FEE_BPS},
        "qc057_break_even_touch_rate": list(QC057_BREAK_EVEN),
        "portfolio_weighting": "equal_weight_per_symbol_with_eligible_legs",
        "evidence": "adjacent_snapshot_touch_proxy_only; queue position and within-window fills are unobserved",
        "symbols": rows_by_symbol, "portfolio": portfolio, "warnings": warnings,
    }


def _fetch_books(client, symbols, timeout):
    try:
        response = client.get(BOOK_TICKER, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or str(payload.get("code")) != "0":
            return {}, "invalid_venue_response"
        data = payload.get("data")
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            return {}, "invalid_venue_response"
    except httpx.HTTPStatusError as exc:
        return {}, f"http_{exc.response.status_code}"
    except httpx.TimeoutException:
        return {}, "request_timeout"
    except httpx.RequestError:
        return {}, "transport_error"
    except ValueError:
        return {}, "invalid_json"

    wanted = {f"{symbol}-USDT": symbol for symbol in symbols}
    books, seen = {}, set()
    for row in data:
        if not isinstance(row, dict) or not isinstance(row.get("symbol"), str):
            continue
        symbol = wanted.get(row["symbol"])
        if symbol is None:
            continue
        if symbol in seen:
            books.pop(symbol, None)
            continue
        seen.add(symbol)
        if quote := _book(row.get("bidPrice"), row.get("askPrice")):
            books[symbol] = quote
    return books, None


def _probe_leg(side, initial, observations, fallback, windows, horizon, poll):
    limit = initial.bid if side == "buy" else initial.ask
    strict_at = loose_at = None
    for elapsed, quote in observations:
        strict, loose = _touch(side, limit, quote)
        if strict and strict_at is None:
            strict_at = elapsed
        if loose and loose_at is None:
            loose_at = elapsed

    def by_deadline(touched_at, cutoff):
        if touched_at is not None and touched_at <= cutoff:
            return True
        if any(cutoff - poll <= elapsed <= cutoff for elapsed, _ in observations):
            return False
        return None

    fallback_quote = fallback[1] if fallback is not None and strict_at is None else None
    fallback_price = (fallback_quote.ask if side == "buy" else fallback_quote.bid) if fallback_quote else None
    return {
        "limit_price": limit, "strict_touch_elapsed_sec": strict_at, "loose_touch_elapsed_sec": loose_at,
        "strict_touch_by_sec": {str(limit): by_deadline(strict_at, limit) for limit in windows},
        "loose_touch_by_sec": {str(limit): by_deadline(loose_at, limit) for limit in windows},
        "fallback_quote_elapsed_sec": fallback[0] if fallback_quote else None, "fallback_price": fallback_price,
        **_execution(side, initial, strict_at is not None and strict_at <= horizon, fallback_quote),
    }


def run_live_maker_shadow_probe(
    symbols, horizon_sec=60, poll_sec=2.0, timeout=10.0, *,
    transport=None, monotonic=time.monotonic, sleep=time.sleep,
):
    """Poll public best quotes on a monotonic schedule and emit hypothetical outcomes."""
    symbols = parse_symbols(symbols)
    horizon, poll, request_timeout = map(_positive, (horizon_sec, poll_sec, timeout))
    if horizon is None or poll is None or poll < 1 or request_timeout is None:
        raise ValueError("Use positive horizon and timeout and poll at least one second apart")
    windows = sorted({cutoff for cutoff in (15, 30, 60) if cutoff <= horizon} | {horizon})
    windows = [int(value) if value == int(value) else value for value in windows]
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    errors, missing = [], {}
    observations, fallback = {symbol: [] for symbol in symbols}, {}
    requests = 0

    with httpx.Client(timeout=request_timeout, trust_env=False, follow_redirects=False, transport=transport) as client:
        def collect(timeout_sec):
            nonlocal requests, last_sent
            last_sent = monotonic()
            requests += 1
            quotes, error = _fetch_books(client, symbols, timeout_sec)
            if error is not None:
                errors.append({"request": requests, "type": error})
            for symbol in set(symbols) - quotes.keys():
                missing[symbol] = missing.get(symbol, 0) + 1
            return quotes

        last_sent = monotonic()
        initial = collect(request_timeout)
        initial = {symbol: quote for symbol, quote in initial.items() if quote.ask > quote.bid}
        started = monotonic()
        deadline = started + horizon
        offset = poll
        while initial:
            final = offset > horizon - 1
            due = deadline if final else started + offset
            wake_at = max(due, last_sent + 1)
            if final or wake_at < deadline:
                delay = wake_at - monotonic()
                if delay > 0:
                    sleep(delay)
                after_wait = monotonic()
                if final or after_wait < min(due + poll, deadline):
                    limit = request_timeout if final else min(request_timeout, deadline - after_wait)
                    quotes = collect(limit)
                    elapsed = monotonic() - started
                    for symbol, quote in quotes.items():
                        if symbol in initial:
                            if elapsed <= horizon:
                                observations[symbol].append((elapsed, quote))
                            if elapsed >= horizon:
                                fallback.setdefault(symbol, (elapsed, quote))
            if final:
                break
            offset = max(offset + poll, math.ceil((monotonic() - started) / poll) * poll)

    records = {}
    for symbol in symbols:
        book = initial.get(symbol)
        if book is None:
            records[symbol] = {"status": "no_resting_quote", "missing_quotes": missing.get(symbol, 0)}
            continue
        records[symbol] = {
            "status": "observed" if observations[symbol] or symbol in fallback else "no_followup_quote",
            "best_bid": book.bid, "best_ask": book.ask, "mid_price": book.mid, "spread_bps": book.spread_bps,
            "followup_snapshots": len(observations[symbol]), "missing_quotes": missing.get(symbol, 0),
            **{side: _probe_leg(side, book, observations[symbol], fallback.get(symbol), windows, horizon, poll)
               for side in ("buy", "sell")},
        }
    legs = [records[symbol][side] for symbol in initial for side in ("buy", "sell")]
    final_key = str(windows[-1])
    known = [leg for leg in legs if leg["strict_touch_by_sec"][final_key] is not None]
    modeled = [leg for leg in legs if leg["net_saving_bps"] is not None]
    return {
        "mode": "live_shadow", "started_utc": started_utc, "horizon_sec": horizon, "poll_sec": poll,
        "http_requests": requests, "errors": errors,
        "evidence": "public sampled quote crossing only; no order was placed and queue/size are unverified",
        "symbols": records,
        "portfolio": {
            "eligible_legs": len(legs), "observed_legs_at_horizon": len(known), "modeled_legs": len(modeled),
            "strict_touch_rate": _average([leg["strict_touch_by_sec"][final_key] for leg in known]),
            "net_saving_bps": _average([leg["net_saving_bps"] for leg in modeled]),
        },
    }
