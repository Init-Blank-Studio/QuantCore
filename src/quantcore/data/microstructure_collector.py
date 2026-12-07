"""Collect public market snapshots into a private, bounded SQLite database."""

from __future__ import annotations

import asyncio
import json
import math
import re
import shutil
import sqlite3
import time
from contextlib import AsyncExitStack, closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median

import httpx

DEFAULT_DB = Path("data/microstructure_collector.db")
DEFAULT_SYMBOLS = ("BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "LINK", "LTC", "SUI", "TRX")
BINGX = "https://open-api.bingx.com/openApi/swap/v2/quote"
BINANCE = "https://fapi.binance.com"
DERIBIT = "https://www.deribit.com/api/v2/public"
APP_ID = 0x51433054
NETWORK_BUDGET = 13.0
BINGX_DEPTH_LIMIT = 20
BINGX_IMPACT_FIELDS = ("buy1000", "sell1000")
TABLE_FIELDS = {
    "bingx_perp_snapshots": (
        "best_bid", "best_ask", "mid_price", "spread_bps", "bid_depth5_usd", "ask_depth5_usd",
        "imbalance_top5", "mark_price", "index_price", "mark_index_basis_bps", "funding_rate",
        "next_funding_time_utc", "open_interest_usd", *BINGX_IMPACT_FIELDS,
    ),
    "binance_perp_snapshots": (
        "best_bid", "best_ask", "spread_bps", "mark_price", "index_price", "funding_rate",
        "open_interest_usd", "bingx_vs_binance_mid_bps", "global_long_short_ratio", "taker_buy_sell_ratio",
    ),
    "deribit_options_snapshots": (
        "dvol", "index_price", "perpetual_index_price", "expiry_utc", "atm_iv",
        "put_25d_iv", "call_25d_iv", "skew_25d",
    ),
}
OPTIONAL = {"bingx_vs_binance_mid_bps", "global_long_short_ratio", "taker_buy_sell_ratio",
            *BINGX_IMPACT_FIELDS}
TABLES = (*TABLE_FIELDS, "collector_runs")
TEXT_FIELDS = {"next_funding_time_utc", "expiry_utc"}


def parse_symbols(raw: str) -> tuple[str, ...]:
    symbols = tuple(dict.fromkeys(part.strip().upper() for part in raw.split(",")))
    if not 1 <= len(symbols) <= 12 or not all(re.fullmatch(r"[A-Z0-9]{2,20}", symbol) for symbol in symbols):
        raise ValueError("Provide 1 to 12 comma-separated base asset symbols")
    return symbols


def _number(value, *, positive=False, nonnegative=False) -> float:
    if isinstance(value, bool):
        raise ValueError("Invalid numeric field")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0) or (nonnegative and result < 0):
        raise ValueError("Invalid numeric field")
    return result


def _utc_ms(value) -> datetime:
    return datetime.fromtimestamp(_number(value, positive=True) / 1000, tz=timezone.utc)


def _utc_text(stamp: datetime) -> str:
    return stamp.astimezone(timezone.utc).isoformat(timespec="seconds")


def _book(bid, ask) -> dict:
    bid, ask = _number(bid, positive=True), _number(ask, positive=True)
    if bid > ask:
        raise ValueError("Crossed order book")
    mid = bid + (ask - bid) / 2
    return {"best_bid": bid, "best_ask": ask, "mid_price": mid, "spread_bps": _number((ask - bid) / mid * 10_000)}


def _impact_bps(levels, mid, direction):
    remaining = 1_000.
    quantities = []
    for price, available in levels:
        dollars = min(remaining, price * available)
        quantities.append(dollars / price)
        remaining -= dollars
        if remaining <= 1e-9:
            vwap = (1_000. - remaining) / math.fsum(quantities)
            return _number(direction * (vwap / mid - 1) * 10_000)
    return None


def _bingx_depth(data: dict) -> dict:
    bids, asks = data["bids"], data["asks"]
    if len(bids) < 5 or len(asks) < 5:
        raise ValueError("Incomplete top-five order book")
    bid, ask = ([(_number(p, positive=True), _number(q, positive=True)) for p, q in levels]
                for levels in (bids, asks))
    if (any(left[0] <= right[0] for left, right in zip(bid, bid[1:]))
            or any(left[0] >= right[0] for left, right in zip(ask, ask[1:]))):
        raise ValueError("Unsorted order book")
    result = _book(bid[0][0], ask[0][0])
    bid_usd, ask_usd = (_number(sum(p * q for p, q in levels[:5]), positive=True) for levels in (bid, ask))
    total = _number(bid_usd + ask_usd, positive=True)
    return {**result, "bid_depth5_usd": bid_usd, "ask_depth5_usd": ask_usd,
            "imbalance_top5": (bid_usd - ask_usd) / total,
            "buy1000": _impact_bps(ask, result["mid_price"], 1),
            "sell1000": _impact_bps(bid, result["mid_price"], -1)}


def _premium(data: dict, *, bingx=False) -> dict:
    mark, index = (_number(data[key], positive=True) for key in ("markPrice", "indexPrice"))
    result = {"mark_price": mark, "index_price": index, "funding_rate": _number(data["lastFundingRate"])}
    if bingx:
        result.update(mark_index_basis_bps=_number((mark / index - 1) * 10_000),
                      next_funding_time_utc=_utc_text(_utc_ms(data["nextFundingTime"])))
    return result


def _index_by_symbol(data: list) -> dict:
    if not isinstance(data, list):
        raise ValueError("Expected symbol list")
    return {row["symbol"]: row for row in data if isinstance(row, dict) and isinstance(row.get("symbol"), str)}


def _own_symbol(data: dict, expected: str) -> dict:
    if data["symbol"] != expected:
        raise ValueError("Mismatched exchange symbol")
    return data


def _curve_chain(data: list, symbol: str, now: datetime) -> tuple[dict, float | None]:
    if not isinstance(data, list):
        raise ValueError("Expected option summary rows")
    months = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
    name_pattern = re.compile(rf"{symbol}-(\d{{1,2}})([A-Z]{{3}})(\d{{2}})-(\d+(?:[d.]\d+)?)-([CP])")
    by_expiry = {}
    indices, delivery_prices = [], []
    for item in data:
        if not isinstance(item, dict):
            continue
        name = str(item.get("instrument_name", ""))
        match = name_pattern.fullmatch(name)
        if match is None:
            continue
        day, month, year, raw_strike, side = match.groups()
        # An expiry future can supply the IV forward without representing the spot index.
        for field, prices in (("underlying_price", indices), ("estimated_delivery_price", delivery_prices)):
            if field == "underlying_price" and item.get("underlying_index") not in {"index_price", f"{symbol.lower()}_usd"}:
                continue
            try:
                prices.append(_number(item.get(field), positive=True))
            except (TypeError, ValueError, OverflowError):
                pass
        try:
            expiry = datetime(2000 + int(year), months.index(month) + 1, int(day), 8, tzinfo=timezone.utc)
            forward = _number(item["underlying_price"], positive=True)
            if not now + timedelta(days=7) <= expiry <= now + timedelta(days=35):
                continue
            strike = _number(raw_strike.replace("d", "."), positive=True)
            iv = _number(item["mark_iv"], positive=True)
            years = (expiry - now).total_seconds() / (365 * 86_400)
            sigma_t = iv / 100 * math.sqrt(years)
            if not 0 < sigma_t < 4:
                continue
            # The venue reports a forward for IV calculations. Black-76 forward
            # delta (undiscounted) uses each strike's own IV and time to expiry.
            d1 = ((math.log(forward) - math.log(strike)) / sigma_t) + sigma_t / 2
            call_delta = .5 * math.erfc(-d1 / math.sqrt(2))
            delta = call_delta if side == "C" else call_delta - 1
            by_expiry.setdefault(expiry, {}).setdefault(side, {})[strike] = (iv, delta, forward)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue

    prices = indices or delivery_prices
    index = median(prices) if prices else None
    for expiry in sorted(by_expiry, key=lambda date: (abs(date - now - timedelta(days=30)), date)):
        chain = by_expiry[expiry]
        calls, puts = chain.get("C", {}), chain.get("P", {})
        strikes = calls.keys() & puts.keys()
        if strikes:
            atm = min(strikes, key=lambda k: (abs(k - calls[k][2] / 2 - puts[k][2] / 2), k))
            return {
                "expiry_utc": _utc_text(expiry),
                "atm_iv": calls[atm][0] / 2 + puts[atm][0] / 2,
                "calls": list(calls.values()), "puts": list(puts.values()),
            }, index
    return {}, index


def _wing_iv(quotes: list, target: float) -> float:
    by_delta = {delta: iv for iv, delta, _ in quotes if (delta > 0) == (target > 0)}
    if target in by_delta:
        return by_delta[target]
    below = max((delta for delta in by_delta if delta < target), default=None)
    above = min((delta for delta in by_delta if delta > target), default=None)
    if below is not None and above is not None and max(target - below, above - target) <= .15:
        return by_delta[below] + (by_delta[above] - by_delta[below]) * (target - below) / (above - below)
    nearest = min(by_delta, key=lambda delta: abs(delta - target), default=None)
    if nearest is None or abs(nearest - target) > .075:
        raise ValueError("25-delta not observed")
    return by_delta[nearest]


class _PublicReads:
    def __init__(self, clients: dict[str, httpx.AsyncClient], deadline: float):
        self.clients = clients
        self.deadline = deadline
        self.errors = {}

    def parse(self, label, parser, data):
        if data is None:
            return None
        try:
            return parser(data)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError, OSError):
            self.errors[label] = "invalid_data"
            return None

    async def get(self, label, url, *, params=None, envelope=None, send_at=None, parser=lambda data: data):
        try:
            async with asyncio.timeout_at(self.deadline):
                if send_at is not None:
                    await asyncio.sleep(max(0, send_at - asyncio.get_running_loop().time()))
                response = await self.clients[label.split("/", 1)[0]].get(url, params=params)
                response.raise_for_status()
                data = response.json()
                if envelope == "bingx":
                    if str(data["code"]) != "0":
                        raise ValueError("BingX request unsuccessful")
                    data = data["data"]
                elif envelope == "deribit":
                    data = data["result"]
                if data is None:
                    raise ValueError("Empty result")
        except httpx.HTTPStatusError as exc:
            self.errors[label] = f"http_{exc.response.status_code}"
        except (TimeoutError, httpx.TimeoutException):
            self.errors[label] = "timeout"
        except httpx.RequestError:
            self.errors[label] = "transport_error"
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            self.errors[label] = "invalid_response"
        else:
            return self.parse(label, parser, data)
        return None


async def _deribit(reads, symbol, now):
    label = f"deribit/{symbol}"
    millis = int(now.timestamp() * 1000)

    def dvol(result):
        # Keep the latest completed minute within the requested recent window.
        latest = max((row for row in result["data"] if millis - 600_000 <= row[0] <= millis - 60_000),
                     key=lambda row: row[0])
        return _number(latest[4], positive=True)

    curve, volatility = await asyncio.gather(
        reads.get(f"{label}/curve", f"{DERIBIT}/get_book_summary_by_currency",
                  params={"currency": symbol, "kind": "option"}, envelope="deribit",
                  parser=lambda data: _curve_chain(data, symbol, now)),
        reads.get(f"{label}/dvol", f"{DERIBIT}/get_volatility_index_data",
                  params={"currency": symbol, "resolution": "60",
                          "start_timestamp": millis - 600_000, "end_timestamp": millis},
                  envelope="deribit", parser=dvol),
    )
    row = {"dvol": volatility}
    surface, index = curve or ({}, None)
    if index is None:
        slots = (f"{label}/curve", f"{label}/dvol")
        if all(reads.errors.get(slot) not in {"http_429", "timeout"} for slot in slots):
            # At most one fallback per coin, staggered if both symbols need it.
            index = await reads.get(
                f"{label}/index", f"{DERIBIT}/get_index_price", envelope="deribit",
                params={"index_name": f"{symbol.lower()}_usd"},
                send_at=asyncio.get_running_loop().time() + (.15 if symbol == "ETH" else 0),
                parser=lambda data: _number(data["index_price"], positive=True),
            )
    if index is None and curve is not None:
        reads.errors.setdefault(f"{label}/index", "missing_index")
    if index is not None:
        # The inverse perpetual references the same BTC/USD or ETH/USD index.
        row.update(index_price=index, perpetual_index_price=index)
    if not surface:
        reads.errors.setdefault(f"{label}/curve", "no_paired_expiry")
        return row
    row.update(expiry_utc=surface["expiry_utc"], atm_iv=surface["atm_iv"])
    row["put_25d_iv"] = reads.parse(f"{label}/put_25d", lambda quotes: _wing_iv(quotes, -.25), surface["puts"])
    row["call_25d_iv"] = reads.parse(f"{label}/call_25d", lambda quotes: _wing_iv(quotes, .25), surface["calls"])
    if row["put_25d_iv"] is not None and row["call_25d_iv"] is not None:
        row["skew_25d"] = row["put_25d_iv"] - row["call_25d_iv"]
    return row


async def _snapshots(clients, symbols, now, budget, pace, ratios):
    loop = asyncio.get_running_loop()
    started = loop.time()
    reads = _PublicReads(clients, started + budget)
    bingx_premium = asyncio.create_task(reads.get(
        "bingx/premium", f"{BINGX}/premiumIndex", envelope="bingx", parser=_index_by_symbol,
    ))
    binance_premium = asyncio.create_task(reads.get(
        "binance/premium", f"{BINANCE}/fapi/v1/premiumIndex", parser=_index_by_symbol,
    ))

    async def bingx(symbol, offset):
        market = f"{symbol}-USDT"
        label = f"bingx/{symbol}"
        depth, base_oi = await asyncio.gather(
            reads.get(f"{label}/depth", f"{BINGX}/depth", params={"symbol": market, "limit": BINGX_DEPTH_LIMIT},
                      envelope="bingx", send_at=started + offset, parser=_bingx_depth),
            reads.get(f"{label}/oi", f"{BINGX}/openInterest", params={"symbol": market},
                      envelope="bingx", send_at=started + offset + pace / 2,
                      parser=lambda data: _number(_own_symbol(data, market)["openInterest"], nonnegative=True)),
        )
        premiums = await bingx_premium
        premium = reads.parse(f"{label}/premium", lambda data: _premium(data[market], bingx=True), premiums)
        row = {**(depth or {}), **(premium or {})}
        if base_oi is not None and premium:
            row["open_interest_usd"] = reads.parse(
                f"{label}/oi_usd", lambda qty: _number(qty * premium["mark_price"]), base_oi,
            )
        return row

    async def binance(symbol, offset):
        market = f"{symbol}USDT"
        label = f"binance/{symbol}"
        def read_book(data):
            data = _own_symbol(data, market)
            return _book(data["bidPrice"], data["askPrice"])

        book_task = asyncio.create_task(reads.get(
            f"{label}/book", f"{BINANCE}/fapi/v1/ticker/bookTicker", params={"symbol": market},
            send_at=started + offset, parser=read_book,
        ))
        oi = reads.get(f"{label}/oi", f"{BINANCE}/fapi/v1/openInterest", params={"symbol": market},
                       parser=lambda data: _number(_own_symbol(data, market)["openInterest"], nonnegative=True))

        async def ratio(endpoint, field):
            def parse(data):
                item = data[-1]
                if "symbol" in item or field == "longShortRatio":
                    _own_symbol(item, market)
                measured = _utc_ms(item["timestamp"])
                if not now - timedelta(minutes=45) <= measured <= now:
                    raise ValueError("Stale or future Binance ratio")
                return _number(item[field], nonnegative=True)
            return await reads.get(f"{label}/{field}", f"{BINANCE}/futures/data/{endpoint}",
                                   params={"symbol": market, "limit": 1, "period": "15m"}, parser=parse)

        row = {}
        if ratios:
            base_oi, ls, taker = await asyncio.gather(
                oi, ratio("globalLongShortAccountRatio", "longShortRatio"), ratio("takerlongshortRatio", "buySellRatio"),
            )
            row.update(global_long_short_ratio=ls, taker_buy_sell_ratio=taker)
        else:
            base_oi = await oi
        book, premiums = await asyncio.gather(book_task, binance_premium)
        premium = reads.parse(f"{label}/premium", lambda data: _premium(data[market]), premiums)
        row.update(book or {})
        row.update(premium or {})
        if base_oi is not None and premium:
            row["open_interest_usd"] = reads.parse(
                f"{label}/oi_usd", lambda qty: _number(qty * premium["mark_price"]), base_oi,
            )
        return row

    a, b, c = await asyncio.gather(
        asyncio.gather(*(bingx(symbol, i * pace) for i, symbol in enumerate(symbols))),
        asyncio.gather(*(binance(symbol, i * pace) for i, symbol in enumerate(symbols))),
        asyncio.gather(*(_deribit(reads, symbol, now) for symbol in ("BTC", "ETH"))),
    )
    for symbol, left, right in zip(symbols, a, b, strict=True):
        if "mid_price" in left and "mid_price" in right:
            right["bingx_vs_binance_mid_bps"] = reads.parse(
                f"cross/{symbol}/mid", lambda mid: _number((mid / right["mid_price"] - 1) * 10_000), left["mid_price"],
            )
    rows = dict(zip(TABLE_FIELDS, (dict(zip(symbols, a)), dict(zip(symbols, b)), dict(zip(("BTC", "ETH"), c)))))
    return rows, reads.errors


def _bytes(path):
    sizes = 0
    for suffix in ("", "-wal", "-shm", "-journal"):
        try:
            sizes += Path(f"{path}{suffix}").stat().st_size
        except FileNotFoundError:
            pass
    return sizes


def _collector_path(path: Path) -> Path:
    path = path.resolve()
    if path.name.casefold().startswith(("quantcore_paper.", "quantcore_live")) or path.name.casefold() == "market-data.lock":
        raise ValueError("Collector must use an independent database")
    return path


def _readonly(path):
    wal = Path(f"{path}-wal")
    try:
        has_wal = wal.stat().st_size > 0
    except FileNotFoundError:
        has_wal = False
    # With no WAL frames, immutable mode avoids creating sidecars for a status read.
    uri = path.as_uri() + ("?mode=ro" if has_wal else "?mode=ro&immutable=1")
    conn = sqlite3.connect(uri, uri=True, timeout=.2)
    conn.execute("PRAGMA query_only=ON")
    return conn


def _verify_owner(conn):
    if conn.execute("PRAGMA application_id").fetchone()[0] != APP_ID:
        raise ValueError("Not a QuantCore collector database")


def _checkpoint(conn):
    if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
        raise RuntimeError("Collector WAL has an active reader")


def _initialize(conn, fresh):
    if fresh:
        conn.execute("PRAGMA auto_vacuum=FULL")
    else:
        _verify_owner(conn)
    if conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
        raise RuntimeError("Collector could not enable WAL")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA journal_size_limit=0")
    if fresh:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(f"PRAGMA application_id={APP_ID}")
            for table, fields in TABLE_FIELDS.items():
                columns = ", ".join(f"{key} {'TEXT' if key in TEXT_FIELDS else 'REAL'}" for key in fields)
                conn.execute(f"""CREATE TABLE {table} (
                    ts_utc TEXT NOT NULL, symbol TEXT NOT NULL, {columns}, PRIMARY KEY(ts_utc, symbol)
                ) WITHOUT ROWID""")
                conn.execute(f"CREATE INDEX {table}_symbol_ts ON {table}(symbol, ts_utc)")
            conn.execute("""CREATE TABLE collector_runs (
                ts_utc TEXT PRIMARY KEY, started_utc TEXT NOT NULL, elapsed_seconds REAL NOT NULL,
                success_count INTEGER NOT NULL, failure_count INTEGER NOT NULL, rows_written INTEGER NOT NULL,
                db_bytes INTEGER NOT NULL, errors_json TEXT NOT NULL, warnings_json TEXT NOT NULL
            ) WITHOUT ROWID""")
    _checkpoint(conn)
    if not fresh:
        changed = False
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in conn.execute("PRAGMA table_info(bingx_perp_snapshots)")}
            for name in BINGX_IMPACT_FIELDS:
                if name not in columns:
                    conn.execute(f"ALTER TABLE bingx_perp_snapshots ADD COLUMN {name} REAL")
                    changed = True
        if changed:
            _checkpoint(conn)


def _cleanup(conn, path, cutoff, cap, free_reserve):
    """Prune entire timestamp batches, preserving alignment across the three feeds."""
    warnings = {}
    while True:
        free = shutil.disk_usage(path.parent).free
        if free < free_reserve // 4:
            raise RuntimeError("Insufficient free disk space for safe WAL maintenance")
        size_limited = _bytes(path) > cap or free < free_reserve
        where = "" if size_limited else "WHERE ts_utc < ?"
        query = " UNION ".join(
            f"SELECT ts_utc FROM (SELECT DISTINCT ts_utc FROM {table} {where} ORDER BY ts_utc LIMIT 64)"
            for table in TABLES
        )
        timestamps = [row[0] for row in conn.execute(
            f"SELECT ts_utc FROM ({query}) ORDER BY ts_utc LIMIT 64", () if size_limited else (cutoff,) * len(TABLES),
        )]
        if not timestamps:
            if size_limited:
                raise RuntimeError("Collector cannot reserve sufficient disk space")
            return [f"{reason}: {count} timestamp buckets pruned" for reason, count in warnings.items()]
        placeholders = ",".join("?" for _ in timestamps)
        with conn:
            for table in TABLES:
                conn.execute(f"DELETE FROM {table} WHERE ts_utc IN ({placeholders})", timestamps)
        _checkpoint(conn)
        reason = "space_limit" if size_limited else "retention"
        warnings[reason] = warnings.get(reason, 0) + len(timestamps)


def _store(conn, rows, stamp):
    written = 0
    for table, fields in TABLE_FIELDS.items():
        columns = ", ".join(("ts_utc", "symbol", *fields))
        placeholders = ",".join("?" for _ in range(len(fields) + 2))
        values = [(stamp, symbol, *(row.get(field) for field in fields)) for symbol, row in rows[table].items()
                  if any(row.get(field) is not None for field in fields)]
        written += conn.executemany(f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", values).rowcount
    return written


def _counts(rows):
    complete = expected = 0
    for table, fields in TABLE_FIELDS.items():
        required = set(fields) - OPTIONAL
        for row in rows[table].values():
            expected += 1
            complete += all(row.get(field) is not None for field in required)
    return complete, expected - complete


async def collect_once(
    path: Path = DEFAULT_DB, *, symbols=DEFAULT_SYMBOLS, timeout=10.0, max_db_mb=1024, retention_days=365,
    ratios=True, transport=None, now=None, pace=1.03, budget=NETWORK_BUDGET,
):
    """Collect at most one immutable record per quarter-hour bucket and instrument."""
    if not math.isfinite(timeout) or timeout <= 0 or not math.isfinite(max_db_mb) or max_db_mb < .25 or retention_days < 1:
        raise ValueError("Timeout must be positive, DB cap at least 0.25 MiB, and retention at least one day")
    symbols = parse_symbols(",".join(symbols))
    started = time.monotonic()
    now = datetime.now(timezone.utc) if now is None else now
    if now.utcoffset() is None:
        raise ValueError("Collection timestamp must include a timezone")
    now = now.astimezone(timezone.utc)
    bucket = now.replace(minute=now.minute // 15 * 15, second=0, microsecond=0)
    stamp = _utc_text(bucket)
    cap = int(max_db_mb * 1024 ** 2)
    # Allow for index and WAL writes, with a separate minimum-free-filesystem margin.
    reserve = min(16 * 1024 ** 2, max(128 * 1024, cap // 16))
    free_reserve = max(64 * 1024 ** 2, reserve * 2)
    path = _collector_path(path)
    target = cap - reserve - 32 * 1024
    fresh = not path.exists()
    if not fresh:
        with closing(_readonly(path)) as check:
            _verify_owner(check)
            if check.execute("SELECT 1 FROM collector_runs WHERE ts_utc=?", (stamp,)).fetchone():
                return {"ts_utc": stamp, "duplicate": True, "db_bytes": _bytes(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    if fresh and shutil.disk_usage(path.parent).free < free_reserve:
        raise RuntimeError("Insufficient free disk space to create collector database")
    with closing(sqlite3.connect(path, timeout=.2)) as conn:
        _initialize(conn, fresh)
        cutoff = _utc_text(now - timedelta(days=retention_days))
        warnings = _cleanup(conn, path, cutoff, target, free_reserve)
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        conn.execute(f"PRAGMA max_page_count={(cap - reserve) // page_size}")
        async with AsyncExitStack() as stack:
            clients = {
                venue: await stack.enter_async_context(httpx.AsyncClient(
                    timeout=timeout, trust_env=False, follow_redirects=False, transport=transport,
                    limits=httpx.Limits(max_connections=limit, max_keepalive_connections=min(limit, 6)),
                ))
                for venue, limit in (("bingx", 8), ("binance", 12), ("deribit", 10))
            }
            rows, errors = await _snapshots(clients, symbols, now, min(NETWORK_BUDGET, budget), pace, ratios)
        success, failure = _counts(rows)
        _checkpoint(conn)
        warnings += _cleanup(conn, path, cutoff, target, free_reserve)
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM collector_runs WHERE ts_utc=?", (stamp,)).fetchone():
                return {"ts_utc": stamp, "duplicate": True, "db_bytes": _bytes(path)}
            written = _store(conn, rows, stamp)
            elapsed = round(time.monotonic() - started, 3)
            estimated_bytes = conn.execute("PRAGMA page_count").fetchone()[0] * page_size
            conn.execute("INSERT INTO collector_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                stamp, _utc_text(now), elapsed, success, failure, written, estimated_bytes,
                json.dumps(errors, sort_keys=True), json.dumps(warnings),
            ))
        _checkpoint(conn)
    return {"ts_utc": stamp, "elapsed_seconds": round(time.monotonic() - started, 3), "success_count": success,
            "failure_count": failure, "rows_written": written, "db_bytes": _bytes(path),
            "errors": errors, "warnings": warnings}


def status(path: Path = DEFAULT_DB) -> dict:
    path = _collector_path(path)
    result = {"db_bytes": 0, "db_mb": 0.0, "tables": {}, "latest_run": None, "latest_missing_rate": None}
    for table in TABLE_FIELDS:
        result["tables"][table] = {"rows": 0, "first_utc": None, "last_utc": None}
    if not path.exists():
        return result
    with closing(_readonly(path)) as conn:
        _verify_owner(conn)
        conn.execute("BEGIN")
        for table in TABLE_FIELDS:
            count, first, last = conn.execute(f"SELECT COUNT(*), MIN(ts_utc), MAX(ts_utc) FROM {table}").fetchone()
            result["tables"][table] = {"rows": count, "first_utc": first, "last_utc": last}
        row = conn.execute("SELECT * FROM collector_runs ORDER BY ts_utc DESC LIMIT 1").fetchone()
        if row:
            keys = ("ts_utc", "started_utc", "elapsed_seconds", "success_count", "failure_count", "rows_written", "db_bytes")
            result["latest_run"] = {**dict(zip(keys, row[:7])), "errors": json.loads(row[7]),
                                    "warnings": json.loads(row[8])}
            result["latest_missing_rate"] = row[4] / (row[3] + row[4])
    result["db_bytes"] = _bytes(path)
    result["db_mb"] = round(result["db_bytes"] / 1024 ** 2, 4)
    return result
