"""Public Lighter observations and isolated, forward-only virtual ledgers."""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
from pathlib import Path
import sqlite3
import statistics
import time

import httpx
import numpy as np
import pandas as pd

from quantcore.ops.shadow_desk import (
    BAR, BTC, CORE, DAY, EPS, HOUR, Candle, Lot, Market, MarketUnavailable,
    Position, continuous, core_targets, n40_due, n40_targets, order_quantity,
)

BASE = "https://mainnet.zklighter.elliot.ai/api/v1/"
BINANCE_FAPI_KLINES = "https://fapi.binance.com/fapi/v1/klines"
BINANCE_FAPI_LSR = "https://fapi.binance.com/futures/data/globalLongShortAccountRatio"
BINANCE_FAPI_OI = "https://fapi.binance.com/futures/data/openInterestHist"
BINANCE_FAPI_WHALE_POS = "https://fapi.binance.com/futures/data/topLongShortPositionRatio"
ENDPOINTS = frozenset(("orderBookDetails", "funding-rates", "orderBookOrders",
                       "candles", "fundings"))
ROOT = Path(__file__).resolve().parents[3]
STATE_DIR = ROOT / "data/lighter_shadow"
FRAME = 15 * 60_000
BOOK_MAX_AGE = 120_000
PUBLIC_INTERVAL = 1.35
HISTORY = 362
FUND_HOURS = 30 * 24
FCT_SETTLEMENT_HOURS = 8
FCT_PRIOR_SETTLEMENTS = 90
FCT_OBSERVATIONS = (FCT_PRIOR_SETTLEMENTS + 1) * FCT_SETTLEMENT_HOURS
FCT_VOL_BARS = 84
FCT_GROSS = .60
FCT_SINGLE = .45
FCT_VOL_GOAL = .18
START_EQUITY = 1_000.
COMMISSION = 0.
CAP_BYTES = 512 * 1024**2
PAGE_SIZE = 4096
MAX_PAGES = (CAP_BYTES - 2 * 1024**2) // (2 * PAGE_SIZE + 24)
DEPTH_USD = (100, 1_000, 10_000)
BINGX_DB = Path("/var/lib/quantcore/microstructure/microstructure.db")
PAIR_MS = 5 * 60_000
BINGX_TAKER_BPS = 5.
MARKET_ID, DESK_ID, CACHE_ID = 0x51437001, 0x51437002, 0x51437003

S2D = "LIGHTER_S2D"
FAST = "LIGHTER_FAST_CS_3D"
SQUEEZE = "LIGHTER_FUND_SQUEEZE"
N40 = "LIGHTER_N40_DB45"
FCT = "LIGHTER_FCT_8H_HYST"
TAKER = "LIGHTER_TAKER_N40"
OILSR = "LIGHTER_OI_LSR_12C"
SUPER5 = "LIGHTER_SUPER_5_NET"
ALPHA100 = "LIGHTER_ALPHA_100"
ALPHA200 = "LIGHTER_ALPHA_200"
ALPHA300 = "LIGHTER_ALPHA_300"
RETIRED_BOOKS = frozenset({SQUEEZE, N40, FCT, FAST, SUPER5})
ACTIVE_BOOKS = (ALPHA300, ALPHA200, ALPHA100, OILSR, TAKER, S2D)
GATES = {S2D: .06, FAST: .06, SQUEEZE: 0., N40: .045, FCT: .06, TAKER: .045, OILSR: .045, SUPER5: .025, ALPHA100: .03, ALPHA200: .03, ALPHA300: .03}
DD_KILL = {
    S2D: Decimal("0.23173916401697692"),
    FAST: Decimal("0.42873784083981786"),
    SQUEEZE: Decimal("0.3854727971823154"),
    N40: Decimal("0.13681262467914668"),
    FCT: Decimal("0.11995675494385705"),
    TAKER: Decimal("0.21651990661533127"),
    OILSR: Decimal("0.37768147241795663"),
    SUPER5: Decimal("0.40000000000000000"),
    ALPHA100: Decimal("0.29223618328005496"),
    ALPHA200: Decimal("0.27750000000000000"),
    ALPHA300: Decimal("0.29850000000000000"),
}
ADDON_T0 = {
    FCT: ("fct_t0", "T0_FCT"),
    TAKER: ("taker_t0", "T0_TAKER"),
    OILSR: ("oilsr_t0", "T0_OILSR"),
    SUPER5: ("super5_t0", "T0_SUPER5"),
    ALPHA100: ("alpha100_t0", "T0_ALPHA100"),
    ALPHA200: ("alpha200_t0", "T0_ALPHA200"),
    ALPHA300: ("alpha300_t0", "T0_ALPHA300"),
}
SUPER5_SLEEVES = (S2D, N40, FCT, TAKER, OILSR)
SUPER5_TARGET_GROSS = 2.0
SUPER5_MAX_GROSS = 3.0
ALPHA100_TARGET_GROSS = 2.0
ALPHA100_MAX_GROSS = 3.0
ALPHA100_OI_BARS = 42
ALPHA200_TARGET_GROSS = 2.33
ALPHA200_WARMUP_GROSS = 1.80
ALPHA200_VOL_TARGET = 0.35
ALPHA200_MIN_GROSS = 0.80
ALPHA200_MAX_GROSS = 3.50
ALPHA200_OI_BARS = 18
ALPHA200_TOP_K = 8
ALPHA200_MIN_POOL = 16
ALPHA200_MAX_ALT_SPREAD_BPS = 12.0
ALPHA200_MAX_ALT_IMPACT_BPS = 8.0
ALPHA300_WHALE_BARS = 42
BARS_PER_YEAR = 365 * 6
TAKER_WINDOW_DAYS = 14
TAKER_VOL_DAYS = 30
TAKER_LEGS_PER_SIDE = 8
TAKER_GROSS = 1.0
TAKER_TOP_UNIVERSE = 40
TAKER_MIN_ELIGIBLE = 16
TAKER_INTERVAL = 0.08
STOPPED = "STOPPED_BY_DD_KILL"
SQUEEZE_LEGS = 4
SQUEEZE_WEIGHT = .25
ATR_LENGTH = 14
# Lighter advertises exceptionally high funding clamps for these markets.
EXTREME_FUNDING_CLAMP_EXCLUDE = frozenset({"ARC", "RIVER"})

# The public market catalog includes synthetic equities, commodities and FX in
# the same perp class and operator as crypto. New symbols require classification.
CRYPTO = {s.removesuffix("-USDT") for s in CORE} | set("""
0G 1000BONK 1000FLOKI 1000NOT 1000PEPE 1000SHIB 1000TOSHI 2Z AAVE AERO
AI16Z ANSEM APEX APT ARB ARC ASTER AVNT AXS BCH BE BERA BIO BIRB CAP CC
CHIP CRO CRV DASH DATA DOLO DOT DYDX DUSK EDGE EDEN EIGEN ENA ETHFI FARTCOIN FF
FIL FOGO FOLKS GMX GRAM GRASS HBAR HYPE ICP INJ JTO JUP KAITO LAUNCHCOIN LDO
LINEA LIT LITE MEGA MET MKR MNT MON MORPHO MYX NEAR NIGHT NMR ONDO OP PENDLE
PENGU PIPPIN POL POPCAT PROVE PUMP PYTH QNT RAIL RAY RESOLV RIVER ROBO S SEI
SKR SKY STABLE STBL STRK SYRUP TAO TIA TRUMP UNI USELESS VIRTUAL VVV WEN
WIF WLFI WLD XLM XMR XPL YZY ZEC ZK ZORA ZRO
""".split())
VENUES = {"lighter", "binance", "bybit", "hyperliquid"}


def now_ms():
    return time.time_ns() // 1_000_000


def utc(stamp):
    return datetime.fromtimestamp(stamp / 1000, tz=timezone.utc).isoformat()


def number(raw, *, positive=False):
    if isinstance(raw, bool):
        raise MarketUnavailable("Unexpected boolean in market data")
    value = float(raw)
    if not math.isfinite(value) or (positive and value <= 0):
        raise MarketUnavailable("Non-finite or non-positive market data")
    return value


@dataclass(frozen=True)
class Instrument:
    market_id: int
    lot: Lot
    maker: float
    taker: float
    listed: int


@dataclass(frozen=True)
class RangeCandle(Candle):
    high: float | None
    low: float | None


@dataclass(frozen=True)
class Settlement:
    rate: float
    per_unit: float


@dataclass(frozen=True)
class OrderBook:
    bids: tuple
    asks: tuple
    received: int

    @property
    def mid(self):
        return (self.bids[0][0] + self.asks[0][0]) / 2

    @property
    def spread(self):
        return (self.asks[0][0] - self.bids[0][0]) / self.mid * 10_000

    def vwap(self, signed_qty, *, by_notional=False):
        levels = self.asks if signed_qty > 0 else self.bids
        left = abs(signed_qty)
        if not math.isfinite(left) or left == 0:
            raise MarketUnavailable("Invalid virtual order size")
        filled_qty = filled_usd = 0.
        for price, available in levels:
            capacity = available * price if by_notional else available
            take = min(left, capacity)
            qty = take / price if by_notional else take
            filled_qty += qty
            filled_usd += qty * price
            left -= take
            if left <= abs(signed_qty) * 1e-12:
                return filled_usd / filled_qty
        return None

    def impact(self, fill, direction):
        return None if fill is None else direction * (fill / self.mid - 1) * 10_000


def levels(rows, *, bids):
    aggregated = defaultdict(float)
    for row in rows:
        price = number(row["price"], positive=True)
        amount = number(row["remaining_base_amount"])
        if amount < 0:
            raise MarketUnavailable("Negative depth")
        if amount:
            aggregated[price] += amount
    return tuple(sorted(aggregated.items(), reverse=bids))


class Lighter:
    def __init__(self, http, clock=now_ms, *, interval=0.):
        self.http = http
        self.clock = clock
        self.calls = self.errors = 0
        self.elapsed_ms = 0.
        self.interval = interval
        self.next_request = 0.

    def get(self, endpoint, field, **params):
        if endpoint not in ENDPOINTS:
            raise ValueError("Endpoint outside the public Lighter allowlist")
        remaining = self.next_request - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        started = time.monotonic()
        self.next_request = started + self.interval
        self.calls += 1
        try:
            response = self.http.get(BASE + endpoint, params=params)
            response.raise_for_status()
            payload = response.json()
            if payload.get("code") != 200:
                raise MarketUnavailable(f"{endpoint}: public API rejected request")
            result = payload if field is None else payload[field]
            if field is not None and not isinstance(result, list):
                raise MarketUnavailable(f"{endpoint}: expected a list")
            return result
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError,
                MarketUnavailable) as exc:
            self.errors += 1
            status = f" HTTP {exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError) else ""
            raise MarketUnavailable(f"{endpoint}:{status or ' invalid or unavailable response'}") from exc
        finally:
            self.elapsed_ms += (time.monotonic() - started) * 1000

    def catalog(self):
        found = {}
        identifiers = set()
        for row in self.get("orderBookDetails", "order_book_details"):
            name = row["symbol"]
            if (name not in CRYPTO or row["market_type"] != "perp"
                    or row["status"] != "active" or row["is_frozen"] is not False
                    or row.get("market_deployer") != "lighter"):
                continue
            symbol = name + "-USDT"
            identifier = int(row["market_id"])
            decimals = int(row["supported_size_decimals"])
            if symbol in found or identifier in identifiers or not 0 <= decimals <= 18:
                raise MarketUnavailable("Ambiguous market identity or invalid lot precision")
            identifiers.add(identifier)
            found[symbol] = Instrument(
                identifier,
                Lot(Decimal(1).scaleb(-decimals),
                    Decimal(str(number(row["min_base_amount"], positive=True))),
                    Decimal(str(number(row["min_quote_amount"], positive=True)))),
                number(row["maker_fee"]), number(row["taker_fee"]), int(row["created_at"]),
            )
        return found

    def rates(self, instruments):
        by_id = {i.market_id: s for s, i in instruments.items()}
        rates = defaultdict(dict)
        for row in self.get("funding-rates", "funding_rates"):
            venue, symbol = row["exchange"], by_id.get(int(row["market_id"]))
            if (symbol is not None and venue in VENUES
                    and row["symbol"] == symbol.removesuffix("-USDT")):
                if venue in rates[symbol]:
                    raise MarketUnavailable("Duplicate current funding rate")
                rates[symbol][venue] = number(row["rate"])
        return rates

    def book(self, instrument):
        payload = self.get("orderBookOrders", None, market_id=instrument.market_id, limit=250)
        bids, asks = levels(payload["bids"], bids=True), levels(payload["asks"], bids=False)
        if not bids or not asks or bids[0][0] >= asks[0][0]:
            raise MarketUnavailable(f"Missing or crossed order book market_id={instrument.market_id}")
        return OrderBook(bids, asks, self.clock())

    def binance_taker_daily(self, symbol, end):
        """Read-only public Binance USD-M daily klines for strictly closed taker-buy ratio."""
        binance_sym = symbol.removesuffix("-USDT") + "USDT"
        if self.interval > 0:
            time.sleep(TAKER_INTERVAL)
        try:
            response = self.http.get(
                BINANCE_FAPI_KLINES,
                params={"symbol": binance_sym, "interval": "1d",
                        "endTime": end - 1, "limit": TAKER_VOL_DAYS + 5},
            )
            if response.status_code == 400:
                return None
            response.raise_for_status()
            rows = response.json()
            if not isinstance(rows, list):
                return None
            parsed = []
            for row in rows:
                if not isinstance(row, list) or len(row) < 11:
                    continue
                opened = int(row[0])
                closed = int(row[6])
                if closed >= end:
                    continue
                qv = number(row[7], positive=True)
                tbq = number(row[10])
                if tbq < 0 or tbq > qv * 1.0001:
                    continue
                parsed.append((opened, qv, min(tbq, qv)))
            parsed.sort(key=lambda item: item[0])
            return parsed
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError, MarketUnavailable):
            return None

    def binance_oi_lsr_daily(self, symbol, end):
        """Read-only public Binance USD-M daily L/S account ratio & OI history strictly < end."""
        binance_sym = symbol.removesuffix("-USDT") + "USDT"
        if self.interval > 0:
            time.sleep(TAKER_INTERVAL)
        try:
            r_lsr = self.http.get(
                BINANCE_FAPI_LSR,
                params={"symbol": binance_sym, "period": "1d", "endTime": end - 1, "limit": 10},
            )
            r_oi = self.http.get(
                BINANCE_FAPI_OI,
                params={"symbol": binance_sym, "period": "1d", "endTime": end - 1, "limit": 10},
            )
            if r_lsr.status_code == 400 or r_oi.status_code == 400:
                return None
            r_lsr.raise_for_status()
            r_oi.raise_for_status()
            lsr_rows, oi_rows = r_lsr.json(), r_oi.json()
            if not isinstance(lsr_rows, list) or not isinstance(oi_rows, list):
                return None
            lsr = sorted(
                (int(row["timestamp"]), number(row["longShortRatio"], positive=True))
                for row in lsr_rows if int(row["timestamp"]) < end
            )
            oi = sorted(
                (int(row["timestamp"]), number(row["sumOpenInterestValue"], positive=True))
                for row in oi_rows if int(row["timestamp"]) < end
            )
            return (lsr, oi) if len(lsr) >= 7 and len(oi) >= 8 else None
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError, MarketUnavailable):
            return None

    def binance_oi_lsr_4h(self, symbol, end):
        """Read-only public Binance USD-M 4H L/S account ratio & OI history strictly < end."""
        binance_sym = symbol.removesuffix("-USDT") + "USDT"
        if self.interval > 0:
            time.sleep(TAKER_INTERVAL)
        try:
            r_lsr = self.http.get(
                BINANCE_FAPI_LSR,
                params={"symbol": binance_sym, "period": "4h", "endTime": end - 1, "limit": 48},
            )
            r_oi = self.http.get(
                BINANCE_FAPI_OI,
                params={"symbol": binance_sym, "period": "4h", "endTime": end - 1, "limit": 48},
            )
            if r_lsr.status_code == 400 or r_oi.status_code == 400:
                return None
            r_lsr.raise_for_status()
            r_oi.raise_for_status()
            lsr_rows, oi_rows = r_lsr.json(), r_oi.json()
            if not isinstance(lsr_rows, list) or not isinstance(oi_rows, list):
                return None
            lsr = sorted(
                (int(row["timestamp"]), number(row["longShortRatio"], positive=True))
                for row in lsr_rows if int(row["timestamp"]) < end
            )
            oi = sorted(
                (int(row["timestamp"]), number(row["sumOpenInterestValue"], positive=True))
                for row in oi_rows if int(row["timestamp"]) < end
            )
            return (lsr, oi) if len(lsr) >= 36 and len(oi) >= 43 else None
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError, MarketUnavailable):
            return None

    def binance_4h_ret3d(self, symbol, end):
        """Read-only public Binance USD-M 4H close-to-close 3D (18-bar) return strictly < end."""
        binance_sym = symbol.removesuffix("-USDT") + "USDT"
        if self.interval > 0:
            time.sleep(TAKER_INTERVAL)
        try:
            resp = self.http.get(
                BINANCE_FAPI_KLINES,
                params={"symbol": binance_sym, "interval": "4h", "endTime": end - 1, "limit": 24},
            )
            if resp.status_code == 400:
                return None
            resp.raise_for_status()
            rows = resp.json()
            if not isinstance(rows, list):
                return None
            closes = sorted(
                (int(row[0]), number(row[4], positive=True))
                for row in rows if int(row[0]) < end
            )
            if len(closes) < ALPHA200_OI_BARS + 1:
                return None
            c_now, c_prev = closes[-1][1], closes[-(ALPHA200_OI_BARS + 1)][1]
            return c_now / c_prev - 1.0 if c_prev > EPS else None
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError, MarketUnavailable):
            return None

    def binance_whale_pos_4h(self, symbol, end):
        """Read-only public Binance USD-M 4H top-trader position L/S ratio strictly < end."""
        binance_sym = symbol.removesuffix("-USDT") + "USDT"
        if self.interval > 0:
            time.sleep(TAKER_INTERVAL)
        try:
            resp = self.http.get(
                BINANCE_FAPI_WHALE_POS,
                params={"symbol": binance_sym, "period": "4h", "endTime": end - 1, "limit": 48},
            )
            if resp.status_code == 400:
                return None
            resp.raise_for_status()
            rows = resp.json()
            if not isinstance(rows, list):
                return None
            out = sorted(
                (int(row["timestamp"]), number(row["longShortRatio"], positive=True))
                for row in rows if int(row["timestamp"]) < end
            )
            return out if len(out) >= 36 else None
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError, MarketUnavailable):
            return None

    def candles(self, instrument, start, end):
        rows = self.get("candles", "c", market_id=instrument.market_id, resolution="4h",
                        start_timestamp=start - 1, end_timestamp=end - 1, count_back=0)
        result = {}
        for row in rows:
            stamp = int(row["t"])
            if not start <= stamp < end:
                continue
            if stamp % BAR or stamp in result:
                raise MarketUnavailable("Misaligned or duplicate candle")
            turnover = number(row.get("V", 0))
            if turnover < 0:
                raise MarketUnavailable("Negative quote volume")
            close = number(row["c"], positive=True)
            high, low = (number(row[k], positive=True) for k in ("h", "l"))
            if not low <= close <= high:
                raise MarketUnavailable("Invalid candle price range")
            result[stamp] = RangeCandle(stamp, close, turnover, high, low)
        return result

    def funding(self, instrument, first, last):
        result = {}
        while first <= last:
            end = min(last, first + 739 * HOUR)
            # Millisecond request boundaries, second timestamps in the response.
            # Pad for endpoint rounding and keep only the exact desired UTC slots.
            rows = self.get("fundings", "fundings", market_id=instrument.market_id,
                            resolution="1h", start_timestamp=first - 2 * HOUR,
                            end_timestamp=end + 1000, count_back=0)
            for row in rows:
                stamp = int(row["timestamp"]) * 1000
                if not first <= stamp <= end:
                    continue
                side = row["direction"]
                rate, per_unit = number(row["rate"]), number(row["value"])
                if side not in ("long", "short") or stamp % HOUR or stamp in result:
                    raise MarketUnavailable("Invalid hourly funding identity")
                direction = 1 if side == "long" else -1
                result[stamp] = Settlement(direction * abs(rate) / 100, direction * abs(per_unit))
            first = end + HOUR
        return result


MARKET_SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    slot INTEGER PRIMARY KEY, sampled INTEGER NOT NULL, calls INTEGER NOT NULL,
    errors INTEGER NOT NULL, latency_ms REAL NOT NULL, error TEXT
);
CREATE TABLE IF NOT EXISTS snapshots (
    slot INTEGER NOT NULL REFERENCES frames(slot) ON DELETE CASCADE,
    symbol TEXT NOT NULL, received INTEGER NOT NULL,
    bid REAL NOT NULL, ask REAL NOT NULL, mid REAL NOT NULL, spread_bps REAL NOT NULL,
    buy100 REAL, sell100 REAL, buy1000 REAL, sell1000 REAL, buy10000 REAL, sell10000 REAL,
    maker_fee REAL NOT NULL, taker_fee REAL NOT NULL, min_quote REAL NOT NULL,
    hourly_rate REAL NOT NULL, other_venues TEXT NOT NULL,
    PRIMARY KEY (slot, symbol)
) WITHOUT ROWID;
"""
DESK_SCHEMA = """
CREATE TABLE IF NOT EXISTS bars (ends INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS events (
    ends INTEGER NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL,
    PRIMARY KEY (ends, kind)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS equity (
    book TEXT NOT NULL, ends INTEGER NOT NULL REFERENCES bars(ends),
    cash REAL NOT NULL, equity REAL NOT NULL, gross REAL NOT NULL, legs INTEGER NOT NULL,
    funding REAL NOT NULL, blocked INTEGER NOT NULL,
    PRIMARY KEY (book, ends)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS positions (
    book TEXT NOT NULL, symbol TEXT NOT NULL, market_id INTEGER NOT NULL,
    qty REAL NOT NULL, entry REAL NOT NULL, PRIMARY KEY (book, symbol)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS squeeze_legs (
    symbol TEXT PRIMARY KEY, opened_at INTEGER NOT NULL REFERENCES bars(ends),
    entry_atr REAL NOT NULL CHECK(entry_atr>0), exit_reason TEXT
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS fct_hyst_state (
    slot INTEGER PRIMARY KEY CHECK(slot=1), ends INTEGER NOT NULL REFERENCES bars(ends),
    memberships TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS book_halts (
    book TEXT PRIMARY KEY, state TEXT NOT NULL, ends INTEGER NOT NULL REFERENCES bars(ends),
    peak REAL NOT NULL, equity REAL NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS trades (
    book TEXT NOT NULL, ends INTEGER NOT NULL REFERENCES bars(ends), symbol TEXT NOT NULL,
    received INTEGER NOT NULL, qty REAL NOT NULL, vwap REAL NOT NULL, mid REAL NOT NULL,
    spread_bps REAL NOT NULL, slippage_bps REAL NOT NULL, fee REAL NOT NULL,
    realized REAL NOT NULL, PRIMARY KEY (book, ends, symbol)
) WITHOUT ROWID;
"""
CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS candles (
    symbol TEXT NOT NULL, market_id INTEGER NOT NULL, opened INTEGER NOT NULL,
    close REAL NOT NULL, turnover REAL NOT NULL, PRIMARY KEY (symbol, market_id, opened)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS candle_ranges (
    symbol TEXT NOT NULL, market_id INTEGER NOT NULL, opened INTEGER NOT NULL,
    high REAL NOT NULL, low REAL NOT NULL, PRIMARY KEY (symbol,market_id,opened)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS funding (
    symbol TEXT NOT NULL, market_id INTEGER NOT NULL, hour INTEGER NOT NULL,
    rate REAL NOT NULL, per_unit REAL NOT NULL, PRIMARY KEY (symbol, market_id, hour)
) WITHOUT ROWID;
"""


def local_path(path):
    path = path.absolute()
    resolved = path.resolve()
    if path != resolved or any(p.lower().startswith(".env") or p.lower() == "notes" for p in path.parts):
        raise ValueError("Unsafe Lighter state path")
    if path.is_relative_to(ROOT) and not path.is_relative_to(STATE_DIR):
        raise ValueError("Repository state must remain under data/lighter_shadow")
    for suffix in ("", "-wal", "-shm", "-journal"):
        item = Path(str(path) + suffix)
        if item.is_symlink() or (item.exists() and (not item.is_file() or item.stat().st_nlink != 1)):
            raise ValueError("Lighter database paths cannot alias other files")
    return resolved


def database(path, identity, schema, *, read_only=False):
    path = local_path(path)
    if not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path.as_uri() + ("?mode=ro" if read_only else "?mode=rwc"),
                         uri=True, timeout=30, isolation_level=None)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        with transaction(db, write=not read_only):
            actual = db.execute("PRAGMA application_id").fetchone()[0]
            if actual == 0 and not read_only:
                if db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
                    raise ValueError("Refusing to initialize an unrelated SQLite database")
                db.execute(f"PRAGMA application_id={identity}")
            elif actual != identity:
                raise ValueError("Wrong SQLite application ID")
            if not read_only:
                legacy = identity == DESK_ID and actual == DESK_ID and not db.execute(
                    "SELECT 1 FROM sqlite_schema WHERE name='book_halts'").fetchone()
                for statement in schema.strip().split(";"):
                    if statement.strip():
                        db.execute(statement)
                if legacy:
                    migrate_halts(db)
        if not read_only:
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise ValueError("SQLite WAL mode unavailable")
            db.execute("PRAGMA journal_size_limit=0")
            if identity == MARKET_ID:
                if db.execute("PRAGMA page_size").fetchone()[0] != PAGE_SIZE:
                    raise ValueError("Unexpected collector page size")
                if db.execute(f"PRAGMA max_page_count={MAX_PAGES}").fetchone()[0] != MAX_PAGES:
                    raise ValueError("Existing collector exceeds its page budget")
        return db
    except BaseException:
        db.close()
        raise


@contextmanager
def transaction(db, *, write=True):
    db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
    try:
        yield
        db.commit()
    except BaseException:
        db.rollback()
        raise


INVALID_INPUT = (MarketUnavailable, KeyError, ValueError, TypeError, ArithmeticError)


def require_symbols(catalog, names):
    missing = set(names) - catalog.keys()
    if missing:
        raise MarketUnavailable(f"Missing Lighter markets: {', '.join(sorted(missing))}")


def check_quotes(books, clock):
    now = clock()
    if any(not 0 <= now - book.received <= BOOK_MAX_AGE for book in books.values()):
        raise MarketUnavailable("L2 quotes too old for this batch")


def collect(db, source, slot):
    error = None
    # A reader holding old WAL frames must release them before we append a
    # new batch. Otherwise repeated writes could evade the main-file cap.
    checkpoint = db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    if checkpoint[0]:
        raise MarketUnavailable("Collector checkpoint busy; frame skipped")
    with transaction(db):
        if db.execute("SELECT 1 FROM frames WHERE slot=?", (slot,)).fetchone():
            return "skip"
        rows = []
        try:
            catalog = source.catalog()
            require_symbols(catalog, CORE)
            instruments = {s: catalog[s] for s in CORE}
            rates = source.rates(instruments)
            if any("lighter" not in rates.get(s, {}) for s in CORE):
                raise MarketUnavailable("Missing Lighter hourly funding quote")
            books = {s: source.book(instruments[s]) for s in CORE}
            check_quotes(books, source.clock)
            if source.clock() // FRAME * FRAME != slot:
                raise MarketUnavailable("Collector crossed its 15-minute window")
            for symbol, book in books.items():
                instrument = instruments[symbol]
                comparisons = {v: r for v, r in rates[symbol].items() if v != "lighter"}
                impacts = [book.impact(book.vwap(side * dollars, by_notional=True), side)
                           for dollars in DEPTH_USD for side in (1, -1)]
                rows.append((slot, symbol, book.received, book.bids[0][0], book.asks[0][0],
                             book.mid, book.spread, *impacts, instrument.maker, instrument.taker,
                             float(instrument.lot.minimum_usd), rates[symbol]["lighter"],
                             json.dumps(comparisons, sort_keys=True)))
        except INVALID_INPUT as exc:
            error = str(exc) if isinstance(exc, MarketUnavailable) else type(exc).__name__

        # Bound growth by retiring oldest complete frames, including their
        # dependent rows. An attempt consumes at most one frame per slot.
        if db.execute("PRAGMA page_count").fetchone()[0] - db.execute(
                "PRAGMA freelist_count").fetchone()[0] >= MAX_PAGES - 256:
            db.execute("DELETE FROM frames WHERE slot IN (SELECT slot FROM frames ORDER BY slot LIMIT 256)")
        db.execute("INSERT INTO frames VALUES (?, ?, ?, ?, ?, ?)",
                   (slot, source.clock(), source.calls, max(source.errors, int(error is not None)),
                    source.elapsed_ms, error))
        if error is None:
            db.executemany("INSERT INTO snapshots VALUES (" + ",".join("?" * 18) + ")", rows)
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    if error is not None:
        raise MarketUnavailable(error)
    return "collected"


def cached_candles(db, source, symbol, instrument, end, size):
    start = end - size * BAR
    keys = (symbol, instrument.market_id)
    rows = {r["opened"]: RangeCandle(r["opened"], r["close"], r["turnover"], r["high"], r["low"])
            for r in db.execute(
                "SELECT opened,close,turnover,high,low FROM candles LEFT JOIN candle_ranges"
                " USING(symbol,market_id,opened) WHERE symbol=? AND market_id=?"
                " AND opened>=? AND opened<?", (*keys, start, end))}
    range_start = end - min(size, ATR_LENGTH + 2) * BAR
    first = next((stamp for stamp in range(start, end, BAR) if stamp not in rows
                  or (stamp >= range_start and rows[stamp].high is None)), None)
    if first is not None:
        fresh = source.candles(instrument, first, end)
        db.executemany("INSERT OR REPLACE INTO candles VALUES (?, ?, ?, ?, ?)", [
            (*keys, r.opened, r.close, r.turnover) for r in fresh.values()
        ])
        db.executemany("INSERT OR REPLACE INTO candle_ranges VALUES (?, ?, ?, ?, ?)", [
            (*keys, r.opened, r.high, r.low) for r in fresh.values()
        ])
        rows.update(fresh)
    return [rows[stamp] for stamp in sorted(rows)]


def cached_funding(db, source, symbol, instrument, first, last):
    keys = (symbol, instrument.market_id)
    rows = {r["hour"]: Settlement(r["rate"], r["per_unit"]) for r in db.execute(
        "SELECT hour,rate,per_unit FROM funding WHERE symbol=? AND market_id=? AND hour BETWEEN ? AND ?",
        (*keys, first, last))}
    missing = next((stamp for stamp in range(first, last + HOUR, HOUR) if stamp not in rows), None)
    if missing is not None:
        fresh = source.funding(instrument, missing, last)
        db.executemany("INSERT OR REPLACE INTO funding VALUES (?, ?, ?, ?, ?)", [
            (*keys, stamp, item.rate, item.per_unit) for stamp, item in fresh.items()
        ])
        rows.update(fresh)
    return rows


def fast_targets(candles):
    scores = {}
    vol = {}
    for symbol in CORE:
        log_prices = np.log([r.close for r in candles[symbol][-86:]])
        prior = float(np.diff(log_prices)[-85:-1].std(ddof=1))
        if not math.isfinite(prior) or prior <= EPS:
            raise MarketUnavailable(f"Missing volatility for FAST: {symbol}")
        vol[symbol] = prior
        scores[symbol] = (log_prices[-1] - log_prices[-19]) / (prior * math.sqrt(18))
    ranked = sorted(CORE, key=lambda s: (scores[s], s))
    weights = {}
    for side, names in ((-1, ranked[:3]), (1, ranked[-3:])):
        total = math.fsum(1 / vol[s] for s in names)
        weights.update({s: side * .60 / (total * vol[s]) for s in names})
    return weights


def squeeze_signals(candles, rates, end):
    hours = range(end - FUND_HOURS * HOUR, end + HOUR, HOUR)
    counts = {s: sum(stamp in rates[s] for stamp in hours) for s in CORE}
    if min(counts.values()) != len(hours):
        return {}, f"warmup {min(counts.values())}/{len(hours)} hourly observations per core market"
    signals = {}
    for symbol in CORE:
        prices = np.log([r.close for r in candles[symbol][-91:]])
        returns = prices[6:] - prices[:-6]
        prior = returns[:-1]
        sd = float(prior.std(ddof=1))
        if sd <= EPS:
            raise MarketUnavailable(f"Invalid 24H return volatility: {symbol}")
        z = (returns[-1] - prior.mean()) / sd
        observed = [rates[symbol][stamp].rate for stamp in hours]
        q05, q95 = np.quantile(observed[:-1], (.05, .95))
        if observed[-1] > q95 and z > 1.5:
            signals[symbol] = (-1., abs(z))
        elif observed[-1] < q05 and z < -1.5:
            signals[symbol] = (1., abs(z))
    return signals, None


def entry_atr(candles):
    # The decision candle is excluded from all 14 true ranges.
    history = candles[-(ATR_LENGTH + 2):-1]
    if len(history) != ATR_LENGTH + 1 or any(r.high is None or r.low is None for r in history):
        raise MarketUnavailable("Missing closed candle ranges for squeeze entry ATR")
    ranges = [max(bar.high - bar.low, abs(bar.high - previous.close), abs(bar.low - previous.close))
              for previous, bar in zip(history[:-1], history[1:], strict=True)]
    return number(statistics.mean(ranges), positive=True)


def squeeze_plan(db, candles, rates, end, positions):
    states = {row["symbol"]: row for row in db.execute("SELECT * FROM squeeze_legs")}
    if set(states) != positions.keys() or len(states) > SQUEEZE_LEGS:
        # A leg opened by the legacy strategy has no verified entry ATR and
        # must not be reclassified as a compliant forward observation.
        db.execute("INSERT INTO events VALUES (?, 'squeeze_legacy', ?)", (
            end, "Legacy squeeze positions or metadata mismatch; trading frozen",
        ))
        return None, {}
    exits = {}
    for symbol, row in states.items():
        p = positions[symbol]
        reason = row["exit_reason"]
        if reason is None:
            if end - row["opened_at"] >= DAY:
                reason = "TIME_24H"
            else:
                observed = [bar for bar in candles[symbol] if bar.opened >= row["opened_at"]]
                if not observed or any(bar.high is None or bar.low is None for bar in observed):
                    raise MarketUnavailable("Missing closed candle ranges for squeeze stop")
                distance = 2.5 * row["entry_atr"]
                hit = (min(bar.low for bar in observed) <= p.entry - distance if p.qty > 0
                       else max(bar.high for bar in observed) >= p.entry + distance)
                if hit:
                    reason = "STOP_2_5_ATR"
        if reason is not None:
            db.execute("UPDATE squeeze_legs SET exit_reason=? WHERE symbol=?", (reason, symbol))
            if row["exit_reason"] is None:
                db.execute("INSERT INTO events VALUES (?, ?, ?)", (end, f"squeeze_exit:{symbol}", reason))
            exits[symbol] = 0.

    signals, warmup = squeeze_signals(candles, rates, end)
    if warmup:
        db.execute("INSERT INTO events VALUES (?, 'warmup', ?)", (end, warmup))
    slots = SQUEEZE_LEGS - len(positions) + len(exits)
    candidates = sorted((s for s in signals if s not in positions), key=lambda s: (-signals[s][1], s))[:slots]
    sizes = {s: SQUEEZE_WEIGHT * signals[s][0] for s in candidates}
    return {**exits, **sizes}, {s: entry_atr(candles[s]) for s in candidates}


def fct_funding_inputs(rates, end):
    # The 721-point hourly window alone has only 90 complete eight-hour
    # windows. Read seven additional preceding hours to reproduce one current
    # settlement plus 90 disjoint prior ones. Each bin is (close-8h, close].
    hours = range(end - (FCT_OBSERVATIONS - 1) * HOUR, end + HOUR, HOUR)
    covered = min(sum(stamp in rates[s] for stamp in hours) for s in CORE)
    if covered != FCT_OBSERVATIONS:
        return None, f"warmup {covered}/{FCT_OBSERVATIONS} contiguous hourly observations per core market"
    return pd.DataFrame({
        s: [math.fsum(rates[s][stamp].rate for stamp in hours[i:i + FCT_SETTLEMENT_HOURS])
            for i in range(0, FCT_OBSERVATIONS, FCT_SETTLEMENT_HOURS)]
        for s in CORE
    }), None


def fct_inputs(candles, settlements):
    logs = np.log(pd.DataFrame({s: [r.close for r in candles[s][-91:]] for s in CORE}))
    ret24 = logs.diff(6).iloc[6:]
    previous = ret24.iloc[:-1]
    sigma = previous.std()
    z = (ret24.iloc[-1] - previous.mean()).div(sigma.where(sigma > EPS))
    prior = settlements.iloc[:-1]
    current = settlements.iloc[-1]
    extreme = (current > prior.quantile(.95)).astype(float) - (current < prior.quantile(.05)).astype(float)
    short_mean = settlements.iloc[-3:].mean().rank(method="average", pct=True)
    return short_mean + .5 * extreme, z, logs.diff().tail(FCT_VOL_BARS)


def fct_hysteresis(score, z, holdings):
    median = score.median()
    long_order = sorted((s for s in score.index if np.isfinite(score[s]) and z[s] >= -2),
                        key=lambda s: (score[s], s))
    short_order = sorted((s for s in score.index if np.isfinite(score[s]) and z[s] <= 2),
                         key=lambda s: (-score[s], s))
    held_l = [s for s in long_order if holdings.get(s, 0.) > 0 and score[s] < median]
    held_s = [s for s in short_order if holdings.get(s, 0.) < 0 and score[s] > median]
    longs = list(dict.fromkeys([*held_l, *(s for s in long_order[:3] if score[s] < median)]))[:3]
    shorts = list(dict.fromkeys([*held_s, *(s for s in short_order[:3] if score[s] > median)]))[:3]
    count = min(len(longs), len(shorts))
    if not count:
        return {}
    leg = FCT_GROSS / (2 * count)
    return dict.fromkeys(longs[:count], leg) | dict.fromkeys(shorts[:count], -leg)


def fct_scale(raw, returns):
    if not raw:
        return {}
    names = list(raw)
    sample = returns[names].tail(FCT_VOL_BARS).to_numpy()
    if len(sample) != FCT_VOL_BARS or not np.isfinite(sample).all():
        return {}
    weights = np.asarray(list(raw.values()))
    volatility = math.sqrt(max(0., float(weights @ np.cov(sample, rowvar=False) @ weights)) * 2190)
    if volatility <= EPS:
        return {}
    factor = min(FCT_VOL_GOAL / volatility, FCT_GROSS / np.abs(weights).sum(),
                 FCT_SINGLE / max(abs(weights)))
    return {s: float(w * factor) for s, w in raw.items()}


def fct_plan(db, candles, rates, end):
    settlements, warmup = fct_funding_inputs(rates, end)
    if warmup:
        db.execute("INSERT INTO events VALUES (?, 'fct_warmup', ?)", (end, warmup))
        return None, None
    state = db.execute("SELECT memberships FROM fct_hyst_state WHERE slot=1").fetchone()
    holdings = json.loads(state["memberships"]) if state is not None else {}
    if (not isinstance(holdings, dict) or any(
            s not in CORE or number(weight) == 0 for s, weight in holdings.items())):
        raise MarketUnavailable("Invalid persisted FCT memberships")
    score, z, returns = fct_inputs(candles, settlements)
    memberships = fct_hysteresis(score, z, holdings)
    return fct_scale(memberships, returns), memberships


def taker_n40_targets(daily_by_symbol, end):
    """Frozen QC-075 Top-40 14D taker-buy ratio (8L/8S equal-dollar, 100% gross)."""
    expected_last = end - DAY
    candidates = []
    for symbol, rows in daily_by_symbol.items():
        if not rows:
            continue
        by_day = {opened: (qv, tbq) for opened, qv, tbq in rows if opened <= expected_last}
        if len(by_day) < TAKER_VOL_DAYS:
            continue
        recent_days = [expected_last - k * DAY for k in range(TAKER_WINDOW_DAYS)]
        if any(day not in by_day for day in recent_days):
            continue
        vol_days = sorted(by_day)[-TAKER_VOL_DAYS:]
        avg_qv = math.fsum(by_day[d][0] for d in vol_days) / TAKER_VOL_DAYS
        sum_qv = math.fsum(by_day[d][0] for d in recent_days)
        sum_tbq = math.fsum(by_day[d][1] for d in recent_days)
        if sum_qv <= EPS or avg_qv <= EPS:
            continue
        ratio = sum_tbq / sum_qv
        if not math.isfinite(ratio):
            continue
        candidates.append((avg_qv, ratio, symbol))
    if len(candidates) < TAKER_MIN_ELIGIBLE:
        return None
    candidates.sort(key=lambda item: (-item[0], item[2]))
    top_pool = candidates[:TAKER_TOP_UNIVERSE]
    ranked = sorted(top_pool, key=lambda item: (item[1], item[2]))
    k = min(TAKER_LEGS_PER_SIDE, len(ranked) // 2)
    if k < 1:
        return None
    per_leg = (TAKER_GROSS / 2.0) / k
    weights = {}
    for _, _, sym in ranked[:k]:
        weights[sym] = -per_leg
    for _, _, sym in ranked[-k:]:
        weights[sym] = per_leg
    return weights


def taker_plan(db, source, catalog, end):
    fetcher = getattr(source, "binance_taker_daily", None)
    if fetcher is None:
        return None
    eligible = sorted(
        s for s, i in catalog.items()
        if i.listed <= end - 361 * BAR
        and s.removesuffix("-USDT") not in EXTREME_FUNDING_CLAMP_EXCLUDE
    )
    daily_by_symbol = {}
    for symbol in eligible:
        rows = fetcher(symbol, end)
        if rows:
            daily_by_symbol[symbol] = rows
    weights = taker_n40_targets(daily_by_symbol, end)
    if weights is None:
        db.execute("INSERT INTO events VALUES (?, 'taker_skip', ?)", (
            end, f"Binance public taker flow below min pool ({len(daily_by_symbol)}/{TAKER_MIN_ELIGIBLE})",
        ))
        return None
    return weights


def oi_lsr_targets(candles, metrics_by_symbol):
    """Frozen QC-076b/077 Engine #5: 7D negated retail L/S ratio + 7D sign(ret)*OI_chg (3L/3S, 100% gross)."""
    lsr_vals, oi_vals = {}, {}
    for sym, pair in metrics_by_symbol.items():
        if sym not in candles or len(candles[sym]) < 43:
            continue
        lsr_rows, oi_rows = pair
        if len(lsr_rows) < 7 or len(oi_rows) < 8:
            continue
        lsr_mean = math.fsum(v for _, v in lsr_rows[-7:]) / 7.0
        oi_now, oi_prev = oi_rows[-1][1], oi_rows[-8][1]
        if oi_prev <= EPS:
            continue
        oi_chg = oi_now / oi_prev - 1.0
        ret7 = candles[sym][-1].close / candles[sym][-43].close - 1.0
        sign_r = 1.0 if ret7 > 0 else (-1.0 if ret7 < 0 else 0.0)
        lsr_vals[sym] = -lsr_mean
        oi_vals[sym] = sign_r * oi_chg
    if len(lsr_vals) < 6:
        return None
    s_lsr = pd.Series(lsr_vals).rank(pct=True)
    s_oi = pd.Series(oi_vals).rank(pct=True)
    score = (s_lsr + s_oi).dropna()
    if len(score) < 6:
        return None
    ordered = sorted(score.index, key=lambda s: (float(score[s]), s))
    k = min(3, len(ordered) // 2)
    per_leg = 0.5 / k
    weights = {}
    for sym in ordered[:k]:
        weights[sym] = -per_leg
    for sym in ordered[-k:]:
        weights[sym] = per_leg
    return weights


def oi_lsr_plan(db, source, core, end):
    fetcher = getattr(source, "binance_oi_lsr_daily", None)
    if fetcher is None:
        return None
    metrics = {}
    for sym in CORE:
        res = fetcher(sym, end)
        if res is not None:
            metrics[sym] = res
    weights = oi_lsr_targets(core, metrics)
    if weights is None:
        db.execute("INSERT INTO events VALUES (?, 'oilsr_skip', ?)", (
            end, f"Binance public OI/LSR below min pool ({len(metrics)}/6)",
        ))
        return None
    return weights


def super5_net_targets(targets, positions, core, db):
    """Single-account netted 5-engine super-portfolio scaled to 2.0x gross (capped 3.0x)."""
    active_sleeves = []
    for book in SUPER5_SLEEVES:
        t = targets.get(book)
        if t is not None:
            active_sleeves.append(t)
        elif positions.get(book):
            # Preserve active sleeve holdings (e.g. N40 between 72H rebalances) using last book equity
            row = db.execute("SELECT equity FROM equity WHERE book=? ORDER BY ends DESC LIMIT 1", (book,)).fetchone()
            eq = float(row["equity"]) if row is not None and row["equity"] > EPS else START_EQUITY
            approx = {}
            for sym, pos in positions[book].items():
                px = core[sym][-1].close if sym in core and core[sym] else pos.entry
                approx[sym] = pos.qty * px / eq
            if approx:
                active_sleeves.append(approx)
    if not active_sleeves:
        return None
    net = defaultdict(float)
    w_sleeve = 1.0 / len(active_sleeves)
    for sleeve in active_sleeves:
        for sym, wt in sleeve.items():
            net[sym] += w_sleeve * wt
    gross = math.fsum(abs(v) for v in net.values())
    if gross <= EPS:
        return {}
    scale = min(SUPER5_TARGET_GROSS / gross, SUPER5_MAX_GROSS / gross)
    return {sym: wt * scale for sym, wt in net.items() if abs(wt * scale) > EPS}


def oi_lsr_4h_targets(candles, metrics_by_symbol):
    """Frozen QC-078a OI_LSR_8H_7D: 42-bar (7D) negated LSR mean + sign(ret7)*OI_chg (3L/3S, 100% gross)."""
    lsr_vals, oi_vals = {}, {}
    for sym, pair in metrics_by_symbol.items():
        if sym not in candles or len(candles[sym]) < ALPHA100_OI_BARS + 1:
            continue
        lsr_rows, oi_rows = pair
        if len(lsr_rows) < 36 or len(oi_rows) < ALPHA100_OI_BARS + 1:
            continue
        lsr_win = lsr_rows[-ALPHA100_OI_BARS:]
        lsr_mean = math.fsum(v for _, v in lsr_win) / len(lsr_win)
        oi_now, oi_prev = oi_rows[-1][1], oi_rows[-(ALPHA100_OI_BARS + 1)][1]
        if oi_prev <= EPS:
            continue
        oi_chg = oi_now / oi_prev - 1.0
        ret7 = candles[sym][-1].close / candles[sym][-(ALPHA100_OI_BARS + 1)].close - 1.0
        sign_r = 1.0 if ret7 > 0 else (-1.0 if ret7 < 0 else 0.0)
        lsr_vals[sym] = -lsr_mean
        oi_vals[sym] = sign_r * oi_chg
    if len(lsr_vals) < 6:
        return None
    score = (pd.Series(lsr_vals).rank(pct=True) + pd.Series(oi_vals).rank(pct=True)).dropna()
    if len(score) < 6:
        return None
    ordered = sorted(score.index, key=lambda s: (float(score[s]), s))
    k = min(3, len(ordered) // 2)
    per_leg = 0.5 / k
    weights = {sym: -per_leg for sym in ordered[:k]}
    weights.update({sym: per_leg for sym in ordered[-k:]})
    return weights


def alpha100_plan(db, source, core, targets, positions, end):
    """Frozen QC-078c Book #9 (DUO_ROCKET_7D ~VT30): 50% OI_LSR_8H_7D + 50% TAKER_N40 scaled to 2.0x gross."""
    fetcher = getattr(source, "binance_oi_lsr_4h", None)
    oi_leg = None
    if fetcher is not None:
        metrics = {}
        for sym in CORE:
            res = fetcher(sym, end)
            if res is not None:
                metrics[sym] = res
        oi_leg = oi_lsr_4h_targets(core, metrics)
    if oi_leg is None:
        db.execute("INSERT INTO events VALUES (?, 'alpha100_skip', ?)", (
            end, "Binance public 4H OI/LSR unavailable or below min pool (6)",
        ))
        return None

    taker_leg = targets.get(TAKER)
    if taker_leg is None and positions.get(TAKER):
        row = db.execute("SELECT equity FROM equity WHERE book=? ORDER BY ends DESC LIMIT 1", (TAKER,)).fetchone()
        eq = float(row["equity"]) if row is not None and row["equity"] > EPS else START_EQUITY
        taker_leg = {
            sym: pos.qty * (core[sym][-1].close if sym in core and core[sym] else pos.entry) / eq
            for sym, pos in positions[TAKER].items()
        }
    sleeves = [oi_leg] + ([taker_leg] if taker_leg else [])
    net = defaultdict(float)
    w_s = 1.0 / len(sleeves)
    for sl in sleeves:
        for sym, wt in sl.items():
            net[sym] += w_s * wt
    gross = math.fsum(abs(v) for v in net.values())
    if gross <= EPS:
        return {}
    scale = min(ALPHA100_TARGET_GROSS / gross, ALPHA100_MAX_GROSS / gross)
    return {sym: wt * scale for sym, wt in net.items() if abs(wt * scale) > EPS}


def dd_governor_mult(dd_now: float) -> float:
    """Strictly causal smooth drawdown throttle: <=8% -> 1.0, 8..18% -> linear 1.0..0.45, >=18% -> 0.45."""
    if dd_now <= 0.08:
        return 1.0
    if dd_now >= 0.18:
        return 0.45
    return 1.0 - (dd_now - 0.08) / 0.10 * 0.55


def alpha200_dynamic_gross(db, book=ALPHA200) -> float:
    """Causal 20D realized vol-target (VT35) + smooth drawdown governor."""
    rows = db.execute("SELECT equity, gross FROM equity WHERE book=? ORDER BY ends", (book,)).fetchall()
    if not rows:
        return ALPHA200_WARMUP_GROSS
    equities = [float(r["equity"]) for r in rows]
    grosses = [float(r["gross"]) for r in rows]
    peak = max(START_EQUITY, max(equities))
    last_eq = equities[-1]
    dd_now = max(0.0, 1.0 - last_eq / peak) if peak > 0 else 0.0

    base_gross = ALPHA200_WARMUP_GROSS
    if len(rows) >= 30:
        win_eq = equities[-121:]
        win_g = grosses[-121:]
        unlev = []
        for i in range(1, len(win_eq)):
            if win_eq[i - 1] <= EPS or win_g[i - 1] <= 0.05:
                continue
            r_bar = win_eq[i] / win_eq[i - 1] - 1.0
            unlev.append(r_bar / max(win_g[i - 1], 0.50))
        if len(unlev) >= 20:
            rv = float(np.std(unlev, ddof=1) * math.sqrt(BARS_PER_YEAR))
            if rv > 1e-6:
                base_gross = max(ALPHA200_MIN_GROSS, min(ALPHA200_MAX_GROSS, ALPHA200_VOL_TARGET / rv))
    return min(ALPHA200_MAX_GROSS, max(0.50, base_gross * dd_governor_mult(dd_now)))


def book_is_liquid(book: OrderBook, *, max_spread_bps: float = ALPHA200_MAX_ALT_SPREAD_BPS,
                   max_impact_bps: float = ALPHA200_MAX_ALT_IMPACT_BPS) -> bool:
    """Institutional Lighter L2 depth gate for non-Core altcoins ($1k both sides)."""
    if book.spread > max_spread_bps:
        return False
    buy_fill = book.vwap(1_000.0, by_notional=True)
    sell_fill = book.vwap(-1_000.0, by_notional=True)
    if buy_fill is None or sell_fill is None:
        return False
    buy_imp = book.impact(buy_fill, 1)
    sell_imp = book.impact(sell_fill, -1)
    if buy_imp is None or sell_imp is None:
        return False
    return buy_imp <= max_impact_bps and sell_imp <= max_impact_bps


def oi_lsr_top40_3d_targets(metrics_by_symbol, ret3d_by_symbol, top_k=ALPHA200_TOP_K, liquid_check=None):
    """QC-080a low-turnover OI_LSR_TOP40_8H_LOWTO: rank(-lsr_3d) + 0.5*rank(oi_trend_3d) + 0.25*rank(-dlsr_3d)."""
    neg_lsr, oi_trend, neg_dlsr = {}, {}, {}
    for sym, pair in metrics_by_symbol.items():
        ret3 = ret3d_by_symbol.get(sym)
        if ret3 is None or not math.isfinite(ret3):
            continue
        lsr_rows, oi_rows = pair
        if len(lsr_rows) < ALPHA200_OI_BARS + 1 or len(oi_rows) < ALPHA200_OI_BARS + 1:
            continue
        lsr_win = lsr_rows[-ALPHA200_OI_BARS:]
        lsr_mean = math.fsum(v for _, v in lsr_win) / len(lsr_win)
        dlsr = lsr_rows[-1][1] - lsr_rows[-(ALPHA200_OI_BARS + 1)][1]
        oi_now, oi_prev = oi_rows[-1][1], oi_rows[-(ALPHA200_OI_BARS + 1)][1]
        if oi_prev <= EPS:
            continue
        oi_chg = oi_now / oi_prev - 1.0
        sign_r = 1.0 if ret3 > 0 else (-1.0 if ret3 < 0 else 0.0)
        neg_lsr[sym] = -lsr_mean
        oi_trend[sym] = sign_r * oi_chg
        neg_dlsr[sym] = -dlsr
    if len(neg_lsr) < ALPHA200_MIN_POOL:
        return None
    score = (
        pd.Series(neg_lsr).rank(pct=True)
        + 0.5 * pd.Series(oi_trend).rank(pct=True)
        + 0.25 * pd.Series(neg_dlsr).rank(pct=True)
    ).dropna()
    if len(score) < ALPHA200_MIN_POOL:
        return None
    ordered = sorted(score.index, key=lambda s: (float(score[s]), s))

    def _pick(candidates):
        picked = []
        for sym in candidates:
            if liquid_check is not None and sym not in CORE and not liquid_check(sym):
                continue
            picked.append(sym)
            if len(picked) >= top_k:
                break
        return picked

    shorts = _pick(ordered)
    longs = _pick(reversed(ordered))
    # Prevent any symbol overlap if candidate pool shrank aggressively after filtering.
    long_set = set(longs)
    shorts = [s for s in shorts if s not in long_set]
    k = min(len(shorts), len(longs))
    if k < 1:
        return None
    per_leg = 0.5 / k
    weights = {sym: -per_leg for sym in shorts[:k]}
    weights.update({sym: per_leg for sym in longs[:k]})
    return weights


def alpha200_plan(db, source, catalog, core, targets, positions, end, *, prefetched_books=None, shared_ctx=None):
    """QC-080 hardened Book #10 (TRIO_LOWTO VT35+DDGOV + L2 liquidity gate)."""
    oi_fetcher = getattr(source, "binance_oi_lsr_4h", None)
    ret_fetcher = getattr(source, "binance_4h_ret3d", None)
    taker_fetcher = getattr(source, "binance_taker_daily", None)
    if oi_fetcher is None:
        db.execute("INSERT INTO events VALUES (?, 'alpha200_skip', ?)", (
            end, "Binance public 4H OI/LSR fetcher unavailable",
        ))
        return None

    eligible = sorted(
        s for s, i in catalog.items()
        if i.listed <= end - 361 * BAR
        and i.taker == COMMISSION
        and s.removesuffix("-USDT") not in EXTREME_FUNDING_CLAMP_EXCLUDE
    )
    # Select causal Top-40 by 14D quote volume if daily taker endpoint is available, else use eligible pool.
    if taker_fetcher is not None and len(eligible) > TAKER_TOP_UNIVERSE:
        vols = []
        for sym in eligible:
            rows = taker_fetcher(sym, end)
            if rows and len(rows) >= TAKER_WINDOW_DAYS:
                qv14 = math.fsum(qv for _, qv, _ in rows[-TAKER_WINDOW_DAYS:])
                if qv14 > 0:
                    vols.append((qv14, sym))
        if len(vols) >= ALPHA200_MIN_POOL:
            vols.sort(key=lambda x: (-x[0], x[1]))
            pool = [sym for _, sym in vols[:TAKER_TOP_UNIVERSE]]
        else:
            pool = eligible[:TAKER_TOP_UNIVERSE]
    else:
        pool = eligible[:TAKER_TOP_UNIVERSE]

    # Ensure Core-12 symbols are included in fetch if eligible so both OI sleeves reuse the same calls.
    fetch_syms = sorted(set(pool) | (set(CORE) & set(eligible)))
    metrics = {}
    ret3d = {}
    for sym in fetch_syms:
        res = oi_fetcher(sym, end)
        if res is None:
            continue
        metrics[sym] = res
        if sym in core and len(core[sym]) >= ALPHA200_OI_BARS + 1:
            c_prev = core[sym][-(ALPHA200_OI_BARS + 1)].close
            if c_prev > EPS:
                ret3d[sym] = core[sym][-1].close / c_prev - 1.0
        elif ret_fetcher is not None:
            r3 = ret_fetcher(sym, end)
            if r3 is not None:
                ret3d[sym] = r3

    filtered_alts = []

    def _liquid_check(sym):
        if sym not in catalog:
            return False
        try:
            if prefetched_books is not None and sym in prefetched_books:
                bk = prefetched_books[sym]
            else:
                bk = source.book(catalog[sym])
                if prefetched_books is not None:
                    prefetched_books[sym] = bk
        except INVALID_INPUT:
            filtered_alts.append(sym)
            return False
        ok = book_is_liquid(bk)
        if not ok:
            filtered_alts.append(sym)
        return ok

    oi_c12_leg = oi_lsr_4h_targets(core, {s: metrics[s] for s in CORE if s in metrics})
    oi_t40_leg = oi_lsr_top40_3d_targets(
        {s: metrics[s] for s in pool if s in metrics}, ret3d,
        top_k=ALPHA200_TOP_K, liquid_check=_liquid_check,
    )
    if filtered_alts:
        db.execute("INSERT OR REPLACE INTO events VALUES (?, 'alpha200_liq_filter', ?)", (
            end, ",".join(sorted(set(filtered_alts))),
        ))
    if shared_ctx is not None:
        shared_ctx["pool"] = pool
        shared_ctx["oi_c12_leg"] = oi_c12_leg
        shared_ctx["oi_t40_leg"] = oi_t40_leg
    if oi_c12_leg is None or oi_t40_leg is None:
        db.execute("INSERT INTO events VALUES (?, 'alpha200_skip', ?)", (
            end, f"OI sleeves below min pool (c12={'ok' if oi_c12_leg else 'miss'}, t40={'ok' if oi_t40_leg else 'miss'}, m={len(metrics)})",
        ))
        return None

    taker_leg = targets.get(TAKER)
    if taker_leg is None and positions.get(TAKER):
        row = db.execute("SELECT equity FROM equity WHERE book=? ORDER BY ends DESC LIMIT 1", (TAKER,)).fetchone()
        eq = float(row["equity"]) if row is not None and row["equity"] > EPS else START_EQUITY
        taker_leg = {
            sym: pos.qty * (core[sym][-1].close if sym in core and core[sym] else pos.entry) / eq
            for sym, pos in positions[TAKER].items()
            if sym in catalog and catalog[sym].taker == COMMISSION
        }
    if shared_ctx is not None:
        shared_ctx["taker_leg"] = taker_leg
    sleeves = [oi_c12_leg, oi_t40_leg] + ([taker_leg] if taker_leg else [])
    net = defaultdict(float)
    w_s = 1.0 / len(sleeves)
    for sl in sleeves:
        for sym, wt in sl.items():
            net[sym] += w_s * wt
    gross = math.fsum(abs(v) for v in net.values())
    if gross <= EPS:
        return {}
    target_gross = alpha200_dynamic_gross(db, book=ALPHA200)
    scale = min(target_gross / gross, ALPHA200_MAX_GROSS / gross)
    return {sym: wt * scale for sym, wt in net.items() if abs(wt * scale) > EPS}


def whale_fade_top40_targets(whale_by_symbol, top_k=ALPHA200_TOP_K, liquid_check=None):
    """QC-080/081 WHALE_FADE_TOP40_8H_7D: rank(-mean(top_trader_pos_lsr_7d)), 8L/8S, 1.0x gross."""
    neg_whale = {}
    for sym, rows in whale_by_symbol.items():
        if len(rows) < 36:
            continue
        win = rows[-ALPHA300_WHALE_BARS:]
        whale_mean = math.fsum(v for _, v in win) / len(win)
        neg_whale[sym] = -whale_mean
    if len(neg_whale) < ALPHA200_MIN_POOL:
        return None
    score = pd.Series(neg_whale).rank(pct=True).dropna()
    if len(score) < ALPHA200_MIN_POOL:
        return None
    ordered = sorted(score.index, key=lambda s: (float(score[s]), s))

    def _pick(candidates):
        picked = []
        for sym in candidates:
            if liquid_check is not None and sym not in CORE and not liquid_check(sym):
                continue
            picked.append(sym)
            if len(picked) >= top_k:
                break
        return picked

    shorts = _pick(ordered)
    longs = _pick(reversed(ordered))
    long_set = set(longs)
    shorts = [s for s in shorts if s not in long_set]
    k = min(len(shorts), len(longs))
    if k < 1:
        return None
    per_leg = 0.5 / k
    weights = {sym: -per_leg for sym in shorts[:k]}
    weights.update({sym: per_leg for sym in longs[:k]})
    return weights


def alpha300_plan(db, source, catalog, core, targets, positions, end, *, prefetched_books=None, shared_ctx=None):
    """QC-081 Book #11 (QUAD_WHALE_FADE VT35+DDGOV + L2 liquidity gate)."""
    whale_fetcher = getattr(source, "binance_whale_pos_4h", None)
    if whale_fetcher is None:
        db.execute("INSERT INTO events VALUES (?, 'alpha300_skip', ?)", (
            end, "Binance public 4H whale position ratio fetcher unavailable",
        ))
        return None

    ctx = shared_ctx if shared_ctx is not None else {}
    oi_c12_leg = ctx.get("oi_c12_leg")
    oi_t40_leg = ctx.get("oi_t40_leg")
    pool = ctx.get("pool")
    taker_leg = ctx.get("taker_leg")

    if oi_c12_leg is None or oi_t40_leg is None or not pool:
        db.execute("INSERT INTO events VALUES (?, 'alpha300_skip', ?)", (
            end, f"Missing shared OI sleeves (c12={'ok' if oi_c12_leg else 'miss'}, t40={'ok' if oi_t40_leg else 'miss'})",
        ))
        return None

    whale_by_symbol = {}
    for sym in pool:
        rows = whale_fetcher(sym, end)
        if rows is not None:
            whale_by_symbol[sym] = rows

    filtered_alts = []

    def _liquid_check(sym):
        if sym not in catalog:
            return False
        try:
            if prefetched_books is not None and sym in prefetched_books:
                bk = prefetched_books[sym]
            else:
                bk = source.book(catalog[sym])
                if prefetched_books is not None:
                    prefetched_books[sym] = bk
        except INVALID_INPUT:
            filtered_alts.append(sym)
            return False
        ok = book_is_liquid(bk)
        if not ok:
            filtered_alts.append(sym)
        return ok

    whale_leg = whale_fade_top40_targets(whale_by_symbol, top_k=ALPHA200_TOP_K, liquid_check=_liquid_check)
    if filtered_alts:
        db.execute("INSERT OR REPLACE INTO events VALUES (?, 'alpha300_liq_filter', ?)", (
            end, ",".join(sorted(set(filtered_alts))),
        ))
    if whale_leg is None:
        db.execute("INSERT INTO events VALUES (?, 'alpha300_skip', ?)", (
            end, f"Whale-fade sleeve below min pool ({len(whale_by_symbol)}/{ALPHA200_MIN_POOL})",
        ))
        return None

    if taker_leg is None and targets.get(TAKER) is not None:
        taker_leg = targets.get(TAKER)
    sleeves = [oi_c12_leg, oi_t40_leg, whale_leg] + ([taker_leg] if taker_leg else [])
    net = defaultdict(float)
    w_s = 1.0 / len(sleeves)
    for sl in sleeves:
        for sym, wt in sl.items():
            net[sym] += w_s * wt
    gross = math.fsum(abs(v) for v in net.values())
    if gross <= EPS:
        return {}
    target_gross = alpha200_dynamic_gross(db, book=ALPHA300)
    scale = min(target_gross / gross, ALPHA200_MAX_GROSS / gross)
    return {sym: wt * scale for sym, wt in net.items() if abs(wt * scale) > EPS}


def dd_killed(book, peak, equity):
    peak, equity = Decimal(str(peak)), Decimal(str(equity))
    return peak - equity > peak * DD_KILL[book]


def migrate_halts(db):
    for book in GATES:
        peak = START_EQUITY
        for row in db.execute("SELECT ends,equity FROM equity WHERE book=? ORDER BY ends", (book,)):
            peak = max(peak, row["equity"])
            if dd_killed(book, peak, row["equity"]):
                db.execute("INSERT INTO book_halts VALUES (?,?,?,?,?)",
                           (book, STOPPED, row["ends"], peak, row["equity"]))
                break


def fill_position(position, qty, fill):
    remaining = position.qty + qty
    reducing = position.qty * qty < 0
    realized = (min(abs(position.qty), abs(qty)) * math.copysign(1, position.qty)
                * (fill - position.entry)) if reducing else 0.
    if abs(remaining) < EPS:
        return None, realized
    if reducing:
        entry = position.entry if remaining * position.qty > 0 else fill
    else:
        entry = (abs(position.qty) * position.entry + abs(qty) * fill) / abs(remaining)
    return Position(remaining, entry), realized


def account(db, name, end, positions, targets, catalog, quotes, rates, last, *, entry_atrs=None):
    previous = db.execute("SELECT cash FROM equity WHERE book=? AND ends=?", (name, last)).fetchone()
    addon = ADDON_T0.get(name)
    if last is not None and previous is None:
        if addon is None or positions or db.execute("SELECT 1 FROM equity WHERE book=? LIMIT 1", (name,)).fetchone():
            raise MarketUnavailable("Incomplete portfolio state")
    if addon is not None and previous is None:
        ev_kind, t0_label = addon
        if positions or db.execute("SELECT 1 FROM events WHERE kind=? LIMIT 1", (ev_kind,)).fetchone():
            raise MarketUnavailable(f"Incomplete {name} starting state")
        db.execute("INSERT INTO events VALUES (?, ?, ?)", (end, ev_kind, f"{t0_label} starting cash $1,000.00"))
    funding = 0.
    if previous is not None:
        funding = math.fsum(-pos.qty * rates[s][stamp].per_unit for s, pos in positions.items()
                            for stamp in range(last + HOUR, end + HOUR, HOUR))
    cash = (previous["cash"] if previous is not None else START_EQUITY) + funding
    equity = cash + math.fsum(p.qty * (quotes[s].mid - p.entry) for s, p in positions.items())
    blocked = 0
    stopped = db.execute("SELECT 1 FROM book_halts WHERE book=?", (name,)).fetchone()
    if targets is not None and equity > 0 and not stopped:
        symbols = (targets if name == SQUEEZE else positions.keys() | targets.keys())
        sequence = (sorted(symbols, key=lambda s: (bool(targets[s]), s))
                    if name == SQUEEZE else sorted(symbols))
        for symbol in sequence:
            book, instrument = quotes[symbol], catalog[symbol]
            target = number(targets.get(symbol, 0.))
            position = positions.get(symbol, Position(0., book.mid))
            sizing = equity
            if name == SQUEEZE and target:
                sizing = cash + math.fsum(p.qty * (quotes[s].mid - p.entry)
                                          for s, p in positions.items())
                if sizing <= 0 or len(positions) >= SQUEEZE_LEGS:
                    blocked += 1
                    continue
            delta_usd = target * sizing - position.qty * book.mid
            pure_exit = target == 0. and position.qty != 0.
            if abs(delta_usd) < EPS:
                continue
            if not pure_exit and abs(delta_usd) / equity < GATES[name]:
                blocked += 1
                continue
            qty = order_quantity(delta_usd, book.mid, instrument.lot)
            if not qty:
                blocked += 1
                continue
            vwap = book.vwap(qty)
            if vwap is None or abs(qty) * vwap < float(instrument.lot.minimum_usd):
                blocked += 1
                continue
            fee = abs(qty * vwap) * COMMISSION
            if name == SQUEEZE and not pure_exit:
                gross = math.fsum(abs(p.qty) * quotes[s].mid for s, p in positions.items())
                post_fill_equity = sizing + qty * (book.mid - vwap) - fee
                if gross + abs(qty) * book.mid > post_fill_equity + EPS:
                    blocked += 1
                    continue
            replacement, realized = fill_position(position, qty, vwap)
            cash += realized - fee
            if replacement is None:
                positions.pop(symbol)
                if name == SQUEEZE:
                    db.execute("DELETE FROM squeeze_legs WHERE symbol=?", (symbol,))
            else:
                positions[symbol] = replacement
                if name == SQUEEZE and not pure_exit:
                    db.execute("INSERT INTO squeeze_legs VALUES (?, ?, ?, NULL)",
                               (symbol, end, entry_atrs[symbol]))
            impact = book.impact(vwap, math.copysign(1, qty))
            db.execute("INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                name, end, symbol, book.received, qty, vwap, book.mid, book.spread,
                impact, fee, realized,
            ))
    net = number(cash + math.fsum(p.qty * (quotes[s].mid - p.entry)
                                   for s, p in positions.items()))
    gross = math.fsum(abs(p.qty) * quotes[s].mid for s, p in positions.items()) / net if net > 0 else 0.
    prior_peak = db.execute("SELECT MAX(equity) FROM equity WHERE book=?", (name,)).fetchone()[0]
    peak = max(START_EQUITY, net, prior_peak if prior_peak is not None else START_EQUITY)
    if not stopped and dd_killed(name, peak, net):
        db.execute("INSERT INTO book_halts VALUES (?, ?, ?, ?, ?)", (name, STOPPED, end, peak, net))
        db.execute("INSERT INTO events VALUES (?, ?, ?)", (end, f"dd_kill:{name}", STOPPED))
    db.execute("DELETE FROM positions WHERE book=?", (name,))
    db.executemany("INSERT INTO positions VALUES (?,?,?,?,?)", [
        (name, s, catalog[s].market_id, p.qty, p.entry) for s, p in sorted(positions.items())
    ])
    db.execute("INSERT INTO equity VALUES (?,?,?,?,?,?,?,?)", (
        name, end, cash, net, gross, len(positions), funding, blocked,
    ))


def advance(db, cache, source, end, last, *, retired=()):
    retired_set = frozenset(retired)
    catalog = source.catalog()
    positions = {book: {} for book in GATES}
    for row in db.execute("SELECT * FROM positions"):
        symbol = row["symbol"]
        if symbol not in catalog or catalog[symbol].market_id != row["market_id"]:
            raise MarketUnavailable(f"Held market missing or changed identity: {symbol}")
        positions[row["book"]][symbol] = Position(row["qty"], row["entry"])
    held = set().union(*(p.keys() for p in positions.values()))
    require_symbols(catalog, set(CORE) | held)
    core = {s: cached_candles(cache, source, s, catalog[s], end, HISTORY) for s in CORE}
    if any(not continuous(core[s], end, HISTORY) for s in CORE):
        raise MarketUnavailable("Core market 4H candle gap or latest candle missing")
    for s in sorted(held - set(CORE)):
        if not continuous(cached_candles(cache, source, s, catalog[s], end, 1), end, 1):
            raise MarketUnavailable(f"Missing latest closed 4H candle for held market {s}")
    # Reuse the frozen numerical strategy routines only. No BingX client is used.
    targets = dict.fromkeys(GATES)
    stopped = {row[0] for row in db.execute("SELECT book FROM book_halts")}
    active_stopped = stopped | retired_set
    if end % DAY == 0:
        if S2D not in active_stopped:
            targets[S2D], _ = core_targets(core, end)
        if FAST not in active_stopped:
            targets[FAST] = fast_targets(core)
        if TAKER not in active_stopped:
            targets[TAKER] = taker_plan(db, source, catalog, end)
        if OILSR not in active_stopped:
            targets[OILSR] = oi_lsr_plan(db, source, core, end)
    if n40_due(end) and N40 not in active_stopped:
        eligible = {s for s, i in catalog.items() if i.listed <= end - 361 * BAR
                    and s.removesuffix("-USDT") not in EXTREME_FUNDING_CLAMP_EXCLUDE}
        candles = dict(core)
        for s in sorted(eligible - core.keys()):
            candles[s] = cached_candles(cache, source, s, catalog[s], end, 361)
        # A stale current candle must not cause a previously eligible market to
        # disappear silently from the dynamic liquidity ranking.
        if any(candles[s] and candles[s][-1].opened != end - BAR
               and continuous(candles[s], end - BAR, 360) for s in eligible):
            raise MarketUnavailable("Stale N40 candidate candle")
        try:
            targets[N40], _ = n40_targets(Market(candles, {}, eligible), end)
        except MarketUnavailable as exc:
            raise MarketUnavailable(str(exc).replace("BingX", "Lighter")) from exc

    rates = {}
    squeeze_core = set(CORE) if SQUEEZE not in active_stopped else set()
    fct_core = set(CORE) if FCT not in active_stopped and end % (2 * BAR) == 0 else set()
    for symbol in sorted(squeeze_core | fct_core | held):
        hours = (FCT_OBSERVATIONS - 1 if symbol in fct_core else
                 FUND_HOURS if symbol in squeeze_core else 0)
        first = end - hours * HOUR
        if last is not None and symbol in held:
            first = min(first, last + HOUR)
        rates[symbol] = cached_funding(cache, source, symbol, catalog[symbol], first, end)
        if last is not None and symbol in held and any(
                stamp not in rates[symbol] for stamp in range(last + HOUR, end + HOUR, HOUR)):
            raise MarketUnavailable(f"Missing realized hourly funding for held market {symbol}")
    entry_atrs = {}
    if SQUEEZE not in active_stopped:
        targets[SQUEEZE], entry_atrs = squeeze_plan(db, core, rates, end, positions[SQUEEZE])
    memberships = None
    if fct_core:
        targets[FCT], memberships = fct_plan(db, core, rates, end)
    if end % DAY == 0 and SUPER5 not in active_stopped:
        targets[SUPER5] = super5_net_targets(targets, positions, core, db)
    if end % (2 * BAR) == 0 and ALPHA100 not in active_stopped:
        targets[ALPHA100] = alpha100_plan(db, source, core, targets, positions, end)
    prefetched_books = {}
    shared_ctx = {}
    if end % (2 * BAR) == 0 and ALPHA200 not in active_stopped:
        targets[ALPHA200] = alpha200_plan(
            db, source, catalog, core, targets, positions, end,
            prefetched_books=prefetched_books, shared_ctx=shared_ctx,
        )
    if end % (2 * BAR) == 0 and ALPHA300 not in active_stopped:
        targets[ALPHA300] = alpha300_plan(
            db, source, catalog, core, targets, positions, end,
            prefetched_books=prefetched_books, shared_ctx=shared_ctx,
        )

    retired_flattens = []
    for book in sorted(retired_set & GATES.keys()):
        if positions[book]:
            targets[book] = {}
            retired_flattens.append(book)
        else:
            targets[book] = None

    symbols = held.union(*(weights.keys() for weights in targets.values() if weights is not None))
    require_symbols(catalog, symbols)
    trading_symbols = set().union(*(positions[b].keys() for b in GATES if b not in stopped),
                                  *(weights.keys() for weights in targets.values() if weights is not None))
    if any(catalog[s].taker != COMMISSION for s in trading_symbols):
        raise MarketUnavailable("A required Lighter market no longer advertises zero taker fees")
    quotes = {
        s: (prefetched_books[s] if s in prefetched_books else source.book(catalog[s]))
        for s in sorted(symbols)
    }
    check_quotes(quotes, source.clock)
    if source.clock() // BAR * BAR != end:
        raise MarketUnavailable("Latest closed 4H candle changed during the step")
    db.execute("INSERT INTO bars VALUES (?)", (end,))
    if memberships is not None:
        db.execute("INSERT OR REPLACE INTO fct_hyst_state VALUES (1, ?, ?)",
                   (end, json.dumps(memberships, allow_nan=False)))
    for book in retired_flattens:
        db.execute("INSERT INTO events VALUES (?, ?, ?)", (end, f"book_retired:{book}", "flattened & frozen"))
    for book in GATES:
        account(db, book, end, positions[book], targets[book], catalog, quotes, rates, last,
                entry_atrs=entry_atrs if book == SQUEEZE else None)
    cache.execute("DELETE FROM candles WHERE opened<?", (end - (HISTORY + 1) * BAR,))
    cache.execute("DELETE FROM candle_ranges WHERE opened<?", (end - (HISTORY + 1) * BAR,))
    cache.execute("DELETE FROM funding WHERE hour<?", (end - (FCT_OBSERVATIONS - 1 + 4) * HOUR,))
    db.execute("DELETE FROM events WHERE ends=? AND kind='failure'", (end,))
    if last is not None and end - last != BAR:
        db.execute("INSERT INTO events VALUES (?, 'gap', ?)", (
            end, f"{(end-last)//BAR-1} missed bars; actual funding caught up without backfill",
        ))


def step(db, cache, source, end, *, retired=()):
    with transaction(db):
        last = db.execute("SELECT MAX(ends) FROM bars").fetchone()[0]
        if last is not None and end <= last:
            return "skip"
        db.execute("SAVEPOINT step")
        try:
            with transaction(cache):
                advance(db, cache, source, end, last, retired=retired)
        except INVALID_INPUT as exc:
            db.execute("ROLLBACK TO step")
            db.execute("RELEASE step")
            detail = str(exc) if isinstance(exc, MarketUnavailable) else type(exc).__name__
            db.execute("INSERT OR REPLACE INTO events VALUES (?, 'failure', ?)", (end, detail))
        else:
            db.execute("RELEASE step")
            return "stepped"
    raise MarketUnavailable(detail)


def distribution(values):
    if not values:
        return "—"
    p50, p90 = np.quantile(values, (.50, .90))
    return f"{p50:.3f}/{p90:.3f}"


def cost_pair_section(market, bingx_path):
    title = "BingX vs Lighter 同时段 $1k 单边成本（BingX − Lighter，bps）"
    if bingx_path is None:
        return [title, "未提供 BingX 盘口库"]
    path = Path(bingx_path).absolute()
    resolved = path.resolve()
    if any(part.lower().startswith(".env") or part.lower() == "notes"
           for candidate in (path, resolved) for part in candidate.parts):
        raise ValueError("Invalid BingX microstructure input path")
    if not resolved.is_file():
        return [title, "未提供 BingX 盘口库"]
    if market is None:
        return [title, "待验：无 Lighter 采集帧"]
    try:
        with closing(sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True, timeout=1)) as bingx:
            bingx.row_factory = sqlite3.Row
            bingx.execute("PRAGMA query_only=ON")
            # Only use a public observation table, never an account or fills table.
            columns = {r["name"] for r in bingx.execute("PRAGMA table_info(bingx_perp_snapshots)")}
            impacts = {"buy1000", "sell1000"} <= columns
            levels_stored = {"bids_json", "asks_json"} <= columns
            if not (impacts or levels_stored):
                return [title, "待验：BingX 库缺逐档盘口或实测双侧 $1k VWAP；深度合计不可还原"]
            actual = defaultdict(list)
            aliases = {alias: s for s in CORE for alias in
                       (s, s.removesuffix("-USDT"), s.replace("-", ""))}
            fields = "buy1000,sell1000" if impacts else "bids_json,asks_json"
            for row in bingx.execute(
                    f"SELECT symbol,ts_utc,{fields} FROM bingx_perp_snapshots ORDER BY ts_utc"):
                symbol = aliases.get(row["symbol"])
                if symbol is None:
                    continue
                try:
                    parsed = datetime.fromisoformat(row["ts_utc"])
                    if parsed.tzinfo is None:
                        continue
                    stamp = int(parsed.timestamp() * 1000)
                    costs = bingx_impact(row, impacts, stamp)
                except (ValueError, TypeError, ArithmeticError, MarketUnavailable):
                    continue
                if costs is not None:
                    actual[symbol].append((stamp, *costs))
    except sqlite3.Error:
        return [title, "待验：BingX 盘口库无法只读查询或证据表字段不完整"]

    by_symbol, by_hour = defaultdict(list), defaultdict(list)
    by_day, paired = defaultdict(list), []
    for symbol in CORE:
        lighter = market.execute(
            "SELECT received,buy1000,sell1000 FROM snapshots WHERE symbol=?"
            " AND buy1000 IS NOT NULL AND sell1000 IS NOT NULL ORDER BY received,slot",
            (symbol,)).fetchall()
        venue = sorted(actual[symbol])
        stamps = [r[0] for r in venue]
        candidates = []
        for i, row in enumerate(lighter):
            stamp = row["received"]
            candidates.extend((abs(stamp - stamps[j]), i, j)
                              for j in range(bisect_left(stamps, stamp - PAIR_MS),
                                             bisect_right(stamps, stamp + PAIR_MS)))
        used_lighter, used_bingx = set(), set()
        for _, i, j in sorted(candidates):
            if i in used_lighter or j in used_bingx:
                continue
            row = lighter[i]
            own = (row["buy1000"], row["sell1000"])
            if not all(math.isfinite(v) and v >= 0 for v in own):
                continue
            used_lighter.add(i)
            used_bingx.add(j)
            other = tuple(BINGX_TAKER_BPS + v for v in venue[j][1:])
            costs = (*other, *own, *(b - l for b, l in zip(other, own, strict=True)))
            utc_stamp = datetime.fromtimestamp(row["received"] / 1000, tz=timezone.utc)
            paired.append(costs)
            by_symbol[symbol].append(costs)
            by_hour[utc_stamp.hour].append(costs)
            by_day["周末" if utc_stamp.weekday() >= 5 else "工作日"].append(costs)

    def format_costs(label, pairs):
        if not pairs:
            return f"{label} | 0 对（待验）"
        medians = [statistics.median(column) for column in zip(*pairs, strict=True)]
        return (f"{label} | {len(pairs)} 对 | BingX 买/卖 {medians[0]:.3f}/{medians[1]:.3f}"
                f" | Lighter 买/卖 {medians[2]:.3f}/{medians[3]:.3f}"
                f" | 成本差买/卖 {medians[4]:+.3f}/{medians[5]:+.3f} bps")

    return [title, format_costs("全样本", paired),
            *(format_costs(s, by_symbol[s]) for s in CORE),
            *(format_costs(f"UTC {hour:02d}h", by_hour[hour]) for hour in range(24)),
            *(format_costs(day, by_day[day]) for day in ("工作日", "周末"))]


def bingx_impact(row, precomputed, stamp):
    if precomputed:
        if row["buy1000"] is None or row["sell1000"] is None:
            return None
        values = tuple(number(row[k]) for k in ("buy1000", "sell1000"))
        return values if min(values) >= 0 else None
    depth = []
    for key, reverse in (("bids_json", True), ("asks_json", False)):
        rows = json.loads(row[key])
        book_side = sorted(((number(p, positive=True), number(q, positive=True)) for p, q in rows),
                           reverse=reverse)
        depth.append(tuple(book_side))
    bids, asks = depth
    if not bids or not asks or bids[0][0] >= asks[0][0]:
        return None
    book = OrderBook(bids, asks, stamp)
    impacts = tuple(book.impact(book.vwap(side * 1_000, by_notional=True), side) for side in (1, -1))
    return impacts if all(value is not None for value in impacts) else None


def report(desk, market, bingx_path=None):
    lines = ["Lighter 影子纸盘（每本起始 $1,000）"]
    if desk is None:
        lines.append("尚无账本文件")
    else:
        with transaction(desk, write=False):
            halts = {}
            if desk.execute("SELECT 1 FROM sqlite_schema WHERE name='book_halts'").fetchone():
                halts = {r["book"]: r for r in desk.execute("SELECT * FROM book_halts")}
            for book in GATES:
                rows = desk.execute("SELECT * FROM equity WHERE book=? ORDER BY ends", (book,)).fetchall()
                peak, drawdown = START_EQUITY, 0.
                for row in rows:
                    peak = max(peak, row["equity"])
                    drawdown = max(drawdown, 1 - row["equity"] / peak)
                slip = desk.execute("SELECT AVG(slippage_bps) FROM trades WHERE book=?",
                                    (book,)).fetchone()[0]
                net = rows[-1]["equity"] if rows else START_EQUITY
                legs = rows[-1]["legs"] if rows else 0
                gross = statistics.mean(r["gross"] for r in rows) if rows else 0.
                avg_slip = "—" if slip is None else f"{slip:.3f}"
                halt = halts.get(book)
                status = (f" | {halt['state']} {utc(halt['ends'])}"
                          f" 峰值 ${halt['peak']:.2f} / 净值 ${halt['equity']:.2f}") if halt else ""
                if book in ADDON_T0 and rows:
                    status += f" | {ADDON_T0[book][1]} {utc(rows[0]['ends'])}"
                if book in RETIRED_BOOKS:
                    status += " | RETIRED"
                lines.append(
                    f"{book} | {len(rows)} 柱 | 净值 ${net:.2f} | 收益 {net/START_EQUITY-1:+.2%}"
                    f" | 最大回撤 {drawdown:.2%} | {legs} 腿 | 平均敞口 {gross:.2%}"
                    f" | 资金费 ${sum(r['funding'] for r in rows):+.4f} | VWAP {avg_slip} bps"
                    f" | 拦截 {sum(r['blocked'] for r in rows)} 腿{status}"
                )
            event = desk.execute("SELECT ends,kind,detail FROM events ORDER BY ends DESC LIMIT 1").fetchone()
            if event:
                lines.append(f"{utc(event['ends'])} | {event['kind']} | {event['detail']}")
    lines.append("\nLighter 盘口采集质量（价差/冲击中位数与 P90，bps）")
    if market is None:
        return "\n".join([*lines, "尚无采集文件", "", *cost_pair_section(None, bingx_path)])
    with transaction(market, write=False):
        first, last, count, ok, calls, errors = market.execute(
            "SELECT MIN(slot),MAX(slot),COUNT(*),COUNT(*)-COUNT(error),SUM(calls),SUM(errors) FROM frames"
        ).fetchone()
        if not count:
            return "\n".join([*lines, "尚无采集帧", "", *cost_pair_section(market, bingx_path)])
        lines.append(f"{utc(first)} 至 {utc(last)} | {ok}/{count} 完整帧"
                     f" | API 成功率 {max(0, calls-errors)/calls if calls else 0.:.2%} ({calls} 请求)")
        for symbol in CORE:
            rows = market.execute("SELECT * FROM snapshots WHERE symbol=?", (symbol,)).fetchall()
            spreads = distribution([r["spread_bps"] for r in rows])
            impacts = []
            for dollars in (1000, 10000):
                for side in ("buy", "sell"):
                    key = f"{side}{dollars}"
                    values = [r[key] for r in rows if r[key] is not None]
                    impacts.append(f"{distribution(values)} ({len(values)}/{len(rows)})")
            rate = f"{statistics.mean(r['hourly_rate'] for r in rows):+.5%}" if rows else "—"
            lines.append(f"{symbol} | L1 {spreads} | $1k 买/卖 {impacts[0]} / {impacts[1]}"
                         f" | $10k 买/卖 {impacts[2]} / {impacts[3]} | 小时资金费 {rate}")
        lines.extend(["", *cost_pair_section(market, bingx_path)])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("collect-snapshot", "step", "report"):
        action.add_argument(f"--{name}", action="store_true")
    parser.add_argument("--state-dir", type=Path, default=STATE_DIR)
    parser.add_argument("--bingx-microstructure-db", type=Path, default=None,
                        help="read-only paired-cost input for --report")
    args = parser.parse_args(argv)
    if args.bingx_microstructure_db is not None and not args.report:
        parser.error("--bingx-microstructure-db requires --report")
    market = args.state_dir / "lighter_market.sqlite"
    desk = args.state_dir / "lighter_desk.sqlite"
    cache = args.state_dir / "ohlcv_cache/market.sqlite"
    try:
        if args.report:
            with ExitStack() as stack:
                connections = [
                    stack.enter_context(closing(database(path, ident, "", read_only=True)))
                    if local_path(path).exists() else None
                    for path, ident in ((desk, DESK_ID), (market, MARKET_ID))
                ]
                print(report(*connections, bingx_path=args.bingx_microstructure_db or BINGX_DB))
            return 0
        with httpx.Client(timeout=8., trust_env=False, follow_redirects=False) as http:
            # Pace the public request burst below the 60/minute Standard limit.
            source = Lighter(http, now_ms, interval=PUBLIC_INTERVAL)
            now = source.clock()
            if args.collect_snapshot:
                with closing(database(market, MARKET_ID, MARKET_SCHEMA)) as db:
                    print(collect(db, source, now // FRAME * FRAME))
            else:
                with (closing(database(desk, DESK_ID, DESK_SCHEMA)) as db,
                      closing(database(cache, CACHE_ID, CACHE_SCHEMA)) as warmup):
                    print(step(db, warmup, source, now // BAR * BAR, retired=RETIRED_BOOKS))
        return 0
    except (MarketUnavailable, OSError, sqlite3.Error, ValueError) as exc:
        parser.exit(1, f"Lighter shadow: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
