"""QC-064 forward-only virtual desk. All HTTP routes are public GETs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import sqlite3
from statistics import median, mean
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic, sleep

import httpx
import numpy as np
import pandas as pd

from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy


HOUR = 3_600_000
BAR = 4 * HOUR
DAY = 24 * HOUR
WARMUP = 362
START_CASH = 1000.0
FEE = .001
SLIPPAGE = .000228
EPS = 1e-12
ANCHOR = "SHADOW_BASE_S2D"
D1A = "SHADOW_D1A"
STATIC = "SHADOW_STATIC_MATCH"
DB12 = "SHADOW_DB12"
N40 = "SHADOW_N40_DB45"
COMBO = "SHADOW_COMBO_IVOL"
BOOKS = (ANCHOR, D1A, STATIC, DB12, N40, COMBO)
GATES = dict(zip(BOOKS, (.06, .06, .06, .12, .045, .06), strict=True))
CORE = tuple(s + "-USDT" for s in "BTC ETH SOL BNB XRP DOGE ADA AVAX LINK SUI LTC TRX".split())
BTC = CORE[0]
SYMBOL = re.compile(r"[A-Z0-9]+-USDT")
DEFAULT_DB = Path("data/shadow/shadow_desk.sqlite")
DEFAULT_COLLECTOR = Path("data/collector/microstructure.db")
DESK_ID = 0x51433064
BINGX = "https://open-api.bingx.com"
QUOTE = "/openApi/swap/v2/quote/"
KLINES = "/openApi/swap/v3/quote/klines"
DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"


class MarketUnavailable(RuntimeError):
    """The current step could not obtain a complete, timely input."""


@dataclass(frozen=True)
class Candle:
    opened: int
    close: float
    turnover: float


@dataclass(frozen=True)
class Lot:
    step: Decimal
    minimum_qty: Decimal
    minimum_usd: Decimal


@dataclass(frozen=True)
class Quote:
    bid: float
    ask: float

    @property
    def mid(self):
        return (self.bid + self.ask) / 2

    @property
    def spread(self):
        return (self.ask - self.bid) / self.mid * 10_000


@dataclass(frozen=True)
class Funding:
    rate: float
    mark: float


@dataclass(frozen=True)
class Volatility:
    value: float
    source: str
    observed: int


@dataclass(frozen=True)
class Market:
    candles: dict[str, list[Candle]]
    lots: dict[str, Lot]
    eligible: set[str]


@dataclass(frozen=True)
class Position:
    qty: float
    entry: float


def iso(stamp):
    return datetime.fromtimestamp(stamp / 1000, tz=timezone.utc).isoformat()


def epoch(stamp):
    parsed = datetime.fromisoformat(stamp)
    if parsed.utcoffset() is None:
        raise ValueError("A timezone is required")
    return int(parsed.timestamp() * 1000)


def number(value, *, positive=False):
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError("Non-finite or non-positive market value")
    return result


def continuous(rows, end, size):
    expected = range(end - size * BAR, end, BAR)
    tail = rows[-size:]
    return (len(tail) == size and all(
        r.opened == stamp and math.isfinite(r.close) and r.close > 0
        and math.isfinite(r.turnover) and r.turnover > 0
        for r, stamp in zip(tail, expected, strict=True)
    ))


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def dvol_at(path, rest, end):
    """Each coin uses its own latest safe observation. Percent becomes decimal."""
    coins = ("BTC", "ETH")
    values = {}
    if path.is_file():
        try:
            with closing(readonly(path)) as db:
                for coin in coins:
                    rows = db.execute(
                        """SELECT ts_utc, dvol FROM deribit_options_snapshots
                           WHERE symbol=? AND ts_utc>=? AND ts_utc<? AND dvol>0
                           ORDER BY ts_utc DESC""",
                        (coin, iso(end - 6 * HOUR)[:19], iso(end)[:19]),
                    )
                    for stamp, value in rows:
                        try:
                            observed = epoch(stamp)
                            if end - 6 * HOUR <= observed < end:
                                values[coin] = (number(value, positive=True), observed, "collector")
                                break
                        except (ValueError, TypeError, OverflowError):
                            continue
        except sqlite3.Error:
            values.clear()
    for coin in coins:
        if coin not in values:
            try:
                payload = rest(coin, end)
                observations = [
                    (int(row[0]) + HOUR, number(row[4], positive=True))
                    for row in payload if int(row[0]) % HOUR == 0
                    and end - 6 * HOUR <= int(row[0]) + HOUR < end
                ]
                observed, value = max(observations)
                values[coin] = (value, observed, "rest")
            except (MarketUnavailable, KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
                raise MarketUnavailable(f"{coin} DVOL unavailable inside the causal 6h window") from exc
    return Volatility(
        mean(v[0] for v in values.values()) / 100,
        "+".join(sorted({v[2] for v in values.values()})),
        min(v[1] for v in values.values()),
    )


class PublicMarket:
    """Bounded, throttled public requests and a separate rolling candle cache."""

    def __init__(self, client, cache):
        self.client = client
        self.cache = cache
        self.deadline = 0.0
        self.next_request = 0.0
        self.throttle = Lock()

    def begin(self):
        self.deadline = monotonic() + 85

    def request(self, url, params=None):
        for attempt in range(3):
            with self.throttle:
                now = monotonic()
                delay = max(0., self.next_request - now)
                if now + delay >= self.deadline:
                    raise MarketUnavailable("Public request time budget exceeded")
                self.next_request = now + delay + .065
            if delay:
                sleep(delay)
            try:
                response = self.client.get(url, params=params)
                response.raise_for_status()
                packet = response.json()
                if url == DVOL_URL:
                    return packet["result"]["data"]
                if str(packet["code"]) == "0":
                    return packet["data"]
                if str(packet["code"]) not in {"429", "100410", "100411"}:
                    raise MarketUnavailable(f"BingX public API code {packet['code']}")
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in {429, 500, 502, 503, 504}:
                    raise MarketUnavailable(f"Public endpoint HTTP {exc.response.status_code}") from exc
            except httpx.TransportError:
                pass
            except (ValueError, KeyError, TypeError) as exc:
                raise MarketUnavailable("Invalid public response envelope") from exc
            if attempt < 2:
                with self.throttle:
                    self.next_request = max(self.next_request, monotonic() + .5 * 2**attempt)
        raise MarketUnavailable("Public endpoint unavailable after retries")

    def get(self, route, params=None):
        if route not in {KLINES, *(QUOTE + name for name in ("contracts", "ticker", "bookTicker", "fundingRate"))}:
            raise ValueError("This is not a shadow desk public market route")
        return self.request(BINGX + route, params)

    def parallel(self, symbols, func):
        names = sorted(symbols)
        with ThreadPoolExecutor(max_workers=12) as executor:
            return dict(zip(names, executor.map(func, names), strict=True))

    def candles(self, symbol, end, *, required=True):
        if not SYMBOL.fullmatch(symbol):
            raise MarketUnavailable("Invalid contract symbol")
        path = self.cache / (symbol + ".json")
        if path.is_symlink() or (path.exists() and path.stat().st_nlink != 1):
            raise MarketUnavailable("Unsafe candle cache path")
        start = end - WARMUP * BAR
        previous = {}
        if path.exists():
            previous = {r[0]: Candle(*r) for r in json.loads(path.read_text(encoding="utf-8"))
                        if start <= r[0] < end}
        cursor = max(previous, default=start - BAR) + BAR
        if cursor < end:
            rows = self.get(KLINES, {
                "symbol": symbol, "interval": "4h", "startTime": cursor,
                "endTime": end - 1, "limit": (end - cursor) // BAR,
            })
            if not isinstance(rows, list):
                raise MarketUnavailable(f"Invalid BingX candle response for {symbol}")
            if not rows and required:
                raise MarketUnavailable(f"Empty BingX candles for {symbol}")
            fresh = {}
            for row in rows:
                stamp = int(row["time"])
                if cursor <= stamp < end and stamp % BAR == 0:
                    close = number(row["close"], positive=True)
                    quote_volume = row.get("quoteVolume")
                    turnover = (number(quote_volume) if quote_volume is not None
                                else close * number(row["volume"]))
                    fresh[stamp] = Candle(stamp, close, turnover)
            if end - BAR not in fresh:
                if required:
                    raise MarketUnavailable(f"Stale BingX candles for {symbol}")
                # A non-held candidate without a current trade cannot pass 60-day continuity.
                return [v for _, v in sorted((previous | fresh).items())]
            previous.update(fresh)
            text = json.dumps([[r.opened, r.close, r.turnover] for _, r in sorted(previous.items())],
                              allow_nan=False, separators=(",", ":"))
            # Exclusive temporary files plus replace keep the previous window on failure.
            with NamedTemporaryFile(dir=self.cache, encoding="utf-8", mode="w", delete=False) as handle:
                scratch = Path(handle.name)
                try:
                    handle.write(text)
                except BaseException:
                    handle.close()
                    scratch.unlink()
                    raise
            try:
                scratch.replace(path)
            finally:
                scratch.unlink(missing_ok=True)
        return [v for _, v in sorted(previous.items())]

    def market(self, end, required, refresh_pool):
        rows = self.get(QUOTE + "contracts")
        if not isinstance(rows, list) or not rows:
            raise MarketUnavailable("Empty BingX contract catalogue")
        contracts = {r["symbol"]: r for r in rows if SYMBOL.fullmatch(str(r.get("symbol", "")))
                     and r.get("currency") == "USDT"}
        enabled = {
            s for s, r in contracts.items() if str(r.get("status")) == "1"
            and not r.get("offTime")
            and all(str(r.get(k)).lower() == "true" for k in ("apiStateOpen", "apiStateClose"))
        }
        eligible = {s for s in enabled if int(contracts[s].get("launchTime") or 0) <= end - 361 * BAR}
        requested = required | (eligible if refresh_pool else set())
        if not required <= contracts.keys():
            raise MarketUnavailable("Required BingX contracts missing")
        histories = self.parallel(requested, lambda s: self.candles(s, end, required=s in required))
        lots = {}
        for symbol in enabled & requested:
            row = contracts[symbol]
            step = Decimal(str(row["stepSize"])) if row.get("stepSize") else Decimal(1).scaleb(
                -int(row["quantityPrecision"])
            )
            qty = Decimal(str(row["tradeMinQuantity"]))
            usd = Decimal(str(row["tradeMinUSDT"]))
            if not all(v.is_finite() for v in (step, qty, usd)) or min(step, qty) <= 0 or usd < 0:
                raise MarketUnavailable(f"Invalid BingX order limits for {symbol}")
            lots[symbol] = Lot(step, qty, usd)
        if not required <= lots.keys():
            raise MarketUnavailable("A required BingX contract is not open for API trading")
        return Market(histories, lots, eligible)

    def quotes(self, symbols, end):
        batch = self.get(QUOTE + "ticker")
        if not isinstance(batch, list) or not batch:
            raise MarketUnavailable("Empty BingX ticker payload")
        by_symbol = {r.get("symbol"): r for r in batch}

        def parse(row, direct=False):
            bid, ask = (number(row[k], positive=True) for k in (
                ("bid_price", "ask_price") if direct else ("bidPrice", "askPrice")
            ))
            for field in (("bid_qty", "ask_qty") if direct else ("bidQty", "askQty")):
                number(row[field], positive=True)
            stamp = int(row["time" if direct else "closeTime"])
            now = datetime.now(timezone.utc).timestamp() * 1000
            if bid > ask or not max(end, now - 120_000) <= stamp <= now + 30_000:
                raise ValueError("Crossed or stale L1")
            return Quote(bid, ask)

        def fetch(symbol):
            try:
                return parse(by_symbol[symbol])
            except (KeyError, ValueError, TypeError):
                payload = self.get(QUOTE + "bookTicker", {"symbol": symbol})
                row = payload["book_ticker"]
                if row.get("symbol", symbol) != symbol:
                    raise MarketUnavailable(f"Wrong L1 symbol for {symbol}")
                return parse(row, direct=True)

        return self.parallel(symbols, fetch)

    def funding(self, slots):
        def fetch(symbol):
            end = max(slots[symbol])
            span = (end - min(slots[symbol])) // (8 * HOUR) + 2
            data = self.get(QUOTE + "fundingRate", {"symbol": symbol, "endTime": end, "limit": span})
            rates = {}
            for row in data:
                stamp = int(row.get("fundingTime") or row["time"])
                if row.get("symbol", symbol) == symbol and stamp in slots[symbol]:
                    rates[stamp] = Funding(number(row["fundingRate"]), number(row["markPrice"], positive=True))
            return rates

        return self.parallel(slots, fetch)

    def rest_dvol(self, coin, end):
        return self.request(DVOL_URL, {
            "currency": coin, "resolution": "3600", "start_timestamp": end - 7 * HOUR,
            "end_timestamp": end - 1,
        })


def core_targets(candles, end, dvol=None):
    strategy = CovVolTargetTSMOMStrategy()
    stamp = pd.Timestamp(end - BAR, unit="ms", tz="UTC")
    history = {
        symbol: pd.DataFrame(
            {"close": [r.close for r in candles[symbol]]},
            index=pd.to_datetime([r.opened for r in candles[symbol]], unit="ms", utc=True),
        ) for symbol in CORE
    }
    baseline = strategy.compute_targets(history, stamp)
    if dvol is None:
        return baseline, None
    raw = strategy.base.compute_targets(history, stamp)
    active = {s: w for s, w in raw.items() if w}
    if not active:
        return baseline, raw
    closes = np.array([history[s]["close"].to_numpy()[-(strategy.covariance_bars + 1):]
                       for s in active])
    returns = closes[:, 1:] / closes[:, :-1] - 1
    sample = np.atleast_2d(np.cov(returns, ddof=1))
    cov = (1 - strategy.shrinkage) * sample + strategy.shrinkage * np.diag(np.diag(sample))
    weights = np.array(list(active.values()))
    realized = math.sqrt(max(0., float(weights @ cov @ weights)) * 6 * 365)
    blended = (realized + dvol) / 2
    scale = min(strategy.max_scale, strategy.max_weight / max(abs(weights)),
                strategy.max_gross / sum(abs(weights)), strategy.target_portfolio_ann_vol / blended)
    return baseline, {s: float(w * scale) for s, w in raw.items()}


def n40_due(end):
    return end % (3 * DAY) == 0


def tilt_beta(weights, betas, goal):
    current = float(weights @ betas)
    if abs(current - goal) <= EPS:
        return weights
    j = int(np.argmax(betas) if goal > current else np.argmin(betas))
    alpha = min(1., max(0., (goal - current) / (betas[j] - current)))
    adjusted = weights * (1 - alpha)
    adjusted[j] += alpha
    return adjusted


def n40_targets(market, end):
    selected = sorted(
        (s for s in market.eligible if s in market.candles
         and continuous(market.candles[s], end, 361)),
        key=lambda s: (-math.fsum(r.turnover for r in market.candles[s][-180:]), s),
    )[:40]
    if len(selected) < 40:
        raise MarketUnavailable(f"Only {len(selected)} BingX contracts have continuous 60-day data")

    closes = pd.DataFrame({s: [r.close for r in market.candles[s][-361:]]
                           for s in sorted(set(selected) | {BTC})})
    logs = np.log(closes)
    ret = logs.diff().iloc[1:]
    btc = ret[BTC]
    btc_var = btc.var()
    if not math.isfinite(btc_var) or btc_var <= EPS:
        raise MarketUnavailable("BTC variance is insufficient for N40")
    beta = ret.apply(lambda values: values.cov(btc) / btc_var)
    recent = ret.tail(120)
    vol = recent.std()
    variance = (recent.var() + beta**2 * recent[BTC].var()
                - 2 * beta * recent.apply(lambda values: values.cov(recent[BTC])))
    residual_vol = np.sqrt(variance.clip(lower=0))
    momentum = logs.iloc[-1] - logs.iloc[-85]
    score = (momentum - beta * momentum[BTC]) / (residual_vol * math.sqrt(84))
    # BTC regressed on itself has exactly zero residual regardless of floating point noise.
    ranked = sorted((s for s in selected if s != BTC and residual_vol[s] > EPS
                     and math.isfinite(score[s]) and vol[s] > EPS),
                    key=lambda s: (score[s], s))
    if len(ranked) < 16:
        raise MarketUnavailable("Too few valid BTC residual momentum scores")
    longs, shorts = ranked[-8:], ranked[:8]
    bl, bs = (beta.loc[names].to_numpy() for names in (longs, shorts))
    low, high = max(min(bl), min(bs)), min(max(bl), max(bs))
    if high < low:
        return {}, len(selected)  # QC-063 has no beta-neutral target for this selection.
    left, right = (1 / vol.loc[names].to_numpy() for names in (longs, shorts))
    left /= left.sum()
    right /= right.sum()
    goal = float(np.clip((left @ bl + right @ bs) / 2, low, high))
    left, right = tilt_beta(left, bl, goal), tilt_beta(right, bs, goal)
    weights = dict(zip(longs + shorts, [*left * .30, *-right * .30], strict=True))
    weights[longs[0]] -= math.fsum(weights.values())
    if abs(math.fsum(w * beta[s] for s, w in weights.items())) > 1e-10:
        raise MarketUnavailable("N40 residual beta imbalance")
    return weights, len(selected)


def allocation(db, end):
    # Midnight snapshots mark the preceding UTC day's close. Only committed,
    # paired closes before this decision can enter the rolling estimate.
    rows = db.execute(
        """SELECT bar_ts_utc, book_id, equity FROM shadow_equity
           WHERE book_id IN (?, ?) AND bar_ts_utc>=? AND bar_ts_utc<?
           AND substr(bar_ts_utc, 12, 8)='00:00:00' ORDER BY bar_ts_utc""",
        (ANCHOR, N40, iso(end - 62 * DAY), iso(end)),
    ).fetchall()
    if not rows:
        return .30
    panel = pd.DataFrame(rows, columns=["t", "book", "equity"]).pivot(
        index="t", columns="book", values="equity"
    ).reindex(columns=[ANCHOR, N40])
    panel.index = pd.to_datetime(panel.index, utc=True)
    daily = panel.asfreq("D").pct_change(fill_method=None).tail(60).dropna()
    if len(daily) < 14:
        return .30
    base_vol, sleeve_vol = daily.std(ddof=1)
    if not (math.isfinite(base_vol + sleeve_vol) and min(base_vol, sleeve_vol) > EPS):
        return .30
    return float(base_vol / (base_vol + sleeve_vol))


def combine(base, sleeve, share):
    return {s: (1 - share) * base.get(s, 0.) + share * sleeve.get(s, 0.)
            for s in base.keys() | sleeve.keys()}


SCHEMA = """
CREATE TABLE IF NOT EXISTS shadow_runs (
    run_id INTEGER PRIMARY KEY,
    bar_ts_utc TEXT NOT NULL, dvol_source TEXT, dvol_ts_utc TEXT,
    n40_valid INTEGER, elapsed_seconds REAL NOT NULL, status TEXT NOT NULL,
    reason TEXT, combo_n40_share REAL
);
CREATE INDEX IF NOT EXISTS shadow_run_by_bar ON shadow_runs (bar_ts_utc, status);
CREATE TABLE IF NOT EXISTS shadow_equity (
    book_id TEXT NOT NULL, bar_ts_utc TEXT NOT NULL,
    equity REAL NOT NULL, cash REAL NOT NULL, unrealized_pnl REAL NOT NULL,
    funding REAL NOT NULL, commission REAL NOT NULL, slippage REAL NOT NULL,
    gross_exposure REAL NOT NULL, net_exposure REAL NOT NULL, legs INTEGER NOT NULL,
    blocked_legs INTEGER NOT NULL, l1_median_bps REAL, l1_mean_bps REAL,
    PRIMARY KEY (book_id, bar_ts_utc)
);
CREATE TABLE IF NOT EXISTS shadow_positions (
    book_id TEXT NOT NULL, symbol TEXT NOT NULL, qty REAL NOT NULL,
    entry_price REAL NOT NULL, mark_price REAL NOT NULL, updated_at TEXT NOT NULL,
    PRIMARY KEY (book_id, symbol)
);
CREATE TABLE IF NOT EXISTS shadow_trades (
    book_id TEXT NOT NULL, bar_ts_utc TEXT NOT NULL, symbol TEXT NOT NULL,
    qty REAL NOT NULL, mid_price REAL NOT NULL, fill_price REAL NOT NULL,
    l1_spread_bps REAL NOT NULL, commission REAL NOT NULL, slippage REAL NOT NULL,
    realized_pnl REAL NOT NULL, PRIMARY KEY (book_id, bar_ts_utc, symbol)
);
CREATE TABLE IF NOT EXISTS shadow_sleeve (
    slot INTEGER PRIMARY KEY CHECK (slot=1), weights_json TEXT NOT NULL, n40_valid INTEGER NOT NULL
);
"""


def safe_path(path, root, *, state=False):
    """Forbid aliases into the repo's live state and credential paths."""
    path = path.absolute()
    resolved = path.resolve()
    for candidate in (path, resolved):
        if any(part.lower().startswith(".env") or part.lower() == "notes" for part in candidate.parts):
            raise ValueError("This path is outside the shadow desk's allowed inputs")
    permitted = root / ("data/shadow" if state else "data/collector")
    if any(p.is_relative_to(root) and not p.is_relative_to(permitted) for p in (path, resolved)):
        raise ValueError(f"Repository path must stay under {permitted}")
    if state:
        if path != resolved:
            raise ValueError("Shadow state may not use symbolic links")
        for item in (resolved, Path(str(resolved) + "-wal"), Path(str(resolved) + "-shm"),
                     Path(str(resolved) + "-journal")):
            if item.is_symlink() or (item.exists() and (not item.is_file() or item.stat().st_nlink != 1)):
                raise ValueError("Shadow database files may not be aliases")
    return resolved


def verify_identity(db, *, initialize=False):
    app_id, = db.execute("PRAGMA application_id").fetchone()
    if app_id == DESK_ID:
        return
    if (initialize and app_id == 0
            and not db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()):
        db.execute(f"PRAGMA application_id={DESK_ID}")
        return
    raise ValueError("Path does not point to a QC-064 shadow database")


def open_desk(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=100, isolation_level=None)
    try:
        # Check the file format and schema identity before changing its journal mode.
        verify_identity(db, initialize=True)
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)
        db.row_factory = sqlite3.Row
        return db
    except BaseException:
        db.close()
        raise


def load_books(db):
    positions = {book: {} for book in BOOKS}
    for r in db.execute("SELECT * FROM shadow_positions"):
        positions[r["book_id"]][r["symbol"]] = Position(r["qty"], r["entry_price"])
    latest = {book: db.execute(
        "SELECT * FROM shadow_equity WHERE book_id=? ORDER BY bar_ts_utc DESC LIMIT 1",
        (book,),
    ).fetchone() for book in BOOKS}
    return positions, latest


def settlement_slots(positions, latest, end):
    by_book = {}
    by_symbol = defaultdict(set)
    interval = 8 * HOUR
    for book, holdings in positions.items():
        last = epoch(latest[book]["bar_ts_utc"]) if latest[book] is not None else end
        slots = range((last // interval + 1) * interval, end + 1, interval)
        if holdings and len(slots) > 999:
            raise MarketUnavailable("Funding gap exceeds the bounded settlement window")
        by_book[book] = slots
        for symbol in holdings:
            by_symbol[symbol].update(slots)
    return by_book, {s: dates for s, dates in by_symbol.items() if dates}


def funding_cash(positions, slots, funding):
    payments = ((position, funding[symbol][stamp])
                for symbol, position in positions.items() for stamp in slots)
    return math.fsum(-position.qty * settlement.mark * settlement.rate
                     for position, settlement in payments)


def order_quantity(delta_usd, mid, lot):
    qty = (Decimal(str(abs(delta_usd))) / Decimal(str(mid)) / lot.step)
    # Downward rounding with an epsilon only for binary round-off of exact step multiples.
    steps = int(qty + Decimal("0.000000000001"))
    sized = steps * lot.step
    if sized < lot.minimum_qty or sized * Decimal(str(mid)) < lot.minimum_usd:
        return 0.
    return math.copysign(float(sized), delta_usd)


def virtual_fill(position, qty, mid):
    fill = mid * (1 + math.copysign(SLIPPAGE, qty))
    commission = abs(qty * fill) * FEE
    slippage = abs(qty) * abs(fill - mid)
    remaining = position.qty + qty
    closes = position.qty * qty < 0
    realized = (
        min(abs(position.qty), abs(qty)) * math.copysign(1, position.qty) * (fill - position.entry)
        if closes else 0.
    )
    if abs(remaining) < EPS:
        return None, fill, commission, slippage, realized
    if closes:
        entry = position.entry if remaining * position.qty > 0 else fill
    else:
        entry = (abs(position.qty) * position.entry + abs(qty) * fill) / abs(remaining)
    return Position(remaining, entry), fill, commission, slippage, realized


def account(db, book, end, holdings, previous, targets, market, quotes, funding_amount):
    stamp = iso(end)
    qtys = holdings.copy()
    cash = (previous["cash"] if previous is not None else START_CASH) + funding_amount
    sizing_equity = cash + math.fsum(
        p.qty * (quotes[s].mid - p.entry) for s, p in qtys.items()
    )
    fees = slip = 0.
    blocked = 0
    sampled = holdings.keys() | (targets.keys() if targets is not None else set())
    spreads = [quotes[s].spread for s in sampled]
    if targets is not None and sizing_equity > 0:
        for symbol in sorted(set(sampled)):
            target = targets.get(symbol, 0.)
            if not math.isfinite(target):
                raise MarketUnavailable(f"Non-finite target for {book}")
            quote = quotes[symbol]
            pos = qtys.get(symbol, Position(0., quote.mid))
            delta_usd = target * sizing_equity - pos.qty * quote.mid
            if abs(delta_usd) < EPS:
                continue
            exit_leg = abs(target) < EPS and abs(pos.qty) >= EPS
            if not exit_leg and abs(delta_usd / sizing_equity) < GATES[book]:
                blocked += 1
                continue
            qty = order_quantity(delta_usd, quote.mid, market.lots[symbol])
            if not qty:
                blocked += 1
                continue
            replacement, fill, fee, slippage, realized = virtual_fill(pos, qty, quote.mid)
            if Decimal(str(abs(qty))) * Decimal(str(fill)) < market.lots[symbol].minimum_usd:
                blocked += 1
                continue
            if replacement is None:
                qtys.pop(symbol, None)
            else:
                qtys[symbol] = replacement
            cash += realized - fee
            fees += fee
            slip += slippage
            db.execute("INSERT INTO shadow_trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                book, stamp, symbol, qty, quote.mid, fill, quote.spread, fee, slippage, realized,
            ))
    unrealized = math.fsum(p.qty * (quotes[s].mid - p.entry) for s, p in qtys.items())
    equity = cash + unrealized
    notionals = [p.qty * quotes[s].mid for s, p in qtys.items()]
    db.execute("DELETE FROM shadow_positions WHERE book_id=?", (book,))
    db.executemany("INSERT INTO shadow_positions VALUES (?, ?, ?, ?, ?, ?)", [
        (book, s, p.qty, p.entry, quotes[s].mid, stamp) for s, p in sorted(qtys.items())
    ])
    db.execute("INSERT INTO shadow_equity VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
        book, stamp, equity, cash, unrealized, funding_amount, fees, slip,
        math.fsum(map(abs, notionals)) / equity if equity > 0 else 0.,
        math.fsum(notionals) / equity if equity > 0 else 0.,
        len(qtys), blocked, median(spreads) if spreads else None, mean(spreads) if spreads else None,
    ))


def process_bar(db, source, collector, end):
    positions, latest = load_books(db)
    saved = db.execute("SELECT weights_json, n40_valid FROM shadow_sleeve WHERE slot=1").fetchone()
    sleeve, n40_valid = (json.loads(saved[0]), saved[1]) if saved else ({}, 0)
    refresh = n40_due(end)
    required = set(CORE).union(*positions.values(), () if refresh else sleeve)
    source.begin()
    market = source.market(end, required, refresh)
    if not all(continuous(market.candles.get(s, []), end, WARMUP) for s in CORE):
        raise MarketUnavailable("Core 12 current bar or continuous indicator warmup missing")
    if not all(continuous(market.candles.get(s, []), end, 1) for s in required):
        raise MarketUnavailable("A required contract has no valid latest closed bar")

    dvol, reason = None, None
    try:
        dvol = dvol_at(collector, source.rest_dvol, end)
    except MarketUnavailable as exc:
        reason = str(exc)
    if refresh:
        sleeve, n40_valid = n40_targets(market, end)
        db.execute(
            "INSERT OR REPLACE INTO shadow_sleeve VALUES (1, ?, ?)",
            (json.dumps(sleeve, sort_keys=True, allow_nan=False), n40_valid),
        )

    share = allocation(db, end)
    targets = dict.fromkeys(BOOKS)
    if end % DAY == 0:
        base, d1a = core_targets(market.candles, end, dvol.value if dvol else None)
        targets.update({
            ANCHOR: base, D1A: d1a, STATIC: {s: .5546875 * w for s, w in base.items()},
            DB12: base, COMBO: combine(base, sleeve, share),
        })
    if refresh:
        targets[N40] = sleeve
    active = tuple(b for b in BOOKS if b != D1A or dvol is not None)
    all_symbols = set().union(*(positions[b].keys() | (targets[b] or {}).keys() for b in active))
    quotes = source.quotes(all_symbols, end) if all_symbols else {}
    if set(quotes) != all_symbols or any(
        not 0 < q.bid <= q.ask or not math.isfinite(q.mid) for q in quotes.values()
    ):
        raise MarketUnavailable("Missing or invalid current L1 quote")

    active_positions = {b: positions[b] for b in active}
    by_book, by_symbol = settlement_slots(active_positions, latest, end)
    if by_symbol:
        funded = source.funding(by_symbol)
        if any(not slots <= funded.get(s, {}).keys() for s, slots in by_symbol.items()):
            raise MarketUnavailable("Missing actual BingX funding settlement")
    else:
        funded = {}
    for book in active:
        cashflow = number(funding_cash(positions[book], by_book[book], funded))
        account(db, book, end, positions[book], latest[book], targets[book], market, quotes, cashflow)
    return dvol, n40_valid, share, reason


def step(db, source, collector, end):
    """Serialize a bar and keep the error event even when all state writes roll back."""
    if end <= 0 or end % BAR:
        raise ValueError("Bar close must align to the UTC 4H grid")
    started = monotonic()
    stamp = iso(end)
    db.execute("BEGIN IMMEDIATE")
    try:
        if db.execute(
            "SELECT 1 FROM shadow_runs WHERE bar_ts_utc>=? AND status IN ('ok','partial') LIMIT 1",
            (stamp,),
        ).fetchone():
            db.commit()
            return "skip", "Already processed or superseded by a newer bar"
        db.execute("SAVEPOINT bar")
        dvol = n40_valid = share = reason = None
        try:
            dvol, n40_valid, share, reason = process_bar(db, source, collector, end)
            status = "partial" if reason else "ok"
        except (MarketUnavailable, KeyError, TypeError, ValueError, ArithmeticError, OSError) as exc:
            db.execute("ROLLBACK TO bar")
            status = "error"
            reason = f"{type(exc).__name__}: {exc}" if isinstance(exc, MarketUnavailable) else type(exc).__name__
        db.execute("RELEASE bar")
        db.execute(
            """INSERT INTO shadow_runs
               (bar_ts_utc, dvol_source, dvol_ts_utc, n40_valid, elapsed_seconds, status, reason, combo_n40_share)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (stamp, dvol.source if dvol else None, iso(dvol.observed) if dvol else None,
             n40_valid, monotonic() - started, status, reason, share),
        )
        db.commit()
        return status, reason
    except BaseException:
        db.rollback()
        raise


def report(db):
    print("Book                     Bars    Equity      Return     Max DD    Sharpe  Legs    Avg gross"
          "    Cum fee/fund net    L1 mean bp  Blocks")
    for book in BOOKS:
        rows = list(db.execute("SELECT * FROM shadow_equity WHERE book_id=? ORDER BY bar_ts_utc", (book,)))
        if not rows:
            print(f"{book:24} {0:4}  {START_CASH:9.2f}      0.00%      0.00%       —     0"
                  "        0.00%               0.00           —       0")
            continue
        equity = np.array([START_CASH, *(r["equity"] for r in rows)])
        drawdown = max(1 - equity / np.maximum.accumulate(equity))
        last = rows[-1]
        dates = np.array([epoch(r["bar_ts_utc"]) for r in rows])
        sharpe = "—"
        if dates[-1] - dates[0] >= 7 * DAY:
            eligible = (np.diff(dates) == BAR) & (equity[1:-1] > 0)
            returns = equity[2:][eligible] / equity[1:-1][eligible] - 1
            if len(returns) >= 42 and returns.std(ddof=1) > EPS:
                sharpe = f"{returns.mean() / returns.std(ddof=1) * math.sqrt(6 * 365):.3f}"
        expense = math.fsum(r["commission"] - r["funding"] for r in rows)
        spread = "—" if last["l1_mean_bps"] is None else f"{last['l1_mean_bps']:.2f}"
        print(f"{book:24} {len(rows):4}  {last['equity']:9.2f}  "
              f"{last['equity'] / START_CASH - 1:9.2%}  {drawdown:9.2%}  {sharpe:>8}  "
              f"{last['legs']:4}  {mean(r['gross_exposure'] for r in rows):10.2%}"
              f"         {expense:10.2f}  {spread:>10}  {last['blocked_legs']:6}")
    run = db.execute("SELECT * FROM shadow_runs ORDER BY run_id DESC LIMIT 1").fetchone()
    if run:
        print(f"Latest attempt {run['bar_ts_utc']} {run['status']}"
              + (f" — {run['reason']}" if run["reason"] else ""))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--step", action="store_true", help="Process only the latest closed UTC 4H bar")
    action.add_argument("--report", action="store_true", help="Read the isolated desk's current results")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--collector-db", type=Path, default=DEFAULT_COLLECTOR)
    args = parser.parse_args(argv)
    try:
        root = Path(__file__).resolve().parents[3]
        path = safe_path(args.db, root, state=True)
        if args.report:
            with closing(readonly(path)) as db:
                verify_identity(db)
                db.row_factory = sqlite3.Row
                report(db)
            return 0
        collector = safe_path(args.collector_db, root)
        if path == collector:
            raise ValueError("Shadow state and collector paths must differ")
        cache = path.parent / "ohlcv_cache"
        if cache.is_symlink() or cache.absolute() != cache.resolve():
            raise ValueError("Unsafe shadow cache directory")
        cache.mkdir(parents=True, exist_ok=True)
        end = int(datetime.now(timezone.utc).timestamp() * 1000) // BAR * BAR
        with closing(open_desk(path)) as db, httpx.Client(
            timeout=4., trust_env=False, follow_redirects=False,
        ) as client:
            status, reason = step(db, PublicMarket(client, cache), collector, end)
        print(f"{iso(end)} {status}" + (f" — {reason}" if reason else ""))
        return int(status in {"error", "partial"})
    except (ValueError, sqlite3.Error, OSError) as exc:
        parser.exit(1, f"Shadow desk: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
