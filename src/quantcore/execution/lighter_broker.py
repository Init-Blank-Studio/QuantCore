"""Offline Lighter broker contract. No production transport or private-key loader."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
from enum import StrEnum
from hashlib import sha256
from ipaddress import ip_address
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Protocol

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import Fill, OrderIntent, OrderSide, OrderType
from quantcore.execution.base import BrokerAdapter, ReconciliationError, ReconciliationReport

BAR_MS = 14_400_000
MAX_SKEW_MS = 2_000
MAX_READ_AGE_MS = 5_000
MAX_SPREAD = Decimal(".01")
PROTECTION = Decimal(".005")
CLIENT_INDEX_MAX = (1 << 48) - 1
ROOT = Path(__file__).resolve().parents[3]
STATE_DIR = ROOT / "data/lighter_execution"
DB_ID = 0x51437101
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


class LighterPreflightError(ReconciliationError):
    pass


class LighterEvidenceError(ReconciliationError):
    pass


class LighterRiskError(ReconciliationError):
    pass


class PendingVenueOrder(ReconciliationError):
    pass


class AmbiguousVenueOrder(PendingVenueOrder):
    pass


class Read(StrEnum):
    CLOCK = "clock"
    KEY = "restricted_key"
    ACCOUNT = "account"
    MARKETS = "markets"
    OPEN = "open_orders"
    NONCE = "next_nonce"
    QUOTE = "quote"
    HISTORY = "order_and_trades"


class Action(StrEnum):
    PLACE = "place_order"
    CANCEL = "cancel_order"
    REDUCE = "emergency_reduce_only"


@dataclass(frozen=True)
class KeyScope:
    environment: str
    account_index: int
    api_key_index: int
    public_key: str


@dataclass(frozen=True)
class Manifest:
    environment: str
    owner: str
    account_index: int
    api_key_index: int
    public_key: str
    market_ids: frozenset[int]
    egress_ip: str
    min_validity_seconds: int
    min_equity_usd: Decimal
    max_equity_usd: Decimal
    sizing_equity_cap_usd: Decimal

    def __post_init__(self):
        if self.environment not in ("mainnet", "testnet"):
            raise LighterPreflightError("Unsupported Lighter environment")
        if not isinstance(self.owner, str) or not re.fullmatch(r"0x[0-9a-fA-F]{40}", self.owner):
            raise LighterPreflightError("Invalid owner address")
        if not isinstance(self.public_key, str) or not re.fullmatch(r"(?:[0-9a-fA-F]{2}){16,128}", self.public_key):
            raise LighterPreflightError("Invalid expected public key")
        integer(self.account_index, "account_index")
        if not 4 <= integer(self.api_key_index, "api_key_index") <= 254:
            raise LighterPreflightError("api_key_index must be in [4, 254]")
        ids = frozenset(integer(value, "market_id", maximum=32767) for value in self.market_ids)
        if not ids:
            raise LighterPreflightError("Approved market whitelist must be nonempty")
        integer(self.min_validity_seconds, "min_validity_seconds", minimum=1)
        try:
            ip = str(ip_address(self.egress_ip))
        except ValueError as exc:
            raise LighterPreflightError("Expected one fixed egress IP address") from exc
        low = decimal(self.min_equity_usd, "min_equity_usd", positive=True)
        high = decimal(self.max_equity_usd, "max_equity_usd", positive=True)
        cap = decimal(self.sizing_equity_cap_usd, "sizing_equity_cap_usd", positive=True)
        if not low <= cap <= high:
            raise LighterPreflightError("Invalid equity approval interval or sizing cap")
        for name, value in (("owner", self.owner.lower()), ("public_key", self.public_key.lower()),
                            ("market_ids", ids), ("egress_ip", ip), ("min_equity_usd", low),
                            ("max_equity_usd", high), ("sizing_equity_cap_usd", cap)):
            object.__setattr__(self, name, value)

    @property
    def scope(self):
        return KeyScope(self.environment, self.account_index, self.api_key_index, self.public_key)


@dataclass(frozen=True)
class Evidence:
    """Raw response plus verified reader metadata, never inferred from an empty list."""

    payload: Mapping
    environment: str
    account_index: int
    observed_ms: int
    authenticated: bool
    complete: bool
    cursor: str | None


@dataclass(frozen=True)
class TxIntent:
    scope: KeyScope
    action: Action
    market_id: int
    side: OrderSide
    client_order_index: int
    nonce: int
    quantity_atoms: int
    limit_price_atoms: int
    reduce_only: bool
    cancel_order_id: str | None = None
    time_in_force: str = "IOC"


class LighterReader(Protocol):
    write_calls: int

    def read(self, resource: Read, scope: KeyScope, **identity) -> Evidence: ...


class LighterTransport(LighterReader, Protocol):
    def post_once(self, intent: TxIntent, signed: bytes) -> Mapping: ...


class LighterSigner(Protocol):
    def public_key(self, scope: KeyScope) -> str: ...

    def sign_place_order(self, intent: TxIntent) -> bytes: ...

    def sign_cancel_order(self, intent: TxIntent) -> bytes: ...

    def sign_emergency_reduce_only(self, intent: TxIntent) -> bytes: ...


@dataclass(frozen=True)
class Rules:
    market_id: int
    symbol: str
    size_step: Decimal
    tick: Decimal
    min_size: Decimal
    min_notional: Decimal


@dataclass(frozen=True)
class Account:
    balance: Decimal
    available_margin: Decimal
    unrealized_pnl: Decimal
    equity: Decimal
    positions: dict[int, Decimal]
    marks: dict[int, Decimal]
    open_count: int
    pending_count: int
    observed_ms: int


@dataclass(frozen=True)
class PreflightReport:
    account: Account
    next_nonce: int
    markets: dict[int, Rules]
    write_calls: int


def decimal(value, field, *, positive=False):
    if not isinstance(value, (str, int, float, Decimal)) or isinstance(value, bool):
        raise LighterEvidenceError(f"Invalid {field}")
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise LighterEvidenceError(f"Invalid {field}") from exc
    if not result.is_finite() or abs(result) > Decimal("1e20") or (positive and result <= 0):
        raise LighterEvidenceError(f"Invalid {field}")
    return result


def integer(value, field, *, minimum=0, maximum=(1 << 63) - 1):
    if type(value) is str and re.fullmatch(r"[0-9]{1,19}", value):
        value = int(value)
    if type(value) is not int or not minimum <= value <= maximum:
        raise LighterEvidenceError(f"Invalid {field}")
    return value


def field(record, key):
    if not isinstance(record, Mapping) or key not in record:
        raise LighterEvidenceError(f"Missing raw {key}")
    return record[key]


def text(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value):
        raise LighterEvidenceError(f"Invalid {name}")
    return value


def utc_ms():
    return time.time_ns() // 1_000_000


def timestamp_ms(value):
    if not isinstance(value, datetime) or value.utcoffset() is None or value.microsecond:
        raise LighterEvidenceError("Expected a timezone-aware closed 4H bar timestamp")
    stamp = int(value.timestamp()) * 1_000
    if stamp <= 0 or stamp % BAR_MS:
        raise LighterEvidenceError("Unaligned 4H bar")
    return stamp


def json_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(json_text(value).encode()).hexdigest()


def client_index(run_id, bar, market_id, side, action, leg):
    key = [run_id, bar, market_id, side.value, action.value, leg]
    return int(digest(key)[:16], 16) % (CLIENT_INDEX_MAX - 1) + 1


def atoms(value, step, *, ceiling=False):
    return int((value / step).to_integral_value(rounding=ROUND_CEILING if ceiling else ROUND_FLOOR))


def exact_atoms(value, step, name):
    count = atoms(value, step)
    if count * step != value:
        raise LighterEvidenceError(f"{name} outside market precision")
    return count


def order_side(value):
    try:
        return OrderSide(value)
    except ValueError as exc:
        raise LighterEvidenceError("Invalid order side") from exc


def signed(side, qty):
    return qty if side == OrderSide.BUY else -qty


def window_stamp(seen, now):
    return now - MAX_READ_AGE_MS <= seen <= now + MAX_SKEW_MS


class VerifiedReader:
    def __init__(self, manifest, transport, clock):
        self.manifest = manifest
        self.transport = transport
        self.clock = clock

    def read(self, resource, **identity):
        try:
            response = self.transport.read(resource, self.manifest.scope, **identity)
        except Exception as exc:
            raise LighterEvidenceError(f"{resource.value} read failed") from exc
        if not isinstance(response, Evidence):
            raise LighterEvidenceError(f"{resource.value} missing raw evidence metadata")
        if (response.authenticated is not True or response.complete is not True
                or response.cursor is not None or response.environment != self.manifest.environment
                or integer(response.account_index, "evidence account_index") != self.manifest.account_index
                or not window_stamp(integer(response.observed_ms, "observed_ms"), self.clock())):
            raise LighterEvidenceError(f"{resource.value} authentication, pagination, scope or freshness failure")
        if integer(field(response.payload, "code"), "code") != 200:
            raise LighterEvidenceError(f"{resource.value} rejected by venue")
        return response

    def payload(self, resource, **identity):
        return self.read(resource, **identity).payload

    def time(self, bar=None):
        server = integer(field(self.payload(Read.CLOCK), "server_ms"), "server_ms")
        if abs(server - self.clock()) > MAX_SKEW_MS:
            raise LighterEvidenceError("Lighter clock offset exceeded")
        if bar is not None and not 0 <= server - bar < BAR_MS:
            raise LighterEvidenceError("Bar is unclosed or no longer the latest closed 4H bar")
        return server

    def verify_key(self, public_key, server):
        row = self.payload(Read.KEY)
        m = self.manifest
        markets = field(row, "market_ids")
        if not isinstance(markets, list) or not markets:
            raise LighterPreflightError("Venue restricted market whitelist is empty or unavailable")
        approved = {integer(x, "restricted market_id", maximum=32767) for x in markets}
        if (approved != m.market_ids or len(approved) != len(markets)
                or field(row, "environment") != m.environment
                or str(field(row, "l1_address")).lower() != m.owner
                or integer(field(row, "account_index"), "account_index") != m.account_index
                or integer(field(row, "api_key_index"), "api_key_index") != m.api_key_index
                or str(field(row, "public_key")).lower() != m.public_key
                or not isinstance(public_key, str) or public_key.lower() != m.public_key
                or field(row, "egress_ip") != m.egress_ip
                or field(row, "withdrawals_allowed") is not False
                or field(row, "transfers_allowed") is not False):
            raise LighterPreflightError("Restricted key permissions, account, public key, IP or environment drift")
        expires = integer(field(row, "expires_ms"), "expires_ms", minimum=1)
        if expires <= server or expires - server < m.min_validity_seconds * 1_000:
            raise LighterPreflightError("Restricted key expired or minimum validity not met")

    def nonce(self):
        row = self.payload(Read.NONCE)
        if (integer(field(row, "account_index"), "account_index") != self.manifest.account_index
                or integer(field(row, "api_key_index"), "api_key_index") != self.manifest.api_key_index):
            raise LighterEvidenceError("Nonce response identity mismatch")
        return integer(field(row, "nonce"), "nonce", maximum=(1 << 63) - 2)

    def markets(self):
        rules = {}
        symbols = set()
        for row in rows(self.payload(Read.MARKETS), "order_book_details"):
            mid = integer(field(row, "market_id"), "market_id", maximum=32767)
            if mid not in self.manifest.market_ids:
                continue
            symbol = text(field(row, "symbol"), "symbol")
            if (mid in rules or symbol in symbols or field(row, "status") != "active"
                    or field(row, "is_frozen") is not False
                    or field(row, "market_type") != "perp"
                    or field(row, "quote_asset") != "USDC"
                    or decimal(field(row, "maker_fee"), "maker_fee") != 0
                    or decimal(field(row, "taker_fee"), "taker_fee") != 0):
                raise LighterEvidenceError("Unapproved or nonzero-fee market metadata")
            step = Decimal(1).scaleb(-integer(field(row, "supported_size_decimals"), "size decimals", maximum=12))
            tick = Decimal(1).scaleb(-integer(field(row, "supported_price_decimals"), "price decimals", maximum=12))
            min_size = decimal(field(row, "min_base_amount"), "min_base_amount", positive=True)
            min_quote = decimal(field(row, "min_quote_amount"), "min_quote_amount", positive=True)
            exact_atoms(min_size, step, "Minimum size")
            initial = decimal(field(row, "default_initial_margin_fraction"), "initial margin", positive=True)
            maintenance = decimal(field(row, "maintenance_margin_fraction"), "maintenance margin", positive=True)
            if not maintenance <= initial <= 10_000:
                raise LighterEvidenceError("Invalid contract margin settings")
            rules[mid] = Rules(mid, symbol + "-USDC", step, tick, min_size, min_quote)
            symbols.add(symbol)
        if rules.keys() != self.manifest.market_ids:
            raise LighterEvidenceError("Approved market metadata incomplete")
        return rules

    def account(self, rules):
        response = self.read(Read.ACCOUNT)
        accounts = rows(response.payload, "accounts")
        if len(accounts) != 1 or integer(field(response.payload, "total"), "account total") != 1:
            raise LighterEvidenceError("Expected one raw account")
        row = accounts[0]
        if (integer(field(row, "index"), "index") != self.manifest.account_index
                or integer(field(row, "account_index"), "account_index") != self.manifest.account_index
                or str(field(row, "l1_address")).lower() != self.manifest.owner):
            raise LighterEvidenceError("Raw account identity mismatch")
        balances = [decimal(field(row, key), key) for key in
                    ("collateral", "available_balance", "total_asset_value")]
        positions, marks, seen = {}, {}, set()
        pnl = Decimal(0)
        for position in rows(row, "positions"):
            mid = integer(field(position, "market_id"), "position market_id", maximum=32767)
            amount = decimal(field(position, "position"), "position amount")
            gain = decimal(field(position, "unrealized_pnl"), "unrealized_pnl")
            side = field(position, "sign")
            if (type(side) is not int or side not in (-1, 0, 1) or mid in seen or amount < 0
                    or (amount and not side) or (not amount and gain)):
                raise LighterEvidenceError("Invalid raw position quantity or sign")
            seen.add(mid)
            if amount:
                if mid not in rules or field(position, "symbol") != rules[mid].symbol.removesuffix("-USDC"):
                    raise LighterEvidenceError("Unexpected live position market")
                positions[mid] = side * amount
                position_value = decimal(field(position, "position_value"), "raw position value", positive=True)
                marks[mid] = position_value / amount
            pnl += gain
        balance, free, equity = balances
        if free < 0 or abs(balance + pnl - equity) > Decimal(".01"):
            raise LighterEvidenceError("Raw balance, unrealized PnL and equity do not reconcile")
        return Account(balance, free, pnl, equity, positions, marks,
                       integer(field(row, "total_order_count"), "total_order_count"),
                       integer(field(row, "pending_order_count"), "pending_order_count"),
                       response.observed_ms)

    def open_orders(self):
        items = rows(self.payload(Read.OPEN), "orders")
        found = {}
        for item in items:
            key = identity_text(field(item, "order_id"), "order_id")
            if (key in found or integer(field(item, "account_index"), "order account_index")
                    != self.manifest.account_index):
                raise LighterEvidenceError("Open order identity mismatch")
            found[key] = item
        return found

    def quote(self, rules):
        row = self.payload(Read.QUOTE, market_id=rules.market_id)
        if integer(field(row, "market_id"), "quote market_id") != rules.market_id:
            raise LighterEvidenceError("Wrong quote market")
        if not window_stamp(integer(field(row, "quote_ms"), "quote_ms"), self.clock()):
            raise LighterEvidenceError("Stale venue quote")
        bid = decimal(field(row, "bid"), "bid", positive=True)
        ask = decimal(field(row, "ask"), "ask", positive=True)
        exact_atoms(bid, rules.tick, "bid")
        exact_atoms(ask, rules.tick, "ask")
        if bid >= ask or (ask - bid) / ((ask + bid) / 2) > MAX_SPREAD:
            raise LighterEvidenceError("Crossed or excessively wide quote")
        return bid, ask


def rows(record, key):
    items = field(record, key)
    if not isinstance(items, list) or any(not isinstance(item, Mapping) for item in items):
        raise LighterEvidenceError(f"Invalid raw {key} array")
    return items


def identity_text(value, name):
    if type(value) is int:
        value = str(integer(value, name))
    return text(value, name)


def preflight(manifest, reader: LighterReader, local_public_key, *, clock=utc_ms):
    if type(reader.write_calls) is not int or reader.write_calls != 0:
        raise LighterPreflightError("Preflight requires an unused independent read-only transport")
    venue = VerifiedReader(manifest, reader, clock)
    try:
        server = venue.time()
        venue.verify_key(local_public_key, server)
        markets = venue.markets()
        account = venue.account(markets)
        opens = venue.open_orders()
        nonce = venue.nonce()
        if (account.positions or opens or account.open_count or account.pending_count
                or not manifest.min_equity_usd <= account.equity <= manifest.max_equity_usd):
            raise LighterPreflightError("Cold start requires empty positions and orders and approved equity")
        return PreflightReport(account, nonce, markets, reader.write_calls)
    except LighterEvidenceError as exc:
        raise LighterPreflightError(str(exc)) from exc
    finally:
        if type(reader.write_calls) is not int or reader.write_calls != 0:
            raise LighterPreflightError("Preflight transport attempted a write")


SCHEMA = """
CREATE TABLE IF NOT EXISTS broker_state (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1), scope_hash TEXT NOT NULL,
    next_nonce INTEGER, peak TEXT, hard_halt TEXT, waterline INTEGER,
    positions TEXT NOT NULL DEFAULT '{}', position_observed_ms INTEGER, ledger TEXT
);
CREATE TABLE IF NOT EXISTS lighter_batches (
    batch_key TEXT PRIMARY KEY, bar INTEGER NOT NULL, action TEXT NOT NULL,
    planned INTEGER NOT NULL CHECK(planned>0), status TEXT NOT NULL,
    approval_hash TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS one_strategy_batch_per_bar
    ON lighter_batches(bar) WHERE action='place_order';
CREATE TABLE IF NOT EXISTS orders (
    client_order_index INTEGER PRIMARY KEY CHECK(client_order_index>0),
    batch_key TEXT NOT NULL REFERENCES lighter_batches(batch_key), leg INTEGER NOT NULL,
    intent_id TEXT NOT NULL,
    nonce INTEGER NOT NULL, market_id INTEGER NOT NULL, side TEXT NOT NULL, action TEXT NOT NULL,
    quantity_atoms INTEGER NOT NULL, quantity TEXT NOT NULL, limit_atoms INTEGER NOT NULL,
    limit_price TEXT NOT NULL, size_step TEXT NOT NULL, tick TEXT NOT NULL, symbol TEXT NOT NULL,
    decision_price TEXT NOT NULL, reference_order_id TEXT, reference_client_index INTEGER,
    initial_executed TEXT NOT NULL, before_positions TEXT NOT NULL, created_ms INTEGER NOT NULL,
    reduce_only INTEGER NOT NULL CHECK(reduce_only IN (0,1)),
    intent_digest TEXT NOT NULL, venue_order_id TEXT, tx_hash TEXT, status TEXT NOT NULL,
    UNIQUE(batch_key, leg)
);
CREATE TABLE IF NOT EXISTS lighter_inflight (
    slot INTEGER PRIMARY KEY CHECK(slot=1), client_order_index INTEGER NOT NULL UNIQUE
        REFERENCES orders(client_order_index), status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS lighter_trades (
    market_id INTEGER NOT NULL, trade_id TEXT NOT NULL,
    client_order_index INTEGER NOT NULL REFERENCES orders(client_order_index),
    observed_trade TEXT NOT NULL, fill TEXT NOT NULL, PRIMARY KEY(market_id,trade_id)
);
"""


@contextmanager
def atomic(db):
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.commit()
    except BaseException:
        db.rollback()
        raise


def safe_path(path):
    path = Path(path).absolute()
    if (path != path.resolve() or any(p.lower().startswith(".env") or p.lower() == "notes"
                                      for p in path.parts)):
        raise ValueError("Unsafe Lighter file path")
    if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("Lighter files cannot alias other files")
    return path


@contextmanager
def single_writer(path, account_scope):
    scope_hash = digest(account_scope)
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(scope_hash, threading.Lock())
    if not lock.acquire(blocking=False):
        raise LighterRiskError("Another process or thread is handling this account")
    try:
        lock_path = safe_path(path.parent / f"lighter-{scope_hash}.lock")
        with lock_path.open("a+b") as owner:
            try:
                owner.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(owner.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise LighterRiskError("Lighter account writer lock busy") from exc
            binding = digest(path.name).encode("ascii")
            owner.seek(0)
            existing = owner.read()
            if existing and existing != binding:
                raise LighterRiskError("Account lock already binds a different journal in this directory")
            if existing and not path.exists():
                raise LighterRiskError("Previously bound Lighter journal is missing")
            if not existing:
                owner.write(binding)
                owner.flush()
                os.fsync(owner.fileno())
            yield
    finally:
        lock.release()


def dump_positions(positions):
    return json_text({str(mid): str(qty) for mid, qty in positions.items() if qty})


def load_positions(raw):
    return {int(mid): Decimal(qty) for mid, qty in json.loads(raw).items()}


def latest(db):
    return db.execute("SELECT * FROM broker_state WHERE singleton=1").fetchone()


def pending(db):
    return db.execute(
        "SELECT orders.* FROM lighter_inflight JOIN orders USING(client_order_index)"
    ).fetchone()


@dataclass(frozen=True)
class Leg:
    intent: OrderIntent
    execution_price: float


@dataclass(frozen=True)
class Candidate:
    rules: Rules
    side: OrderSide
    quantity: Decimal
    limit: Decimal
    decision: Decimal
    order_id: str | None = None
    target_index: int | None = None
    already_executed: Decimal = Decimal(0)
    reduce_only: bool = False


@dataclass(frozen=True)
class Trade:
    trade_id: str
    time_ms: int
    qty: Decimal
    price: Decimal
    fee: Decimal

    def record(self):
        return json_text([self.time_ms, str(self.qty.normalize()),
                          str(self.price.normalize()), str(self.fee.normalize())])


def reference_price(row, side, price):
    limit = Decimal(row["limit_price"])
    decision = Decimal(row["decision_price"])
    adverse = price > limit if side == OrderSide.BUY else price < limit
    if (row["action"] != Action.CANCEL and adverse) or abs(price / decision - 1) > Decimal(".10"):
        raise LighterEvidenceError("Execution price outside the signed protection or sanity band")


class LighterBroker(BrokerAdapter):
    def __init__(self, manifest: Manifest, transport: LighterTransport, signer: LighterSigner,
                 db_path: Path, *, clock=utc_ms):
        self.manifest = manifest
        self.transport = transport
        self.signer = signer
        self.clock = clock
        self.reader = VerifiedReader(manifest, transport, clock)
        self.path = safe_path(db_path)
        if self.path.is_relative_to(ROOT) and not self.path.is_relative_to(STATE_DIR):
            raise ValueError("Lighter journal must be in its dedicated state directory")
        self.account_scope = [manifest.environment, manifest.account_index]
        self.scope_hash = digest([*self.account_scope, manifest.owner, manifest.api_key_index,
                                  manifest.public_key, sorted(manifest.market_ids), manifest.egress_ip])
        self.write_calls = 0

    def public_key(self):
        try:
            return self.signer.public_key(self.manifest.scope)
        except Exception as exc:
            raise LighterPreflightError("Local signer public key unavailable") from exc

    def preflight(self):
        return preflight(self.manifest, self.transport, self.public_key(), clock=self.clock)

    @contextmanager
    def journal(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with single_writer(self.path, self.account_scope):
                for suffix in ("", "-wal", "-shm", "-journal"):
                    safe_path(str(self.path) + suffix)
                with closing(sqlite3.connect(self.path, isolation_level=None, timeout=.1)) as db:
                    db.row_factory = sqlite3.Row
                    db.execute("PRAGMA foreign_keys=ON")
                    with atomic(db):
                        app = db.execute("PRAGMA application_id").fetchone()[0]
                        if app == 0:
                            if db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
                                raise LighterRiskError("Refusing to initialize unrelated SQLite state")
                            for sql in SCHEMA.split(";"):
                                if sql.strip():
                                    db.execute(sql)
                            db.execute(f"PRAGMA application_id={DB_ID}")
                            db.execute("INSERT INTO broker_state(singleton,scope_hash) VALUES (1,?)",
                                       (self.scope_hash,))
                        elif app != DB_ID or latest(db)["scope_hash"] != self.scope_hash:
                            raise LighterRiskError("Lighter journal identity changed")
                    if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                        raise LighterRiskError("Cannot obtain SQLite WAL mode")
                    db.execute("PRAGMA synchronous=FULL")
                    yield db
        except sqlite3.Error as exc:
            raise LighterRiskError("Lighter journal transaction or lock failed") from exc

    def verified_context(self, bar=None):
        server = self.reader.time(bar)
        self.reader.verify_key(self.public_key(), server)
        rules = self.reader.markets()
        account = self.reader.account(rules)
        orders = self.reader.open_orders()
        if account.open_count != len(orders):
            raise LighterEvidenceError("Account and active order count disagree")
        return account, rules, orders

    def bootstrap(self, db, ledger, account, open_orders):
        state = latest(db)
        if state["ledger"] is not None:
            return
        if (account.positions or open_orders or account.open_count or account.pending_count
                or ledger.positions or ledger.fills
                or not self.manifest.min_equity_usd <= account.equity <= self.manifest.max_equity_usd
                or abs(decimal(ledger.cash_usd, "local cash") - account.equity) > Decimal(".01")):
            raise LighterPreflightError("Cold account or opening local ledger failed approval")
        nonce = self.reader.nonce()
        with atomic(db):
            db.execute("UPDATE broker_state SET next_nonce=?,peak=?,ledger=?,position_observed_ms=? WHERE singleton=1",
                       (nonce, str(account.equity), json_text(ledger.to_state_dict()), account.observed_ms))

    def verify_positions(self, db, account):
        state = latest(db)
        if (load_positions(state["positions"]) != account.positions
                or (state["position_observed_ms"] is not None
                    and account.observed_ms < state["position_observed_ms"])):
            raise LighterEvidenceError("Raw exchange positions differ from durable watermark or regressed")

    def sync_ledger(self, db, ledger):
        state = latest(db)["ledger"]
        if state is not None:
            ledger.load_state_dict(json.loads(state))
            ledger.fills[:] = [Fill.model_validate_json(row[0]) for row in
                               db.execute("SELECT fill FROM lighter_trades ORDER BY rowid")]

    def risk(self, db, account):
        state = latest(db)
        peak = max(Decimal(state["peak"]), account.equity)
        drawdown = (peak - account.equity) / peak
        halt = state["hard_halt"]
        if halt is None and (drawdown >= Decimal(".40") or account.equity < self.manifest.min_equity_usd):
            halt = "Persistent hard drawdown or funding floor"
        with atomic(db):
            db.execute("UPDATE broker_state SET peak=?,hard_halt=? WHERE singleton=1", (str(peak), halt))
        return halt, drawdown

    def start_batch(self, db, run, bar, action, planned, approval_hash):
        key = digest([run, bar, action.value])
        if db.execute("SELECT 1 FROM lighter_batches WHERE batch_key=?", (key,)).fetchone():
            raise LighterRiskError("Batch was already started; remaining legs cannot be replayed")
        with atomic(db):
            db.execute("INSERT INTO lighter_batches VALUES (?,?,?,?,?,?)",
                       (key, bar, action.value, planned, "RUNNING", approval_hash))
        return key

    def check_batch_available(self, db, bar):
        if pending(db):
            raise PendingVenueOrder("A durable intent requires read-only recovery first")
        state = latest(db)
        if state["waterline"] is not None and bar <= state["waterline"]:
            raise LighterRiskError("Strategy bar has already completed")
        if db.execute("SELECT 1 FROM lighter_batches WHERE bar=? AND action=?",
                      (bar, Action.PLACE.value)).fetchone():
            raise LighterRiskError("Strategy bar already started; remaining legs cannot be replayed")

    def ordinary_candidate(self, leg, account, rules, halted, drawdown):
        intent = leg.intent
        if intent.order_type != OrderType.MARKET:
            raise LighterRiskError("Only bounded IOC market semantics are supported")
        matches = [r for r in rules.values() if r.symbol == intent.symbol]
        if len(matches) != 1:
            raise LighterRiskError("Unapproved order symbol")
        market = matches[0]
        qty = decimal(intent.qty, "intent quantity", positive=True)
        reference = decimal(intent.decision_price, "decision price", positive=True)
        execution = decimal(leg.execution_price, "execution price", positive=True)
        side = order_side(intent.side)
        bid, ask = self.reader.quote(market)
        touch = ask if side == OrderSide.BUY else bid
        mid = (bid + ask) / 2
        if abs(execution / mid - 1) > MAX_SPREAD or abs(reference / mid - 1) > Decimal(".10"):
            raise LighterEvidenceError("Execution or decision price deviates from fresh quote")
        limit = protective_limit(market, side, touch)
        if halted:
            raise LighterRiskError("Hard halt persists; use separately authorized emergency reduction")
        held = account.positions.get(market.market_id, Decimal(0))
        reducing = held * signed(side, qty) < 0
        if reducing and qty > abs(held):
            raise LighterRiskError("Normal order cannot flip a live position")
        if not reducing:
            if drawdown >= Decimal(".25"):
                raise LighterRiskError("Soft drawdown halt blocks new exposure")
            cap = min(self.manifest.sizing_equity_cap_usd, account.equity)
            gross = sum(abs(q) * account.marks[mid] for mid, q in account.positions.items())
            reference_mark = max(touch, limit, account.marks.get(market.market_id, touch))
            room = min(cap - gross, account.available_margin)
            qty = min(qty, max(Decimal(0), room / reference_mark))
        qty = atoms(qty, market.size_step) * market.size_step
        if qty < market.min_size or qty * min(touch, limit) < market.min_notional:
            raise LighterRiskError("Quantity below executable minimum after sizing")
        return Candidate(market, side, qty, limit, reference, reduce_only=reducing)

    def submit_order(self, intent: OrderIntent, ledger: PortfolioLedger, execution_price: float) -> Fill | None:
        fills = self.submit_batch(intent.client_order_id, intent.timestamp,
                                  [Leg(intent, execution_price)], ledger)
        return fills[-1] if fills else None

    def submit_batch(self, run_id, bar_ts, legs: Sequence[Leg], ledger):
        run = text(run_id, "run_id")
        bar = timestamp_ms(bar_ts)
        if not legs or any(timestamp_ms(leg.intent.timestamp) != bar for leg in legs):
            raise LighterRiskError("All batch legs must share a closed 4H bar")
        approved = [[leg.intent.client_order_id, leg.intent.symbol, str(leg.intent.side),
                     str(leg.intent.qty), str(leg.intent.decision_price), str(leg.execution_price)]
                    for leg in legs]
        with self.journal() as db:
            self.check_batch_available(db, bar)
            account, rules, opens = self.verified_context(bar)
            self.bootstrap(db, ledger, account, opens)
            self.verify_positions(db, account)
            if opens or account.pending_count:
                raise PendingVenueOrder("Unexpected active or pending venue orders")
            if self.reader.nonce() != latest(db)["next_nonce"]:
                raise PendingVenueOrder("Venue nonce does not match the durable next nonce")
            hard, dd = self.risk(db, account)
            first = self.ordinary_candidate(legs[0], account, rules, hard, dd)
            key = self.start_batch(db, run, bar, Action.PLACE, len(legs), digest(approved))
            all_fills = []
            for sequence, leg in enumerate(legs):
                candidate = first
                if sequence:
                    account, rules, opens = self.verified_context(bar)
                    self.verify_positions(db, account)
                    if opens or account.pending_count:
                        raise PendingVenueOrder("Venue still has active or pending orders")
                    hard, dd = self.risk(db, account)
                    candidate = self.ordinary_candidate(leg, account, rules, hard, dd)
                fills, status = self.send(db, key, run, bar, sequence, Action.PLACE, candidate,
                                          account, ledger, intent_id=leg.intent.client_order_id)
                all_fills.extend(fills)
                if status != "FILLED" and sequence + 1 < len(legs):
                    raise LighterRiskError("Terminal partial leg; further strategy legs blocked")
            return all_fills

    def emergency_reduce_only(self, request_id, bar_ts, symbol, ledger, *, quantity=None):
        run, bar = text(request_id, "request_id"), timestamp_ms(bar_ts)
        with self.journal() as db:
            if pending(db):
                raise PendingVenueOrder("Cannot reduce against an unverified pending order")
            account, rules, opens = self.verified_context(bar)
            if latest(db)["ledger"] is None:
                raise LighterRiskError("An initialized journal is required for emergency reduction")
            self.risk(db, account)
            if opens or account.pending_count:
                raise PendingVenueOrder("Cannot reduce with unresolved active orders")
            self.verify_positions(db, account)
            markets = [rule for rule in rules.values() if rule.symbol == symbol]
            if len(markets) != 1:
                raise LighterRiskError("Unapproved emergency market")
            rule = markets[0]
            current = account.positions.get(rule.market_id, Decimal(0))
            if not current:
                return ()
            absolute = abs(current)
            requested = absolute if quantity is None else decimal(quantity, "reduce amount", positive=True)
            if requested > absolute:
                raise LighterRiskError("Emergency reduction exceeds verified live position")
            quantity = atoms(requested, rule.size_step) * rule.size_step
            side = OrderSide.SELL if current > 0 else OrderSide.BUY
            bid, ask = self.reader.quote(rule)
            limit = protective_limit(rule, side, bid if side == OrderSide.SELL else ask)
            if quantity < rule.min_size or quantity * min(bid, limit) < rule.min_notional:
                raise LighterRiskError("Minimum step or notional residual requires manual handling")
            candidate = Candidate(rule, side, quantity, limit, (bid + ask) / 2, reduce_only=True)
            key = self.start_batch(db, run, bar, Action.REDUCE, 1, digest([symbol, str(quantity)]))
            fills, _ = self.send(db, key, run, bar, 0, Action.REDUCE, candidate, account, ledger)
            return tuple(fills)

    def cancel_order(self, request_id, bar_ts, market_id, order_id, ledger):
        run, bar = text(request_id, "request_id"), timestamp_ms(bar_ts)
        order_id = identity_text(order_id, "order_id")
        with self.journal() as db:
            if pending(db):
                raise PendingVenueOrder("Cannot cancel around an unverified nonce")
            account, rules, opens = self.verified_context(bar)
            if latest(db)["ledger"] is None:
                raise LighterRiskError("An initialized journal is required for cancellation")
            self.verify_positions(db, account)
            if market_id not in rules or order_id not in opens or account.pending_count:
                raise LighterRiskError("No verified cancellable order in the authorized market")
            row = opens[order_id]
            if integer(field(row, "market_id"), "market_id") != market_id:
                raise LighterRiskError("Cancellation target is on a different market")
            rule = rules[market_id]
            qty = decimal(field(row, "initial_base_amount"), "initial size", positive=True)
            executed = decimal(field(row, "executed_base_amount"), "executed size")
            exact_atoms(qty, rule.size_step, "initial size")
            if not 0 <= executed < qty:
                raise LighterEvidenceError("Invalid live cancellation quantity")
            target = integer(field(row, "client_order_index"), "target client index", minimum=1,
                             maximum=CLIENT_INDEX_MAX-1)
            side = order_side(field(row, "side"))
            bid, ask = self.reader.quote(rule)
            candidate = Candidate(rule, side, qty, (bid + ask) / 2, (bid + ask) / 2,
                                  order_id, target, executed)
            key = self.start_batch(db, run, bar, Action.CANCEL, 1, digest([market_id, order_id]))
            fills, _ = self.send(db, key, run, bar, 0, Action.CANCEL, candidate, account, ledger)
            return tuple(fills)

    def send(self, db, batch, run, bar, leg, action, candidate, account, ledger, *, intent_id=None):
        rules = candidate.rules
        nonce = self.reader.nonce()
        if pending(db) or nonce != latest(db)["next_nonce"]:
            raise PendingVenueOrder("Nonce or durable pending queue changed before signing")
        client = client_index(run, bar, rules.market_id, candidate.side, action, leg)
        qty_atoms = 0 if action == Action.CANCEL else exact_atoms(candidate.quantity, rules.size_step, "quantity")
        limit_atoms = 0 if action == Action.CANCEL else exact_atoms(candidate.limit, rules.tick, "limit price")
        if action != Action.CANCEL and not (0 < qty_atoms < 1 << 63 and 0 < limit_atoms < 1 << 63):
            raise LighterRiskError("Signed quantity or price atoms exceed supported bounds")
        tx = TxIntent(self.manifest.scope, action, rules.market_id, candidate.side, client, nonce,
                      qty_atoms, limit_atoms, candidate.reduce_only, candidate.order_id,
                      "" if action == Action.CANCEL else "IOC")
        summary = [run, bar, leg, action.value, rules.market_id, candidate.side.value, client, nonce,
                   qty_atoms, limit_atoms, tx.reduce_only, candidate.order_id]
        with atomic(db):
            db.execute(
                """INSERT INTO orders (
                       client_order_index,batch_key,leg,intent_id,nonce,market_id,side,action,quantity_atoms,
                       quantity,limit_atoms,limit_price,size_step,tick,symbol,decision_price,
                       reference_order_id,reference_client_index,initial_executed,before_positions,
                       created_ms,intent_digest,reduce_only,status
                   ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'PRE_SEND')""",
                (client, batch, leg, text(intent_id if intent_id is not None else run, "intent_id"),
                 nonce, rules.market_id, candidate.side.value, action.value,
                 qty_atoms, str(candidate.quantity), limit_atoms, str(candidate.limit), str(rules.size_step),
                 str(rules.tick), rules.symbol, str(candidate.decision), candidate.order_id,
                 candidate.target_index, str(candidate.already_executed),
                 dump_positions(account.positions), self.clock(), digest(summary), int(tx.reduce_only)),
            )
            db.execute("INSERT INTO lighter_inflight VALUES (1,?,'PRE_SEND')", (client,))
        try:
            if action == Action.PLACE:
                signed_payload = self.signer.sign_place_order(tx)
            elif action == Action.CANCEL:
                signed_payload = self.signer.sign_cancel_order(tx)
            elif action == Action.REDUCE:
                signed_payload = self.signer.sign_emergency_reduce_only(tx)
            else:
                raise LighterRiskError("Unsupported signing intent")
        except Exception as exc:
            raise LighterRiskError("Structured signature failed before submission") from exc
        if type(signed_payload) is not bytes or not signed_payload:
            raise LighterRiskError("Signer did not return a signed envelope")
        server = self.reader.time(bar)
        self.reader.verify_key(self.public_key(), server)
        if self.clock() - account.observed_ms > MAX_READ_AGE_MS:
            raise LighterEvidenceError("Account snapshot expired during signing")
        if action != Action.CANCEL:
            bid, ask = self.reader.quote(rules)
            if ((candidate.side == OrderSide.BUY and ask > candidate.limit)
                    or (candidate.side == OrderSide.SELL and bid < candidate.limit)):
                raise LighterEvidenceError("Touch moved beyond signed protection during signing")
        if self.reader.nonce() != nonce:
            raise PendingVenueOrder("Nonce drift occurred during signing")
        with atomic(db):
            set_status(db, client, "INFLIGHT")
        self.write_calls += 1
        try:
            ack = self.transport.post_once(tx, signed_payload)
            if integer(field(ack, "code"), "submit code") != 200:
                raise LighterEvidenceError("Submit acknowledgement rejected")
            tx_hash = identity_text(field(ack, "tx_hash"), "tx_hash")
            venue_order = ack.get("order_id")
            if venue_order is not None:
                venue_order = identity_text(venue_order, "venue order ID")
            with atomic(db):
                db.execute("UPDATE orders SET tx_hash=?,venue_order_id=? WHERE client_order_index=?",
                           (tx_hash, venue_order, client))
        except Exception as exc:
            with atomic(db):
                set_status(db, client, "PENDING_UNVERIFIED")
            raise AmbiguousVenueOrder("Submit outcome ambiguous; no write retry is permitted") from exc
        return self.resolve(db, ledger)


    def recover_inflight(self, ledger: PortfolioLedger) -> tuple[Fill, ...]:
        with self.journal() as db:
            if pending(db) is None:
                self.sync_ledger(db, ledger)
                return ()
            fills, _ = self.resolve(db, ledger, recovering=True)
            return tuple(fills)

    def resolve(self, db, ledger, *, recovering=False):
        row = pending(db)
        client = row["client_order_index"]
        try:
            account, rules, _ = self.verified_context()
            if row["status"] == "PRE_SEND":
                self.verify_positions(db, account)
                if self.reader.nonce() != row["nonce"]:
                    raise LighterEvidenceError("Nonce changed on unsent intent")
                with atomic(db):
                    self.finish(db, row, "NEVER_SENT", abandon_remainder=True)
                self.sync_ledger(db, ledger)
                return [], "NEVER_SENT"
            history, trade_rows, venue_id, tx_hash, executed, final = self.order_evidence(row)
            # Sample positions after order/trade history to reject a stale snapshot
            # that could coincidentally match an earlier filled amount.
            account = self.reader.account(rules)
            if account.observed_ms < max(history.observed_ms, latest(db)["position_observed_ms"]) or any(
                    x.time_ms > account.observed_ms for x in trade_rows):
                raise LighterEvidenceError("Position snapshot predates execution evidence")
            expected = load_positions(row["before_positions"])
            side = OrderSide(row["side"])
            mid = row["market_id"]
            expected[mid] = expected.get(mid, Decimal(0)) + signed(side, sum(
                (trade.qty for trade in trade_rows), Decimal(0)))
            if {k: v for k, v in expected.items() if v} != account.positions:
                raise LighterEvidenceError("Raw positions do not explain observed fills")
            if row["reduce_only"] and not safe_reduction(
                    load_positions(row["before_positions"]).get(mid, Decimal(0)), expected[mid]):
                raise LighterEvidenceError("Reduce-only evidence increases or flips position")
            open_now = self.reader.open_orders()
            if len(open_now) != account.open_count:
                raise LighterEvidenceError("Post-trade account and active order count disagree")
            verified_terminal = final and executed and venue_id not in open_now and not account.pending_count
            if verified_terminal and self.reader.nonce() != row["nonce"] + 1:
                verified_terminal = False
        except (LighterEvidenceError, LighterPreflightError) as exc:
            with atomic(db):
                set_status(db, client, "PENDING_UNVERIFIED")
            raise PendingVenueOrder(f"Order evidence incomplete: {exc}") from exc

        recorded = {r["trade_id"]: r["observed_trade"] for r in db.execute(
            "SELECT trade_id,observed_trade FROM lighter_trades WHERE client_order_index=?", (client,))}
        if not recorded.keys() <= {t.trade_id for t in trade_rows}:
            with atomic(db):
                set_status(db, client, "PENDING_UNVERIFIED")
            raise PendingVenueOrder("Previously verified trade missing from paginated history")
        try:
            with atomic(db):
                fills = self.commit_fills(db, row, trade_rows, venue_id, account)
                db.execute("UPDATE orders SET tx_hash=?,venue_order_id=? WHERE client_order_index=?",
                           (tx_hash, venue_id, client))
                if verified_terminal:
                    db.execute("UPDATE broker_state SET next_nonce=? WHERE singleton=1", (row["nonce"] + 1,))
                    self.finish(db, row, final, abandon_remainder=recovering)
                else:
                    set_status(db, client, "PENDING_UNVERIFIED")
        except LighterEvidenceError as exc:
            with atomic(db):
                set_status(db, client, "PENDING_UNVERIFIED")
            raise PendingVenueOrder(str(exc)) from exc
        self.sync_ledger(db, ledger)
        if not verified_terminal:
            raise PendingVenueOrder("Verified fills recorded; terminal status or nonce still unverified")
        return fills, final

    def order_evidence(self, row):
        client = row["client_order_index"]
        target = row["reference_client_index"] if row["action"] == Action.CANCEL else client
        reference_id = row["reference_order_id"] or row["venue_order_id"]
        envelope = self.reader.read(Read.HISTORY, market_id=row["market_id"],
                                    client_order_index=target, order_id=reference_id,
                                    tx_hash=row["tx_hash"], operation_index=client)
        payload = envelope.payload
        tx = field(payload, "transaction")
        tx_hash = identity_text(field(tx, "tx_hash"), "transaction hash")
        if (integer(field(tx, "nonce"), "transaction nonce") != row["nonce"]
                or integer(field(tx, "api_key_index"), "transaction key") != self.manifest.api_key_index
                or integer(field(tx, "client_order_index"), "operation index") != client
                or field(tx, "action") != row["action"]
                or field(tx, "confirmed") is not True
                or (row["tx_hash"] and tx_hash != row["tx_hash"])):
            raise LighterEvidenceError("Transaction evidence differs from the signed intent")
        records = rows(payload, "orders")
        if len(records) != 1:
            raise LighterEvidenceError("Expected one raw order across active and terminal history")
        order = records[0]
        self.verify_order_row(order, row, target)
        venue_id = identity_text(field(order, "order_id"), "order_id")
        if reference_id and reference_id != venue_id:
            raise LighterEvidenceError("Venue order identifier changed")
        if row["action"] != Action.CANCEL:
            if (field(order, "reduce_only") is not bool(row["reduce_only"])
                    or decimal(field(order, "price"), "signed protection price", positive=True)
                    != Decimal(row["limit_price"])):
                raise LighterEvidenceError("Venue order differs from signed protection or reduce-only flag")
        expected_qty = Decimal(row["quantity"])
        if decimal(field(order, "initial_base_amount"), "initial size", positive=True) != expected_qty:
            raise LighterEvidenceError("Venue order quantity differs from signed size")

        by_id = {}
        for record in rows(payload, "trades"):
            self.verify_order_row(record, row, target)
            if identity_text(field(record, "order_id"), "trade order_id") != venue_id:
                raise LighterEvidenceError("Trade belongs to a different order")
            trade_id = identity_text(field(record, "trade_id"), "trade_id")
            qty = decimal(field(record, "base_amount"), "trade quantity", positive=True)
            exact_atoms(qty, Decimal(row["size_step"]), "trade size")
            price = decimal(field(record, "price"), "trade price", positive=True)
            exact_atoms(price, Decimal(row["tick"]), "trade price")
            fee = decimal(field(record, "fee_usdc"), "trade fee")
            stamp = integer(field(record, "timestamp_ms"), "trade time")
            if (fee != 0 or stamp > envelope.observed_ms or
                    (row["action"] != Action.CANCEL and stamp < row["created_ms"] - MAX_SKEW_MS)):
                raise LighterEvidenceError("Invalid execution time or unexpected Standard-account fee")
            reference_price(row, OrderSide(row["side"]), price)
            trade = Trade(trade_id, stamp, qty, price, fee)
            if trade_id in by_id and by_id[trade_id] != trade:
                raise LighterEvidenceError("One trade ID has conflicting raw records")
            by_id[trade_id] = trade
        trades = sorted(by_id.values(), key=lambda t: (t.time_ms, t.trade_id))
        total = sum((t.qty for t in trades), Decimal(0))
        if total > expected_qty:
            raise LighterEvidenceError("Unique executed quantity exceeds signed size")
        actual = order.get("executed_base_amount")
        terminal_quantity_verified = False
        if actual is not None:
            reported = decimal(actual, "raw executed base amount")
            if not total <= reported <= expected_qty:
                raise LighterEvidenceError("Raw executed size contradicts trades or signed quantity")
            terminal_quantity_verified = total == reported
        final = field(order, "status")
        if final not in ("ACTIVE", "FILLED", "CANCELED", "REJECTED", "EXPIRED"):
            raise LighterEvidenceError("Unsupported raw order state")
        if final == "FILLED" and total != expected_qty:
            terminal_quantity_verified = False
        if final == "REJECTED" and total:
            raise LighterEvidenceError("Rejected order has observed fills")
        average = order.get("avg_execution_price")
        if average is not None:
            avg = decimal(average, "average execution price", positive=bool(total))
            if total and terminal_quantity_verified and abs(
                    avg - sum(t.qty * t.price for t in trades) / total) > Decimal(row["tick"]):
                raise LighterEvidenceError("Average execution price differs from raw trades")
        before = Decimal(row["initial_executed"])
        while before > 0 and trades:
            trade = trades.pop(0)
            before -= trade.qty
        if before != 0:
            raise LighterEvidenceError("Cancellation executed quantity cannot be tied to original trades")
        return envelope, trades, venue_id, tx_hash, terminal_quantity_verified, (
            final if final != "ACTIVE" else None)

    def verify_order_row(self, item, row, target):
        if (integer(field(item, "account_index"), "order account_index") != self.manifest.account_index
                or integer(field(item, "market_id"), "order market_id") != row["market_id"]
                or integer(field(item, "client_order_index"), "order client index") != target
                or order_side(field(item, "side")) != OrderSide(row["side"])):
            raise LighterEvidenceError("Order/trade evidence is for a different account, market, index or side")

    def commit_fills(self, db, row, trades, venue_id, account):
        state = json.loads(latest(db)["ledger"])
        copy = PortfolioLedger(state["initial_cash_usd"])
        copy.load_state_dict(state)
        fills = []
        client, mid = row["client_order_index"], row["market_id"]
        for trade in trades:
            observed = trade.record()
            stored = db.execute("SELECT client_order_index,observed_trade FROM lighter_trades"
                                " WHERE market_id=? AND trade_id=?", (mid, trade.trade_id)).fetchone()
            if stored:
                if tuple(stored) != (client, observed):
                    raise LighterEvidenceError("Duplicate trade ID across orders or changed evidence")
                continue
            fill = copy.apply_fill(
                client_order_id=row["intent_id"], venue_order_id=venue_id,
                timestamp=datetime.fromtimestamp(trade.time_ms / 1000, tz=timezone.utc),
                symbol=row["symbol"], side=OrderSide(row["side"]), qty=float(trade.qty),
                decision_price=float(row["decision_price"]), fill_price=float(trade.price),
                fee_usd=float(trade.fee), reason=row["action"],
            )
            db.execute("INSERT INTO lighter_trades VALUES (?,?,?,?,?)",
                       (mid, trade.trade_id, client, observed, fill.model_dump_json()))
            fills.append(fill)
        db.execute("UPDATE broker_state SET positions=?,ledger=?,position_observed_ms=? WHERE singleton=1",
                   (dump_positions(account.positions), json_text(copy.to_state_dict()), account.observed_ms))
        return fills

    def finish(self, db, order, final, *, abandon_remainder):
        client, key = order["client_order_index"], order["batch_key"]
        db.execute("UPDATE orders SET status=? WHERE client_order_index=?", (final, client))
        db.execute("DELETE FROM lighter_inflight WHERE client_order_index=?", (client,))
        batch = db.execute("SELECT * FROM lighter_batches WHERE batch_key=?", (key,)).fetchone()
        finished = db.execute(
            "SELECT COUNT(*) FROM orders WHERE batch_key=?"
            " AND status IN ('FILLED','CANCELED','EXPIRED','REJECTED')", (key,)
        ).fetchone()[0] == batch["planned"]
        if finished or final != "FILLED" or abandon_remainder:
            db.execute("UPDATE lighter_batches SET status=? WHERE batch_key=?",
                       ("CLOSED" if finished else "ABORTED", key))
        if finished and batch["action"] == Action.PLACE:
            db.execute("UPDATE broker_state SET waterline=? WHERE singleton=1", (batch["bar"],))

    def reconcile(self, ledger: PortfolioLedger, prices: dict[str, float],
                  tolerance_usd: float = 2.0) -> ReconciliationReport:
        tolerance = decimal(tolerance_usd, "reconciliation tolerance")
        if tolerance < 0:
            raise LighterEvidenceError("Negative reconciliation tolerance")
        marks = {s: float(decimal(px, "local mark", positive=True)) for s, px in prices.items()}
        with self.journal() as db:
            if pending(db):
                self.resolve(db, ledger, recovering=True)
            account, rules, open_orders = self.verified_context()
            if open_orders or account.pending_count:
                raise PendingVenueOrder("External or unidentified venue orders")
            if latest(db)["ledger"] is not None:
                self.risk(db, account)
                self.verify_positions(db, account)
            expected = {rules[mid].symbol: float(q) for mid, q in account.positions.items()}
            local_qty = {s: float(decimal(p.qty, "local quantity")) for s, p in ledger.positions.items()}
            mismatches = {
                s: (local_qty.get(s, 0.), expected.get(s, 0.))
                for s in local_qty.keys() | expected.keys()
                if not math.isclose(local_qty.get(s, 0.), expected.get(s, 0.), rel_tol=0., abs_tol=1e-12)
            }
            try:
                local_equity = float(decimal(ledger.equity(marks), "local equity"))
            except KeyError as exc:
                raise LighterEvidenceError("Missing mark for local position") from exc
            venue_equity = float(account.equity)
            diff = abs(local_equity - venue_equity)
            if diff > tolerance or mismatches:
                raise ReconciliationError("Lighter equity or local positions differ from verified venue state")
            return ReconciliationReport(True, local_equity, venue_equity, diff, mismatches, float(tolerance))


def set_status(db, client, state):
    db.execute("UPDATE orders SET status=? WHERE client_order_index=?", (state, client))
    db.execute("UPDATE lighter_inflight SET status=? WHERE client_order_index=?", (state, client))


def safe_reduction(before, after):
    return not after or (before * after > 0 and abs(after) <= abs(before))


def protective_limit(market, side, touch):
    value = touch * (1 + PROTECTION if side == OrderSide.BUY else 1 - PROTECTION)
    limit = atoms(value, market.tick, ceiling=side == OrderSide.SELL) * market.tick
    if limit <= 0:
        raise LighterEvidenceError("Price protection below one tick")
    return limit


class RecordedReader:
    """Preflight fixture reader. This class cannot sign or submit."""

    write_calls = 0

    def __init__(self, dataset):
        self.dataset = dataset

    def read(self, resource, scope, **identity):
        return Evidence(**field(self.dataset, resource.value))


def public_json(path):
    path = safe_path(path)
    if path.suffix.lower() != ".json":
        raise ValueError("Expected an explicit public JSON file")
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--preflight-only", action="store_true", required=True)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--offline-evidence", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        raw = public_json(args.manifest)
        manifest = Manifest(**raw)
        fixture = public_json(args.offline_evidence)
        replay_time = integer(field(fixture, "replay_time_ms"), "replay_time_ms")
        report = preflight(manifest, RecordedReader(field(fixture, "responses")),
                           field(fixture, "local_public_key"), clock=lambda: replay_time)
    except (ReconciliationError, TypeError, ValueError, OSError) as exc:
        cli.exit(1, f"Lighter offline preflight failed: {exc}\n")
    print(json_text({"mode": "offline_fixture", "status": "verified",
                     "write_calls": report.write_calls, "balance_usd": str(report.account.balance),
                     "available_margin_usd": str(report.account.available_margin),
                     "unrealized_pnl_usd": str(report.account.unrealized_pnl),
                     "equity_usd": str(report.account.equity), "next_nonce": report.next_nonce,
                     "market_count": len(report.markets)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
