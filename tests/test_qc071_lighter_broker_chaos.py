"""QC-071a fault injection. All venue evidence and signatures are in-memory fixtures."""

from contextlib import closing
from dataclasses import asdict, replace
from datetime import datetime, timezone
from decimal import Decimal
import json
import sqlite3

import pytest

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderIntent, OrderSide
from quantcore.execution import lighter_broker as lb


BAR = 1_800_000_000_000 // lb.BAR_MS * lb.BAR_MS
OWNER = "0x" + "12" * 20
PUB = "34" * 40
ACCOUNT = 731
KEY = 7
IP = "192.0.2.42"
SYMBOLS = {5: "BTC", 8: "ETH"}


class SimulatedDeath(BaseException):
    pass


class FakeSigner:
    def __init__(self):
        self.key = PUB
        self.signed = []
        self.failure = None

    def public_key(self, scope):
        return self.key

    def sign(self, action, intent):
        assert type(intent) is lb.TxIntent and action == intent.action
        assert intent.scope.api_key_index == KEY and intent.scope.account_index == ACCOUNT
        if self.failure:
            raise self.failure
        self.signed.append(intent)
        return b"offline-signature"

    def sign_place_order(self, intent):
        return self.sign(lb.Action.PLACE, intent)

    def sign_cancel_order(self, intent):
        return self.sign(lb.Action.CANCEL, intent)

    def sign_emergency_reduce_only(self, intent):
        assert intent.reduce_only and intent.time_in_force == "IOC"
        return self.sign(lb.Action.REDUCE, intent)


class FakeVenue:
    def __init__(self):
        self.bar = BAR
        self.offset = 0
        self.elapsed = 0
        self.positions = {}
        self.open = {}
        self.nonce = 31
        self.balance = Decimal("300")
        self.available = Decimal("300")
        self.pnl = Decimal(0)
        self.write_calls = 0
        self.posts = []
        self.historical = {}
        self.fail_post = None
        self.active = False
        self.partial = None
        self.hide_history = False
        self.modify = {}

    def time(self):
        return self.bar + 660_000 + self.elapsed

    def key(self):
        return {"environment": "testnet", "account_index": ACCOUNT, "api_key_index": KEY,
                "l1_address": OWNER, "public_key": PUB, "market_ids": list(SYMBOLS),
                "egress_ip": IP, "expires_ms": self.time() + 50_000_000,
                "withdrawals_allowed": False, "transfers_allowed": False}

    def account(self):
        return {"total": "1", "accounts": [{
            "index": ACCOUNT, "account_index": ACCOUNT, "l1_address": OWNER,
            "collateral": str(self.balance), "available_balance": str(self.available),
            "total_asset_value": str(self.balance + self.pnl), "total_order_count": len(self.open),
            "pending_order_count": 0, "positions": [
                {"market_id": mid, "symbol": SYMBOLS[mid], "position_value": str(abs(qty) * 100),
                 "position": str(abs(qty)), "sign": 1 if qty > 0 else -1, "unrealized_pnl":
                     str(self.pnl if mid == min(self.positions) else 0)}
                for mid, qty in sorted(self.positions.items()) if qty
            ],
        }]}

    def contract(self, mid):
        return {"market_id": mid, "symbol": SYMBOLS[mid], "status": "active", "market_type": "perp",
                "quote_asset": "USDC", "is_frozen": False, "maker_fee": "0", "taker_fee": "0",
                "supported_size_decimals": 2, "supported_price_decimals": 2,
                "min_base_amount": "0.01", "min_quote_amount": "1.00",
                "default_initial_margin_fraction": 500, "maintenance_margin_fraction": 300}

    def read(self, resource, scope, **identity):
        assert type(resource) is lb.Read
        assert scope.environment == "testnet" and scope.account_index == ACCOUNT
        when = self.time()
        if resource == lb.Read.CLOCK:
            raw = {"server_ms": when + self.offset}
        elif resource == lb.Read.KEY:
            raw = self.key()
        elif resource == lb.Read.ACCOUNT:
            raw = self.account()
        elif resource == lb.Read.MARKETS:
            raw = {"order_book_details": [self.contract(mid) for mid in SYMBOLS]}
        elif resource == lb.Read.OPEN:
            raw = {"orders": list(self.open.values())}
        elif resource == lb.Read.NONCE:
            raw = {"account_index": ACCOUNT, "api_key_index": KEY, "nonce": self.nonce}
        elif resource == lb.Read.QUOTE:
            raw = {"market_id": identity["market_id"], "bid": "99.99", "ask": "100.01", "quote_ms": when}
        else:
            assert resource == lb.Read.HISTORY
            row = self.historical.get(identity["operation_index"])
            raw = {"orders": [], "trades": []} if self.hide_history or row is None else row
        response = lb.Evidence({"code": 200, **raw}, "testnet", ACCOUNT, when, True, True, None)
        modify = self.modify.get(resource)
        return modify(response) if modify else response

    def post_once(self, intent, signed):
        assert signed == b"offline-signature"
        assert intent.action in lb.Action
        self.write_calls += 1
        self.posts.append(intent)
        assert intent.nonce == self.nonce
        self.nonce += 1
        if intent.action == lb.Action.CANCEL:
            order = dict(self.open.pop(intent.cancel_order_id))
            qty = Decimal("0.12")
            target = order["client_order_index"]
        else:
            target = intent.client_order_index
            qty = Decimal(intent.quantity_atoms) / 100
            order = {"order_id": f"order-{target}", "account_index": ACCOUNT,
                     "market_id": intent.market_id, "client_order_index": target,
                     "side": intent.side.value, "initial_base_amount": str(qty),
                     "price": str(Decimal(intent.limit_price_atoms) / 100),
                     "reduce_only": intent.reduce_only}
        initial = Decimal(order["initial_base_amount"])
        done = self.partial if self.partial is not None else qty
        order.update(executed_base_amount=str(done), status=(
            "ACTIVE" if self.active else "FILLED" if done == initial else "CANCELED"))
        if self.active:
            self.open[order["order_id"]] = order
        side = 1 if intent.side == OrderSide.BUY else -1
        self.positions[intent.market_id] = (
            self.positions.get(intent.market_id, Decimal(0)) + side * done)
        price = "100.02" if side > 0 else "99.98"
        trade = {"trade_id": f"trade-{target}", "base_amount": str(done),
                 "timestamp_ms": self.time(), "price": price, "fee_usdc": "0",
                 **{k: order[k] for k in ("account_index", "market_id", "client_order_index",
                                           "side", "order_id")}}
        tx_hash = f"tx-{intent.client_order_index}"
        self.historical[intent.client_order_index] = {
            "transaction": {"confirmed": True, "tx_hash": tx_hash, "nonce": intent.nonce,
                            "api_key_index": KEY, "client_order_index": intent.client_order_index,
                            "action": intent.action.value},
            "orders": [order], "trades": [trade] if done else [],
        }
        if self.fail_post:
            if self.fail_post == "code":
                return {"code": 215, "tx_hash": tx_hash}
            raise self.fail_post
        return {"code": 200, "tx_hash": tx_hash,
                "order_id": order["order_id"] if intent.action != lb.Action.CANCEL else None}

    def add_external_active(self, mid=5):
        row = {"order_id": "known-active", "account_index": ACCOUNT, "market_id": mid,
               "client_order_index": 23, "side": "buy", "initial_base_amount": ".30",
               "executed_base_amount": "0", "status": "ACTIVE"}
        self.open[row["order_id"]] = row


def with_payload(evidence, **updates):
    return replace(evidence, payload={**evidence.payload, **updates})


def with_account(evidence, *, remove=None, **updates):
    account = dict(evidence.payload["accounts"][0])
    if remove:
        del account[remove]
    account.update(updates)
    return with_payload(evidence, accounts=[account])


class Bench:
    def __init__(self, path):
        self.path = path
        self.venue = FakeVenue()
        self.signer = FakeSigner()
        self.ledger = PortfolioLedger(300)
        self.manifest = lb.Manifest("testnet", OWNER, ACCOUNT, KEY, PUB, frozenset(SYMBOLS),
                                    IP, 600, Decimal("100"), Decimal("400"), Decimal("200"))
        self.broker = self.restart()

    def restart(self):
        return lb.LighterBroker(self.manifest, self.venue, self.signer, self.path,
                                clock=self.venue.time)

    @property
    def ts(self):
        return datetime.fromtimestamp(self.venue.bar / 1000, tz=timezone.utc)

    def intent(self, *, run="run", symbol="BTC-USDC", qty=.35, time=None):
        return OrderIntent(client_order_id=run, timestamp=time or self.ts, symbol=symbol,
                           side=OrderSide.BUY, qty=qty, decision_price=100)

    def submit(self, **kw):
        return self.broker.submit_order(self.intent(**kw), self.ledger, 100.)

    def raw(self, sql):
        with closing(sqlite3.connect(self.path)) as conn:
            return conn.execute(sql).fetchall()

    def history(self):
        return next(reversed(self.venue.historical.values()))

    def advance(self):
        self.venue.bar += lb.BAR_MS


@pytest.fixture
def bench(tmp_path):
    return Bench(tmp_path / "lighter.sqlite")


# Fault class 1: independent terminal quantity evidence and exact partial fills.
def test_qc1_terminal_partial_deduplicates_trade_and_does_not_invent_remainder(bench):
    venue = bench.venue
    venue.partial = Decimal(".12")
    venue.modify[lb.Read.HISTORY] = lambda e: with_payload(
        e, trades=e.payload["trades"] * 2)
    result = bench.submit()
    assert result.qty == pytest.approx(.12)
    assert bench.ledger.position_qty("BTC-USDC") == pytest.approx(.12)
    assert bench.raw("SELECT status,quantity FROM orders") == [("CANCELED", "0.35")]
    assert bench.raw("SELECT COUNT(*) FROM lighter_trades") == [(1,)]
    assert bench.raw("SELECT waterline FROM broker_state") == [(BAR,)]


@pytest.mark.parametrize("damage", ["missing-executed", "fake-complete", "missing-price", "overfill", "duplicate-conflict"])
def test_qc1_partial_evidence_fails_closed(bench, damage):
    venue = bench.venue
    venue.partial = Decimal(".12")

    def fail(e):
        order = dict(e.payload["orders"][0])
        trade = dict(e.payload["trades"][0])
        if damage == "missing-executed":
            order.pop("executed_base_amount")
            order["filled"] = ".35"
        elif damage == "fake-complete":
            order.update(executed_base_amount=".35", status="FILLED")
        elif damage == "missing-price":
            trade.pop("price")
        elif damage == "overfill":
            trade["base_amount"] = ".36"
        trades = [trade, {**trade, "base_amount": ".11"}] if damage == "duplicate-conflict" else [trade]
        return with_payload(e, orders=[order], trades=trades)

    venue.modify[lb.Read.HISTORY] = fail
    with pytest.raises(lb.PendingVenueOrder):
        bench.submit()
    expected = .12 if damage in {"missing-executed", "fake-complete"} else 0.
    assert bench.ledger.position_qty("BTC-USDC") == pytest.approx(expected)
    assert bench.raw("SELECT status FROM lighter_inflight") == [("PENDING_UNVERIFIED",)]
    assert bench.raw("SELECT waterline FROM broker_state") == [(None,)]
    venue.modify.clear()
    fresh_ledger = PortfolioLedger(300)
    bench.restart().recover_inflight(fresh_ledger)
    assert fresh_ledger.position_qty("BTC-USDC") == pytest.approx(.12)
    assert bench.raw("SELECT COUNT(*) FROM lighter_trades") == [(1,)]
    assert venue.write_calls == 1


def test_qc1_emergency_residual_below_minimum_stays_open(bench):
    bench.submit()
    # A small normally executable reduction leaves a verified $0.99 residual.
    bench.advance()
    bench.broker.emergency_reduce_only("reduce", bench.ts, "BTC-USDC", bench.ledger, quantity=".34")
    assert bench.ledger.position_qty("BTC-USDC") == pytest.approx(.01)
    with pytest.raises(lb.LighterRiskError, match="residual"):
        bench.broker.emergency_reduce_only("dust", bench.ts, "BTC-USDC", bench.ledger)
    assert bench.venue.write_calls == 2


# Fault class 2: empty, unauthenticated, stale, malformed or wrong-account reads.
@pytest.mark.parametrize("fault", ["wrong-code", "missing-positions", "wrong-index", "pagination",
                                    "truncated-json", "unauthenticated", "stale"])
def test_qc2_corrupted_account_does_not_claim_empty(bench, fault):
    def bad(e):
        if fault == "wrong-code":
            return with_payload(e, code=212)
        if fault == "missing-positions":
            return with_account(e, remove="positions")
        if fault == "wrong-index":
            return with_account(e, account_index=ACCOUNT+1)
        if fault == "pagination":
            return replace(e, complete=False, cursor="next")
        if fault == "truncated-json":
            raise json.JSONDecodeError("truncated", "{", 1)
        if fault == "unauthenticated":
            return replace(e, authenticated=False)
        return replace(e, observed_ms=bench.venue.time() - 9_000)

    bench.venue.modify[lb.Read.ACCOUNT] = bad
    with pytest.raises(lb.LighterPreflightError):
        bench.broker.preflight()
    with pytest.raises(lb.LighterEvidenceError):
        bench.submit()
    assert bench.raw("SELECT waterline FROM broker_state") == [(None,)]
    assert not bench.signer.signed and bench.venue.write_calls == 0


def test_qc2_clean_empty_account_and_offline_cli(bench, tmp_path, capsys):
    report = bench.broker.preflight()
    assert report.write_calls == 0 and not report.account.positions
    assert (report.account.balance, report.account.available_margin, report.account.unrealized_pnl,
            report.account.equity) == (300, 300, 0, 300)
    manifest_path = tmp_path / "approval.json"
    manifest_payload = asdict(bench.manifest)
    for name in ("min_equity_usd", "max_equity_usd", "sizing_equity_cap_usd"):
        manifest_payload[name] = str(manifest_payload[name])
    manifest_payload["market_ids"] = sorted(manifest_payload["market_ids"])
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")
    fixture = tmp_path / "recorded.json"
    fixture.write_text(json.dumps({
        "replay_time_ms": bench.venue.time(), "local_public_key": PUB,
        "responses": {r.value: asdict(bench.venue.read(r, bench.manifest.scope))
                      for r in (lb.Read.CLOCK, lb.Read.KEY, lb.Read.MARKETS, lb.Read.ACCOUNT,
                                lb.Read.OPEN, lb.Read.NONCE)},
    }), encoding="utf-8")
    assert lb.main(["--preflight-only", "--manifest", str(manifest_path),
                    "--offline-evidence", str(fixture)]) == 0
    assert json.loads(capsys.readouterr().out)["write_calls"] == 0
    assert not bench.path.exists()


# Fault class 3: prices, size, precision and the exchange clock.
@pytest.mark.parametrize("fault", ["nan-price", "inf-size", "negative", "crossed", "quote-stale",
                                    "market", "precision", "future-bar", "clock-skew"])
def test_qc3_rejects_bad_price_quantity_market_or_time(bench, fault):
    order = bench.intent()
    price = 100
    params = {"nan-price": {"ask": "NaN"}, "negative": {"bid": "-99"},
              "crossed": {"bid": "100.02"}, "quote-stale": {"quote_ms": bench.venue.time()-6000},
              "market": {"market_id": 404}, "precision": {"ask": "100.012"}}
    if fault in params:
        bench.venue.modify[lb.Read.QUOTE] = lambda e: with_payload(e, **params[fault])
    if fault == "inf-size":
        order = order.model_copy(update={"qty": float("inf")})
    if fault == "future-bar":
        order = order.model_copy(update={"timestamp": datetime.fromtimestamp(
            (BAR + lb.BAR_MS) / 1000, tz=timezone.utc)})
    if fault == "clock-skew":
        bench.venue.offset = 4_000
    with pytest.raises(lb.LighterEvidenceError):
        bench.broker.submit_order(order, bench.ledger, price)
    assert not bench.signer.signed and bench.venue.write_calls == 0


def test_qc3_signed_size_floor_and_abnormal_actual_average(bench):
    bench.venue.modify[lb.Read.HISTORY] = lambda e: with_payload(
        e, orders=[{**e.payload["orders"][0], "avg_execution_price": "10000"}])
    with pytest.raises(lb.PendingVenueOrder, match="Average execution price"):
        bench.submit(qty=9.879)
    tx = bench.venue.posts[0]
    assert tx.quantity_atoms == 198
    assert bench.raw("SELECT quantity FROM orders") == [("1.98",)]
    assert bench.raw("SELECT COUNT(*) FROM lighter_trades") == [(0,)]
    del bench.venue.modify[lb.Read.HISTORY]
    assert bench.restart().recover_inflight(bench.ledger)[0].qty == pytest.approx(1.98)


def test_qc3_soft_and_persistent_hard_drawdown_and_emergency_only(bench):
    bench.submit()
    bench.advance()
    bench.venue.balance = Decimal("224")
    bench.venue.available = Decimal("224")
    with pytest.raises(lb.LighterRiskError, match="Soft drawdown"):
        bench.submit()
    bench.venue.balance = Decimal("180")
    with pytest.raises(lb.LighterRiskError, match="Hard halt"):
        bench.submit()
    bench.venue.balance = Decimal("300")
    with pytest.raises(lb.LighterRiskError, match="Hard halt"):
        bench.restart().submit_order(bench.intent(), bench.ledger, 100.)
    with pytest.raises(lb.LighterRiskError, match="exceeds"):
        bench.broker.emergency_reduce_only("over-size", bench.ts, "BTC-USDC", bench.ledger, quantity=".36")
    assert bench.venue.write_calls == 1
    bench.venue.partial = Decimal(".15")
    fills = bench.broker.emergency_reduce_only("safe", bench.ts, "BTC-USDC", bench.ledger)
    assert [f.qty for f in fills] == [.15]
    tx = bench.venue.posts[-1]
    assert tx.reduce_only and tx.side == OrderSide.SELL and tx.quantity_atoms == 35
    assert bench.ledger.position_qty("BTC-USDC") == pytest.approx(.20)
    assert bench.raw("SELECT hard_halt FROM broker_state")[0][0]


# Fault class 4: loss of acknowledgement, delayed visibility, key/nonce drift.
@pytest.mark.parametrize("post_failure", ["timeout", "429", "502", "504", "code", "late-200"])
def test_qc4_no_resend_on_ambiguous_ack_or_delay(bench, post_failure):
    venue = bench.venue
    venue.hide_history = True
    if post_failure != "late-200":
        venue.fail_post = "code" if post_failure == "code" else TimeoutError(post_failure)
    with pytest.raises(lb.PendingVenueOrder):
        bench.submit()
    repeat = bench.restart()
    with pytest.raises(lb.PendingVenueOrder):
        repeat.submit_order(bench.intent(run="different-run"), bench.ledger, 100.)
    with pytest.raises(lb.PendingVenueOrder):
        repeat.recover_inflight(bench.ledger)
    assert venue.write_calls == 1 and not bench.ledger.fills
    venue.elapsed += 301
    venue.hide_history = False
    assert len(repeat.recover_inflight(bench.ledger)) == 1
    with pytest.raises(lb.LighterRiskError, match="already completed"):
        repeat.submit_order(bench.intent(run="different-run"), bench.ledger, 100.)
    assert venue.write_calls == 1 and {s.action for s in bench.signer.signed} == {lb.Action.PLACE}


@pytest.mark.parametrize("drift", [-1, 1])
def test_qc4_nonce_conflict_never_uses_alternate_nonce(bench, drift):
    bench.submit()
    bench.advance()
    bench.venue.nonce += drift
    with pytest.raises(lb.PendingVenueOrder, match="nonce"):
        bench.submit()
    assert bench.venue.write_calls == 1


@pytest.mark.parametrize("field,value", [
    ("market_ids", []), ("egress_ip", "192.0.2.43"), ("expires_ms", 1000),
    ("public_key", "66"*40), ("environment", "mainnet"), ("withdrawals_allowed", True),
    ("transfers_allowed", True), ("api_key_index", 3), ("api_key_index", 255)])
def test_qc4_restricted_key_drift_blocks_post(bench, field, value):
    bench.venue.modify[lb.Read.KEY] = lambda e: with_payload(e, **{field: value})
    with pytest.raises(lb.LighterPreflightError):
        bench.broker.preflight()
    with pytest.raises(lb.LighterPreflightError):
        bench.submit()
    assert bench.venue.write_calls == 0 and not bench.signer.signed


@pytest.mark.parametrize("slot", [0, 1, 2, 3, 255])
def test_qc4_manifest_rejects_reserved_slots(bench, slot):
    with pytest.raises(lb.LighterPreflightError, match="api_key_index"):
        replace(bench.manifest, api_key_index=slot)


def test_qc4_late_trade_and_known_cancel_race(bench):
    bench.submit()
    bench.advance()
    bench.venue.add_external_active()
    bench.venue.fail_post = TimeoutError("late cancel")
    bench.venue.hide_history = True
    with pytest.raises(lb.AmbiguousVenueOrder):
        bench.broker.cancel_order("cancel", bench.ts, 5, "known-active", bench.ledger)
    with pytest.raises(lb.PendingVenueOrder):
        bench.broker.cancel_order("cancel", bench.ts, 5, "known-active", bench.ledger)
    bench.venue.elapsed += 301
    bench.venue.hide_history = False
    recovered = bench.restart().recover_inflight(bench.ledger)
    assert len(recovered) == 1 and recovered[0].qty == .12
    assert bench.ledger.position_qty("BTC-USDC") == pytest.approx(.47)
    assert bench.venue.write_calls == 2 and bench.venue.posts[-1].action == lb.Action.CANCEL


# Fault class 5: process boundaries, locks and atomic state.
def test_qc5_death_before_signing_marks_unsent_and_abandons_bar(bench):
    bench.signer.failure = SimulatedDeath()
    with pytest.raises(SimulatedDeath):
        bench.submit()
    assert bench.raw("SELECT status FROM lighter_inflight") == [("PRE_SEND",)]
    assert bench.venue.write_calls == 0
    bench.signer.failure = None
    assert bench.restart().recover_inflight(bench.ledger) == ()
    assert bench.raw("SELECT status FROM orders") == [("NEVER_SENT",)]
    with pytest.raises(lb.LighterRiskError, match="already started"):
        bench.submit()
    assert bench.venue.write_calls == 0


def test_qc5_death_after_durable_boundary_does_not_repost(bench, monkeypatch):
    def die(*args, **kwargs):
        assert bench.raw("SELECT status FROM lighter_inflight") == [("INFLIGHT",)]
        raise SimulatedDeath

    monkeypatch.setattr(bench.venue, "post_once", die)
    with pytest.raises(SimulatedDeath):
        bench.submit()
    with pytest.raises(lb.PendingVenueOrder):
        bench.restart().recover_inflight(bench.ledger)
    assert bench.venue.write_calls == 0
    assert bench.raw("SELECT status FROM lighter_inflight") == [("PENDING_UNVERIFIED",)]
    assert bench.raw("PRAGMA integrity_check") == [("ok",)]
    assert bench.raw("PRAGMA journal_mode") == [("wal",)]


def test_qc5_interrupted_three_leg_batch_never_replays_rest(bench):
    bench.venue.fail_post = SimulatedDeath()
    legs = [lb.Leg(bench.intent(symbol=s), 100.) for s in ("BTC-USDC", "ETH-USDC", "BTC-USDC")]
    with pytest.raises(SimulatedDeath):
        bench.broker.submit_batch("three", bench.ts, legs, bench.ledger)
    recovered = bench.restart()
    assert len(recovered.recover_inflight(bench.ledger)) == 1
    assert recovered.recover_inflight(bench.ledger) == ()
    assert recovered.reconcile(bench.ledger, {"BTC-USDC": 100.}).ok
    with pytest.raises(lb.LighterRiskError, match="already started"):
        recovered.submit_batch("three", bench.ts, legs, bench.ledger)
    assert bench.raw("SELECT waterline FROM broker_state") == [(None,)]
    assert bench.raw("SELECT status FROM lighter_batches") == [("ABORTED",)]
    assert bench.venue.write_calls == 1


def test_qc5_database_trigger_rolls_back_trade_and_waterline(bench):
    bench.venue.hide_history = True
    with pytest.raises(lb.PendingVenueOrder):
        bench.submit()
    with closing(sqlite3.connect(bench.path)) as conn:
        conn.execute("""CREATE TRIGGER reject_terminal BEFORE UPDATE OF status ON orders
                        WHEN NEW.status='FILLED' BEGIN SELECT RAISE(FAIL,'injected'); END""")
        conn.commit()
    bench.venue.hide_history = False
    with pytest.raises(lb.LighterRiskError, match="journal transaction"):
        bench.restart().recover_inflight(bench.ledger)
    assert bench.raw("SELECT COUNT(*) FROM lighter_trades") == [(0,)]
    assert bench.raw("SELECT waterline FROM broker_state") == [(None,)]
    assert not bench.ledger.fills
    with closing(sqlite3.connect(bench.path)) as conn:
        conn.execute("DROP TRIGGER reject_terminal")
        conn.commit()
    assert len(bench.restart().recover_inflight(bench.ledger)) == 1
    assert bench.venue.write_calls == 1 and len(bench.ledger.fills) == 1


def test_qc5_external_sqlite_lock_leaves_wal_intact(bench):
    with bench.broker.journal():
        pass
    with closing(sqlite3.connect(bench.path, isolation_level=None)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        with pytest.raises(lb.LighterRiskError, match="transaction or lock"):
            bench.submit()
        conn.rollback()
    assert bench.venue.write_calls == 0 and bench.raw("SELECT COUNT(*) FROM orders") == [(0,)]
    assert bench.submit().qty == .35


def test_qc5_different_filename_cannot_bypass_account_lock(bench):
    bench.submit()
    duplicate = lb.LighterBroker(bench.manifest, bench.venue, bench.signer,
                                 bench.path.with_name("another.sqlite"), clock=bench.venue.time)
    with pytest.raises(lb.LighterRiskError, match="different journal"):
        duplicate.submit_order(bench.intent(), bench.ledger, 100.)
    assert bench.venue.write_calls == 1


def test_qc1_verified_active_partial_stays_pending_until_terminal(bench):
    bench.venue.active = True
    bench.venue.partial = Decimal(".12")
    with pytest.raises(lb.PendingVenueOrder, match="terminal"):
        bench.submit()
    assert bench.ledger.fills[0].client_order_id == "run"
    assert bench.ledger.position_qty("BTC-USDC") == pytest.approx(.12)
    with pytest.raises(lb.PendingVenueOrder):
        bench.restart().recover_inflight(bench.ledger)
    assert len(bench.ledger.fills) == 1
    bench.venue.open.clear()
    bench.history()["orders"][0]["status"] = "CANCELED"
    assert bench.restart().recover_inflight(bench.ledger) == ()
    assert bench.raw("SELECT waterline FROM broker_state") == [(BAR,)]


def test_qc2_local_equity_mismatch_is_a_reconciliation_error(bench):
    bench.submit()
    bench.ledger.cash_usd -= 3
    with pytest.raises(lb.ReconciliationError, match="equity"):
        bench.restart().reconcile(bench.ledger, {"BTC-USDC": 100.})
    assert bench.venue.write_calls == 1


def test_qc4_local_signer_public_key_drift_blocks_post(bench):
    bench.signer.key = "66" * 40
    with pytest.raises(lb.LighterPreflightError, match="public key"):
        bench.submit()
    assert bench.venue.write_calls == 0


def test_qc4_extra_nonce_after_ack_cannot_finalize_or_release_pending(bench):
    original = bench.venue.post_once

    def send_then_conflict(intent, signed):
        ack = original(intent, signed)
        bench.venue.nonce += 1
        return ack

    bench.venue.post_once = send_then_conflict
    with pytest.raises(lb.PendingVenueOrder, match="nonce"):
        bench.submit()
    assert bench.raw("SELECT waterline FROM broker_state") == [(None,)]
    assert len(bench.ledger.fills) == 1 and bench.venue.write_calls == 1
    with pytest.raises(lb.PendingVenueOrder):
        bench.restart().recover_inflight(bench.ledger)
    assert len(bench.ledger.fills) == 1 and bench.venue.write_calls == 1


def test_qc5_missing_bound_journal_cannot_bootstrap_again(bench):
    with bench.broker.journal():
        pass
    bench.path.unlink()
    with pytest.raises(lb.LighterRiskError, match="journal is missing"):
        bench.restart().submit_order(bench.intent(), bench.ledger, 100.)
    assert bench.venue.write_calls == 0 and not bench.path.exists()


def test_qc5_account_writer_blocks_parallel_instance(bench):
    with bench.broker.journal():
        with pytest.raises(lb.LighterRiskError, match="process or thread"):
            bench.restart().submit_order(bench.intent(), bench.ledger, 100.)
    assert bench.venue.write_calls == 0
    bench.submit()
    assert bench.venue.write_calls == 1


def test_qc5_same_bar_success_advances_only_after_all_legs(bench):
    legs = [lb.Leg(bench.intent(run=s, symbol=s), 100.) for s in ("BTC-USDC", "ETH-USDC")]
    fill = bench.broker.submit_batch("pair", bench.ts, legs, bench.ledger)
    assert len(fill) == 2 and bench.raw("SELECT waterline FROM broker_state") == [(BAR,)]
    assert bench.raw("SELECT position_observed_ms FROM broker_state") == [(bench.venue.time(),)]
    assert bench.raw("SELECT nonce FROM orders ORDER BY leg") == [(31,), (32,)]


def test_qc2_raw_position_value_and_equity_fields_stay_distinct(bench):
    bench.submit()
    bench.venue.available = Decimal("210")
    bench.venue.pnl = Decimal("12")
    reader = bench.broker.reader
    observed = reader.account(reader.markets())
    assert observed.balance == 300 and observed.available_margin == 210
    assert observed.unrealized_pnl == 12 and observed.equity == 312
    assert observed.positions == {5: Decimal(".35")} and observed.marks == {5: Decimal("100")}
