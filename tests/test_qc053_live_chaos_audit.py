"""Fault injection through Canary, the broker and temporary SQLite WAL ledgers."""

import sqlite3
from contextlib import closing
from unittest.mock import Mock

import ccxt
import pandas as pd
import pytest
from test_live_canary_qc014 import ETH, LATEST, NOW, RUN, SOL, intent, seed, workspace

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderSide, Position, VenueCostConfig, make_client_order_id
from quantcore.execution.base import ReconciliationError
from quantcore.execution.bingx_broker import (
    AmbiguousVenueOrder, BingXBroker, CanaryClockError, PendingVenueOrder, ReconciliationMismatchError,
)
from quantcore.execution.bingx_time import bingx_error_summary
from quantcore.ops import live_canary as canary
from quantcore.ops.alerts import format_live_canary_alert
from quantcore.ops.state_db import StateDB
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy


def persisted(path):
    with closing(StateDB(path)) as db:
        return {
            "engine": db.load_engine_state(RUN), "bars": db.paper_bar_range(RUN),
            "fills": db.count_fills(), "journal": canary.CanaryJournal(db, RUN).read(),
            "orders": db.conn.execute("SELECT client_order_id, qty, status FROM orders").fetchall(),
        }


def step(options, **changes):
    return canary.run_live_canary_step(**{**options, "feed": Mock(), **changes})


def restart(options, venue, path):
    with closing(StateDB(path)) as db:
        return {**options, "broker": BingXBroker(
            state_db=db, run_id=RUN, costs=VenueCostConfig(), live=True, confirm_live=True, exchange=venue,
        )}


@pytest.mark.parametrize("failure", [
    TimeoutError("timeout"), ccxt.ExchangeNotAvailable("502 Bad Gateway"),
    ccxt.ExchangeNotAvailable("504 Gateway Timeout"),
], ids=["timeout", "502", "504"])
def test_timeout_after_fill_never_reposts_even_with_delayed_history(workspace, failure):
    venue, path, options = workspace
    seed(path)
    baseline = persisted(path)

    def accepted_then_failed(**kwargs):
        venue._create_order(**kwargs)
        raise failure

    venue.create_order.side_effect = accepted_then_failed
    with pytest.raises(AmbiguousVenueOrder, match="requires recovery") as raised:
        step(options)
    notification = format_live_canary_alert(bingx_error_summary(raised.value))
    assert "❌ Canary 失败（AmbiguousVenueOrder）" in notification
    assert "下单结果待核验，已阻断后续订单" in notification
    assert str(failure) not in notification
    cid = make_client_order_id(RUN, LATEST.to_pydatetime(), SOL, OrderSide.BUY)
    assert venue.create_order.call_args.kwargs["params"]["clientOrderId"] == cid
    pending = persisted(path)
    assert pending["orders"] == [(cid, venue.positions[SOL], "pending")]
    assert pending["bars"] == baseline["bars"] and pending["engine"] == baseline["engine"]
    assert pending["fills"] == 0 and pending["journal"]["timestamp"] == LATEST.isoformat()

    venue.visible_orders = False
    options = restart(options, venue, path)
    with pytest.raises(PendingVenueOrder, match="not found"):
        step(options)
    assert persisted(path) == pending
    venue.visible_orders = True
    recovered = step(options)
    assert recovered["recovered_interrupted_batch"] and recovered["halted"]
    assert not recovered["permanent_halt"]
    assert "已恢复中断批次" in format_live_canary_alert(recovered)
    assert venue.create_order.call_count == 1
    assert persisted(path)["fills"] == 1 and persisted(path)["journal"] is None


def test_recovery_with_unexplained_venue_position_holds_bar_and_blocks_orders(workspace):
    venue, path, options = workspace
    seed(path)
    venue.fail_after_fill = True
    with pytest.raises(AmbiguousVenueOrder):
        step(options)
    venue.positions[ETH] = .2
    options = restart(options, venue, path)
    with pytest.raises(ReconciliationMismatchError, match="reconciliation failed") as raised:
        step(options)
    assert "🔎 对账：失败" in format_live_canary_alert(bingx_error_summary(raised.value))
    assert venue.create_order.call_count == 1
    assert persisted(path)["journal"] is not None
    assert persisted(path)["bars"][1] != LATEST.isoformat()


def test_terminal_partial_fill_uses_actual_quantity_and_average(workspace):
    venue, path, options = workspace
    seed(path)

    def partial(**kwargs):
        row = venue._create_order(**{**kwargs, "amount": kwargs["amount"] * .6})
        row.update(status="canceled", average=101.25)
        venue.equity -= row["filled"] * 1.25
        return row

    venue.create_order.side_effect = partial
    result = step(options)
    fill, = result["new_fills"]
    submitted = venue.create_order.call_args.kwargs["amount"]
    assert fill["qty"] == pytest.approx(submitted * .6)
    assert fill["fill_price"] == 101.25
    assert persisted(path)["engine"]["ledger"]["positions"][SOL]["qty"] == pytest.approx(submitted * .6)
    with closing(StateDB(path)) as db:
        qty, avg = db.conn.execute("SELECT qty, fill_price FROM fills").fetchone()
        assert qty == pytest.approx(submitted * .6)
        assert avg == 101.25
    assert step(options)["bars_processed"] == 0
    assert venue.create_order.call_count == 1


@pytest.mark.parametrize("force_flatten", [False, True])
def test_sub_step_dust_does_not_send_orders_across_two_bars(workspace, monkeypatch, force_flatten):
    venue, path, options = workspace
    seed(path)
    dust = .005
    ledger = PortfolioLedger(250)
    ledger.positions[SOL] = Position(symbol=SOL, qty=dust, avg_entry_price=100)
    ledger.cash_usd -= dust * 100
    venue.positions[SOL] = dust
    with closing(StateDB(path)) as db:
        db.save_engine_state(
            run_id=RUN, updated_utc=LATEST.to_pydatetime(), ledger_state=ledger.to_state_dict(),
            risk_state={}, pending_targets={},
        )
    monkeypatch.setattr(MultiSpeedTSMOMStrategy, "compute_targets", lambda *_: {SOL: 0.})
    if force_flatten:
        (path.parent / "KILL_SWITCH").touch()
    for now in (NOW, NOW + canary.BAR):
        result = step(options, now_utc=now)
        assert result["bars_processed"] == 1 and not result["permanent_halt"]
        assert result["positions"] == [{"symbol": SOL, "qty": dust}]
    venue.create_order.assert_not_called()


@pytest.mark.parametrize("bad_fill", [
    {"filled": .205}, {"average": None, "price": 100}, {"filled": 0.},
], ids=["above-rounded-order", "no-average", "zero-filled-closed"])
def test_inconsistent_fill_stays_pending_without_synthetic_ledger_entry(workspace, bad_fill):
    venue, path, options = workspace
    broker = options["broker"]
    with closing(StateDB(path)) as db:
        broker.state_db = db
        ledger = PortfolioLedger(250)
        venue.create_order.side_effect = lambda **kwargs: {**venue._create_order(**kwargs), **bad_fill}
        order = intent(SOL, .209)
        with pytest.raises(ReconciliationError):
            broker.submit_order(order, ledger, 100)
        assert venue.create_order.call_args.kwargs["amount"] == .2
        assert db.conn.execute("SELECT qty, status FROM orders").fetchone() == (.2, "pending")
        assert ledger.positions == {} and db.count_fills() == 0
        if bad_fill.get("filled") == .205:
            venue.orders[0]["filled"] = .205
            with pytest.raises(PendingVenueOrder, match="conflicts"):
                broker.submit_order(order, ledger, 100)
            assert venue.create_order.call_count == 1


def test_read_backoff_is_bounded_and_only_success_can_trade(workspace, monkeypatch):
    venue, path, options = workspace
    seed(path)
    pause = Mock()
    monkeypatch.setattr("quantcore.execution.bingx_broker.time.sleep", pause)
    real_balance = venue.fetch_balance.side_effect
    baseline = persisted(path)
    # A non-JSON response may surface as an adapter BadResponse.
    venue.fetch_balance.side_effect = [
        ccxt.RateLimitExceeded("429"), ccxt.ExchangeNotAvailable("503"), ccxt.BadResponse("truncated"),
    ]
    with pytest.raises(ccxt.BadResponse):
        step(options)
    assert [row.args[0] for row in pause.call_args_list] == [1, 2]
    assert venue.fetch_balance.call_count == 3 and persisted(path) == baseline
    venue.create_order.assert_not_called()

    pause.reset_mock()
    failures = iter([ccxt.RateLimitExceeded("429"), ccxt.ExchangeNotAvailable("503")])

    def transient_balance():
        if error := next(failures, None):
            raise error
        return real_balance()

    venue.fetch_balance.side_effect = transient_balance
    assert step(options)["bars_processed"] == 1
    assert [row.args[0] for row in pause.call_args_list] == [1, 2]
    assert venue.create_order.call_count == 1


@pytest.mark.parametrize("what", ["nan_equity", "missing_equity", "missing_contracts", "nan_bid", "missing_quote"])
def test_malformed_reads_preserve_existing_account_state(workspace, what):
    venue, path, options = workspace
    seed(path)
    if what == "nan_equity":
        venue.equity = float("nan")
    elif what == "missing_equity":
        venue.fetch_balance.side_effect = lambda: {"info": {"data": {}}}
    elif what == "missing_contracts":
        venue.fetch_positions = lambda: [{"symbol": SOL, "side": "long"}]
    elif what == "nan_bid":
        venue.fetch_tickers = lambda symbols: {symbol: {"bid": float("nan"), "ask": 100, "last": 100}
                                                for symbol in symbols}
    else:
        venue.fetch_tickers = lambda _: {}
    baseline = persisted(path)
    with pytest.raises(ReconciliationError):
        step(options)
    assert persisted(path) == baseline
    venue.create_order.assert_not_called()


@pytest.mark.parametrize(("endpoint", "response", "error"), [
    ("positions", {"code": 0}, "positions response"),
    ("positions", {"data": []}, "positions response"),
    ("positions", {"code": 0, "data": [{"positionAmt": "1"}]}, "venue position mark"),
    ("positions", {"code": 0, "data": [{"positionAmt": "1", "markPrice": "NaN"}]}, "venue position mark"),
    ("openOrders", {"code": 0, "data": {}}, "open orders response"),
])
def test_installed_ccxt_cannot_convert_malformed_success_envelope_to_empty(tmp_path, monkeypatch, endpoint, response, error):
    exchange = ccxt.bingx()
    wire = Mock(return_value=response)
    monkeypatch.setattr(exchange, "fetch", wire)
    monkeypatch.setattr(exchange, "sign", lambda path, *args: {"url": path, "method": "GET", "headers": {}, "body": None})
    with closing(StateDB(tmp_path / "wire.db")) as db:
        broker = BingXBroker(
            state_db=db, run_id=RUN, costs=VenueCostConfig(), live=True, confirm_live=True, exchange=exchange,
        )
        broker._markets = {}
        if endpoint == "positions":
            monkeypatch.setattr(exchange, "fetch_balance", lambda: {"info": {"equity": 250}})
            call = broker.live_account
        else:
            call = broker.open_orders
        with pytest.raises(ReconciliationError, match=error):
            call()
        assert wire.call_count == 1 and wire.call_args.args[1] == "GET"
        assert db.count_fills() == 0


@pytest.mark.parametrize("fault", ["latest_missing", "lagged", "nonfinite_ohlcv", "nonfinite_funding"])
def test_bad_symbol_data_on_cold_start_is_not_persisted(workspace, fault):
    venue, path, options = workspace
    store = canary.ParquetStore(path.parent)
    clean = store.load_ohlcv.return_value
    broken = clean.copy()
    if fault == "latest_missing":
        broken = broken[broken["timestamp"] != LATEST]
    elif fault == "lagged":
        broken = broken[broken["timestamp"] < LATEST]
    elif fault == "nonfinite_ohlcv":
        broken.loc[broken["timestamp"] == LATEST, "high"] = float("inf")
    else:
        store.load_funding.side_effect = lambda _, symbol: (
            pd.DataFrame({"timestamp": [LATEST], "funding_rate": [float("nan")]}) if symbol == SOL else None
        )
    store.load_ohlcv.side_effect = lambda _, symbol, tf: broken if symbol == SOL else clean
    before = persisted(path)
    with pytest.raises(canary.CanaryMarketDataError, match=SOL):
        step(options)
    assert persisted(path) == before
    venue.create_order.assert_not_called()


@pytest.mark.parametrize(("now", "offset"), [(NOW, 61_000), (NOW.floor("4h") + pd.Timedelta(seconds=2), 5000)])
def test_clock_skew_skips_before_preflight_mutations(workspace, now, offset):
    venue, path, options = workspace
    seed(path)
    before = persisted(path)
    venue.load_time_difference.return_value = offset
    feed = Mock()
    with pytest.raises(CanaryClockError):
        step(options, now_utc=now, feed=feed)
    feed.sync_ohlcv.assert_not_called()
    venue.set_leverage.assert_not_called()
    venue.create_order.assert_not_called()
    assert persisted(path) == before and not before["engine"]["risk"].get("permanent_halt")


@pytest.mark.parametrize("durable_fill", [False, True], ids=["crash-before-local-fill", "crash-after-local-fill"])
def test_three_leg_crash_restart_preserves_wal_and_never_resends_first_leg(workspace, monkeypatch, durable_fill):
    venue, path, options = workspace
    seed(path)
    monkeypatch.setattr(MultiSpeedTSMOMStrategy, "compute_targets", lambda *_: {
        "BTC/USDT:USDT": .2, ETH: .2, SOL: .2,
    })
    original = StateDB.record_fill
    planned = []
    evaluate = canary.CanaryRiskManager.evaluate

    def record_plan(manager, **kwargs):
        decision = evaluate(manager, **kwargs)
        planned.extend(intent.symbol for intent in decision.orders)
        return decision

    def crash(db, fill, **kwargs):
        if durable_fill:
            original(db, fill, **kwargs)
        raise RuntimeError("injected first-leg process interruption")

    before = persisted(path)
    with monkeypatch.context() as interrupted:
        interrupted.setattr(StateDB, "record_fill", crash)
        interrupted.setattr(canary.CanaryRiskManager, "evaluate", record_plan)
        with pytest.raises(RuntimeError, match="first-leg"):
            step(options)
    crashed = persisted(path)
    assert set(planned) == {"BTC/USDT:USDT", ETH, SOL}
    assert len(venue.orders) == 1 and len(crashed["orders"]) == 1
    assert crashed["fills"] == int(durable_fill) and crashed["bars"] == before["bars"]
    assert crashed["journal"]["kind"] == "bar"
    options = restart(options, venue, path)
    summary = step(options)
    assert summary["recovered_interrupted_batch"] and summary["halted"] and not summary["permanent_halt"]
    assert step(options)["bars_processed"] == 0
    assert venue.create_order.call_count == 1
    with closing(StateDB(path)) as db:
        assert db.conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert db.conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert db.conn.execute("SELECT COUNT(*) FROM snapshots").fetchone() == (1,)
        assert db.count_fills() == 1 and canary.CanaryJournal(db, RUN).read() is None


def test_failed_fill_status_update_rolls_back_fill_before_connection_closes(workspace):
    venue, path, options = workspace
    broker = options["broker"]
    with closing(StateDB(path)) as db:
        broker.state_db = db
        db.conn.execute("""
            CREATE TEMP TRIGGER reject_status BEFORE UPDATE OF status ON orders
            BEGIN SELECT RAISE(ABORT, 'injected status write failure'); END
        """)
        order = intent(SOL, .2)
        with pytest.raises(sqlite3.IntegrityError, match="status write failure"):
            broker.submit_order(order, PortfolioLedger(250), 100)
        assert db.count_fills() == 0
        assert db.get_order_status(order.client_order_id) == "pending"
        assert db.conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    assert venue.create_order.call_count == 1



def test_strict_ccxt_reads_accept_valid_empty_and_populated_envelopes(tmp_path, monkeypatch):
    exchange = ccxt.bingx()
    wire = Mock()
    monkeypatch.setattr(exchange, "fetch", wire)
    monkeypatch.setattr(exchange, "sign", lambda path, *args: {"url": path, "method": "GET", "headers": {}, "body": None})
    monkeypatch.setattr(exchange, "fetch_balance", lambda: {"info": {"equity": "250"}})
    exchange.set_markets([{
        "id": "SOL-USDT", "symbol": SOL, "base": "SOL", "quote": "USDT", "settle": "USDT",
        "type": "swap", "swap": True, "spot": False, "linear": True, "inverse": False,
        "contract": True, "contractSize": 1, "precision": {"amount": .01},
        "limits": {"amount": {"min": .01}, "cost": {"min": 2}},
    }])
    wire.side_effect = [
        {"code": 0, "data": []},
        {"code": 0, "data": [{
            "symbol": "SOL-USDT", "positionSide": "SHORT", "positionAmt": ".06", "markPrice": "100",
        }]},
        {"code": 0, "data": {"orders": []}},
    ]
    with closing(StateDB(tmp_path / "wire.db")) as db:
        broker = BingXBroker(
            state_db=db, run_id=RUN, costs=VenueCostConfig(), live=True, confirm_live=True, exchange=exchange,
        )
        assert broker.live_account() == (250., {})
        assert broker.live_account() == (250., {SOL: -.06})
        assert broker.open_orders() == []
    assert [call.args[1] for call in wire.call_args_list] == ["GET", "GET", "GET"]



def test_ccxt_inferred_full_quantity_is_not_execution_evidence(tmp_path, monkeypatch):
    exchange = ccxt.bingx()
    market = {
        "id": "SOL-USDT", "symbol": SOL, "base": "SOL", "quote": "USDT", "settle": "USDT",
        "type": "swap", "swap": True, "spot": False, "linear": True, "inverse": False,
        "contract": True, "contractSize": 1, "precision": {"amount": .01},
        "limits": {"amount": {"min": .01}, "cost": {"min": 2}},
    }
    exchange.set_markets([market])
    payload = {"orderId": "1", "symbol": "SOL-USDT", "positionSide": "BOTH",
               "side": "BUY", "type": "MARKET", "status": "FILLED", "origQty": ".2", "avgPrice": "101"}
    original = intent(SOL, .2)
    payload["clientOrderId"] = original.client_order_id
    inferred = exchange.parse_order(payload, exchange.market(SOL))
    actual = exchange.parse_order({**payload, "executedQty": ".12"}, exchange.market(SOL))
    assert inferred["filled"] == .2
    write = Mock(return_value=inferred)
    monkeypatch.setattr(exchange, "create_order", write)
    monkeypatch.setattr(exchange, "set_leverage", Mock())
    with closing(StateDB(tmp_path / "filled.db")) as db:
        broker = BingXBroker(
            state_db=db, run_id=RUN, costs=VenueCostConfig(), live=True, confirm_live=True, exchange=exchange,
        )
        lookup = Mock(side_effect=[inferred, actual])
        monkeypatch.setattr(broker, "_lookup_order", lookup)
        ledger = PortfolioLedger(250)
        with pytest.raises(PendingVenueOrder, match="confirmed filled quantity"):
            broker.submit_order(original, ledger, 100)
        assert ledger.positions == {} and db.count_fills() == 0
        assert db.get_order_status(original.client_order_id) == "pending"
        fill = broker.submit_order(original, ledger, 100)
        assert (fill.qty, fill.fill_price) == (.12, 101)
        assert db.count_fills() == 1
        assert write.call_count == 1 and lookup.call_count == 2
