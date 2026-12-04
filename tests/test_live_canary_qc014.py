from dataclasses import asdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import ccxt
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderIntent, OrderSide, Position, VenueCostConfig
from quantcore.execution.base import ReconciliationError
from quantcore.execution.bingx_broker import AmbiguousVenueOrder, BingXBroker, PendingVenueOrder
from quantcore.ops import cli, live_canary as canary
from quantcore.ops.alerts import format_live_canary_alert
from quantcore.ops.state_db import StateDB
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy

ROOT = Path(__file__).resolve().parents[1]
UNIVERSE = ROOT / "configs/universe.yaml"
CONFIG = ROOT / "configs/live_canary_tsmom.yaml"
SOL, ETH = "SOL/USDT:USDT", "ETH/USDT:USDT"
RUN = "live_canary_tsmom_multispeed"
NOW = pd.Timestamp("2026-11-29T12:06:00Z")
LATEST = NOW.floor("4h") - canary.BAR


class Exchange:
    precisionMode = ccxt.TICK_SIZE
    has = {}

    def __init__(self, symbols):
        self.markets = {
            symbol: {"contractSize": 1, "precision": {"amount": 0.01},
                     "limits": {"amount": {"min": 0.01}, "cost": {"min": 16.54 if symbol == ETH else 2}}}
            for symbol in symbols
        }
        self.equity = 250.0
        self.withdrawals = False
        self.orders = []
        self.positions = {}
        self.fail_after_fill = False
        self.visible_orders = True
        self.load_time_difference = Mock(return_value=0)
        self.set_position_mode = Mock()
        self.set_margin_mode = Mock()
        self.set_leverage = Mock()
        self.fetch_position_mode = Mock(return_value={"hedged": False})
        self.fetch_margin_mode = Mock(return_value={"marginMode": "cross"})
        self.create_order = Mock(side_effect=self._create_order)
        self.fetch_balance = Mock(side_effect=lambda: {"info": {"data": {"balance": {"equity": self.equity}}}})
        self.fetch_open_orders = Mock(return_value=[])
        self.fetch_orders = Mock(side_effect=lambda s, limit: [o for o in self.orders if o["symbol"] == s]
                                 if self.visible_orders else [])

    def load_markets(self):
        return self.markets

    def account_v1_private_get_account_apipermissions(self):
        return {"data": {"enableWithdrawals": self.withdrawals}}

    def fetch_positions(self):
        return [
            {"symbol": symbol, "contracts": abs(qty), "side": "long" if qty > 0 else "short", "contractSize": 1}
            for symbol, qty in self.positions.items() if abs(qty) > 1e-12
        ]

    def fetch_tickers(self, symbols):
        return {symbol: {"bid": 99.99, "ask": 100.01, "last": 100.0} for symbol in symbols}

    def _create_order(self, *, symbol, type, side, amount, params):
        qty = amount if side == "buy" else -amount
        held = self.positions.get(symbol, 0.0)
        if params.get("reduceOnly"):
            assert qty * held < 0 and abs(qty) <= abs(held) + 1e-12
        fee = amount * 100 * 0.0005
        self.positions[symbol] = held + qty
        self.equity -= fee
        row = {"id": str(len(self.orders) + 1), "clientOrderId": params["clientOrderId"], "status": "closed",
               "filled": amount, "average": 100, "fee": {"cost": fee, "currency": "USDT"},
               "symbol": symbol, "side": side}
        self.orders.append(row)
        if self.fail_after_fill:
            raise ConnectionError("injected disconnection")
        return row


def intent(symbol, quantity, side="buy", reason="rebalance", client_id=None):
    return OrderIntent(
        client_order_id=client_id or f"{symbol}-{side}", timestamp=LATEST.to_pydatetime(), symbol=symbol,
        side=side, qty=quantity, decision_price=100, reason=reason,
    )


@pytest.fixture
def adapter(tmp_path):
    database = StateDB(tmp_path / "adapter.db")
    exchange = Exchange([SOL, ETH])
    broker = BingXBroker(state_db=database, run_id=RUN, costs=VenueCostConfig(),
                         live=True, confirm_live=True, exchange=exchange)
    try:
        yield broker, exchange
    finally:
        database.close()


def test_round_down_and_dynamic_minimum_and_reduce_only(adapter):
    broker, venue = adapter
    ledger = PortfolioLedger(250)
    assert broker._round_amount_down(SOL, 0.089999999) == 0.08
    assert broker._round_amount_down(SOL, 0.08) == 0.08
    assert broker.compute_dynamic_min_notionals([SOL, ETH], {SOL: 100, ETH: 100}) == {SOL: 7, ETH: 18.194}
    assert broker.submit_order(intent(SOL, 0.08), ledger, 100).qty == 0.08
    assert broker.submit_order(intent(ETH, 0.12), ledger, 100) is None
    assert venue.create_order.call_count == 1
    assert broker.submit_order(intent(SOL, 0.2, "sell", "emergency_flatten"), ledger, 100).qty == 0.08
    sent = venue.create_order.call_args.kwargs
    assert sent["params"]["reduceOnly"] is True and sent["params"]["positionSide"] == "BOTH"
    assert ledger.positions == {}


@pytest.mark.parametrize("condition,value,error", [
    ("withdrawals", True, PermissionError), ("withdrawals", None, PermissionError),
    ("equity", 149, ValueError), ("equity", 351, ValueError),
])
def test_preflight_blocks_unsafe_permissions_and_capital(adapter, condition, value, error):
    broker, venue = adapter
    setattr(venue, condition, value)
    with pytest.raises(error):
        broker.preflight_live_account([SOL, ETH])
    venue.set_position_mode.assert_not_called()
    venue.create_order.assert_not_called()


def test_preflight_leverage_failure_is_not_swallowed_and_dry_preflight_has_no_io(adapter):
    broker, venue = adapter
    venue.set_leverage.side_effect = ccxt.BadRequest("mock leverage limit")
    with pytest.raises(ccxt.BadRequest):
        broker.preflight_live_account([SOL, ETH])
    assert venue.set_leverage.call_args.args == (2, SOL, {"side": "BOTH"})
    venue.create_order.assert_not_called()
    venue.fetch_balance.reset_mock()
    venue.load_time_difference.reset_mock()
    dry = BingXBroker(state_db=broker.state_db, run_id=RUN, costs=VenueCostConfig(), exchange=venue)
    assert dry.preflight_live_account([SOL])["dry_run"]
    venue.fetch_balance.assert_not_called()
    venue.load_time_difference.assert_not_called()


@pytest.mark.parametrize("explicit_equity", [True, False])
def test_reconciliation_uses_swap_equity_with_unrealized_pnl(adapter, explicit_equity):
    broker, venue = adapter
    ledger = PortfolioLedger(250)
    ledger.positions[SOL] = Position(symbol=SOL, qty=1, avg_entry_price=100)
    ledger.cash_usd = 150
    venue.positions[SOL] = 1
    if explicit_equity:
        venue.fetch_balance.side_effect = None
        venue.fetch_balance.return_value = {"total": {"USDT": 250}, "info": {"data": {"balance": {"equity": 260}}}}
    else:
        venue.fetch_balance.side_effect = None
        venue.fetch_balance.return_value = {"total": {"USDT": 250}, "info": {}}
        venue.fetch_positions = lambda: [{"symbol": SOL, "side": "long", "contracts": 1,
                                          "contractSize": 1, "unrealizedPnl": 10}]
    result = broker.reconcile(ledger, {SOL: 110})
    assert result.ok and result.venue_equity_usd == 260
    ledger.positions[SOL].qty = 0.999
    with pytest.raises(ReconciliationError, match="positions"):
        broker.reconcile(ledger, {SOL: 110})
    venue.create_order.assert_not_called()


def test_pending_order_resolves_from_history_and_unknown_pending_never_resends(adapter, monkeypatch):
    broker, venue = adapter
    monkeypatch.setattr("quantcore.execution.bingx_broker.time.sleep", lambda delay: None)
    ledger = PortfolioLedger(250)
    order = intent(SOL, 0.2)
    venue.fail_after_fill = True
    with pytest.raises(AmbiguousVenueOrder):
        broker.submit_order(order, ledger, 100)
    venue.visible_orders = False
    with pytest.raises(PendingVenueOrder):
        broker.submit_order(order, ledger, 100)
    assert venue.create_order.call_count == 1
    venue.visible_orders = True
    actual = venue.orders[0].copy()
    actual.pop("clientOrderId")
    actual["clientOrderID"] = order.client_order_id
    venue.fetch_orders.side_effect = [ccxt.RequestTimeout("mock"), [actual]]
    fill = broker.submit_order(order, ledger, 100)
    assert fill.qty == 0.2 and fill.reason.endswith("_recovered")
    assert venue.create_order.call_count == 1 and venue.fetch_open_orders.call_count == 2


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    settings["db_path"] = str(tmp_path / "quantcore_live.db")
    settings["report_path"] = str(tmp_path / "live_canary_report.md")
    cfg = tmp_path / "canary.yaml"
    cfg.write_text(yaml.safe_dump(settings), encoding="utf-8")
    paper = tmp_path / "paper.db"
    # Verification should not open or alter the project's paper DB.
    paper.write_bytes(b"synthetic paper database sentinel")
    symbols = yaml.safe_load(UNIVERSE.read_text(encoding="utf-8"))["top12_swap"]
    venue = Exchange(symbols)
    db_path = Path(settings["db_path"])
    db = StateDB(db_path)
    adapter = BingXBroker(state_db=db, run_id=RUN, costs=VenueCostConfig(),
                          live=True, confirm_live=True, exchange=venue)
    db.close()
    candles = pd.DataFrame({
        "timestamp": pd.date_range(LATEST - 362 * canary.BAR, LATEST + canary.BAR, freq="4h"),
        "open": 100.0, "close": 100.0, "high": 101.0, "low": 99.0, "volume": 10_000.0,
    })
    store = Mock()
    store.load_ohlcv.return_value = candles
    store.load_funding.return_value = None
    monkeypatch.setattr(canary, "ParquetStore", lambda path: store)
    monkeypatch.setattr(MultiSpeedTSMOMStrategy, "compute_targets", lambda self, history, ts: {SOL: 0.3})
    parameters = dict(live=True, confirm_live=True, config_path=cfg, universe_path=UNIVERSE,
                      paper_db_path=paper, now_utc=NOW, broker=adapter)
    yield venue, db_path, parameters
    assert paper.read_bytes() == b"synthetic paper database sentinel"


def seed(db_path, *, holding=False, old_bar=True):
    db = StateDB(db_path)
    try:
        ledger = PortfolioLedger(250)
        if holding:
            ledger.positions[SOL] = Position(symbol=SOL, qty=0.5, avg_entry_price=100)
            ledger.cash_usd = 200.0
        db.save_engine_state(
            run_id=RUN, updated_utc=datetime.now(timezone.utc), ledger_state=ledger.to_state_dict(),
            risk_state={}, pending_targets={SOL: 0.3},
        )
        if old_bar:
            ts = (LATEST - 5 * canary.BAR).to_pydatetime()
            db.mark_bar_processed(RUN, ts, datetime.now(timezone.utc))
    finally:
        db.close()


def test_live_only_steps_latest_closed_bar_and_is_idempotent(workspace):
    venue, db_path, options = workspace
    seed(db_path)
    feed = Mock()
    first = canary.run_live_canary_step(**options, feed=feed)
    again = canary.run_live_canary_step(**options, feed=feed)
    assert first["bars_processed"] == 1 and again["bars_processed"] == 0
    assert venue.create_order.call_count == 1
    assert first["live_vs_paper_gap"] is None
    report = (options["config_path"].parent / "live_canary_report.md").read_text(encoding="utf-8")
    assert "容差 $" in report
    db = StateDB(db_path)
    try:
        rows = db.conn.execute("SELECT bar_ts FROM processed_bars ORDER BY bar_ts").fetchall()
        assert rows == [((LATEST - 5 * canary.BAR).isoformat(),), (LATEST.isoformat(),)]
    finally:
        db.close()


def test_cold_run_rejects_unknown_positions_before_account_mutation(workspace):
    venue, _, options = workspace
    venue.positions[SOL] = 1.0
    with pytest.raises(ReconciliationError, match="unmanaged positions"):
        canary.run_live_canary_step(**options, feed=Mock())
    venue.set_position_mode.assert_not_called()
    venue.create_order.assert_not_called()


def test_interrupted_live_bar_recovers_fill_without_retransmission(workspace):
    venue, db_path, options = workspace
    seed(db_path)
    venue.fail_after_fill = True
    with pytest.raises(AmbiguousVenueOrder):
        canary.run_live_canary_step(**options, feed=Mock())
    recovered = canary.run_live_canary_step(**options, feed=Mock())
    assert recovered["recovered_interrupted_batch"] and recovered["bars_processed"] == 0
    assert venue.create_order.call_count == 1
    assert recovered["new_fills"][0]["reason"].endswith("_recovered")


@pytest.mark.parametrize("emergency", [False, True])
def test_kill_switch_and_emergency_send_only_reduce_only(workspace, emergency):
    venue, db_path, options = workspace
    seed(db_path, holding=True)
    venue.positions[SOL] = 0.5
    if emergency:
        result = canary.emergency_flatten_canary(**options)
        assert result["flatten_complete"] and result["permanent_halt"]
    else:
        Path("KILL_SWITCH").touch()
        result = canary.run_live_canary_step(**options, feed=Mock())
        assert result["kill_switch_active"]
    assert not result["positions"]
    assert venue.create_order.call_count == 1
    call = venue.create_order.call_args.kwargs
    assert call["params"]["reduceOnly"] is True and call["side"] == "sell"


def test_cli_double_confirmation_and_chinese_cards(monkeypatch):
    mocks = [Mock(), Mock()]
    monkeypatch.setattr(cli, "run_live_canary_step", mocks[0])
    monkeypatch.setattr(cli, "emergency_flatten_canary", mocks[1])
    for command, function in zip(("live-step", "emergency-flatten"), mocks):
        result = CliRunner().invoke(cli.app, [command, "--live"])
        assert result.exit_code == 2 and "拒绝实盘" in result.output
        function.assert_not_called()
    card = {
        "timestamp_utc": LATEST.isoformat(), "equity_usd": 251.0, "total_return_pct": 0.4,
        "drawdown_pct": 0.02, "positions": [{"symbol": SOL, "qty": -1}], "reconciliation": {"ok": True},
        "live_vs_paper_gap": {"return_gap_pp": 0.1, "avg_shortfall_gap_bps": -0.2},
    }
    rehearsal = format_live_canary_alert(card)
    live = format_live_canary_alert({**card, "dry_run": False})
    assert rehearsal.startswith("🧪 Canary 演练") and live.startswith("📈📈📈 Canary 实盘")
    assert all(text in live for text in ("空 SOL", "对账：正常", "-0.20 bps", "回撤：2.00%（首根）"))


def test_preflight_changes_unverified_modes_and_verifies_the_result(adapter):
    broker, venue = adapter
    venue.fetch_position_mode.side_effect = [{"hedged": True}, {"hedged": False}]
    venue.fetch_margin_mode.side_effect = [{"marginMode": "isolated"}, {"marginMode": "cross"}]
    result = broker.preflight_live_account([SOL])
    assert result["ok"] and result["venue_equity_usd"] == 250
    venue.set_position_mode.assert_called_once_with(False)
    venue.set_margin_mode.assert_called_once_with("cross", SOL)
    venue.create_order.assert_not_called()


def test_unconfirmed_live_ack_never_creates_a_synthetic_fill(adapter):
    broker, venue = adapter
    ledger = PortfolioLedger(250)
    venue.create_order.side_effect = None
    venue.create_order.return_value = {"id": "ack-only", "status": "open", "filled": 0}
    order = intent(SOL, 0.2)
    with pytest.raises(PendingVenueOrder):
        broker.submit_order(order, ledger, 100)
    with pytest.raises(PendingVenueOrder):
        broker.submit_order(order, ledger, 100)
    assert broker.state_db.get_order_status(order.client_order_id) == "pending"
    assert not ledger.fills and not ledger.positions
    venue.create_order.assert_called_once()


def test_paper_gap_uses_identical_start_and_end_and_preserves_database(tmp_path):
    live_path = tmp_path / "live.db"
    paper_path = tmp_path / "paper.db"
    start = LATEST - canary.BAR
    paper = StateDB(paper_path)
    live = StateDB(live_path)
    try:
        paper_ledger, live_ledger = PortfolioLedger(300), PortfolioLedger(250)
        paper.record_snapshot(canary.PAPER_RUN, paper_ledger.mark_to_market(start.to_pydatetime(), {}, halted=False))
        live.record_snapshot(RUN, live_ledger.mark_to_market(start.to_pydatetime(), {}, halted=False))
        paper_ledger.cash_usd = 306
        live_ledger.cash_usd = 260
        paper.record_snapshot(canary.PAPER_RUN, paper_ledger.mark_to_market(LATEST.to_pydatetime(), {}, halted=False))
        live.record_snapshot(RUN, live_ledger.mark_to_market(LATEST.to_pydatetime(), {}, halted=False))
        paper.close()
        before = paper_path.read_bytes()
        gap = canary._paper_gap(paper_path, live, RUN, LATEST)
        assert gap["return_gap_pp"] == pytest.approx(2)
        assert gap["window_start_bar_utc"] == start.isoformat()
        assert gap["avg_shortfall_gap_bps"] is None
        assert paper_path.read_bytes() == before
    finally:
        live.close()


def test_dry_and_real_modes_cannot_share_a_live_client_or_race(workspace):
    venue, db_path, options = workspace
    with pytest.raises(ValueError, match="does not match"):
        canary.run_live_canary_step(**{**options, "live": False, "confirm_live": True}, preflight_only=True)
    with canary._writer_lock(db_path.resolve()):
        with pytest.raises(RuntimeError, match="already running"):
            canary.emergency_flatten_canary(**options)
    venue.create_order.assert_not_called()
    venue.fetch_balance.assert_not_called()


def test_default_step_uses_a_separate_dry_run_account_and_no_private_calls(workspace):
    venue, path, kwargs = workspace
    db = StateDB(path)
    try:
        dry = BingXBroker(state_db=db, run_id=RUN, costs=VenueCostConfig(), exchange=venue)
    finally:
        db.close()
    options = {key: value for key, value in kwargs.items() if key not in {"live", "confirm_live", "broker"}}
    summary = canary.run_live_canary_step(**options, broker=dry, feed=Mock())
    assert summary["dry_run"] and summary["run_id"].endswith("_dry_run")
    assert summary["bars_processed"] == 1
    venue.fetch_balance.assert_not_called()
    venue.fetch_orders.assert_not_called()
    venue.create_order.assert_not_called()
    venue.set_leverage.assert_not_called()
    db = StateDB(path)
    try:
        assert db.load_engine_state(RUN) is None
        assert db.load_engine_state(RUN + "_dry_run") is not None
    finally:
        db.close()


def test_running_account_below_floor_flattens_before_sync_and_persists_halt(workspace):
    venue, path, options = workspace
    seed(path, holding=True)
    venue.positions[SOL] = 0.5
    venue.equity = 140
    feed = Mock()
    summary = canary.run_live_canary_step(**options, feed=feed)
    assert summary["capital_floor_triggered"] and summary["flatten_complete"]
    assert summary["permanent_halt"] and not summary["positions"]
    assert "资金下限触发" in format_live_canary_alert(summary)
    assert venue.create_order.call_args.kwargs["params"]["reduceOnly"]
    venue.set_leverage.assert_not_called()
    feed.sync_ohlcv.assert_not_called()
    with closing(StateDB(path)) as db:
        risk_state = db.load_engine_state(RUN)["risk"]
    assert risk_state["permanent_halt"] and risk_state["halted"]
    assert risk_state["halt_reason"] == canary.FLOOR_HALT_REASON


@pytest.mark.parametrize("equity", [140, 400])
def test_cold_account_capital_fuse_still_blocks_both_ends(workspace, equity):
    venue, _, options = workspace
    venue.equity = equity
    with pytest.raises(ValueError, match="outside"):
        canary.run_live_canary_step(**options, feed=Mock())
    venue.create_order.assert_not_called()
    venue.set_leverage.assert_not_called()


def test_running_above_cap_reconciles_topup_and_limits_new_target(workspace, monkeypatch):
    venue, path, options = workspace
    seed(path)
    venue.equity = 420.0
    monkeypatch.setattr(MultiSpeedTSMOMStrategy, "compute_targets", lambda self, history, ts: {SOL: 1.0})
    summary = canary.run_live_canary_step(**options, feed=Mock())
    assert summary["capital_cap_active"] and summary["sizing_equity_cap_usd"] == 350
    assert summary["capital_cash_adjustment_usd"] == pytest.approx(170)
    assert summary["bars_processed"] == 1 and venue.create_order.call_count == 1
    # Frozen 40% per-asset limit applies to 350 USD sizing equity, not 420 USD.
    assert 0 < venue.create_order.call_args.kwargs["amount"] * 100 <= 140
    assert "资金上限启用" in format_live_canary_alert(summary)


@pytest.mark.parametrize("equity", [50, 500, 10000])
def test_emergency_flatten_ignores_capital_fuses(workspace, equity):
    venue, path, options = workspace
    seed(path, holding=True)
    venue.positions[SOL] = 0.5
    venue.equity = equity
    result = canary.emergency_flatten_canary(**options)
    assert result["flatten_complete"] and result["permanent_halt"]
    assert venue.create_order.call_args.kwargs["params"]["reduceOnly"]
    venue.set_leverage.assert_not_called()


def test_normal_live_step_executes_current_closed_signal_not_old_saved_target(workspace, monkeypatch):
    venue, path, options = workspace
    seed(path, old_bar=False)
    calls = []

    def newest(self, history, timestamp):
        calls.append(timestamp)
        assert all(len(frame) == 362 and frame.index.max() == LATEST for frame in history.values())
        return {SOL: -0.3}

    monkeypatch.setattr(MultiSpeedTSMOMStrategy, "compute_targets", newest)
    result = canary.run_live_canary_step(**options, feed=Mock())
    assert calls and all(timestamp == LATEST for timestamp in calls)
    assert result["signal_execution_mode"] == "immediate_post_close"
    # Seeded prior target was long, actual order follows the newest closed signal.
    assert venue.create_order.call_args.kwargs["side"] == "sell"


@pytest.mark.parametrize("peak,hard", [(350, False), (500, True)])
def test_canary_soft_and_hard_drawdown_still_reduce_positions(workspace, peak, hard):
    venue, path, options = workspace
    seed(path, holding=True)
    venue.positions[SOL] = 0.5
    with closing(StateDB(path)) as db:
        saved = db.load_engine_state(RUN)
        saved["ledger"]["peak_equity_usd"] = peak
        db.save_engine_state(
            run_id=RUN, updated_utc=LATEST.to_pydatetime(), ledger_state=saved["ledger"],
            risk_state=saved["risk"], pending_targets=saved["pending_targets"],
        )
    summary = canary.run_live_canary_step(**options, feed=Mock())
    assert summary["halted"] and summary["permanent_halt"] is hard
    assert not summary["positions"]
    assert venue.create_order.call_args.kwargs["params"]["reduceOnly"]


def test_paper_gap_reads_uncheckpointed_wal_without_writing_paper(tmp_path):
    paper_path, live_path = tmp_path / "paper.db", tmp_path / "live.db"
    start = LATEST - canary.BAR
    with closing(StateDB(paper_path)) as paper, closing(StateDB(live_path)) as live:
        paper.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        paper.conn.execute("PRAGMA wal_autocheckpoint=0")
        initial_db_bytes = paper_path.read_bytes()
        for database, account, capital, final in ((paper, canary.PAPER_RUN, 300, 306), (live, RUN, 250, 260)):
            ledger = PortfolioLedger(capital)
            database.record_snapshot(account, ledger.mark_to_market(start.to_pydatetime(), {}, halted=False))
            ledger.cash_usd = final
            database.record_snapshot(account, ledger.mark_to_market(LATEST.to_pydatetime(), {}, halted=False))
        assert paper_path.with_name(paper_path.name + "-wal").stat().st_size > 0
        assert paper_path.read_bytes() == initial_db_bytes
        gap = canary._paper_gap(paper_path, live, RUN, LATEST)
        assert gap["return_gap_pp"] == pytest.approx(2)
        assert paper_path.read_bytes() == initial_db_bytes


def test_full_flatten_rounds_float_noise_but_not_a_genuinely_off_step_quantity(adapter):
    import math

    broker, venue = adapter
    ledger = PortfolioLedger(250)
    local = math.nextafter(0.03, 0)
    ledger.positions[SOL] = Position(symbol=SOL, qty=local, avg_entry_price=100)
    venue.positions[SOL] = 0.03
    broker.live_account()
    assert broker._round_amount_down(SOL, local) == 0.02
    assert broker._round_full_flatten(SOL, 0.027) == 0.02
    assert broker.submit_order(intent(SOL, local, "sell", "emergency_flatten"), ledger, 100).qty == 0.03
    assert venue.create_order.call_args.kwargs["params"]["reduceOnly"]
    assert venue.positions[SOL] == 0
    assert not ledger.positions


@pytest.mark.parametrize("command", ["live-step", "emergency-flatten"])
def test_canary_notify_can_use_telegram_only_env_fallback(command, monkeypatch):
    import httpx

    from quantcore.ops import alerts

    for name in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(name, raising=False)
    loader = Mock(return_value={"TELEGRAM_BOT_TOKEN": "123:test-telegram", "TELEGRAM_CHAT_ID": "42"})
    transport = Mock(return_value=httpx.Response(200, request=httpx.Request("POST", "https://example.invalid"),
                                                 json={"ok": True}))
    monkeypatch.setattr(alerts, "load_dotenv_file", loader)
    monkeypatch.setattr(alerts.httpx, "post", transport)
    monkeypatch.setattr(cli, "run_live_canary_step", lambda **kwargs: {"bars_processed": 1, "dry_run": True})
    monkeypatch.setattr(cli, "emergency_flatten_canary", lambda **kwargs: {"emergency": True, "dry_run": True})
    cli_result = CliRunner().invoke(cli.app, [command, "--notify"])
    assert cli_result.exit_code == 0, cli_result.output
    loader.assert_called_once_with(Path(".env"), allowed_keys={"TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"})
    assert transport.call_args.kwargs["json"]["chat_id"] == "42"
    assert "123:test-telegram" not in cli_result.output


def test_canary_preflight_help_discloses_account_mode_changes():
    result = CliRunner().invoke(cli.app, ["live-step", "--help"])
    assert result.exit_code == 0, result.output
    assert "2x" in result.output
    assert "不下单" in result.output or "Places no orders" in result.output


def test_reconciliation_discloses_effective_tolerance(adapter):
    broker, venue = adapter
    venue.equity = 253
    ledger = PortfolioLedger(250)

    with pytest.raises(ReconciliationError, match=r"effective tolerance 2\.00 USD"):
        broker.reconcile(ledger, {}, tolerance_usd=2, tolerance_pct=0)

    report = broker.reconcile(ledger, {}, tolerance_usd=2, tolerance_pct=0.015)
    assert report.effective_tolerance_usd == 3.75
    summary = {"timestamp_utc": NOW.isoformat(), "dry_run": False, "reconciliation": asdict(report)}
    assert "对账：正常（差额 $3.00 / 容差 $3.75）" in format_live_canary_alert(summary)


def test_real_bingx_numeric_permissions_whitelist_accepts_read_perp_only_and_rejects_extra():
    from quantcore.ops.live_runner import _key_permissions

    good = Mock()
    good.account_v1_private_get_account_apipermissions.return_value = {
        "permissions": [2, 3], "ipAddresses": ["203.0.113.10"], "note": "canary",
    }
    good.account_v1_private_get_account_apirestrictions.return_value = {
        "ipRestrict": True, "permitsUniversalTransfer": False,
        "enableReading": True, "enableFutures": True, "enableSpotAndMarginTrading": False,
    }
    parsed = _key_permissions(good)
    assert parsed["enableWithdrawals"] is False
    assert parsed["enableFutures"] is True
    assert parsed["permissions"] == [2, 3]
    assert "apiKey" not in parsed

    bad_extra = Mock()
    bad_extra.account_v1_private_get_account_apipermissions.return_value = {"permissions": [2, 3, 5]}
    bad_extra.account_v1_private_get_account_apirestrictions.return_value = {
        "ipRestrict": True, "permitsUniversalTransfer": False,
        "enableReading": True, "enableFutures": True, "enableSpotAndMarginTrading": False,
    }
    assert _key_permissions(bad_extra)["enableWithdrawals"] is not False

    bad_transfer = Mock()
    bad_transfer.account_v1_private_get_account_apipermissions.return_value = {"permissions": [2, 3]}
    bad_transfer.account_v1_private_get_account_apirestrictions.return_value = {
        "ipRestrict": True, "permitsUniversalTransfer": True,
        "enableReading": True, "enableFutures": True, "enableSpotAndMarginTrading": False,
    }
    assert _key_permissions(bad_transfer)["enableWithdrawals"] is not False
