from unittest.mock import Mock, call

import ccxt
import pandas as pd
import pytest

from quantcore.analytics.metrics import append_trial_registry, oos_trial_summary
from quantcore.data.bingx_feed import BingXFeed
from quantcore.data.store import ParquetStore
from quantcore.ops import live_runner
from quantcore.ops.state_db import StateDB


def test_read_only_account_report_uses_mock_clients(monkeypatch):
    monkeypatch.setattr(live_runner, "load_dotenv_file", lambda path: {
        "BINGX_API_KEY": "synthetic-key", "BINGX_API_SECRET": "synthetic-secret",
    })
    monkeypatch.delenv("BINGX_API_KEY", raising=False)
    monkeypatch.delenv("BINGX_API_SECRET", raising=False)
    spot, swap = Mock(), Mock()
    spot.has = {"fetchTradingFees": True}
    spot.load_time_difference.side_effect = ccxt.RequestTimeout("synthetic-time-url")
    spot.fetch_balance.side_effect = ccxt.BadRequest(
        'https://example.invalid/?signature=synthetic-signature bingx '
        '{"code":109400,"msg":"synthetic-key synthetic-secret"}'
    )
    spot.fetch_trading_fees.return_value = {
        symbol: {"maker": 0.001, "taker": 0.002}
        for symbol in ("BTC/USDT", "ETH/USDT", "SOL/USDT")
    }
    swap.has = {}
    swap.fetch_balance.return_value = {"total": {"USDT": 120.0, "BTC": 0}}
    swap.fetch_positions.return_value = [
        {"symbol": "BTC/USDT:USDT", "side": "long", "contracts": 2, "notional": 120.0},
        {"symbol": "ETH/USDT:USDT", "contracts": 0},
    ]
    swap.load_markets.return_value = {"BTC/USDT:USDT": {"active": True}}
    swap.account_v1_private_get_account_apipermissions.return_value = {
        "data": {"enableWithdrawals": True, "apiKey": "synthetic-key"},
    }
    factory = Mock(side_effect=[spot, swap])
    monkeypatch.setattr(live_runner.ccxt, "bingx", factory)

    result = live_runner.check_bingx_account_readonly()
    assert result["spot"]["errors"] == {"balances": {"error_type": "BadRequest", "bingx_code": 109400}}
    assert result["spot"]["time_sync"] == {"ok": False, "error_type": "RequestTimeout"}
    assert result["swap"]["time_sync"] == {"ok": True}
    assert result["spot"]["fees"]["source"] == "account"
    assert result["swap"]["fees"]["source"] == "configured_fallback"
    assert result["swap"]["nonzero_balances"] == {"USDT": 120.0}
    assert result["swap"]["open_positions"][0]["contracts"] == 2
    assert result["swap"]["market_status"]["BTC/USDT:USDT"] is True
    assert result["key_permissions"] == {"enableWithdrawals": True}
    assert result["warnings"]
    assert "synthetic-" not in str(result)
    for client, market_type, factory_call in zip((spot, swap), ("spot", "swap"), factory.call_args_list):
        assert factory_call.args[0]["options"] == {
            "defaultType": market_type, "adjustForTimeDifference": True,
        }
        assert client.method_calls[:2] == [call.load_time_difference(), call.fetch_balance()]
        client.create_order.assert_not_called()
        client.cancel_order.assert_not_called()
        client.set_leverage.assert_not_called()
        client.withdraw.assert_not_called()
    spot.fetch_trading_fees.assert_called_once_with()
    assert live_runner._key_permissions(object()) == "unavailable_via_api"
    swap.account_v1_private_get_account_apipermissions.side_effect = ccxt.BadRequest(
        'bingx {"code":109400,"msg":"synthetic-secret"}'
    )
    assert live_runner._key_permissions(swap) == {
        "status": "query_failed", "error_type": "BadRequest", "bingx_code": 109400,
    }


def test_forward_paper_backfills_in_order_is_idempotent_and_never_places_order(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from quantcore.ops import cli

    start = pd.Timestamp("2026-11-29T00:00:00Z")
    available = {"end": start}
    exchange = Mock()
    monkeypatch.setattr(live_runner.ccxt, "bingx", lambda config: exchange)
    monkeypatch.setattr(live_runner.BingXFeed, "sync_ohlcv", lambda *args, **kwargs: None)
    monkeypatch.setattr(live_runner.ParquetStore, "load_funding", lambda *args: None)

    def price_frame(*args):
        timestamps = pd.date_range(start - 300 * live_runner.BAR, available["end"], freq="4h")
        values = [100 + i / 25 for i in range(len(timestamps))]
        return pd.DataFrame({"timestamp": timestamps, "open": values, "high": values,
                             "low": values, "close": values, "volume": 1000.0})

    monkeypatch.setattr(live_runner.ParquetStore, "load_ohlcv", price_frame)
    from quantcore.strategies.mean_reversion import PortfolioAllocator

    monkeypatch.setattr(PortfolioAllocator, "compute_targets", lambda self, history, ts: {
        next(iter(history)): 0.30,
    })
    opts = dict(
        tier_id="all", db_path=tmp_path / "paper.db", data_path=tmp_path / "data",
        report_path=tmp_path / "report.md",
    )
    first = live_runner.run_paper_update(**opts, now_utc=start + live_runner.BAR)
    assert [t["bars_processed"] for t in first["tiers"].values()] == [1, 1]
    assert all(t["daily_change_pct"] == 0.0 and t["drawdown_pct"] == 0.0 for t in first["tiers"].values())
    available["end"] = start + 4 * live_runner.BAR  # The final candle is still open.
    monkeypatch.setattr(cli, "run_paper_update", lambda tier_id: live_runner.run_paper_update(
        **(opts | {"tier_id": tier_id}), now_utc=start + 4 * live_runner.BAR,
    ))
    send = Mock(return_value={"sent": True})
    monkeypatch.setattr(cli, "send_telegram_message", send)
    command = ["paper-step", "--tier", "all", "--notify"]
    runner = CliRunner()
    second = runner.invoke(cli.app, command)
    assert second.exit_code == 0, second.exception
    assert second.output.count('"bars_processed": 3') == 2
    send.assert_called_once()
    alert = send.call_args.args[0]
    assert all(tier in alert for tier in live_runner.PAPER_TIERS)
    assert all(field in alert for field in ("Equity", "UTC day", "Gross", "Net", "Drawdown", "Circuit breaker"))
    third = runner.invoke(cli.app, command)
    assert third.exit_code == 0, third.exception
    assert third.output.count('"bars_processed": 0') == 2
    send.assert_called_once()
    exchange.create_order.assert_not_called()
    with_report = opts["report_path"].read_text(encoding="utf-8")
    assert "Client order ID" in with_report and "2026-11-29 16:00" in with_report
    db = StateDB(opts["db_path"])
    try:
        for selected in live_runner.PAPER_TIERS:
            run_id = f"paper_{selected}"
            observed = db.conn.execute(
                "SELECT bar_ts FROM processed_bars WHERE run_id = ? ORDER BY bar_ts", (run_id,)
            ).fetchall()
            expected = [(ts.isoformat(),) for ts in pd.date_range(start, periods=4, freq="4h")]
            assert observed == expected
            assert db.conn.execute(
                "SELECT COUNT(*) FROM snapshots WHERE run_id = ?", (run_id,),
            ).fetchone()[0] == 4
            assert db.paper_report_rows(run_id)["total_fills"] >= 1
    finally:
        db.close()


def test_funding_retries_and_preserves_rows_and_diagnostic(tmp_path, monkeypatch):
    feed = BingXFeed(ParquetStore(tmp_path))
    feed.exchange = Mock()
    feed._markets_loaded = True
    monkeypatch.setattr("quantcore.data.bingx_feed.time.sleep", lambda _: None)
    start = pd.Timestamp("2025-06-01", tz="UTC")
    row = {"timestamp": int(start.timestamp() * 1000), "fundingRate": 0.0001}
    feed.exchange.fetch_funding_rate_history.side_effect = [ccxt.RateLimitExceeded("rate limit"), [row]]
    first = feed.sync_funding_history("BTC/USDT:USDT", "2025-06-01", limit_per_call=100)
    assert first["stop_reason"] == "reached_start"
    assert first["rows"] == 1
    assert feed.exchange.fetch_funding_rate_history.call_args_list == [
        call("BTC/USDT:USDT", limit=100, params={}),
        call("BTC/USDT:USDT", limit=100, params={}),
    ]
    feed.exchange.fetch_funding_rate_history.reset_mock()
    feed.exchange.fetch_funding_rate_history.side_effect = ccxt.RequestTimeout("public timeout")
    failure = feed.sync_funding_history("BTC/USDT:USDT", "2025-06-01", limit_per_call=100)
    assert feed.exchange.fetch_funding_rate_history.call_count == 4
    assert failure["stop_reason"] == "exception"
    assert failure["error_type"] == "RequestTimeout"
    assert failure["rows"] == 1 and failure["fetched_rows"] == 0


def test_oos_registry_counts_unique_configurations_across_runs(tmp_path):
    registry = tmp_path / "trials.jsonl"
    base = {
        "split": "oos", "tier_id": "tier_a", "start_utc": "2025-06-08",
        "end_utc": "2026-11-28", "cost_mult": 1.0, "symbols": ["BTC/USDT"],
        "strategy": {"lookback": 24},
    }
    stats = {"sharpe": 0.5, "fills_count": 18}
    append_trial_registry(stats, base, registry)
    append_trial_registry({**stats, "sharpe": 0.6}, base, registry)
    append_trial_registry(stats, {**base, "cost_mult": 2.0}, registry)
    append_trial_registry(stats, {**base, "end_utc": "2026-11-27"}, registry)
    counts, sharpes = oos_trial_summary("2025-06-08", "2026-11-28", registry)
    assert counts == {"trials_raw": 3, "trials_dedup": 2, "dsr_n_trials": 2}
    assert sharpes == [0.6, 0.5]


def test_funding_checks_an_older_page_after_a_short_page(tmp_path, monkeypatch):
    feed = BingXFeed(ParquetStore(tmp_path))
    feed.exchange = Mock()
    feed._markets_loaded = True
    monkeypatch.setattr("quantcore.data.bingx_feed.time.sleep", lambda _: None)
    start = pd.Timestamp("2025-06-01", tz="UTC")
    earlier = int(start.timestamp() * 1000)
    later = earlier + 28_800_000
    feed.exchange.fetch_funding_rate_history.side_effect = [
        [{"timestamp": later, "fundingRate": 0.0002}],
        [],
        [{"timestamp": earlier, "fundingRate": 0.0001}],
    ]
    result = feed.sync_funding_history("BTC/USDT:USDT", "2025-06-01", limit_per_call=100)
    assert result["stop_reason"] == "reached_start"
    assert result["fetched_rows"] == 2
    assert feed.exchange.fetch_funding_rate_history.call_args_list[-1].kwargs["params"] == {
        "endTime": later - 1,
    }


def test_paper_commit_rolls_back_fill_when_snapshot_transaction_fails(tmp_path):
    import sqlite3

    from quantcore.core.types import Fill, OrderIntent, PortfolioSnapshot

    db = StateDB(tmp_path / "paper.db")
    try:
        ts = pd.Timestamp("2026-11-29T00:00Z").to_pydatetime()
        order = OrderIntent(
            client_order_id="synthetic-paper-order", timestamp=ts, symbol="BTC/USDT",
            side="buy", qty=1, decision_price=100,
        )
        fill = Fill(**order.model_dump(), venue_order_id="sim", fill_price=101, fee_usd=1)
        snapshot = PortfolioSnapshot(
            timestamp=ts, equity_usd=998, cash_usd=898, gross_exposure=0.1,
            net_exposure=0.1, drawdown_pct=0.002, halted=False, positions={}, weights={},
        )
        args = dict(
            run_id="test", bar_ts=ts, processed_utc=ts, snap=snapshot,
            ledger_state={}, risk_state={}, pending_targets={}, paper_executions=[(order, fill)],
        )
        db.conn.execute(
            "CREATE TRIGGER fail_snapshot BEFORE INSERT ON snapshots "
            "BEGIN SELECT RAISE(ABORT, 'simulated interruption'); END"
        )
        with pytest.raises(sqlite3.IntegrityError, match="simulated interruption"):
            db.commit_bar_atomic(**args)
        assert not db.is_bar_processed("test", ts)
        assert db.get_order_status(order.client_order_id) is None
        assert db.count_fills() == 0
        db.conn.execute("DROP TRIGGER fail_snapshot")
        db.commit_bar_atomic(**args)
        assert db.is_bar_processed("test", ts)
        assert db.count_fills() == 1
    finally:
        db.close()


def test_funding_repairs_grid_holes_after_a_page_jumps_past_start(tmp_path, monkeypatch):
    feed = BingXFeed(ParquetStore(tmp_path))
    feed.exchange = Mock()
    feed._markets_loaded = True
    monkeypatch.setattr("quantcore.data.bingx_feed.time.sleep", lambda _: None)
    start = int(pd.Timestamp("2025-06-01", tz="UTC").timestamp() * 1000)
    step = 28_800_000

    def row(ts):
        return {"timestamp": ts, "fundingRate": 0.0001}

    feed.exchange.fetch_funding_rate_history.side_effect = [
        [row(start + 2 * step), row(start - step)],
        [row(start + step), row(start)],
    ]
    result = feed.sync_funding_history("BTC/USDT:USDT", "2025-06-01")
    assert result["stop_reason"] == "reached_start"
    assert result["gap_repair_pages"] == 1
    assert result["gap_repair_added"] == 2
    assert result["rows"] == 3
