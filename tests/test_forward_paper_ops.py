import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock, call
from xml.etree import ElementTree

import ccxt
import pandas as pd
import pytest

from quantcore.analytics.metrics import append_trial_registry, configuration_hash, oos_trial_details, oos_trial_summary
from quantcore.data.bingx_feed import BingXFeed
from quantcore.data.store import ParquetStore
from quantcore.ops import live_runner
from quantcore.ops.state_db import StateDB
from quantcore.research.tier_comparison import write_reproducibility_manifest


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
    swap.load_time_difference.return_value = 0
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
    monkeypatch.setattr(live_runner.BingXFeed, "sync_recent_funding", lambda *args, **kwargs: 0)

    def price_frame(*args):
        timestamps = pd.date_range(start - 300 * live_runner.BAR, available["end"], freq="4h")
        values = [100 + i / 25 for i in range(len(timestamps))]
        return pd.DataFrame({"timestamp": timestamps, "open": values, "high": values,
                             "low": values, "close": values, "volume": 1000.0})

    monkeypatch.setattr(live_runner.ParquetStore, "load_ohlcv", price_frame)
    from quantcore.strategies.mean_reversion import PortfolioAllocator

    def targets(self, history, ts):
        first, second, *_ = history
        return {first: 0.16, second: 0.30}

    monkeypatch.setattr(PortfolioAllocator, "compute_targets", targets)
    opts = dict(
        tier_id="all", db_path=tmp_path / "paper.db", data_path=tmp_path / "data",
        report_path=tmp_path / "report.md",
    )
    first = live_runner.run_paper_update(**opts, now_utc=start + live_runner.BAR)
    assert [t["bars_processed"] for t in first["tiers"].values()] == [1, 1, 0, 0, 0, 0]
    assert first["tiers"]["tsmom_multispeed"]["waiting_for_first_complete_bar"]
    assert first["tiers"]["tsmom_cov_vol_target"]["waiting_for_first_complete_bar"]
    assert first["tiers"][live_runner.RMT_TIER]["waiting_for_first_complete_bar"]
    for tier in live_runner.PAPER_TIERS:
        account = first["tiers"][tier]
        assert account["daily_change_pct"] == account["drawdown_pct"] == 0.0
        assert account["positions"] == account["new_fills"] == []
    available["end"] = start + 4 * live_runner.BAR  # The final candle is still open.
    updates = []

    def run_update(tier_id):
        summary = live_runner.run_paper_update(
            **(opts | {"tier_id": tier_id}), now_utc=start + 4 * live_runner.BAR,
        )
        updates.append(summary)
        return summary

    monkeypatch.setattr(cli, "run_paper_update", run_update)
    send = Mock(return_value={"sent": True})
    monkeypatch.setattr(cli, "send_telegram_message", send)
    command = ["paper-step", "--tier", "all", "--notify"]
    runner = CliRunner()
    second = runner.invoke(cli.app, command)
    assert second.exit_code == 0, second.exception
    assert second.output.count('"bars_processed": 3') == 2
    send.assert_called_once()
    alert = send.call_args.args[0]
    assert all(label in alert for label in ("主策略", "纯现货"))
    for tier in live_runner.PAPER_TIERS:
        account = updates[0]["tiers"][tier]
        assert account["initial_equity_usd"] == 1000
        assert account["total_pnl_usd"] == pytest.approx(account["equity_usd"] - 1000)
        assert account["total_return_pct"] == pytest.approx(account["total_pnl_usd"] / 10, abs=0.001)
        positions = account["positions"]
        assert len(positions) == 2
        assert all(set(p) == {"symbol", "weight", "qty"} and p["qty"] for p in positions)
        assert positions == sorted(positions, key=lambda p: abs(p["weight"]), reverse=True)
        assert account["new_fills"] and account["total_fills_for_tier"] == len(account["new_fills"])
        assert all(set(f) == {"symbol", "side", "qty", "fill_price"} for f in account["new_fills"])
    third = runner.invoke(cli.app, command)
    assert third.exit_code == 0, third.exception
    assert third.output.count('"bars_processed": 0') == 6
    assert all(account["new_fills"] == [] for account in updates[1]["tiers"].values())
    assert all(updates[1]["tiers"][tier]["positions"] for tier in live_runner.PAPER_TIERS)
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
    assert oos_trial_details("2025-06-08", "2026-11-28", registry) == (
        counts,
        sharpes,
        sorted(configuration_hash({**base, "cost_mult": cost}) for cost in (1.0, 2.0)),
    )


@pytest.mark.parametrize("backoff", [None, 0.0])
def test_funding_checks_an_older_page_after_a_short_page(tmp_path, monkeypatch, backoff):
    feed = BingXFeed(ParquetStore(tmp_path))
    feed.exchange = Mock()
    feed._markets_loaded = True
    events = Mock()
    monkeypatch.setattr("quantcore.data.bingx_feed.time", Mock(monotonic=lambda: 100.0, sleep=events.sleep))
    events.attach_mock(feed.exchange.fetch_funding_rate_history, "fetch")
    start = pd.Timestamp("2025-06-01", tz="UTC")
    earlier = int(start.timestamp() * 1000)
    later = earlier + 28_800_000
    feed.exchange.fetch_funding_rate_history.side_effect = [
        [{"timestamp": later, "fundingRate": 0.0002}],
        [],
        [{"timestamp": earlier, "fundingRate": 0.0001}],
    ]
    options = {} if backoff is None else {"probe_backoff_seconds": backoff}
    result = feed.sync_funding_history("BTC/USDT:USDT", "2025-06-01", limit_per_call=100, **options)
    assert result["stop_reason"] == "reached_start"
    assert result["fetched_rows"] == 2
    assert feed.exchange.fetch_funding_rate_history.call_args_list[-1].kwargs["params"] == {
        "endTime": later - 1,
    }
    assert [event for event in events.mock_calls if event == call.sleep(0.5)] == (
        [call.sleep(0.5), call.sleep(0.5)] if backoff is None else []
    )
    if backoff is None:
        probe = call.fetch("BTC/USDT:USDT", limit=100, params={"endTime": later - 1})
        assert events.mock_calls[1:] == [
            call.sleep(1.05), call.sleep(0.5), probe, call.sleep(1.05), call.sleep(0.5), probe,
        ]


def test_paper_job_logs_busy_lock_and_skips_process(tmp_path, monkeypatch):
    pytest.importorskip("msvcrt")
    from quantcore.ops import paper_job

    monkeypatch.chdir(tmp_path)
    log = tmp_path / "logs" / "paper-update.log"
    log.parent.mkdir()
    log.write_text("earlier event\n", encoding="utf-8")
    lock = Mock(side_effect=OSError("synthetic lock conflict"))
    popen = Mock()
    monkeypatch.setattr(paper_job.msvcrt, "locking", lock)
    monkeypatch.setattr(paper_job.subprocess, "Popen", popen)

    assert paper_job.main() == 0
    lock.assert_called_once()
    popen.assert_not_called()
    assert re.fullmatch(
        r"earlier event\n\[\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+00:00\] "
        r"Skipped: lock busy \(another paper update is running\)\n",
        log.read_text(encoding="utf-8"),
    )


def test_reproducibility_manifest_contains_counts_hashes_and_funding_metadata(tmp_path):
    store = ParquetStore(tmp_path / "data")
    btc = "BTC/USDT:USDT"
    eth = "ETH/USDT:USDT"
    store.save_funding("bingx", btc, pd.DataFrame({
        "timestamp": pd.date_range("2025-06-08", periods=2, freq="8h", tz="UTC"),
        "funding_rate": [0.00123, 0.00456],
    }))
    paths = {symbol: store.funding_path("bingx", symbol) for symbol in (btc, eth)}
    report = tmp_path / "reports" / "reproducibility_manifest.json"
    hashes = [configuration_hash({"cost_mult": cost}) for cost in (1, 2)]
    result = write_reproducibility_manifest(
        report, {"trials_raw": 3, "trials_dedup": 2, "dsr_n_trials": 2},
        [*hashes, hashes[0]], paths,
    )
    assert json.loads(report.read_text(encoding="utf-8")) == result == {
        "trials_raw": 3,
        "trials_dedup": 2,
        "config_hashes": sorted(hashes),
        "funding": {
            btc: {"rows": 2, "sha256": hashlib.sha256(paths[btc].read_bytes()).hexdigest()},
            eth: {"rows": 0, "sha256": None},
        },
    }


def test_register_4h_task_dry_run_prints_silent_wscript_action():
    powershell = shutil.which("powershell.exe")
    if not powershell:
        pytest.skip("Windows PowerShell is required for the scheduler script")
    script = Path(__file__).resolve().parents[1] / "scripts" / "register_4h_task.ps1"
    result = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        capture_output=True, text=True, check=True,
    )
    header, xml = result.stdout.split("\n", 1)
    assert header.startswith("Dry run. schtasks.exe /Create /F")
    task = ElementTree.fromstring(xml)
    ns = {"task": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    assert task.findtext(".//task:Exec/task:Command", namespaces=ns) == "wscript.exe"
    assert task.findtext(".//task:Exec/task:Arguments", namespaces=ns) == (
        f'//B //Nologo "{script.with_name("run_paper_silent.vbs")}"'
    )
    assert task.findtext(".//task:TimeTrigger/task:Repetition/task:Interval", namespaces=ns) == "PT4H"
    boundary = task.findtext(".//task:TimeTrigger/task:StartBoundary", namespaces=ns)
    assert re.search(r"T(?:00|04|08|12|16|20):05:00Z$", boundary)
    assert task.find(".//task:LogonTrigger", ns) is not None
    assert task.findtext(".//task:MultipleInstancesPolicy", namespaces=ns) == "IgnoreNew"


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
