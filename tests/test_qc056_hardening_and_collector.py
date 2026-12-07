"""QC-056 regressions with temporary ledgers and mocked exchange I/O."""

from contextlib import closing
import json
from unittest.mock import Mock

import pytest

from quantcore.ops import live_canary
from quantcore.ops.state_db import StateDB
from test_live_canary_qc014 import SOL, adapter
from test_qc054_microstructure_collector import C, MarketFixture, get_row, run
from test_vps_health_report import AS_OF, health, workspace, write_book


def test_live_health_uses_real_ledger_even_when_rehearsal_is_stale(workspace, capsys, monkeypatch):
    root, _, _ = workspace
    _, _, plans, _ = health.configuration_checks(root)
    config = plans["S2-D"]
    due = health.floor_4h(AS_OF - health.GRACE) - health.BAR
    dry = config.run_id + "_dry_run"
    with closing(StateDB(root / config.db_path)) as db, db.conn:
        stale = due - 3 * health.BAR
        for table, field in (("processed_bars", "bar_ts"), ("snapshots", "timestamp")):
            db.conn.execute(f"UPDATE {table} SET {field} = ? WHERE run_id = ?", (stale.isoformat(), dry))
        db.conn.execute("UPDATE engine_state SET risk_json = ? WHERE run_id = ?",
                        (json.dumps({"halted": True, "permanent_halt": True}), dry))
        write_book(db.conn, config.run_id, [due - health.BAR, due], capital=300)
    path = root / config.report_path
    path.parent.mkdir()
    path.write_text("# 📈📈📈 Canary 实盘 · S2-D\n", encoding="utf-8")
    report = health.health_report(root, target="S2-D", as_of=AS_OF)
    assert report["GO_LIVE_READINESS"] == "LIVE_ACTIVE"
    assert report["canary"]["run_id"] == config.run_id
    assert report["canary"]["latest_close_utc"] == health.present(due + health.BAR)
    assert report["canary"]["equity_usd"] == 301
    assert report["canary"]["drawdown_pct"] == 6
    assert "Canary 实盘" in health.render(report)
    monkeypatch.chdir(root)
    assert health.main(["--tier", "S2-D", "--as-of", AS_OF.isoformat()]) == 0
    assert "GO_LIVE_READINESS: LIVE_ACTIVE" in capsys.readouterr().out


@pytest.mark.parametrize(("stale", "permanent", "fault"), [
    (True, False, "canary_live_stale"),
    (False, True, "canary_risk_halted"),
])
def test_real_fault_does_not_fall_back_to_fresh_rehearsal(workspace, stale, permanent, fault):
    root, _, path = workspace
    run_id = "live_canary_tsmom_multispeed"
    due = health.floor_4h(AS_OF - health.GRACE) - health.BAR
    with closing(StateDB(path)) as db, db.conn:
        write_book(db.conn, run_id, [due - health.BAR if stale else due], capital=300)
        if permanent:
            db.conn.execute("UPDATE engine_state SET risk_json=? WHERE run_id=?",
                            (json.dumps({"halted": True, "permanent_halt": True}), run_id))
    report = health.health_report(root, as_of=AS_OF)
    assert report["GO_LIVE_READINESS"] == "BLOCKED"
    assert report["canary"]["mode"] == "live"
    assert report["canary"]["permanent_halt"] is permanent
    assert fault in report["faults"]


def test_only_dry_ledger_keeps_legacy_report(workspace):
    root, _, _ = workspace
    report = health.health_report(root, as_of=AS_OF)
    assert report["GO_LIVE_READINESS"] == "READY"
    assert report["canary"]["mode"] == "dry_run"
    assert "Canary 演练" in health.render(report)


@pytest.mark.parametrize("entry", ["run_live_canary_step", "emergency_flatten_canary"])
def test_explicit_dry_configuration_rejects_both_live_entry_points(workspace, monkeypatch, entry):
    root, paper, _ = workspace
    broker = Mock(side_effect=AssertionError("Broker must not be constructed"))
    monkeypatch.setattr(live_canary, "_broker", broker)
    with pytest.raises(ValueError, match="explicitly sets dry_run=true"):
        getattr(live_canary, entry)(
            live=True, confirm_live=True, config_path=root / "configs/live_canary_blend8515.yaml",
            paper_db_path=paper, universe_path=root / "configs/universe.yaml",
        )
    broker.assert_not_called()


@pytest.mark.parametrize("name", ["s2d", "tsmom"])
def test_implicit_dry_default_permits_dual_confirmed_registered_plans(workspace, name):
    root, paper, _ = workspace
    config, _ = live_canary._load_plan(
        root / f"configs/live_canary_{name}.yaml", root / "configs/universe.yaml", paper, live=True,
    )
    assert config.dry_run is True and "dry_run" not in config.model_fields_set


@pytest.mark.parametrize(("payload", "restrictions"), [
    ({"enableWithdrawals": False, "ipRestrict": False}, {}),
    ({"enableWithdrawals": False, "ipRestrict": "true"}, {}),
    ({"enableWithdrawals": False, "permissions": [2, 3]}, {}),
    ({"permissions": [2, 3]}, {"ipRestrict": False}),
    ({"permissions": [2, 3]}, {}),
])
def test_preflight_invalid_ip_rejects_before_balance_or_mode_calls(adapter, payload, restrictions):
    broker, venue = adapter
    venue.account_v1_private_get_account_apipermissions = Mock(return_value={"data": payload})
    venue.account_v1_private_get_account_apirestrictions = Mock(return_value={"data": {
        "enableReading": True, "enableFutures": True, "permitsUniversalTransfer": False,
        "enableSpotAndMarginTrading": False, **restrictions,
    }})
    with pytest.raises(PermissionError, match="BingX API key must have IP restriction enabled"):
        broker.preflight_live_account([SOL], prices={SOL: 100})
    venue.account_v1_private_get_account_apipermissions.assert_called_once_with()
    venue.fetch_balance.assert_not_called()
    venue.set_leverage.assert_not_called()
    venue.create_order.assert_not_called()


def test_numeric_permissions_ip_true_and_legacy_mock_are_accepted(adapter):
    broker, venue = adapter
    assert broker.preflight_live_account([SOL], prices={SOL: 100})["ok"]
    venue.account_v1_private_get_account_apipermissions = Mock(return_value={"permissions": [2, 3]})
    venue.account_v1_private_get_account_apirestrictions = Mock(return_value={"data": {
        "enableReading": True, "enableFutures": True, "permitsUniversalTransfer": False,
        "enableSpotAndMarginTrading": False, "ipRestrict": True,
    }})
    result = broker.preflight_live_account([SOL], prices={SOL: 100})
    assert result["key_permissions"]["ipRestrict"] is True
    venue.account_v1_private_get_account_apirestrictions.assert_called_once_with()


def test_deribit_uses_exactly_four_requests_and_stores_both_surfaces(tmp_path):
    market = MarketFixture()
    path = tmp_path / "market.db"
    report = run(path, market)
    requests = [tag[1:] for tag, _ in market.calls if tag[0] == "www.deribit.com"]
    assert sorted(requests) == sorted(
        (endpoint, coin) for endpoint in ("get_book_summary_by_currency", "get_volatility_index_data")
        for coin in ("BTC", "ETH")
    )
    assert report["errors"] == {}
    for coin in ("BTC", "ETH"):
        row = get_row(path, C, coin)
        assert row["atm_iv"] == 60 and row["dvol"] == 54
        assert row["put_25d_iv"] > row["call_25d_iv"] and row["skew_25d"] > 0


def test_deribit_batch_failure_keeps_dvol_and_other_currency_without_retry(tmp_path):
    market = MarketFixture({("www.deribit.com", "get_book_summary_by_currency", "ETH"): "429"})
    path = tmp_path / "market.db"
    result = run(path, market)
    assert result["errors"] == {"deribit/ETH/curve": "http_429"}
    assert get_row(path, C, "ETH")["dvol"] == 54
    assert get_row(path, C, "ETH")["atm_iv"] is None
    assert get_row(path, C, "BTC")["put_25d_iv"] is not None
    assert sum(tag[0] == "www.deribit.com" for tag, _ in market.calls) == 4


def test_forwards_do_not_masquerade_as_underlying_index(tmp_path, monkeypatch):
    market = MarketFixture()
    original = market.json

    def forwards_only(request):
        if request.url.path.endswith("/get_index_price"):
            coin = request.url.params["index_name"]
            return {"result": {"index_price": 123 if coin == "btc_usd" else 124}}
        result = original(request)
        if request.url.path.endswith("/get_book_summary_by_currency"):
            for row in result["result"]:
                row["underlying_index"] = "SYN.EXPIRY"
        return result

    monkeypatch.setattr(market, "json", forwards_only)
    path = tmp_path / "market.db"
    result = run(path, market)
    for coin, price in (("BTC", 123), ("ETH", 124)):
        row = get_row(path, C, coin)
        assert row["index_price"] == row["perpetual_index_price"] == price
        assert row["put_25d_iv"] is not None and row["call_25d_iv"] is not None
    assert result["errors"] == {}
    calls = [(tag[-1], ts) for tag, ts in market.calls if tag[1] == "get_index_price"]
    assert [coin for coin, _ in calls] == ["btc_usd", "eth_usd"]
    assert calls[1][1] - calls[0][1] >= .10


def test_estimated_delivery_index_is_available_without_iv_surface(tmp_path, monkeypatch):
    market = MarketFixture()
    original = market.json

    def delivery_only(request):
        result = original(request)
        if request.url.path.endswith("/get_book_summary_by_currency"):
            for row in result["result"]:
                row["underlying_index"] = "SYN.EXPIRY"
                row["estimated_delivery_price"] = 102
                row["mark_iv"] = None
        return result

    monkeypatch.setattr(market, "json", delivery_only)
    path = tmp_path / "market.db"
    report = run(path, market)
    assert report["errors"] == {
        "deribit/BTC/curve": "no_paired_expiry",
        "deribit/ETH/curve": "no_paired_expiry",
    }
    assert all(get_row(path, C, coin)["index_price"] == 102 for coin in ("BTC", "ETH"))
    assert not any(tag[1] == "get_index_price" for tag, _ in market.calls)
