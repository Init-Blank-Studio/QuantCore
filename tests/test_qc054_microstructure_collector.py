"""Fully offline collector acceptance using public endpoint fixtures and temporary databases."""

from __future__ import annotations

import asyncio
import configparser
import json
import runpy
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from quantcore.data import microstructure_collector as collector
from quantcore.ops import lighter_shadow

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 4, 10, 2, 15, tzinfo=timezone.utc)
SYMBOLS = ("BTC", "ETH")
A, B, C = collector.TABLE_FIELDS


class MarketFixture:
    def __init__(self, faults=None, symbols=SYMBOLS, now=NOW):
        self.faults = faults or {}
        self.symbols = symbols
        self.now = now
        self.millis = int(now.timestamp() * 1000)
        self.calls = []
        self.transport = httpx.MockTransport(self.get)

    def json(self, request):
        path = request.url.path
        params = request.url.params
        symbol = params.get("symbol")
        if request.url.host == "open-api.bingx.com":
            if path.endswith("/depth"):
                assert params["limit"] == "20"
                return {"code": 0, "data": {"bids": [[99 - i, 2] for i in range(20)],
                                            "asks": [[101 + i, 1] for i in range(20)]}}
            if path.endswith("/openInterest"):
                return {"code": 0, "data": {"symbol": symbol, "openInterest": "10"}}
            if path.endswith("/premiumIndex"):
                return {"code": 0, "data": [
                    {"symbol": f"{s}-USDT", "markPrice": "101", "indexPrice": "100",
                     "lastFundingRate": "-0.0001", "nextFundingTime": self.millis + 3600000}
                    for s in self.symbols
                ]}
        if request.url.host == "fapi.binance.com":
            if path.endswith("/bookTicker"):
                return {"symbol": symbol, "bidPrice": "98", "askPrice": "100"}
            if path.endswith("/premiumIndex"):
                return [
                    {"symbol": f"{s}USDT", "markPrice": "99.5", "indexPrice": "99", "lastFundingRate": "0.0002"}
                    for s in self.symbols
                ]
            if path.endswith("/openInterest"):
                return {"symbol": symbol, "openInterest": "20"}
            if path.endswith("/globalLongShortAccountRatio"):
                return [{"symbol": symbol, "longShortRatio": "1.25", "timestamp": self.millis - 900000}]
            if path.endswith("/takerlongshortRatio"):
                return [{"buySellRatio": "1.45", "timestamp": self.millis - 900000}]
        if request.url.host == "www.deribit.com":
            if path.endswith("/get_volatility_index_data"):
                result = {"data": [[self.millis - 60000, 50, 55, 49, 54], [self.millis, 99, 99, 99, 99]]}
            elif path.endswith("/get_book_summary_by_currency"):
                assert params["kind"] == "option"
                dates = [self.now + timedelta(days=days) for days in (5, 15, 30, 40)]
                calls = {85: 60, 90: 60, 100: 59, 110: 57, 115: 55}
                puts = {85: 67, 90: 63, 100: 61, 110: 62, 115: 65}
                result = [
                    {"instrument_name": f"{params['currency']}-{date:%d%b%y}-{strike}-{side}".upper(),
                     "mark_iv": iv, "underlying_price": 100, "underlying_index": "index_price"}
                    for date in dates
                    for side, ivs in (("C", calls), ("P", puts))
                    for strike, iv in ivs.items()
                ]
            else:
                raise AssertionError(path)
            return {"result": result}
        raise AssertionError(str(request.url))

    async def get(self, request):
        assert request.method == "GET"
        assert not {"authorization", "x-mbx-apikey", "x-bx-apikey"} & request.headers.keys()
        path = request.url.path
        params = request.url.params
        tag = (request.url.host, path.split("/")[-1],
               params.get("symbol", params.get("currency", params.get("index_name"))))
        self.calls.append((tag, time.monotonic()))
        fault = self.faults.get(tag)
        if fault == "timeout":
            raise httpx.ReadTimeout("mock", request=request)
        if fault == "slow":
            await asyncio.sleep(.2)
        if fault == "bad-json":
            return httpx.Response(200, content=b"{")
        if fault == "429":
            return httpx.Response(429)
        if fault == "nan":
            return httpx.Response(200, json={"symbol": params["symbol"], "openInterest": "NaN"})
        return httpx.Response(200, json=self.json(request))


def run(path, market=None, **options):
    market = market if market is not None else MarketFixture(now=options.get("now", NOW))
    return asyncio.run(collector.collect_once(
        path, **{"symbols": market.symbols, "now": NOW, "transport": market.transport, "pace": 0, **options}
    ))


def get_row(path, table, symbol):
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        return dict(db.execute(f"SELECT * FROM {table} WHERE symbol=? ORDER BY ts_utc DESC", (symbol,)).fetchone())


def test_complete_markets_exact_math_and_batch_alignment(tmp_path):
    path = tmp_path / "market.db"
    market = MarketFixture()
    result = run(path, market)
    assert (result["success_count"], result["failure_count"], result["rows_written"]) == (6, 0, 6)
    assert result["errors"] == {}
    call_tags = [tag for tag, _ in market.calls]
    assert ("fapi.binance.com", "bookTicker", "ETHUSDT") in call_tags
    assert [tag for tag in call_tags if tag[:2] == ("open-api.bingx.com", "depth")] == [
        ("open-api.bingx.com", "depth", "BTC-USDT"), ("open-api.bingx.com", "depth", "ETH-USDT"),
    ]
    bingx = get_row(path, A, "BTC")
    binance = get_row(path, B, "BTC")
    deribit = get_row(path, C, "BTC")
    assert bingx["ts_utc"] == binance["ts_utc"] == deribit["ts_utc"] == "2026-12-04T10:00:00+00:00"
    bid, ask = 970, 515
    assert (bingx["best_bid"], bingx["best_ask"], bingx["mid_price"]) == (99, 101, 100)
    assert (bingx["bid_depth5_usd"], bingx["ask_depth5_usd"]) == (bid, ask)
    assert bingx["imbalance_top5"] == pytest.approx((bid - ask) / (bid + ask))
    assert bingx["spread_bps"] == pytest.approx(200)
    assert bingx["buy1000"] == pytest.approx((1000 / (9 + 55 / 110) / 100 - 1) * 10_000)
    assert bingx["sell1000"] == pytest.approx((1 - 1000 / (10 + 30 / 94) / 100) * 10_000)
    assert bingx["mark_index_basis_bps"] == pytest.approx(100)
    assert bingx["open_interest_usd"] == 1010
    assert bingx["funding_rate"] == -.0001
    assert bingx["next_funding_time_utc"] == "2026-12-04T11:02:15+00:00"
    assert binance["spread_bps"] == pytest.approx(2 / 99 * 10_000)
    assert binance["open_interest_usd"] == 1990
    assert binance["bingx_vs_binance_mid_bps"] == pytest.approx((100 / 99 - 1) * 10_000)
    assert (binance["global_long_short_ratio"], binance["taker_buy_sell_ratio"]) == (1.25, 1.45)
    assert (deribit["index_price"], deribit["perpetual_index_price"], deribit["dvol"]) == (100, 100, 54)
    assert deribit["atm_iv"] == 60
    assert deribit["put_25d_iv"] == pytest.approx(63.002319)
    assert deribit["call_25d_iv"] == pytest.approx(55.827666)
    assert deribit["skew_25d"] == pytest.approx(7.174653)
    assert deribit["expiry_utc"] == "2027-01-03T08:00:00+00:00"


def test_timeout_rate_limit_malformed_json_and_nan_preserve_other_fields(tmp_path):
    path = tmp_path / "market.db"
    market = MarketFixture({
        ("open-api.bingx.com", "depth", "BTC-USDT"): "timeout",
        ("fapi.binance.com", "globalLongShortAccountRatio", "BTCUSDT"): "429",
        ("www.deribit.com", "get_volatility_index_data", "ETH"): "bad-json",
        ("fapi.binance.com", "openInterest", "ETHUSDT"): "nan",
    })
    result = run(path, market)
    assert result["rows_written"] == 6 and result["failure_count"] == 3
    assert result["errors"] == {
        "bingx/BTC/depth": "timeout", "binance/BTC/longShortRatio": "http_429",
        "deribit/ETH/dvol": "invalid_response", "binance/ETH/oi": "invalid_data",
    }
    assert get_row(path, A, "BTC")["best_bid"] is None
    assert get_row(path, A, "BTC")["mark_price"] == 101
    assert get_row(path, B, "BTC")["bingx_vs_binance_mid_bps"] is None
    assert get_row(path, C, "ETH")["dvol"] is None
    assert get_row(path, C, "ETH")["skew_25d"] == pytest.approx(7.174653)
    assert collector.status(path)["latest_missing_rate"] == .5


def test_slow_dvol_cannot_block_wings_at_network_deadline(tmp_path):
    path = tmp_path / "market.db"
    market = MarketFixture({("www.deribit.com", "get_volatility_index_data", "ETH"): "slow"})
    result = run(path, market, budget=.10)
    assert result["errors"]["deribit/ETH/dvol"] == "timeout"
    assert get_row(path, C, "ETH")["skew_25d"] == pytest.approx(7.174653)


def test_same_quarter_retry_is_idempotent_and_wal_indexes_exist(tmp_path):
    path = tmp_path / "market.db"
    assert run(path)["rows_written"] == 6
    next_run = MarketFixture()
    assert run(path, next_run, now=NOW + timedelta(minutes=5))["duplicate"]
    assert not next_run.calls
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        for table in collector.TABLE_FIELDS:
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 2
            columns = db.execute(f"PRAGMA index_info({table}_symbol_ts)").fetchall()
            assert [column[2] for column in columns] == ["symbol", "ts_utc"]
        assert db.execute("SELECT COUNT(*) FROM collector_runs").fetchone()[0] == 1


def test_retention_prunes_all_feeds_and_run_metadata_by_same_timestamp(tmp_path):
    path = tmp_path / "market.db"
    for age in (366, 15):
        run(path, now=NOW - timedelta(days=age))
    result = run(path)
    assert result["warnings"] == ["retention: 1 timestamp buckets pruned"]
    report = collector.status(path)
    assert all(table["rows"] == 4 for table in report["tables"].values())
    assert all(table["first_utc"] == "2026-11-19T10:00:00+00:00" for table in report["tables"].values())
    assert report["latest_run"]["warnings"] == result["warnings"]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM collector_runs").fetchone()[0] == 2


def test_size_fuse_shrinks_db_and_preserves_newer_buckets(tmp_path):
    path = tmp_path / "market.db"
    run(path, now=NOW - timedelta(days=2))
    with closing(sqlite3.connect(path)) as db, db:
        for i in range(160):
            stamp = (NOW - timedelta(minutes=15 * (161 - i))).isoformat(timespec="seconds")
            db.execute("INSERT INTO collector_runs VALUES (?, ?, 1, 0, 6, 0, 0, ?, '[]')",
                       (stamp, stamp, json.dumps({"synthetic": "x" * 3000})))
    assert collector._bytes(path) > .5 * 1024 ** 2
    result = run(path, max_db_mb=.5)
    assert result["warnings"][0].startswith("space_limit:")
    assert result["db_bytes"] <= .5 * 1024 ** 2
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        stamps = [row[0] for row in db.execute("SELECT ts_utc FROM collector_runs ORDER BY ts_utc")]
    assert len(stamps) > 1 and len(stamps) < 161
    assert (NOW - timedelta(minutes=30)).isoformat(timespec="seconds") in stamps
    assert (NOW - timedelta(days=2)).replace(minute=0, second=0).isoformat(timespec="seconds") not in stamps


def test_pinned_wal_refuses_new_collection_before_network(tmp_path):
    path = tmp_path / "market.db"
    run(path, now=NOW - timedelta(minutes=30))
    market = MarketFixture()
    with closing(sqlite3.connect(path)) as reader, closing(sqlite3.connect(path)) as writer:
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM collector_runs").fetchone()
        with writer:
            writer.execute("UPDATE collector_runs SET rows_written=999")
        assert Path(f"{path}-wal").stat().st_size > 0
        assert collector.status(path)["latest_run"]["rows_written"] == 999
        with pytest.raises(RuntimeError, match="active reader"):
            run(path, market)
        assert not market.calls


def test_disk_reserve_refuses_to_create_a_new_db(tmp_path, monkeypatch):
    path = tmp_path / "market.db"
    market = MarketFixture()
    monkeypatch.setattr(collector.shutil, "disk_usage", lambda _: type("Usage", (), {"free": 1})())
    with pytest.raises(RuntimeError, match="Insufficient free"):
        run(path, market)
    assert not market.calls
    assert not path.exists()


def test_refuses_foreign_database_and_known_trading_paths(tmp_path):
    path = tmp_path / "foreign.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE unrelated(note TEXT)")
    original = path.read_bytes()
    market = MarketFixture()
    with pytest.raises(ValueError, match="collector database"):
        run(path, market)
    with pytest.raises(ValueError, match="independent database"):
        run(tmp_path / "quantcore_paper.db", market)
    assert not market.calls
    assert path.read_bytes() == original
    assert not (tmp_path / "quantcore_paper.db").exists()


def test_cli_status_is_offline_and_reports_counts_and_ranges(tmp_path, capsys, monkeypatch):
    main = runpy.run_path(str(ROOT / "scripts/collect_microstructure.py"))["main"]
    path = tmp_path / "market.db"
    assert main(["--status", "--db", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["latest_run"] is None
    assert not path.exists()
    run(path)

    def network_forbidden(*args, **kwargs):
        pytest.fail("Status must never reach the network")

    monkeypatch.setattr(httpx, "AsyncClient", network_forbidden)
    before = path.read_bytes()
    paths_before = set(tmp_path.iterdir())
    assert main(["--status", "--db", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["latest_missing_rate"] == 0
    assert report["db_bytes"] == len(before) and report["db_mb"] > 0
    assert report["latest_run"]["rows_written"] == 6
    assert report["tables"][A] == {"rows": 2, "first_utc": "2026-12-04T10:00:00+00:00",
                                    "last_utc": "2026-12-04T10:00:00+00:00"}
    assert path.read_bytes() == before
    assert set(tmp_path.iterdir()) == paths_before


def test_cli_once_wires_symbols_timeout_and_storage_flags(tmp_path, capsys, monkeypatch):
    async def mock_once(path, **kwargs):
        assert path == tmp_path / "test.db"
        assert kwargs == {"symbols": ("ETH", "SUI"), "timeout": 1.25, "max_db_mb": 64.0,
                          "retention_days": 30, "ratios": False}
        return {"rows_written": 6}

    monkeypatch.setattr(collector, "collect_once", mock_once)
    main = runpy.run_path(str(ROOT / "scripts/collect_microstructure.py"))["main"]
    assert main(["--once", "--db", str(tmp_path / "test.db"), "--symbols", "eth,SUI,ETH", "--timeout", "1.25",
                 "--max-db-mb", "64", "--retention-days", "30", "--no-ratios"]) == 0
    assert json.loads(capsys.readouterr().out) == {"rows_written": 6}


def test_units_isolate_timing_state_and_credentials():
    units = ROOT / "deploy/systemd"
    timer = configparser.ConfigParser(interpolation=None)
    service = configparser.ConfigParser(interpolation=None)
    timer.read(units / "quantcore-collector.timer", encoding="utf-8")
    service.read(units / "quantcore-collector.service", encoding="utf-8")
    assert timer["Timer"]["OnCalendar"] == "*-*-* *:02,17,32,47:00 UTC"
    assert timer["Timer"]["Unit"] == "quantcore-collector.service"
    section = service["Service"]
    assert section["User"] == "quantcore"
    assert section["ProtectSystem"] == "strict"
    assert section["TimeoutStartSec"] == "15s"
    assert "/var/lib/quantcore/collector.lock" in section["ExecStart"]
    assert "/var/lib/quantcore/microstructure/microstructure.db" in section["ExecStart"]
    assert "market-data.lock" not in section["ExecStart"]
    assert "EnvironmentFile" not in section
    assert "-/opt/quantcore/.env" in section["InaccessiblePaths"]


@pytest.mark.parametrize("bad_symbols", ["", "BTC-USDT", "BTC,,ETH", ",".join(f"A{i}" for i in range(13))])
def test_bad_symbol_lists_are_rejected(bad_symbols):
    with pytest.raises(ValueError):
        collector.parse_symbols(bad_symbols)


class ThinBingX(MarketFixture):
    def json(self, request):
        result = super().json(request)
        if request.url.host == "open-api.bingx.com" and request.url.path.endswith("/depth"):
            result["data"]["asks"] = [[101 + i, .01] for i in range(20)]
        return result


def test_bingx_insufficient_vwap_is_null_and_does_not_invalidate_l1_snapshot(tmp_path):
    path = tmp_path / "market.db"
    result = run(path, ThinBingX())
    btc = get_row(path, A, "BTC")
    assert btc["buy1000"] is None
    assert btc["sell1000"] > 0
    assert btc["best_ask"] == 101 and btc["ask_depth5_usd"] == pytest.approx(5.15)
    assert result["failure_count"] == 0


@pytest.mark.parametrize("retained", [(), ("buy1000",)])
def test_bingx_legacy_vwap_column_migration_is_additive_and_idempotent(tmp_path, retained):
    path = tmp_path / "legacy.db"
    run(path)
    original = get_row(path, A, "BTC")
    with closing(sqlite3.connect(path)) as db:
        for column in ("buy1000", "sell1000"):
            if column not in retained:
                db.execute(f"ALTER TABLE {A} DROP COLUMN {column}")
            else:
                db.execute(f"UPDATE {A} SET {column}=NULL")
        db.commit()

    next_time = NOW + timedelta(minutes=15)
    market = MarketFixture(now=next_time)
    assert run(path, market, now=next_time)["rows_written"] == 6
    assert run(path, market, now=next_time)["duplicate"] is True
    assert sum(tag[1] == "depth" for tag, _ in market.calls) == len(SYMBOLS)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        for name in ("buy1000", "sell1000"):
            assert [r[1] for r in db.execute(f"PRAGMA table_info({A})")].count(name) == 1
        db.row_factory = sqlite3.Row
        before, after = [dict(r) for r in db.execute(f"SELECT * FROM {A} WHERE symbol='BTC' ORDER BY ts_utc")]
    assert before == {**original, "buy1000": None, "sell1000": None}
    assert after["buy1000"] == original["buy1000"] and after["sell1000"] == original["sell1000"]


def test_collected_bingx_vwap_flows_into_lighter_cli_paired_costs(tmp_path, capsys):
    bingx = tmp_path / "bingx.db"
    run(bingx, MarketFixture(symbols=("BTC",)))
    bingx_row = get_row(bingx, A, "BTC")
    lighter = tmp_path / "lighter_market.sqlite"
    frame = int(NOW.timestamp() * 1000) // lighter_shadow.FRAME * lighter_shadow.FRAME
    received = frame + 4 * 60_000
    with closing(lighter_shadow.database(lighter, lighter_shadow.MARKET_ID, lighter_shadow.MARKET_SCHEMA)) as db:
        db.execute("INSERT INTO frames VALUES (?, ?, ?, ?, ?, ?)", (frame, received, 1, 0, 2., None))
        db.execute("INSERT INTO snapshots VALUES (" + ",".join("?" * 18) + ")", (
            frame, "BTC-USDT", received, 99.9, 100.1, 100., 20., 10., 10., 10., 10., 10., 10.,
            0., 0., 10., 0., "{}",
        ))
    before = bingx.read_bytes()
    assert lighter_shadow.main([
        "--report", "--state-dir", str(tmp_path), "--bingx-microstructure-db", str(bingx)
    ]) == 0
    output = capsys.readouterr().out
    assert "BingX vs Lighter" in output and "全样本 | 1 对" in output and "BTC-USDT | 1 对" in output
    assert f"成本差买/卖 {bingx_row['buy1000']-5:+.3f}/{bingx_row['sell1000']-5:+.3f} bps" in output
    assert bingx.read_bytes() == before


@pytest.mark.parametrize("direction,rate,value,current,long_cf,conflict", [
    ("long", "0.01", "0.01", "0.0001", "-0.01", False),
    ("short", "0.01", "0.01", "0.0001", "0.01", False),
    ("long", "-0.01", "0.01", "-0.0001", "-0.01", True),
])
def test_lighter_funding_evidence_distinguishes_raw_sign_conflict_from_snapshot_flip(
        direction, rate, value, current, long_cf, conflict):
    script = runpy.run_path(str(ROOT / "scripts/qc073b_verify_lighter_funding_units.py"))
    decimal = script["Decimal"]
    evaluated = script["evaluate"](
        {"timestamp": 1_796_662_800, "direction": direction, "rate": rate, "value": value},
        decimal("100"), decimal(current), 1_796_662_800_000,
    )
    assert evaluated["units_check"] == "SUPPORTED"
    assert evaluated["long_one_base_cashflow_usdc"] == long_cf
    assert evaluated["raw_sign_conflict"] is conflict
    if direction == "short":
        assert evaluated["current_snapshot_sign_matches"] is False
