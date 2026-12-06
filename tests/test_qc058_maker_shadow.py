"""Offline SQLite and clocked public HTTP fixtures for QC-058."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import httpx
import pytest

from quantcore.execution import maker_shadow as shadow


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/qc058_maker_shadow_probe.py"
START = datetime(2026, 12, 6, 7, tzinfo=timezone.utc)
TABLE = "bingx_perp_snapshots"


def initialize(conn):
    conn.execute(f"""CREATE TABLE {TABLE}(
        ts_utc TEXT, symbol TEXT, best_bid REAL, best_ask REAL,
        spread_bps REAL, bid_depth5_usd REAL, ask_depth5_usd REAL,
        PRIMARY KEY(ts_utc, symbol)
    )""")


def insert(conn, minute, symbol, bid, ask, spread, bid_depth=3000, ask_depth=6000):
    stamp = (START + timedelta(minutes=minute)).isoformat()
    conn.execute(f"INSERT INTO {TABLE} VALUES (?, ?, ?, ?, ?, ?, ?)",
                 (stamp, symbol, bid, ask, spread, bid_depth, ask_depth))


@pytest.fixture
def books(tmp_path):
    path = tmp_path / "microstructure.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        initialize(conn)
        insert(conn, 0, "BTC", 99, 101, 200, 3000, 6000)
        insert(conn, 15, "BTC", 98, 99, 100, 6000, 9000)
        # A missing quarter hour must not create a replay interval.
        insert(conn, 45, "BTC", 102, 103, 50, 9000, 12000)
        insert(conn, 0, "ETH", 99, 101, 200)
        # Same-side movement alone does not count; a sell at 101 is not crossed.
        insert(conn, 15, "ETH", 98, 102, 400)
    return path


def test_replay_measured_spread_depth_math_break_even_and_gap(books):
    report = shadow.analyze_microstructure_db(books, 150)
    btc, eth = (report["symbols"][symbol] for symbol in ("BTC", "ETH"))
    assert btc["snapshots"] == 3 and btc["paired_windows"] == 1
    assert btc["spread_bps"] == {"samples": 3, "median": 100, "p90": 180}
    assert btc["bid_depth5_usd"] == {"samples": 3, "median": 6000, "p90": 8400}
    assert btc["ask_depth5_usd"] == {"samples": 3, "median": 9000, "p90": 11400}
    assert btc["median_depth_multiple_by_notional"] == {
        "30.0": {"bid": 200, "ask": 300}, "100.0": {"bid": 60, "ask": 90},
        "300.0": {"bid": 20, "ask": 30}, "150.0": {"bid": 40, "ask": 60},
    }
    assert btc["strict_touch_rate"] == .5 and btc["loose_touch_rate"] == .5
    assert btc["adverse_chase_bps"] == pytest.approx(200)
    assert btc["direct_taker_cost_bps"] == pytest.approx(105)
    assert btc["maker_first_cost_bps"] == pytest.approx((-98 + 205) / 2)
    assert btc["net_saving_bps"] == pytest.approx(51.5)
    assert btc["verdict"] == "RECOMMEND_MAKER_FIRST"
    assert eth["strict_touch_rate"] == 0 and eth["loose_touch_rate"] == 1
    assert eth["net_saving_bps"] == pytest.approx(-100)
    assert eth["verdict"] == "DO_NOT_ENABLE"
    assert report["portfolio"]["strict_touch_rate"] == .25
    assert report["portfolio"]["net_saving_bps"] == pytest.approx((51.5 - 100) / 2)
    assert report["portfolio"]["verdict"] == "DO_NOT_ENABLE"


def test_replay_empty_and_malformed_fields_do_not_invent_liquidity(tmp_path):
    path = tmp_path / "empty.db"
    with closing(sqlite3.connect(path)):
        pass
    empty = shadow.analyze_microstructure_db(path)
    assert empty["warnings"] == ["missing_book_table"]
    assert empty["portfolio"]["verdict"] == "INSUFFICIENT_DATA"
    path = tmp_path / "partial.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"CREATE TABLE {TABLE}(ts_utc TEXT, symbol TEXT, best_bid, best_ask)")
        conn.executemany(f"INSERT INTO {TABLE} VALUES (?, 'SOL', ?, ?)", [
            (START.isoformat(), 99, 101),
            ((START + timedelta(minutes=15)).isoformat(), "NaN", 102),
            ((START + timedelta(minutes=30)).isoformat(), 102, 101),
        ])
    report = shadow.analyze_microstructure_db(path)
    assert report["warnings"] == ["missing_fields:ask_depth5_usd,bid_depth5_usd,spread_bps"]
    row = report["symbols"]["SOL"]
    assert row["spread_bps"] == {"samples": 1, "median": 200, "p90": 200}
    assert row["paired_windows"] == 0 and row["strict_touch_rate"] is None
    assert row["bid_depth5_usd"]["median"] is None


def test_replay_reads_committed_wal_without_changing_source_files(tmp_path):
    path = tmp_path / "active.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA wal_autocheckpoint=0")
        with conn:
            initialize(conn)
            insert(conn, 0, "SOL", 10, 11, 900)
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        with conn:
            insert(conn, 15, "SOL", 11, 12, 850)
        before = {item.name: item.read_bytes() for item in tmp_path.iterdir()}
        report = shadow.analyze_microstructure_db(path)
        assert report["symbols"]["SOL"]["paired_windows"] == 1
        assert report["symbols"]["SOL"]["strict_touch_rate"] == .5
        after = {item.name: item.read_bytes() for item in tmp_path.iterdir()}
        assert after == before


def test_refuse_private_or_missing_inputs_without_creating_files(tmp_path):
    with pytest.raises(ValueError, match="collector database"):
        shadow.analyze_microstructure_db(tmp_path / "quantcore_live_s2d.db")
    with pytest.raises(ValueError, match="collector database"):
        shadow.analyze_microstructure_db(tmp_path / ".env")
    with pytest.raises(FileNotFoundError):
        shadow.analyze_microstructure_db(tmp_path / "missing.db")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("reason", ["emergency", "reduce_only", "circuit_breaker"])
def test_urgent_orders_never_rest(reason):
    plan = shadow.evaluate_maker_decision(9, timeout_sec=60, **{reason: True})
    assert plan.route == shadow.DIRECT_TAKER and plan.timeout_sec == 0
    assert plan.fallback_route is None


@pytest.mark.parametrize(("spread", "timeout"), [(None, 60), (0, 60), (float("nan"), 60), (5, 0), (5, -1)])
def test_invalid_passive_conditions_choose_direct(spread, timeout):
    plan = shadow.evaluate_maker_decision(spread, timeout)
    assert plan.route == shadow.DIRECT_TAKER


def test_normal_order_arms_explicit_taker_fallback():
    plan = shadow.evaluate_maker_decision(3, 60)
    assert (plan.route, plan.timeout_sec, plan.fallback_route) == ("POST_ONLY_LIMIT", 60, "DIRECT_TAKER")


class FixtureClock:
    def __init__(self):
        self.elapsed = 0

    def now(self):
        return 100 + self.elapsed

    def sleep(self, duration):
        self.elapsed += duration


def run_probe(callback, *, horizon=60, symbols="BTC/USDT:USDT,ETH-USDT"):
    clock = FixtureClock()
    calls = []

    def handler(request):
        assert request.method == "GET"
        assert str(request.url) == shadow.BOOK_TICKER
        assert not {"authorization", "x-bx-apikey", "x-mbx-apikey"} & request.headers.keys()
        at = clock.elapsed
        calls.append(at)
        result = callback(at, clock, request)
        if isinstance(result, httpx.Response):
            return result
        return httpx.Response(200, json={"code": 0, "data": [
            {"symbol": f"{symbol}-USDT", "bidPrice": bid, "askPrice": ask}
            for symbol, (bid, ask) in result.items()
        ]})

    result = shadow.run_live_maker_shadow_probe(
        symbols, horizon, 2, 10, transport=httpx.MockTransport(handler),
        monotonic=clock.now, sleep=clock.sleep,
    )
    return result, calls


def test_probe_strict_loose_windows_and_taker_chase_cost():
    def quotes(at, *_):
        if at == 10:
            btc = (98, 100)
        elif at == 20:
            btc = (97, 99)
        elif at == 60:
            btc = (98, 102)
        else:
            btc = (99, 101)
        # ETH sell strictly fills from the opposing bid, mirror of BTC buy.
        eth = (101, 102) if at == 30 else (99, 101)
        return {"BTC": btc, "ETH": eth}

    result, calls = run_probe(quotes)
    assert calls == list(range(0, 61, 2))
    btc = result["symbols"]["BTC"]
    buy, sell = btc["buy"], btc["sell"]
    assert buy["loose_touch_elapsed_sec"] == 10 and buy["strict_touch_elapsed_sec"] == 20
    assert buy["strict_touch_by_sec"] == {"15": False, "30": True, "60": True}
    assert buy["loose_touch_by_sec"] == {"15": True, "30": True, "60": True}
    assert buy["execution_route"] == "POST_ONLY_LIMIT" and buy["fallback_price"] is None
    assert buy["maker_first_cost_bps"] == pytest.approx(-98)
    assert sell["strict_touch_by_sec"] == {"15": False, "30": False, "60": False}
    assert sell["loose_touch_by_sec"]["60"] is True
    assert sell["fallback_price"] == 98 and sell["fallback_quote_elapsed_sec"] == 60
    assert sell["adverse_chase_bps"] == pytest.approx(200)
    assert sell["incremental_chase_bps"] == pytest.approx(100)
    assert sell["direct_taker_cost_bps"] == pytest.approx(105)
    assert sell["maker_first_cost_bps"] == pytest.approx(205)
    assert sell["net_saving_bps"] == pytest.approx(-100)
    assert result["symbols"]["ETH"]["sell"]["strict_touch_elapsed_sec"] == 30


def test_terminal_quote_delivered_after_timeout_never_counts_as_strict():
    def quotes(at, clock, _):
        if at == 12:
            clock.sleep(.2)
            return {"BTC": (97, 98)}
        return {"BTC": (99, 101)}

    result, _ = run_probe(quotes, horizon=12, symbols="BTC")
    buy = result["symbols"]["BTC"]["buy"]
    assert buy["strict_touch_elapsed_sec"] is None and buy["strict_touch_by_sec"]["12"] is False
    assert buy["fallback_quote_elapsed_sec"] == pytest.approx(12.2)
    assert buy["execution_route"] == "DIRECT_TAKER"
    assert buy["adverse_chase_bps"] == pytest.approx(-200)


def test_failed_polls_report_errors_and_do_not_create_fallback_prices():
    def quotes(at, clock, request):
        if at == 2:
            raise httpx.ReadTimeout("mock", request=request)
        if at == 4:
            return httpx.Response(429)
        if at == 6:
            return httpx.Response(200, content=b"{")
        return {"BTC": (99, 101), "ETH": (100, 100)}

    result, calls = run_probe(quotes, horizon=6)
    assert calls == [0, 2, 4, 6]
    assert [item["type"] for item in result["errors"]] == ["request_timeout", "http_429", "invalid_json"]
    assert result["symbols"]["ETH"]["status"] == "no_resting_quote"
    buy = result["symbols"]["BTC"]["buy"]
    assert buy["strict_touch_by_sec"]["6"] is None
    assert buy["adverse_chase_bps"] is None and buy["net_saving_bps"] is None


def test_probe_avoids_bursting_for_fractional_horizon_or_slow_request():
    def quotes(at, clock, _):
        if at == 2:
            clock.sleep(4.5)
        return {"BTC": (99, 101)}

    _, calls = run_probe(quotes, horizon=8.5, symbols="BTC")
    assert calls == [0, 2, 8.5]
    assert all(next_at - at >= 1 for at, next_at in zip(calls, calls[1:]))


def test_replay_cli_outputs_markdown_and_parseable_json(books):
    command = [sys.executable, "-B", str(SCRIPT), "--replay-db", str(books)]
    both = subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf-8", check=True).stdout
    assert "BingX Maker-first 盘口回放" in both
    data = json.loads(both.split("```json\n", 1)[1].split("\n```", 1)[0])
    assert data["symbols"]["BTC"]["strict_touch_rate"] == .5
    pure = subprocess.run(command + ["--format", "json"], cwd=ROOT,
                          capture_output=True, encoding="utf-8", check=True).stdout
    assert json.loads(pure) == data
