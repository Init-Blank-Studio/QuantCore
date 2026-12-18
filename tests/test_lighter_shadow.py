from contextlib import ExitStack, closing
import json
import math
from pathlib import Path
import sqlite3

import httpx
import numpy as np
import pandas as pd
import pytest

from quantcore.ops import lighter_shadow as ls


END = 1_800_000_000_000 // (3 * ls.DAY) * (3 * ls.DAY)
NAMES = [s.removesuffix("-USDT") for s in ls.CORE]
NAMES += sorted(ls.CRYPTO - set(NAMES))[:44]
NAMES += [s for s in ("ARC", "RIVER", "ORCL", "MU", "SPX", "XAU", "BTCSPOT") if s not in NAMES]


class PublicFixture:
    def __init__(self):
        self.end = END
        self.calls = []
        self.failure = None
        self.stale = False
        self.funding_ready = False
        self.shock = END + ls.BAR
        self.names = dict(enumerate(NAMES))
        rng = np.random.default_rng(70)
        noise = rng.normal(0, 1, (len(NAMES), 440)) * np.linspace(.001, .037, len(NAMES))[:, None]
        market = rng.normal(.001, .006, 440)
        cents = np.arange(len(NAMES)) / 250
        trend = np.linspace(-.001, .0015, len(NAMES))
        changes = market[None, :] * (1 + cents[:, None]) + noise + trend[:, None]
        self.prices = 100 * np.exp(np.cumsum(changes, axis=1))
        self.base = END - 420 * ls.BAR

    def clock(self):
        return self.end + 11 * 60_000

    def __call__(self, request):
        assert request.method == "GET"
        assert "authorization" not in request.headers and "cookie" not in request.headers
        if request.url.host == "fapi.binance.com":
            params = dict(request.url.params)
            sym = params.get("symbol", "")
            if request.url.path == "/fapi/v1/klines":
                rows = getattr(self, "binance_taker", {}).get(sym)
                if rows is None:
                    return httpx.Response(400, json={"code": -1121, "msg": "Invalid symbol."})
                return httpx.Response(200, json=rows)
            if request.url.path == "/futures/data/globalLongShortAccountRatio":
                period = params.get("period", "1d")
                key = "binance_lsr_4h" if period == "4h" else "binance_lsr"
                rows = getattr(self, key, {}).get(sym)
                return httpx.Response(200, json=rows) if rows is not None else httpx.Response(400)
            if request.url.path == "/futures/data/openInterestHist":
                period = params.get("period", "1d")
                key = "binance_oi_4h" if period == "4h" else "binance_oi"
                rows = getattr(self, key, {}).get(sym)
                return httpx.Response(200, json=rows) if rows is not None else httpx.Response(400)
            raise AssertionError(f"Unexpected Binance path: {request.url.path}")
        assert request.url.host == "mainnet.zklighter.elliot.ai"
        endpoint = request.url.path.rsplit("/", 1)[1]
        params = dict(request.url.params)
        self.calls.append((endpoint, params))
        if self.failure == endpoint:
            return httpx.Response(429)
        if endpoint == "orderBookDetails":
            return httpx.Response(200, json={"code": 200, "order_book_details": [
                {"symbol": name, "market_id": idx, "status": "active",
                 "market_type": "spot" if name == "BTCSPOT" else "perp",
                 "is_frozen": False, "market_deployer": "lighter",
                 "created_at": END - 400 * ls.DAY, "supported_size_decimals": 3,
                 "min_base_amount": "0.001", "min_quote_amount": "10",
                 "maker_fee": "0.0000", "taker_fee": "0.0000"}
                for idx, name in self.names.items()
            ]})
        if endpoint == "funding-rates":
            return httpx.Response(200, json={"code": 200, "funding_rates": [
                {"symbol": name, "market_id": idx, "exchange": venue, "rate": rate}
                for idx, name in self.names.items() for venue, rate in (
                    ("lighter", .0003), ("bybit", -.0007))
            ]})
        idx = int(params["market_id"])
        assert self.names[idx] not in {"ORCL", "MU", "SPX", "XAU", "BTCSPOT"}
        if endpoint == "orderBookOrders":
            def level(price, qty):
                return {"price": str(price), "remaining_base_amount": str(qty),
                        "owner_account_index": "not-persisted"}

            return httpx.Response(200, json={"code": 200,
                "bids": [level(98, 3), level(99, .3), level(95, 250)],
                "asks": [level(104, 3), level(101, .2), level(105, 250),
                         level(101, .1)]})
        start, end = int(params["start_timestamp"]), int(params["end_timestamp"])
        if endpoint == "candles":
            assert params["resolution"] == "4h"
            rows = []
            latest = self.end - (2 if self.stale else 1) * ls.BAR
            for stamp in range((start // ls.BAR + 1) * ls.BAR,
                               min(end, latest) + 1, ls.BAR):
                price = float(self.prices[idx, (stamp-self.base)//ls.BAR])
                if stamp + ls.BAR == self.shock and idx == 0:
                    price *= 1.65
                rows.append({"t": stamp, "c": price, "h": price * 1.01,
                             "l": price * .99, "V": 1_000_000 + 500 * idx})
            # Exchange may include extra open candles. The client must discard them.
            rows.append({"t": self.end, "c": 1e9, "V": 1e9})
            return httpx.Response(200, json={"code": 200, "c": rows})
        assert endpoint == "fundings" and params["resolution"] == "1h"
        rows = []
        for stamp in range((start // ls.HOUR + 1) * ls.HOUR, end + 1, ls.HOUR):
            if not self.funding_ready and stamp < END - 10 * ls.HOUR:
                continue
            if idx == 0 and stamp == self.shock:
                rate, per_unit, direction = .9, .9, "long"
            else:
                direction = "short" if stamp % (2 * ls.HOUR) else "long"
                rate = per_unit = .01 if direction == "short" else .02
            rows.append({"timestamp": stamp // 1000, "direction": direction,
                         "rate": str(rate), "value": str(per_unit)})
        return httpx.Response(200, json={"code": 200, "fundings": rows})


@pytest.fixture
def public():
    return PublicFixture()


@pytest.fixture
def state(tmp_path):
    with ExitStack() as stack:
        yield [
            stack.enter_context(closing(ls.database(tmp_path / filename, ident, schema)))
            for filename, ident, schema in (
                ("lighter_desk.sqlite", ls.DESK_ID, ls.DESK_SCHEMA),
                ("lighter_market.sqlite", ls.MARKET_ID, ls.MARKET_SCHEMA),
                ("ohlcv_cache/market.sqlite", ls.CACHE_ID, ls.CACHE_SCHEMA),
            )
        ]


def source(public):
    return ls.Lighter(httpx.Client(transport=httpx.MockTransport(public),
                                  trust_env=False, follow_redirects=False), public.clock)


def slot(public):
    return public.clock() // ls.FRAME * ls.FRAME


def test_collector_records_depth_and_rates_once(public, state):
    _, market, _ = state
    with closing(source(public).http) as http:
        assert ls.collect(market, ls.Lighter(http, public.clock), slot(public)) == "collected"
        n = len(public.calls)
        assert n == 14
        assert ls.collect(market, ls.Lighter(http, public.clock), slot(public)) == "skip"
        assert len(public.calls) == n
    assert market.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert market.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 12
    row = market.execute("SELECT * FROM snapshots WHERE symbol='BTC-USDT'").fetchone()
    assert (row["bid"], row["ask"], row["mid"], row["spread_bps"]) == (99, 101, 100, 200.)
    assert row["buy100"] > 100 and row["sell1000"] > 100
    assert row["buy10000"] > row["buy1000"] > row["buy100"]
    assert row["maker_fee"] == row["taker_fee"] == 0 and row["min_quote"] == 10
    assert row["hourly_rate"] == .0003 and json.loads(row["other_venues"]) == {"bybit": -.0007}
    assert "owner_account_index" not in str(tuple(row))


def test_collector_rate_limit_commits_error_only(public, state):
    _, market, _ = state
    public.failure = "orderBookOrders"
    with closing(source(public).http) as http:
        with pytest.raises(ls.MarketUnavailable, match="HTTP 429"):
            ls.collect(market, ls.Lighter(http, public.clock), slot(public))
        assert ls.collect(market, ls.Lighter(http, public.clock), slot(public)) == "skip"
    assert len(public.calls) == 3
    assert market.execute("SELECT calls,errors FROM frames").fetchone()[:] == (3, 1)
    assert market.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 0


def test_collector_capacity_recycles_oldest_frames(public, tmp_path, monkeypatch):
    assert ls.MAX_PAGES * (2 * ls.PAGE_SIZE + 24) < ls.CAP_BYTES
    # Lower the page budget to exercise allocation and retention without 512 MB of writes.
    monkeypatch.setattr(ls, "MAX_PAGES", 270)
    path = tmp_path / "market.sqlite"
    with closing(ls.database(path, ls.MARKET_ID, ls.MARKET_SCHEMA)) as db:
        with closing(source(public).http) as http:
            for i in range(310):
                public.end = END + i * ls.FRAME
                ls.collect(db, ls.Lighter(http, public.clock), slot(public))
        first, total = db.execute("SELECT MIN(slot),COUNT(*) FROM frames").fetchone()
        assert first > END and 0 < total < 310
        assert db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 12 * total
        assert db.execute("PRAGMA page_count").fetchone()[0] <= 270
        assert sum(p.stat().st_size for p in tmp_path.iterdir()) <= 2 * 270 * ls.PAGE_SIZE + 32768


def test_forward_books_funding_and_incremental_cache(public, state):
    desk, _, cache = state
    with closing(source(public).http) as http:
        def run():
            return ls.step(desk, cache, ls.Lighter(http, public.clock), public.end)

        assert run() == "stepped"
        start_rows = dict(desk.execute("SELECT book,legs FROM equity"))
        assert set(start_rows) == set(ls.GATES)
        assert start_rows[ls.SQUEEZE] == 0 and start_rows[ls.FAST] == 6
        assert start_rows[ls.S2D] > 0 and start_rows[ls.N40] > 0
        assert desk.execute("SELECT ends FROM bars").fetchall()[0][0] == END
        assert desk.execute("SELECT detail FROM events WHERE kind='warmup'").fetchone()
        # A real fill from the returned book, with exact sizing and zero commission.
        for qty, vwap, mid, spread, impact, fee in desk.execute(
                "SELECT qty,vwap,mid,spread_bps,slippage_bps,fee FROM trades"):
            price = 101 if qty > 0 else 99
            next_price = 104 if qty > 0 else 98
            final_price = 105 if qty > 0 else 95
            size = abs(qty)
            expected = (min(size, .3) * price + min(max(size-.3, 0), 3) * next_price
                        + max(size-3.3, 0) * final_price) / size
            assert vwap == pytest.approx(expected)
            assert mid == 100 and spread == 200 and fee == 0
            assert impact == pytest.approx(math.copysign(1, qty) * (vwap/mid - 1) * 10_000)
        assert list(desk.execute("SELECT 1 FROM trades WHERE vwap NOT IN (99,101)"))
        n = len(public.calls)
        assert run() == "skip" and n == len(public.calls)
        public.end += ls.BAR
        public.funding_ready = True
        assert run() == "stepped"
        requests = [p for e, p in public.calls[n:] if e == "candles"]
        assert requests and all(int(p["start_timestamp"]) >= END - 1 for p in requests)
        assert not desk.execute("SELECT 1 FROM trades WHERE ends=? AND book IN (?,?,?)",
                                (public.end, ls.S2D, ls.FAST, ls.N40)).fetchone()
        assert desk.execute("SELECT qty FROM trades WHERE ends=? AND book=? AND symbol=?",
                            (public.end, ls.SQUEEZE, ls.BTC)).fetchone()[0] < 0
        prior = {book: {} for book in ls.GATES}
        for book, symbol, qty in desk.execute("SELECT book,symbol,qty FROM positions"):
            prior[book][symbol] = qty
        public.end += ls.BAR
        assert run() == "stepped"
        # Each four-hour interval pays 0.02 and receives 0.01 per long unit
        # twice each, with the opposite cash flow for a short.
        for book, funding in desk.execute("SELECT book,funding FROM equity WHERE ends=?", (public.end,)):
            expected = 0.
            for symbol, qty in prior[book].items():
                assert qty != 0
                expected += -qty * sum(
                    .02 if hour % (2 * ls.HOUR) == 0 else -.01
                    for hour in range(public.end-3*ls.HOUR, public.end+ls.HOUR, ls.HOUR))
            assert funding == pytest.approx(expected)
    assert desk.execute("SELECT COUNT(*) FROM equity").fetchone()[0] == 3 * len(ls.GATES)
    assert cache.execute("SELECT MAX(opened) FROM candles").fetchone()[0] == public.end - ls.BAR


def test_step_stale_or_partial_write_rolls_back(public, state, monkeypatch):
    desk, _, cache = state
    with closing(source(public).http) as http:
        assert ls.step(desk, cache, ls.Lighter(http, public.clock), END) == "stepped"
        before = desk.execute("SELECT * FROM positions ORDER BY book,symbol").fetchall()
        public.end += ls.BAR
        public.stale = True
        with pytest.raises(ls.MarketUnavailable, match="candle gap"):
            ls.step(desk, cache, ls.Lighter(http, public.clock), public.end)
        assert desk.execute("SELECT COUNT(*) FROM bars").fetchone()[0] == 1
        assert desk.execute("SELECT * FROM positions ORDER BY book,symbol").fetchall() == before

        public.stale = False
        original = ls.account

        def fail_third(db, name, *args, **kwargs):
            if name == ls.SQUEEZE:
                raise ls.MarketUnavailable("injected ledger failure")
            original(db, name, *args, **kwargs)

        monkeypatch.setattr(ls, "account", fail_third)
        with pytest.raises(ls.MarketUnavailable, match="injected"):
            ls.step(desk, cache, ls.Lighter(http, public.clock), public.end)
        assert desk.execute("SELECT COUNT(*) FROM equity").fetchone()[0] == len(ls.GATES)
        assert desk.execute("SELECT * FROM positions ORDER BY book,symbol").fetchall() == before
        assert cache.execute("SELECT MAX(opened) FROM candles").fetchone()[0] == END - ls.BAR
        assert desk.execute("SELECT detail FROM events WHERE kind='failure'").fetchone()[0] == "injected ledger failure"

        monkeypatch.setattr(ls, "account", original)
        assert ls.step(desk, cache, ls.Lighter(http, public.clock), public.end) == "stepped"
        assert desk.execute("SELECT COUNT(*) FROM equity").fetchone()[0] == 2 * len(ls.GATES)


def test_hourly_funding_sign_and_boundary(public):
    instrument_id = NAMES.index("BTC")
    public.funding_ready = True
    public.shock = END
    with closing(source(public).http) as http:
        api = ls.Lighter(http, public.clock)
        instrument = api.catalog()[ls.BTC]
        rows = api.funding(instrument, END - 3 * ls.HOUR, END)
        assert instrument.market_id == instrument_id
    assert set(rows) == set(range(END - 3 * ls.HOUR, END + ls.HOUR, ls.HOUR))
    assert rows[END].rate == pytest.approx(.009) and rows[END].per_unit == .9
    assert rows[END - ls.HOUR] == ls.Settlement(-.0001, -.01)


def test_cli_report_read_only(public, tmp_path, monkeypatch, capsys):
    factory = httpx.Client
    seen = []

    def client(**kwargs):
        assert kwargs["trust_env"] is kwargs["follow_redirects"] is False
        seen.append(kwargs)
        return factory(transport=httpx.MockTransport(public), **kwargs)

    monkeypatch.setattr(ls.httpx, "Client", client)
    monkeypatch.setattr(ls, "now_ms", public.clock)
    monkeypatch.setattr(ls, "PUBLIC_INTERVAL", 0.)
    args = ["--state-dir", str(tmp_path)]
    assert ls.main(["--report", *args]) == 0 and not list(tmp_path.iterdir())
    assert ls.main(["--collect-snapshot", *args]) == 0
    assert ls.main(["--step", *args]) == 0
    assert len(seen) == 2
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.sqlite")}
    assert ls.main(["--report", *args]) == 0 and len(seen) == 2
    assert all(p.read_bytes() == data for p, data in before.items())
    output = capsys.readouterr().out
    assert all(book in output for book in ls.GATES)
    assert all(s in output for s in ("API 成功率 100.00%", "最大回撤", "$10k", "RETIRED"))
    with closing(ls.database(tmp_path / "lighter_desk.sqlite", ls.DESK_ID, "", read_only=True)) as db:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("DELETE FROM equity")


def test_hardened_timer_units():
    units = Path(ls.__file__).resolve().parents[3] / "deploy/systemd"
    for name, flag, calendar in (
        ("collector", "collect-snapshot", "*-*-* *:04,19,34,49:00 UTC"),
        ("shadow", "step", "*-*-* 00,04,08,12,16,20:02:00 UTC"),
    ):
        stem = units / f"quantcore-lighter-{name}"
        service = stem.with_suffix(".service").read_text()
        timer = stem.with_suffix(".timer").read_text()
        assert f"OnCalendar={calendar}" in timer and "Persistent=false" in timer
        assert f"Unit={stem.name}.service" in timer
        for line in ("User=quantcore", "ProtectSystem=strict", "NoNewPrivileges=true",
                     "CapabilityBoundingSet=", "ProtectProc=invisible", "LockPersonality=yes",
                     "ReadWritePaths=/opt/quantcore/data/lighter_shadow"):
            assert line in service.splitlines()
        assert f"python -B -m quantcore.ops.lighter_shadow --{flag}" in service
        inaccessible = next(line for line in service.splitlines() if line.startswith("InaccessiblePaths="))
        assert " -/etc/quantcore" in inaccessible and "-/opt/quantcore/.env" in inaccessible
        for name in ("quantcore_live.db", "quantcore_paper.db", "quantcore_live_canary.db"):
            assert all(f"-/opt/quantcore/data/{name}{suffix}" in inaccessible.split("=")[1].split()
                       for suffix in ("", "-wal", "-shm"))
        assert "EnvironmentFile=" not in service


def ledger_inputs(public):
    api = source(public)
    try:
        catalog = api.catalog()
        quotes = {s: ls.OrderBook(((99.99, 100.),), ((100.01, 100.),), public.clock()) for s in ls.CORE}
        return catalog, quotes
    finally:
        api.http.close()


def squeeze_candles(end, *, high=101., low=99., latest_high=None, latest_low=None):
    rows = [ls.RangeCandle(stamp, 100., 1., high, low)
            for stamp in range(end - 16 * ls.BAR, end, ls.BAR)]
    if latest_high is not None or latest_low is not None:
        rows[-1] = ls.RangeCandle(end - ls.BAR, 100., 1., latest_high or high, latest_low or low)
    return dict.fromkeys(ls.CORE, rows)


def test_squeeze_uses_fixed_quarter_weights_four_slots_and_frozen_atr(state, public, monkeypatch):
    desk, _, _ = state
    choices = {s: (1., 10. - i) for i, s in enumerate(ls.CORE[:6])}
    monkeypatch.setattr(ls, "squeeze_signals", lambda *args: (choices, None))
    catalog, quotes = ledger_inputs(public)
    candles = squeeze_candles(END, latest_high=900.)
    targets, atrs = ls.squeeze_plan(desk, candles, {}, END, {})
    assert targets == dict.fromkeys(ls.CORE[:4], .25)
    assert atrs == dict.fromkeys(ls.CORE[:4], 2.)
    desk.execute("INSERT INTO bars VALUES (?)", (END,))
    positions = {}
    ls.account(desk, ls.SQUEEZE, END, positions, targets, catalog, quotes, {}, None, entry_atrs=atrs)
    assert len(positions) == 4
    assert all(2.49 < p.qty <= 2.5 for p in positions.values())
    assert desk.execute("SELECT gross FROM equity WHERE book=?", (ls.SQUEEZE,)).fetchone()[0] <= 1
    assert len(desk.execute("SELECT * FROM squeeze_legs WHERE opened_at=? AND entry_atr=2", (END,)).fetchall()) == 4
    monkeypatch.setattr(ls, "squeeze_signals", lambda *args: ({}, None))
    assert ls.squeeze_plan(desk, squeeze_candles(END + ls.BAR), {}, END + ls.BAR, positions) == ({}, {})


@pytest.mark.parametrize("side,reason", [(1., "STOP_2_5_ATR"), (-1., "STOP_2_5_ATR"),
                                          (1., "TIME_24H"), (-1., "TIME_24H")])
def test_squeeze_stop_or_time_exit_persists_until_closed(state, public, monkeypatch, side, reason):
    desk, _, _ = state
    catalog, quotes = ledger_inputs(public)
    monkeypatch.setattr(ls, "squeeze_signals", lambda *args: ({}, "warmup incomplete"))
    desk.execute("INSERT INTO bars VALUES (?)", (END,))
    positions = {}
    ls.account(desk, ls.SQUEEZE, END, positions, {ls.BTC: .25 * side}, catalog, quotes, {}, None,
               entry_atrs={ls.BTC: 2.})
    position = positions[ls.BTC]
    if reason == "TIME_24H":
        before = END + 5 * ls.BAR
        assert ls.squeeze_plan(desk, squeeze_candles(before), {}, before, positions)[0] == {}
        end = END + ls.DAY
        candles = squeeze_candles(end)
    else:
        end = END + ls.BAR
        candles = squeeze_candles(end, latest_low=position.entry - 5 if side > 0 else None,
                                 latest_high=position.entry + 5 if side < 0 else None)
    targets, _ = ls.squeeze_plan(desk, candles, {}, end, positions)
    assert targets == {ls.BTC: 0.}
    assert desk.execute("SELECT exit_reason FROM squeeze_legs").fetchone()[0] == reason
    # When depth or exchange size limits block an exit, the pending trigger must persist.
    later = end + ls.BAR
    assert ls.squeeze_plan(desk, squeeze_candles(later), {}, later, positions)[0] == targets
    rates = {ls.BTC: {hour: ls.Settlement(0., 0.) for hour in range(END + ls.HOUR, later + ls.HOUR, ls.HOUR)}}
    desk.execute("INSERT INTO bars VALUES (?)", (later,))
    ls.account(desk, ls.SQUEEZE, later, positions, targets, catalog, quotes, rates, END)
    assert not positions and not desk.execute("SELECT 1 FROM squeeze_legs").fetchone()


@pytest.mark.parametrize("book", ls.GATES)
def test_drawdown_exact_threshold_and_sticky_mark_only(state, public, book):
    desk, _, _ = state
    threshold = ls.DD_KILL[book]
    baseline = ls.Decimal(1000)
    boundary = baseline * (1 - threshold)
    assert not ls.dd_killed(book, baseline, boundary)
    assert ls.dd_killed(book, baseline, boundary - ls.Decimal("0.00000000000001"))
    assert not ls.dd_killed(book, baseline, boundary + ls.Decimal("0.00000000000001"))
    catalog, quotes = ledger_inputs(public)
    desk.execute("INSERT INTO bars VALUES (?)", (END,))
    desk.execute("INSERT INTO equity VALUES (?,?,?,?,?,?,?,?)", (book, END, 200., 1000., 0., 0, 0., 0))
    desk.execute("INSERT INTO bars VALUES (?)", (END + ls.BAR,))
    ls.account(desk, book, END + ls.BAR, {}, None, catalog, quotes, {}, END)
    stopped = desk.execute("SELECT state,ends,peak,equity FROM book_halts WHERE book=?", (book,)).fetchone()
    assert tuple(stopped) == (ls.STOPPED, END + ls.BAR, 1000., 200.)
    # Re-opening the SQLite database keeps the halt after any equity recovery.
    path = Path(desk.execute("PRAGMA database_list").fetchone()["file"])
    with closing(ls.database(path, ls.DESK_ID, ls.DESK_SCHEMA)) as restored:
        restored.execute("UPDATE equity SET cash=1100 WHERE book=? AND ends=?", (book, END + ls.BAR))
        restored.execute("INSERT INTO bars VALUES (?)", (END + 2 * ls.BAR,))
        ls.account(restored, book, END + 2 * ls.BAR, {}, {ls.BTC: .25}, catalog, quotes, {}, END + ls.BAR,
                   entry_atrs={ls.BTC: 2.})
        assert restored.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 0
        assert restored.execute("SELECT COUNT(*) FROM book_halts").fetchone()[0] == 1
        assert restored.execute("SELECT equity FROM equity WHERE book=? ORDER BY ends DESC",
                                (book,)).fetchone()[0] == 1100
        assert ls.STOPPED in ls.report(restored, None)


def test_existing_schema_preserves_old_equity_and_migrates_exceeded_halt(tmp_path):
    import re

    path = tmp_path / "legacy.sqlite"
    schema = re.sub(r"CREATE TABLE IF NOT EXISTS (?:squeeze_legs|book_halts) .*?WITHOUT ROWID;",
                    "", ls.DESK_SCHEMA, flags=re.S)
    with closing(ls.database(path, ls.DESK_ID, schema)) as old:
        old.execute("INSERT INTO bars VALUES (?)", (END,))
        old.execute("INSERT INTO equity VALUES (?,?,?,?,?,?,?,?)",
                    (ls.S2D, END, 750., 750., 0., 0, 0., 0))
        assert not old.execute("SELECT 1 FROM sqlite_schema WHERE name='book_halts'").fetchone()
        assert "750.00" in ls.report(old, None)
    with closing(ls.database(path, ls.DESK_ID, ls.DESK_SCHEMA)) as db:
        assert db.execute("SELECT equity FROM equity").fetchone()[0] == 750
        assert db.execute("SELECT state FROM book_halts").fetchone()[0] == ls.STOPPED
        assert not db.execute("SELECT 1 FROM squeeze_legs").fetchone()


def test_arc_river_filtered_before_n40_history_fetch(public, state, monkeypatch):
    desk, _, cache = state
    original = ls.n40_targets

    def check(market, end):
        assert ls.EXTREME_FUNDING_CLAMP_EXCLUDE == {"ARC", "RIVER"}
        assert not {"ARC-USDT", "RIVER-USDT"} & market.eligible
        assert not {"ARC-USDT", "RIVER-USDT"} & market.candles.keys()
        return original(market, end)

    monkeypatch.setattr(ls, "n40_targets", check)
    with closing(source(public).http) as http:
        assert ls.step(desk, cache, ls.Lighter(http, public.clock), END) == "stepped"
    requested = {public.names[int(p["market_id"])] for e, p in public.calls if e == "candles"}
    assert not requested & {"ARC", "RIVER"}


@pytest.mark.parametrize("evidence", ["vwap", "levels", "legacy"])
def test_bingx_paired_costs_are_read_only_and_never_approximate_missing_depth(public, state, tmp_path,
                                                                           capsys, evidence):
    _, market, _ = state
    with closing(source(public).http) as http:
        ls.collect(market, ls.Lighter(http, public.clock), slot(public))
    path = tmp_path / "bingx.sqlite"
    columns, values = {
        "vwap": ("buy1000 REAL,sell1000 REAL", (1.25, 2.5)),
        "levels": ("bids_json TEXT,asks_json TEXT", ("[[99, 50]]", "[[101, 50]]")),
        "legacy": ("bid_depth5_usd REAL,ask_depth5_usd REAL", (50_000, 50_000)),
    }[evidence]
    with closing(sqlite3.connect(path)) as db:
        db.execute(f"CREATE TABLE bingx_perp_snapshots(symbol TEXT,ts_utc TEXT,{columns})")
        for delta in (-5 * 60_000, 60_000, 5 * 60_000 + 1):
            db.execute("INSERT INTO bingx_perp_snapshots VALUES (?,?,?,?)",
                       ("BTC", ls.utc(public.clock() + delta), *values))
        db.commit()
    before = path.read_bytes()
    assert ls.main(["--report", "--state-dir", str(tmp_path),
                    "--bingx-microstructure-db", str(path)]) == 0
    output = capsys.readouterr().out
    assert "BingX vs Lighter" in output and path.read_bytes() == before
    if evidence == "legacy":
        assert "深度合计不可还原" in output
    else:
        assert "全样本 | 1 对" in output and "BTC-USDT | 1 对" in output and "ETH-USDT | 0 对" in output
        assert ("BingX 买/卖 6.250/7.500" if evidence == "vwap" else "BingX 买/卖 105.000/105.000") in output
        assert "工作日" in output and "周末" in output and "UTC " in output


def test_fct_uses_disjoint_8h_settlements_average_rank_and_prior_close_z(public):
    end = END
    first = end - 727 * ls.HOUR
    hourly = {}
    groups = {}
    for i, symbol in enumerate(ls.CORE):
        groups[symbol] = [.001 * max(1, i)] * 91
        hourly[symbol] = {}
    groups[ls.CORE[-1]][-1] += .005
    groups[ls.CORE[-2]][-1] -= .030
    for symbol in ls.CORE:
        hourly[symbol] = {first + i * ls.HOUR: ls.Settlement(total / 8, 0)
                          for i, total in enumerate(np.repeat(groups[symbol], 8))}
        hourly[symbol][end + ls.HOUR] = ls.Settlement(99., 0)
    # Construct exactly the 721-hour base window to verify neither a future
    # value nor a partial first 8H bin can replace the missing boundary.
    base = {s: {k: v for k, v in rows.items() if k >= end - 720 * ls.HOUR}
            for s, rows in hourly.items()}
    incomplete, message = ls.fct_funding_inputs(base, end)
    assert incomplete is None and "721/728" in message
    settlements, message = ls.fct_funding_inputs(hourly, end)
    assert message is None and settlements.shape == (91, 12)
    np.testing.assert_allclose(settlements, pd.DataFrame(groups))
    assert settlements.index[-1] == 90

    candles = {
        s: [ls.Candle(end - (91-j)*ls.BAR, float(p), 1.) for j, p in enumerate(public.prices[i, :91])]
        for i, s in enumerate(ls.CORE)
    }
    score, z, returns = ls.fct_inputs(candles, settlements)
    expected_scores = pd.DataFrame(groups).tail(3).mean().rank(pct=True)
    expected_scores[ls.CORE[-1]] += .5
    expected_scores[ls.CORE[-2]] -= .5
    pd.testing.assert_series_equal(score, expected_scores)
    assert score[ls.CORE[0]] == score[ls.CORE[1]]
    for s in ls.CORE:
        logs = np.log([x.close for x in candles[s]])
        past = logs[6:-1] - logs[:-7]
        z_expected = ((logs[-1] - logs[-7]) - np.mean(past)) / np.std(past, ddof=1)
        assert len(past) == 84 and z[s] == pytest.approx(z_expected)
        np.testing.assert_allclose(returns[s], np.diff(logs)[-84:])


def test_fct_momentum_veto_ties_and_hysteresis_median_exit():
    score = pd.Series(dict(zip(ls.CORE, range(12), strict=True)), dtype=float)
    z = pd.Series(0., index=ls.CORE)
    blocked_long, blocked_short = ls.CORE[0], ls.CORE[11]
    z[blocked_long], z[blocked_short] = -2.00001, 2.00001
    retained_long, retained_short = ls.CORE[4], ls.CORE[7]
    z[retained_long], z[retained_short] = -2., 2.
    cold = ls.fct_hysteresis(score, z, {})
    assert blocked_long not in cold and blocked_short not in cold
    assert retained_long not in cold and retained_short not in cold
    previous = {retained_long: .1, retained_short: -.1, blocked_long: .1, blocked_short: -.1}
    membership = ls.fct_hysteresis(score, z, previous)
    assert membership[retained_long] == pytest.approx(.1)
    assert membership[retained_short] == pytest.approx(-.1)
    assert blocked_long not in membership and blocked_short not in membership
    assert sum(membership.values()) == pytest.approx(0.)
    assert sum(abs(w) for w in membership.values()) == pytest.approx(.60)

    crossed = score.copy()
    crossed[retained_long] = score.median()
    crossed[retained_short] = score.median()
    update = ls.fct_hysteresis(crossed, z, membership)
    assert retained_long not in update and retained_short not in update
    with_ties = ls.fct_hysteresis(pd.Series(1., index=ls.CORE), z, update)
    assert with_ties == {}


def test_fct_uses_exact_84_closed_returns_18_percent_and_caps():
    names = ls.CORE[:2]
    base = np.random.default_rng(100).normal(0, .04, (84, 2))
    raw = dict(zip(names, (.3, -.3), strict=True))
    sample = pd.DataFrame(np.vstack([[1., -1.], base]), columns=names)
    target = ls.fct_scale(raw, sample)
    vector = np.array(list(target.values()))
    realized = np.sqrt(float(vector @ np.cov(base, rowvar=False) @ vector) * 2190)
    assert realized == pytest.approx(.18)
    assert sum(abs(w) for w in target.values()) < .60

    small = sample * .001
    assert ls.fct_scale(raw, small) == raw
    clipped = ls.fct_scale({names[0]: .9, names[1]: -.1}, small)
    assert clipped[names[0]] == pytest.approx(.45)
    assert sum(abs(w) for w in clipped.values()) == pytest.approx(.50)
    assert ls.fct_scale(raw, sample.tail(83)) == {}


def test_four_book_database_upgrades_without_backfill_or_t0_reset(tmp_path, public, monkeypatch):
    legacy = ls.DESK_SCHEMA.replace(
        """CREATE TABLE IF NOT EXISTS fct_hyst_state (
    slot INTEGER PRIMARY KEY CHECK(slot=1), ends INTEGER NOT NULL REFERENCES bars(ends),
    memberships TEXT NOT NULL
);
""", "")
    path = tmp_path / "lighter_desk.sqlite"
    four = {book: gate for book, gate in ls.GATES.items() if book not in ls.ADDON_T0}
    with (closing(ls.database(tmp_path / "cache.sqlite", ls.CACHE_ID, ls.CACHE_SCHEMA)) as cache,
          closing(source(public).http) as http):
        with monkeypatch.context() as old, closing(ls.database(path, ls.DESK_ID, legacy)) as desk:
            old.setattr(ls, "GATES", four)
            old.setattr(ls, "fct_plan", lambda *args: (None, None))
            old.setattr(ls, "taker_plan", lambda *args: None)
            old.setattr(ls, "oi_lsr_plan", lambda *args: None)
            old.setattr(ls, "super5_net_targets", lambda *args: None)
            old.setattr(ls, "alpha100_plan", lambda *args: None)
            old.setattr(ls, "alpha200_plan", lambda *args, **kwargs: None)
            old.setattr(ls, "alpha300_plan", lambda *args, **kwargs: None)
            for end in (END, END + ls.BAR):
                public.end = end
                assert ls.step(desk, cache, ls.Lighter(http, public.clock), end) == "stepped"
            original = {
                name: [tuple(r) for r in desk.execute(f"SELECT * FROM {name} ORDER BY 1,2")]
                for name in ("equity", "trades", "events")
            }
            assert not desk.execute("SELECT 1 FROM sqlite_schema WHERE name='fct_hyst_state'").fetchone()
            assert len(original["equity"]) == 8

        with closing(ls.database(path, ls.DESK_ID, ls.DESK_SCHEMA)) as desk:
            third = END + 2 * ls.BAR
            public.end = third
            assert ls.step(desk, cache, ls.Lighter(http, public.clock), third) == "stepped"
            assert [r["ends"] for r in desk.execute("SELECT ends FROM bars ORDER BY ends")] == [
                END, END + ls.BAR, third,
            ]
            for name in ("equity", "trades", "events"):
                assert [tuple(r) for r in desk.execute(
                    f"SELECT * FROM {name} WHERE ends<? ORDER BY 1,2", (third,)
                )] == original[name]
            assert desk.execute("SELECT COUNT(*) FROM equity").fetchone()[0] == 8 + len(ls.GATES)
            row = desk.execute("SELECT ends,cash,equity,funding,legs FROM equity WHERE book=?", (ls.FCT,)).fetchone()
            assert tuple(row) == (third, 1000., 1000., 0., 0)
            taker_row = desk.execute("SELECT ends,cash,equity,funding,legs FROM equity WHERE book=?", (ls.TAKER,)).fetchone()
            assert tuple(taker_row) == (third, 1000., 1000., 0., 0)
            assert desk.execute("SELECT ends FROM events WHERE kind='fct_t0'").fetchone()[0] == third
            assert desk.execute("SELECT ends FROM events WHERE kind='taker_t0'").fetchone()[0] == third
            assert desk.execute("SELECT 1 FROM events WHERE ends=? AND kind='fct_warmup'", (third,)).fetchone()
            assert ls.step(desk, cache, ls.Lighter(http, public.clock), third) == "skip"
            rep = ls.report(desk, None)
            assert "T0_FCT" in rep and "T0_TAKER" in rep
            assert desk.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_fct_decides_only_on_8h_closes_and_preserves_membership_after_reopen(public, state, monkeypatch):
    desk, _, cache = state
    public.funding_ready = True
    # First session picks CORE[2]; subsequent score changes move it out of the
    # cold entry set while keeping it on the long side of the median.
    initial = pd.Series(dict(zip(ls.CORE, range(12), strict=True)), dtype=float)
    stable = initial.copy()
    stable.iloc[2], stable.iloc[4] = initial.iloc[4], initial.iloc[2]
    crossed = stable.copy()
    crossed.iloc[2] = 8.5
    returns = pd.DataFrame(np.random.default_rng(74).normal(0., .001, (84, 12)), columns=ls.CORE)
    decisions = []

    def inputs(candles, settlements):
        score = (initial if public.end == END else stable if public.end == END + 2 * ls.BAR else crossed)
        decisions.append(public.end)
        return score, pd.Series(0., index=ls.CORE), returns

    monkeypatch.setattr(ls, "fct_inputs", inputs)
    with closing(source(public).http) as http:
        assert ls.step(desk, cache, ls.Lighter(http, public.clock), END) == "stepped"
        opening = desk.execute("SELECT ends,memberships FROM fct_hyst_state").fetchone()
        assert opening["ends"] == END and json.loads(opening["memberships"])[ls.CORE[2]] > 0
        public.end += ls.BAR
        assert ls.step(desk, cache, ls.Lighter(http, public.clock), public.end) == "stepped"
        assert decisions == [END]
        assert desk.execute("SELECT ends FROM fct_hyst_state").fetchone()[0] == END
        assert not desk.execute("SELECT 1 FROM trades WHERE ends=? AND book=?",
                                (public.end, ls.FCT)).fetchone()

        db_path = Path(desk.execute("PRAGMA database_list").fetchone()["file"])
        with closing(ls.database(db_path, ls.DESK_ID, ls.DESK_SCHEMA)) as reopened:
            public.end += ls.BAR
            assert ls.step(reopened, cache, ls.Lighter(http, public.clock), public.end) == "stepped"
            assert json.loads(reopened.execute("SELECT memberships FROM fct_hyst_state").fetchone()[0])[
                ls.CORE[2]] > 0
            public.end += ls.BAR
            assert ls.step(reopened, cache, ls.Lighter(http, public.clock), public.end) == "stepped"
            public.end += ls.BAR
            before = tuple(reopened.execute("SELECT ends,memberships FROM fct_hyst_state").fetchone())
            account = ls.account

            def fail_fct(db, name, *args, **kwargs):
                if name == ls.FCT:
                    raise ls.MarketUnavailable("injected FCT commit failure")
                account(db, name, *args, **kwargs)

            with monkeypatch.context() as inject:
                inject.setattr(ls, "account", fail_fct)
                with pytest.raises(ls.MarketUnavailable, match="FCT commit failure"):
                    ls.step(reopened, cache, ls.Lighter(http, public.clock), public.end)
            assert tuple(reopened.execute("SELECT ends,memberships FROM fct_hyst_state").fetchone()) == before
            assert not reopened.execute("SELECT 1 FROM bars WHERE ends=?", (public.end,)).fetchone()
            assert ls.step(reopened, cache, ls.Lighter(http, public.clock), public.end) == "stepped"
            membership = json.loads(reopened.execute("SELECT memberships FROM fct_hyst_state").fetchone()[0])
            assert ls.CORE[2] not in membership or membership[ls.CORE[2]] < 0
            assert decisions == [END, END + 2 * ls.BAR, END + 4 * ls.BAR, END + 4 * ls.BAR]
            assert "T0_FCT" in ls.report(reopened, None)


def test_fct_uses_six_percent_execution_deadband(state, public):
    desk, _, _ = state
    catalog, quotes = ledger_inputs(public)
    positions = {}
    desk.execute("INSERT INTO bars VALUES (?)", (END,))
    ls.account(desk, ls.FCT, END, positions, {ls.BTC: .059}, catalog, quotes, {}, None)
    assert not positions
    assert desk.execute("SELECT blocked FROM equity WHERE book=?", (ls.FCT,)).fetchone()[0] == 1
    end = END + 2 * ls.BAR
    desk.execute("INSERT INTO bars VALUES (?)", (end,))
    ls.account(desk, ls.FCT, end, positions, {ls.BTC: .061}, catalog, quotes, {}, END)
    assert positions[ls.BTC].qty > 0
    assert desk.execute("SELECT COUNT(*) FROM trades WHERE book=?", (ls.FCT,)).fetchone()[0] == 1


def test_taker_n40_targets_ranks_top40_and_selects_8l_8s():
    end = END
    daily = {}
    for i in range(45):
        sym = f"COIN{i:02d}-USDT"
        qv = 1_000_000.0 * (50 - i)
        ratio = 0.40 + 0.005 * i
        rows = [(end - (30 - d) * ls.DAY, qv, qv * ratio) for d in range(30)]
        daily[sym] = rows
    weights = ls.taker_n40_targets(daily, end)
    assert weights is not None and len(weights) == 16
    longs = sorted(s for s, w in weights.items() if w > 0)
    shorts = sorted(s for s, w in weights.items() if w < 0)
    assert shorts == [f"COIN{i:02d}-USDT" for i in range(8)]
    assert longs == [f"COIN{i:02d}-USDT" for i in range(32, 40)]
    assert abs(sum(weights.values())) < 1e-12
    assert abs(sum(abs(w) for w in weights.values()) - 1.0) < 1e-12
    assert ls.taker_n40_targets({k: daily[k] for k in list(daily)[:15]}, end) is None


def test_taker_plan_skips_cleanly_without_breaking_other_books(public, state):
    desk, _, cache = state
    with closing(source(public).http) as http:
        assert ls.step(desk, cache, ls.Lighter(http, public.clock), END) == "stepped"
        assert desk.execute("SELECT COUNT(*) FROM equity").fetchone()[0] == len(ls.GATES)
        assert desk.execute("SELECT 1 FROM events WHERE ends=? AND kind='taker_skip'", (END,)).fetchone()
        assert desk.execute("SELECT 1 FROM events WHERE ends=? AND kind='taker_t0'", (END,)).fetchone()


def test_taker_n40_executes_16_legs_end_to_end_and_settles_funding(public, state):
    desk, _, cache = state
    # Populate 20 eligible Lighter symbols with deterministic closed Binance daily klines
    crypto_names = [n for n in public.names.values() if n in ls.CRYPTO and n not in ls.EXTREME_FUNDING_CLAMP_EXCLUDE][:20]
    public.binance_taker = {}
    for idx, name in enumerate(crypto_names):
        qv = 1_000_000.0 * (25 - idx)
        ratio = 0.42 + 0.008 * idx
        public.binance_taker[name + "USDT"] = [
            [END - (30 - d) * ls.DAY, "100", "101", "99", "100", "10000",
             END - (30 - d) * ls.DAY + ls.DAY - 1, f"{qv:.2f}", 100, "5000", f"{qv * ratio:.2f}", "0"]
            for d in range(30)
        ]
    with closing(source(public).http) as http:
        assert ls.step(desk, cache, ls.Lighter(http, public.clock), END) == "stepped"
        legs = desk.execute("SELECT legs FROM equity WHERE book=? AND ends=?", (ls.TAKER, END)).fetchone()[0]
        assert legs == 16
        assert desk.execute("SELECT COUNT(*) FROM trades WHERE book=?", (ls.TAKER,)).fetchone()[0] == 16
        assert "T0_TAKER" in ls.report(desk, None)


def test_oi_lsr_and_super5_net_execute_cleanly(public, state):
    desk, _, cache = state
    public.binance_lsr = {}
    public.binance_oi = {}
    for idx, sym in enumerate(ls.CORE):
        bsym = sym.removesuffix("-USDT") + "USDT"
        ratio = 0.8 + 0.15 * idx
        public.binance_lsr[bsym] = [
            {"timestamp": END - (10 - d) * ls.DAY, "longShortRatio": f"{ratio:.4f}"}
            for d in range(10)
        ]
        public.binance_oi[bsym] = [
            {"timestamp": END - (10 - d) * ls.DAY, "sumOpenInterestValue": f"{1e8 * (1 + 0.01 * (idx - 5) * d / 10):.2f}"}
            for d in range(10)
        ]
    with closing(source(public).http) as http:
        assert ls.step(desk, cache, ls.Lighter(http, public.clock), END) == "stepped"
        oi_legs = desk.execute("SELECT legs FROM equity WHERE book=? AND ends=?", (ls.OILSR, END)).fetchone()[0]
        s5_legs = desk.execute("SELECT legs FROM equity WHERE book=? AND ends=?", (ls.SUPER5, END)).fetchone()[0]
        assert oi_legs == 6
        assert s5_legs >= 6
        rep = ls.report(desk, None)
        assert "T0_OILSR" in rep and "T0_SUPER5" in rep


def test_alpha100_duo_rocket_executes_at_8h_and_skips_cleanly(public, state):
    desk, _, cache = state
    public.binance_lsr_4h = {}
    public.binance_oi_4h = {}
    for idx, sym in enumerate(ls.CORE):
        bsym = sym.removesuffix("-USDT") + "USDT"
        ratio = 0.75 + 0.12 * idx
        public.binance_lsr_4h[bsym] = [
            {"timestamp": END - (45 - d) * ls.BAR, "longShortRatio": f"{ratio:.4f}"}
            for d in range(45)
        ]
        public.binance_oi_4h[bsym] = [
            {"timestamp": END - (45 - d) * ls.BAR, "sumOpenInterestValue": f"{1e8 * (1 + 0.01 * (idx - 5) * d / 45):.2f}"}
            for d in range(45)
        ]
    with closing(source(public).http) as http:
        assert ls.step(desk, cache, ls.Lighter(http, public.clock), END) == "stepped"
        legs = desk.execute("SELECT legs FROM equity WHERE book=? AND ends=?", (ls.ALPHA100, END)).fetchone()[0]
        gross = desk.execute("SELECT gross FROM equity WHERE book=? AND ends=?", (ls.ALPHA100, END)).fetchone()[0]
        assert legs == 6
        assert 1.8 <= gross <= 2.25
        rep = ls.report(desk, None)
        assert "T0_ALPHA100" in rep
    # Verify exact 1.5x IS MaxDD kill line
    assert ls.DD_KILL[ls.ALPHA100] == ls.Decimal("0.29223618328005496")


def test_alpha200_trio_eq_executes_at_8h_and_skips_cleanly(public, state):
    desk, _, cache = state
    # Directly verify pure target builder math (16+ symbols, 8L/8S, exact 1.0x gross)
    metrics_ok = {}
    ret3_ok = {}
    for idx in range(18):
        sym = f"COIN{idx:02d}-USDT"
        ratio = 0.70 + 0.10 * idx
        lsr_rows = [(END - (22 - d) * ls.BAR, ratio + 0.01 * d * (idx - 8)) for d in range(22)]
        oi_rows = [(END - (22 - d) * ls.BAR, 1e8 * (1 + 0.02 * (idx - 8) * d / 22)) for d in range(22)]
        metrics_ok[sym] = (lsr_rows, oi_rows)
        ret3_ok[sym] = 0.05 if idx >= 9 else -0.05
    w_top40 = ls.oi_lsr_top40_3d_targets(metrics_ok, ret3_ok, top_k=8)
    assert w_top40 is not None and len(w_top40) == 16
    assert abs(sum(abs(v) for v in w_top40.values()) - 1.0) < 1e-9
    assert abs(sum(w_top40.values())) < 1e-9

    # Skip cleanly when below minimum pool (16)
    assert ls.oi_lsr_top40_3d_targets(dict(list(metrics_ok.items())[:10]), ret3_ok) is None

    # End-to-end step(): skips cleanly when mock catalog has <16 eligible coins for Top-40 OI,
    # leaving all other books unaffected.
    with closing(source(public).http) as http:
        assert ls.step(desk, cache, ls.Lighter(http, public.clock), END) == "stepped"
        ev = desk.execute("SELECT * FROM events WHERE kind='alpha200_skip' ORDER BY ends DESC LIMIT 1").fetchone()
        assert ev is not None
    assert ls.DD_KILL[ls.ALPHA200] == ls.Decimal("0.27750000000000000")
    assert ls.ALPHA200_TARGET_GROSS == 2.33
    assert ls.ALPHA200_MAX_GROSS == 3.50


def test_retired_books_flatten_and_freeze_without_extra_fetches(public, state, monkeypatch):
    desk, _, cache = state
    with closing(source(public).http) as http:
        api = ls.Lighter(http, public.clock)
        # Bar 1: normal run (unretired) so FAST/N40/FCT open positions
        assert ls.step(desk, cache, api, END) == "stepped"
        open_before = desk.execute(
            "SELECT COUNT(*) FROM positions WHERE book IN (?,?,?,?,?)",
            tuple(sorted(ls.RETIRED_BOOKS)),
        ).fetchone()[0]
        assert open_before > 0

        # Ensure retired strategy planners are NEVER called once retired
        for fn in ("n40_targets", "squeeze_plan", "fct_plan", "super5_net_targets"):
            def boom(*args, _fn=fn, **kwargs):
                raise AssertionError(f"Retired planner {_fn} must not run")
            monkeypatch.setattr(ls, fn, boom)

        # Bar 2: retire stale books -> flattens open positions & logs book_retired
        public.end = END + ls.BAR
        assert ls.step(desk, cache, api, public.end, retired=ls.RETIRED_BOOKS) == "stepped"
        open_after = desk.execute(
            "SELECT COUNT(*) FROM positions WHERE book IN (?,?,?,?,?)",
            tuple(sorted(ls.RETIRED_BOOKS)),
        ).fetchone()[0]
        assert open_after == 0
        retired_events = desk.execute(
            "SELECT COUNT(*) FROM events WHERE kind LIKE 'book_retired:%' AND ends=?", (public.end,)
        ).fetchone()[0]
        assert retired_events >= 1
        trades_bar2 = desk.execute(
            "SELECT COUNT(*) FROM trades WHERE ends=? AND book IN (?,?,?,?,?)",
            (public.end, *sorted(ls.RETIRED_BOOKS)),
        ).fetchone()[0]
        assert trades_bar2 == open_before
        eq_bar2 = {
            r["book"]: r["equity"]
            for r in desk.execute("SELECT book, equity FROM equity WHERE ends=?", (public.end,))
        }

        # Bar 3: retired books stay frozen (0 trades, identical equity)
        public.end += ls.BAR
        assert ls.step(desk, cache, api, public.end, retired=ls.RETIRED_BOOKS) == "stepped"
        trades_bar3 = desk.execute(
            "SELECT COUNT(*) FROM trades WHERE ends=? AND book IN (?,?,?,?,?)",
            (public.end, *sorted(ls.RETIRED_BOOKS)),
        ).fetchone()[0]
        assert trades_bar3 == 0
        eq_bar3 = {
            r["book"]: r["equity"]
            for r in desk.execute("SELECT book, equity FROM equity WHERE ends=?", (public.end,))
        }
        for book in ls.RETIRED_BOOKS:
            assert eq_bar3[book] == pytest.approx(eq_bar2[book])
        rep = ls.report(desk, None)
        assert " | RETIRED" in rep


def test_alpha200_dd_governor_dynamic_gross_and_l2_filter(state):
    desk, _, _ = state
    # 1. dd_governor_mult boundaries
    assert ls.dd_governor_mult(0.0) == pytest.approx(1.0)
    assert ls.dd_governor_mult(0.08) == pytest.approx(1.0)
    assert ls.dd_governor_mult(0.13) == pytest.approx(0.725)
    assert ls.dd_governor_mult(0.18) == pytest.approx(0.45)
    assert ls.dd_governor_mult(0.25) == pytest.approx(0.45)

    # 2. Warmup gross (no bars yet) -> conservative 1.80x
    assert ls.alpha200_dynamic_gross(desk) == pytest.approx(ls.ALPHA200_WARMUP_GROSS)

    # 3. 35 bars with steady volatility -> VT35 scales dynamically, then DD throttles it
    t0 = END - 35 * ls.BAR
    eq = 1000.0
    for i in range(35):
        r = 0.008 if i % 2 == 0 else -0.006
        eq *= (1.0 + r)
        desk.execute("INSERT INTO bars VALUES (?)", (t0 + i * ls.BAR,))
        desk.execute("INSERT INTO equity VALUES (?,?,?,?,?,?,?,?)", (ls.ALPHA200, t0 + i * ls.BAR, eq, eq, 2.0, 12, 0.0, 0))
    g_normal = ls.alpha200_dynamic_gross(desk)
    assert ls.ALPHA200_MIN_GROSS <= g_normal <= ls.ALPHA200_MAX_GROSS
    # Induce 15% drawdown -> must throttle sharply below g_normal
    eq_dd = eq * 0.85
    desk.execute("INSERT INTO bars VALUES (?)", (t0 + 35 * ls.BAR,))
    desk.execute("INSERT INTO equity VALUES (?,?,?,?,?,?,?,?)", (ls.ALPHA200, t0 + 35 * ls.BAR, eq_dd, eq_dd, 2.0, 12, 0.0, 0))
    g_dd = ls.alpha200_dynamic_gross(desk)
    assert g_dd < g_normal * 0.75

    # 4. Lighter L2 liquidity filter skips wide-spread / thin-depth altcoins and backfills next ranked coin
    metrics_ok = {}
    ret3_ok = {}
    for idx in range(20):
        sym = f"ALT{idx:02d}-USDT"
        lsr_rows = [(END - (22 - d) * ls.BAR, 0.70 + 0.10 * idx) for d in range(22)]
        oi_rows = [(END - (22 - d) * ls.BAR, 1e8 * (1 + 0.02 * (idx - 9) * d / 22)) for d in range(22)]
        metrics_ok[sym] = (lsr_rows, oi_rows)
        ret3_ok[sym] = 0.05 if idx >= 10 else -0.05
    base_picked = ls.oi_lsr_top40_3d_targets(metrics_ok, ret3_ok, top_k=8)
    assert base_picked is not None and len(base_picked) == 16
    worst_short = next(s for s, w in base_picked.items() if w < 0)
    best_long = next(s for s, w in base_picked.items() if w > 0)
    illiquid = {worst_short, best_long}
    picked = ls.oi_lsr_top40_3d_targets(
        metrics_ok, ret3_ok, top_k=8, liquid_check=lambda s: s not in illiquid,
    )
    assert picked is not None and len(picked) == 16
    assert worst_short not in picked and best_long not in picked
    assert abs(sum(abs(v) for v in picked.values()) - 1.0) < 1e-9
    assert abs(sum(picked.values())) < 1e-9

    # book_is_liquid rejects wide spread (>12 bps) and accepts tight deep book
    deep_ok = ls.OrderBook(((99.98, 50.0),), ((100.02, 50.0),), END)
    wide_bad = ls.OrderBook(((99.90, 50.0),), ((100.10, 50.0),), END)
    thin_bad = ls.OrderBook(((99.99, 1.0),), ((100.01, 1.0),), END)
    assert ls.book_is_liquid(deep_ok) is True
    assert ls.book_is_liquid(wide_bad) is False
    assert ls.book_is_liquid(thin_bad) is False


def test_alpha300_quad_whale_fade_math_l2_filter_and_skip(public, state):
    desk, _, cache = state
    whale_map = {
        f"ALT{idx:02d}-USDT": [(END - (44 - d) * ls.BAR, 0.8 + 0.08 * idx) for d in range(44)]
        for idx in range(20)
    }
    base_w = ls.whale_fade_top40_targets(whale_map, top_k=8)
    assert base_w is not None and len(base_w) == 16
    assert abs(sum(abs(v) for v in base_w.values()) - 1.0) < 1e-9
    assert abs(sum(base_w.values())) < 1e-9
    # Fading crowded whale longs: highest ratio (ALT19) must be short, lowest (ALT00) must be long
    assert base_w["ALT19-USDT"] < 0 and base_w["ALT00-USDT"] > 0

    # L2 filter skips wide/illiquid altcoins and backfills next ranked coins
    filt_w = ls.whale_fade_top40_targets(
        whale_map, top_k=8, liquid_check=lambda s: s not in {"ALT00-USDT", "ALT19-USDT"},
    )
    assert filt_w is not None and len(filt_w) == 16
    assert "ALT00-USDT" not in filt_w and "ALT19-USDT" not in filt_w
    assert "ALT01-USDT" in filt_w and "ALT18-USDT" in filt_w

    # Skip cleanly when below minimum pool (16)
    assert ls.whale_fade_top40_targets(dict(list(whale_map.items())[:10])) is None

    # End-to-end step(): skips cleanly without breaking any other book
    with closing(source(public).http) as http:
        assert ls.step(desk, cache, ls.Lighter(http, public.clock), END) == "stepped"
        ev = desk.execute("SELECT * FROM events WHERE kind='alpha300_skip' ORDER BY ends DESC LIMIT 1").fetchone()
        assert ev is not None
    assert ls.DD_KILL[ls.ALPHA300] == ls.Decimal("0.29850000000000000")
