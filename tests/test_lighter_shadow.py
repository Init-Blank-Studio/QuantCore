from contextlib import ExitStack, closing
import json
import math
from pathlib import Path
import sqlite3

import httpx
import numpy as np
import pytest

from quantcore.ops import lighter_shadow as ls


END = 1_800_000_000_000 // (3 * ls.DAY) * (3 * ls.DAY)
NAMES = [s.removesuffix("-USDT") for s in ls.CORE]
NAMES += sorted(ls.CRYPTO - set(NAMES))[:44]
NAMES += ["ORCL", "MU", "SPX", "XAU", "BTCSPOT"]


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
        assert request.url.host == "mainnet.zklighter.elliot.ai"
        assert "authorization" not in request.headers and "cookie" not in request.headers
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
                rows.append({"t": stamp, "c": price, "V": 1_000_000 + 500 * idx})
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


def test_four_forward_books_funding_and_incremental_cache(public, state):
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
    assert desk.execute("SELECT COUNT(*) FROM equity").fetchone()[0] == 12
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

        def fail_third(db, name, *args):
            if name == ls.SQUEEZE:
                raise ls.MarketUnavailable("injected ledger failure")
            original(db, name, *args)

        monkeypatch.setattr(ls, "account", fail_third)
        with pytest.raises(ls.MarketUnavailable, match="injected"):
            ls.step(desk, cache, ls.Lighter(http, public.clock), public.end)
        assert desk.execute("SELECT COUNT(*) FROM equity").fetchone()[0] == 4
        assert desk.execute("SELECT * FROM positions ORDER BY book,symbol").fetchall() == before
        assert cache.execute("SELECT MAX(opened) FROM candles").fetchone()[0] == END - ls.BAR
        assert desk.execute("SELECT detail FROM events WHERE kind='failure'").fetchone()[0] == "injected ledger failure"

        monkeypatch.setattr(ls, "account", original)
        assert ls.step(desk, cache, ls.Lighter(http, public.clock), public.end) == "stepped"
        assert desk.execute("SELECT COUNT(*) FROM equity").fetchone()[0] == 8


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
    assert all(s in output for s in ("API 成功率 100.00%", "最大回撤", "$10k", "warmup"))
    with closing(ls.database(tmp_path / "lighter_desk.sqlite", ls.DESK_ID, "", read_only=True)) as db:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("DELETE FROM equity")


def test_hardened_timer_units():
    units = Path(ls.__file__).resolve().parents[3] / "deploy/systemd"
    for name, flag, calendar in (
        ("collector", "collect-snapshot", "*-*-* *:04,19,34,49:00 UTC"),
        ("shadow", "step", "*-*-* 00,04,08,12,16,20:11:00 UTC"),
    ):
        stem = units / f"quantcore-lighter-{name}"
        service = stem.with_suffix(".service").read_text()
        timer = stem.with_suffix(".timer").read_text()
        assert f"OnCalendar={calendar}" in timer and "Persistent=false" in timer
        assert f"Unit={stem.name}.service" in timer
        for line in ("User=quantcore", "ProtectSystem=strict", "NoNewPrivileges=true",
                     "InaccessiblePaths=-/opt/quantcore/.env -/etc/quantcore",
                     "ReadWritePaths=/opt/quantcore/data/lighter_shadow"):
            assert line in service.splitlines()
        assert f"python -B -m quantcore.ops.lighter_shadow --{flag}" in service
        assert "EnvironmentFile=" not in service
