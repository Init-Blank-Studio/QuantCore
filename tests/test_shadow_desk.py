from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal
import math
from pathlib import Path
import sqlite3

import httpx
import numpy as np
import pytest

from quantcore.ops import shadow_desk as desk


END = 6_933 * 3 * desk.DAY
COIN = desk.BTC
OTHER = "ALT0-USDT"
LOT = desk.Lot(Decimal(".01"), Decimal(".01"), Decimal("5"))


class FixtureMarket:
    def __init__(self):
        self.calls = []
        self.price = 100.
        self.dvol = True
        self.missing = False
        self.no_funding = False
        self.extra = {f"ALT{i}-USDT" for i in range(40)}

    def begin(self):
        self.calls.append("begin")

    def market(self, end, required, refresh_pool):
        self.calls.append(("market", refresh_pool))
        names = required | (self.extra if refresh_pool else set())
        bars = [desk.Candle(t, self.price, 1000.) for t in
                range(end - desk.WARMUP * desk.BAR, end, desk.BAR)]
        candles = {s: bars for s in names}
        if self.missing:
            candles[COIN] = bars[:-1]
        return desk.Market(candles, dict.fromkeys(names, LOT), names)

    def quotes(self, symbols, end):
        self.calls.append("quotes")
        return dict.fromkeys(symbols, desk.Quote(self.price - .1, self.price + .1))

    def funding(self, slots):
        self.calls.append("funding")
        return {} if self.no_funding else {s: dict.fromkeys(times, desk.Funding(.001, self.price)) for s, times in slots.items()}

    def rest_dvol(self, coin, end):
        return [[end - 2 * desk.HOUR, 0, 0, 0, 55. if coin == "BTC" else 65.]] if self.dvol else []


@pytest.fixture
def run(tmp_path, monkeypatch):
    # Deterministic target weights isolate the independent accounting calculation.
    monkeypatch.setattr(desk, "core_targets", lambda history, end, dvol: (
        {COIN: .20}, {COIN: .16} if dvol else None,
    ))
    monkeypatch.setattr(desk, "n40_targets", lambda market, end: ({COIN: -.10, OTHER: .10}, 40))
    path = tmp_path / "shadow.sqlite"
    with closing(desk.open_desk(path)) as db:
        yield db, FixtureMarket(), tmp_path / "collector.sqlite"


def snapshot(db, book, end):
    return db.execute("SELECT * FROM shadow_equity WHERE book_id=? AND bar_ts_utc=?",
                      (book, desk.iso(end))).fetchone()


def frozen_state(db):
    tables = ("shadow_equity", "shadow_positions", "shadow_trades", "shadow_sleeve")
    return [list(db.execute(f"SELECT * FROM {table}")) for table in tables]


def test_book_evolution_and_exact_reconciliation(run, capsys):
    db, source, collector = run
    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert desk.step(db, source, collector, END) == ("ok", None)
    all_quantities = {
        desk.ANCHOR: {COIN: 2.}, desk.D1A: {COIN: 1.6}, desk.STATIC: {COIN: 1.10},
        desk.DB12: {COIN: 2.}, desk.N40: {COIN: -1., OTHER: 1.},
        desk.COMBO: {COIN: 1.10},
    }
    source.price = 110.
    for offset in (desk.BAR, 2 * desk.BAR):
        assert desk.step(db, source, collector, END + offset) == ("ok", None)
    assert db.execute("SELECT COUNT(*) FROM shadow_equity").fetchone()[0] == 18
    assert db.execute("SELECT COUNT(*) FROM shadow_trades").fetchone()[0] == 7
    assert db.execute("SELECT MIN(bar_ts_utc) FROM shadow_equity").fetchone()[0] == desk.iso(END)

    for book, quantities in all_quantities.items():
        first = snapshot(db, book, END)
        fills = {s: 100. * (1 + math.copysign(.000228, q)) for s, q in quantities.items()}
        fees = sum(abs(q) * fills[s] * .001 for s, q in quantities.items())
        slip = sum(abs(q) * .0228 for q in quantities.values())
        assert first["commission"] == pytest.approx(fees)
        assert first["slippage"] == pytest.approx(slip)
        assert first["cash"] == pytest.approx(1000 - fees)
        assert first["equity"] == pytest.approx(1000 - fees - slip)
        assert first["legs"] == len(quantities)
        assert first["l1_median_bps"] == pytest.approx(20.)
        if book == desk.COMBO:
            assert first["blocked_legs"] == 1
        mark_only = snapshot(db, book, END + desk.BAR)
        assert mark_only["funding"] == 0.
        settled = snapshot(db, book, END + 2 * desk.BAR)
        cashflow = -sum(quantities.values()) * 110. * .001
        unrealized = sum(q * (110 - fills[s]) for s, q in quantities.items())
        assert settled["funding"] == pytest.approx(cashflow)
        assert settled["cash"] == pytest.approx(1000 - fees + cashflow)
        assert settled["unrealized_pnl"] == pytest.approx(unrealized)
        assert settled["equity"] == pytest.approx(1000 - fees + cashflow + unrealized)
        assert settled["gross_exposure"] == pytest.approx(
            sum(abs(q) for q in quantities.values()) * 110 / settled["equity"]
        )
    desk.report(db)
    output = capsys.readouterr().out
    assert all(book in output for book in desk.BOOKS)
    assert "Latest attempt" in output and "—" in output


def test_idempotence_and_no_backfill(run):
    db, source, collector = run
    desk.step(db, source, collector, END)
    desk.step(db, source, collector, END + 3 * desk.BAR)
    state, calls = frozen_state(db), source.calls.copy()
    for already in (END + 3 * desk.BAR, END + desk.BAR, END - desk.BAR):
        assert desk.step(db, source, collector, already)[0] == "skip"
    assert frozen_state(db) == state
    assert source.calls == calls
    assert db.execute("SELECT COUNT(*) FROM shadow_runs").fetchone()[0] == 2
    assert db.execute("SELECT COUNT(*) FROM shadow_equity").fetchone()[0] == 12


@pytest.mark.parametrize("failure,offset", [("missing", desk.BAR), ("no_funding", 2 * desk.BAR)])
def test_missing_market_or_settlement_leaves_every_book_intact(run, failure, offset):
    db, source, collector = run
    desk.step(db, source, collector, END)
    state = frozen_state(db)
    setattr(source, failure, True)
    assert desk.step(db, source, collector, END + offset)[0] == "error"
    assert frozen_state(db) == state
    assert db.execute("SELECT status FROM shadow_runs ORDER BY run_id DESC").fetchone()[0] == "error"
    setattr(source, failure, False)
    assert desk.step(db, source, collector, END + offset)[0] == "ok"


def test_mid_transaction_funding_error_rolls_back_prior_accounts(run, monkeypatch):
    db, source, collector = run
    desk.step(db, source, collector, END)
    state = frozen_state(db)
    original = desk.account

    def fail_after_first(db, book, *values):
        if book == desk.D1A:
            raise desk.MarketUnavailable("injected after writing BASE_S2D")
        original(db, book, *values)

    monkeypatch.setattr(desk, "account", fail_after_first)
    assert desk.step(db, source, collector, END + desk.BAR)[0] == "error"
    assert frozen_state(db) == state


def test_dvol_collector_mixed_rest_and_strict_boundary(run):
    db, source, collector = run
    with closing(sqlite3.connect(collector)) as collect:
        collect.execute("CREATE TABLE deribit_options_snapshots (ts_utc TEXT, symbol TEXT, dvol REAL)")
        collect.executemany("INSERT INTO deribit_options_snapshots VALUES (?, ?, ?)", [
            (desk.iso(END - 2 * desk.HOUR), "BTC", 42.),
            (desk.iso(END), "BTC", 999.),
            (desk.iso(END - 7 * desk.HOUR), "ETH", 999.),
        ])
        collect.commit()
    calls = []

    def rest(coin, end):
        calls.append(coin)
        return [[end - 2 * desk.HOUR, 0, 0, 0, 58.],
                [end - desk.HOUR, 0, 0, 0, 999.],
                [end - 8 * desk.HOUR, 0, 0, 0, 999.]]

    result = desk.dvol_at(collector, rest, END)
    assert result == desk.Volatility(.50, "collector+rest", END - 2 * desk.HOUR)
    assert calls == ["ETH"]
    with closing(sqlite3.connect(collector)) as collect:
        collect.execute("INSERT INTO deribit_options_snapshots VALUES (?, 'ETH', 58.)",
                        (desk.iso(END - desk.HOUR),))
        collect.commit()
    assert desk.dvol_at(collector, rest, END) == desk.Volatility(
        .50, "collector", END - 2 * desk.HOUR
    )
    assert calls == ["ETH"]
    source.rest_dvol = rest
    assert desk.step(db, source, collector, END)[0] == "ok"
    saved = db.execute("SELECT dvol_source, dvol_ts_utc FROM shadow_runs").fetchone()
    assert tuple(saved) == ("collector", desk.iso(END - 2 * desk.HOUR))


def test_d1a_staleness_only_skips_its_book_and_recovers_funding(run):
    db, source, collector = run
    desk.step(db, source, collector, END)
    original = tuple(db.execute("SELECT * FROM shadow_positions WHERE book_id=?", (desk.D1A,)).fetchone())
    source.dvol = False
    stale = END + 2 * desk.BAR
    status, reason = desk.step(db, source, collector, stale)
    assert status == "partial" and "6h" in reason
    assert snapshot(db, desk.D1A, stale) is None
    assert tuple(db.execute("SELECT * FROM shadow_positions WHERE book_id=?", (desk.D1A,)).fetchone()) == original
    assert all(snapshot(db, b, stale) is not None for b in desk.BOOKS if b != desk.D1A)
    assert desk.step(db, source, collector, stale)[0] == "skip"
    source.dvol = True
    resumed = stale + desk.BAR
    assert desk.step(db, source, collector, resumed)[0] == "ok"
    assert snapshot(db, desk.D1A, resumed)["funding"] == pytest.approx(-.16)
    assert snapshot(db, desk.ANCHOR, resumed)["funding"] == 0.


def test_n40_residual_and_beta_neutrality():
    rng = np.random.default_rng(430)
    btc = rng.normal(0., .013, desk.WARMUP - 1)
    betas = np.tile(np.linspace(.7, 1.3, 10), 4)
    closes = {COIN: 100 * np.exp(np.r_[0, btc.cumsum()])}
    for i, beta in enumerate(betas):
        returns = beta * btc + rng.normal(0., .007, len(btc))
        returns[-84:] += (i - 20) * .00055
        closes[f"S{i:02}-USDT"] = 100 * np.exp(np.r_[0, returns.cumsum()])
    times = range(END - desk.WARMUP * desk.BAR, END, desk.BAR)
    candles = {s: [desk.Candle(t, value, 1000.) for t, value in zip(times, values, strict=True)]
               for s, values in closes.items()}
    new = "NEW-USDT"
    candles[new] = [desk.Candle(c.opened, c.close, 9e8) for c in candles[COIN][-360:]]
    market = desk.Market(candles, {}, (set(closes) - {COIN}) | {new})
    weights, count = desk.n40_targets(market, END)
    assert count == 40 and len(weights) == 16 and new not in weights
    assert len([w for w in weights.values() if w > 0]) == 8
    assert len([w for w in weights.values() if w < 0]) == 8
    assert sum(weights.values()) == pytest.approx(0., abs=1e-12)
    assert sum(abs(w) for w in weights.values()) == pytest.approx(.60)

    sample = btc[-360:]
    beta = {s: np.cov(np.diff(np.log(closes[s]))[-360:], sample)[0, 1] / sample.var(ddof=1)
            for s in weights}
    assert math.fsum(w * beta[s] for s, w in weights.items()) == pytest.approx(0., abs=1e-10)
    assert min(s for s, w in weights.items() if w > 0) > max(s for s, w in weights.items() if w < 0)


def test_cadence_and_order_gates(run, monkeypatch):
    db, source, collector = run
    assert desk.n40_due(END) and desk.n40_due(END + 3 * desk.DAY)
    assert not desk.n40_due(END + desk.BAR) and not desk.n40_due(END + desk.DAY)
    monkeypatch.setattr(desk, "n40_targets", lambda market, end: ({COIN: .044, OTHER: -.0479}, 40))
    desk.step(db, source, collector, END)
    trades = db.execute("SELECT symbol, qty FROM shadow_trades WHERE book_id=?", (desk.N40,)).fetchall()
    assert [tuple(row) for row in trades] == [(OTHER, -.47)]
    assert snapshot(db, desk.N40, END)["blocked_legs"] == 1
    desk.step(db, source, collector, END + desk.DAY)
    assert db.execute("SELECT COUNT(*) FROM shadow_trades WHERE book_id=?", (desk.N40,)).fetchone()[0] == 1
    assert ("market", False) in source.calls
    assert desk.order_quantity(5.01, 100., desk.Lot(Decimal(".03"), Decimal(".03"), Decimal("5"))) == 0.
    assert desk.order_quantity(-6.01, 100., desk.Lot(Decimal(".03"), Decimal(".03"), Decimal("5"))) == -.06


def test_combo_inverse_vol_uses_paired_prior_days(run):
    db, _, _ = run
    assert desk.allocation(db, END) == .30
    amounts = {desk.ANCHOR: 1000., desk.N40: 1000.}
    for i in range(1, 16):
        for book, shrink in ((desk.ANCHOR, 1.), (desk.N40, .5)):
            amounts[book] *= 1 + (.01 if i % 2 else -.01) * shrink
            db.execute("INSERT INTO shadow_equity VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                book, desk.iso(END + i * desk.DAY), amounts[book], amounts[book],
                0., 0., 0., 0., 0., 0., 0, 0, None, None,
            ))
    assert desk.allocation(db, END + 15 * desk.DAY) == .30
    assert desk.allocation(db, END + 16 * desk.DAY) == pytest.approx(2 / 3)
    db.execute("UPDATE shadow_equity SET equity=1000 WHERE book_id=?", (desk.N40,))
    assert desk.allocation(db, END + 16 * desk.DAY) == .30
    assert desk.combine({COIN: .1}, {COIN: -.1, OTHER: -.2}, .30) == pytest.approx(
        {COIN: .04, OTHER: -.06}
    )


def test_frozen_s2d_and_d1a_use_same_signal():
    rng = np.random.default_rng(100)
    times = range(END - desk.WARMUP * desk.BAR, END, desk.BAR)
    history = {
        s: [desk.Candle(t, px, 1.) for t, px in zip(
            times, 100 * np.exp(np.cumsum(.006 + rng.normal(0, .003, desk.WARMUP))), strict=True
        )] for s in desk.CORE
    }
    base, d1a = desk.core_targets(history, END, .90)
    unmodified, _ = desk.core_targets(history, END)
    assert base == unmodified
    assert sum(abs(w) for w in base.values()) > sum(abs(w) for w in d1a.values()) > 0.
    assert all(base[s] * d1a[s] >= 0. for s in base)


def test_public_market_http_parse_and_incremental_cache(tmp_path, monkeypatch):
    end = int(datetime.now(timezone.utc).timestamp() * 1000) // desk.BAR * desk.BAR
    requests = []
    contracts = [{
        "symbol": COIN, "currency": "USDT", "status": 1, "apiStateOpen": "true",
        "apiStateClose": True, "stepSize": ".01", "tradeMinQuantity": ".01", "tradeMinUSDT": "5",
    }]

    def response(request):
        assert request.method == "GET"
        assert not request.headers.get("authorization")
        requests.append(request)
        params = request.url.params
        route = request.url.path
        if route == desk.KLINES:
            a, z = int(params["startTime"]), int(params["endTime"]) + 1
            rows = [{"time": t, "close": "100", "volume": "50", "quoteVolume": "5025"}
                    for t in range(a, z, desk.BAR)]
            rows.append({"time": z, "close": "999", "volume": "900"})
        elif route == desk.QUOTE + "contracts":
            rows = contracts
        elif route == desk.QUOTE + "ticker":
            rows = [{"symbol": COIN, "bidPrice": "99.9", "askPrice": "100.1",
                     "bidQty": "7", "askQty": "8", "closeTime": int(datetime.now(timezone.utc).timestamp() * 1000)}]
        elif route == desk.QUOTE + "fundingRate":
            rows = [{"symbol": COIN, "fundingTime": end, "fundingRate": "0.001", "markPrice": "101"}]
        else:
            assert request.url.host == "www.deribit.com"
            assert params["resolution"] == "3600"
            return httpx.Response(200, json={"result": {"data": [[end - 2 * desk.HOUR, 0, 0, 0, 60]]}})
        return httpx.Response(200, json={"code": 0, "data": rows})

    monkeypatch.setattr(desk, "sleep", lambda _: None)
    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        market = desk.PublicMarket(client, tmp_path)
        market.begin()
        first = market.market(end, {COIN}, False)
        assert desk.continuous(first.candles[COIN], end, desk.WARMUP)
        assert first.lots[COIN] == LOT
        assert first.candles[COIN][-1].turnover == 5025.
        assert market.quotes({COIN}, end)[COIN].spread == pytest.approx(20.)
        assert market.funding({COIN: {end}}) == {COIN: {end: desk.Funding(.001, 101.)}}
        assert desk.dvol_at(tmp_path / "missing.sqlite", market.rest_dvol, end).value == .60
        second = market.market(end + desk.BAR, {COIN}, False)
        assert desk.continuous(second.candles[COIN], end + desk.BAR, desk.WARMUP)
        assert second.candles[COIN][-1].opened == end
        market.market(end + desk.BAR, {COIN}, False)
    candles = [q for q in requests if q.url.path == desk.KLINES]
    assert len(candles) == 2
    assert candles[0].url.params["limit"] == str(desk.WARMUP)
    assert candles[1].url.params["startTime"] == str(end)
    assert candles[1].url.params["limit"] == "1"


def test_public_retry_and_stale_cache_fails_closed(tmp_path, monkeypatch):
    retries = []

    def response(request):
        retries.append(request.method)
        if len(retries) == 1:
            return httpx.Response(429)
        return httpx.Response(200, json={"code": 0, "data": [{"time": END, "close": "15", "volume": "1"}]})

    monkeypatch.setattr(desk, "sleep", lambda _: None)
    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        market = desk.PublicMarket(client, tmp_path)
        market.begin()
        with pytest.raises(desk.MarketUnavailable, match="Stale"):
            market.candles(COIN, END)
        assert market.candles(COIN, END, required=False) == []
    assert retries == ["GET", "GET", "GET"]
    assert list(tmp_path.iterdir()) == []


def test_foreign_db_cannot_be_modified_and_report_does_not_create(tmp_path):
    foreign = tmp_path / "foreign.sqlite"
    with closing(sqlite3.connect(foreign)) as conn:
        conn.execute("CREATE TABLE real_state (a)")
    before = foreign.read_bytes()
    with pytest.raises(ValueError, match="QC-064"):
        desk.open_desk(foreign)
    assert foreign.read_bytes() == before
    assert set(tmp_path.iterdir()) == {foreign}
    with pytest.raises(ValueError):
        desk.safe_path(tmp_path / ".env", tmp_path, state=False)
    with pytest.raises(ValueError):
        desk.safe_path(tmp_path / "data" / "quantcore_paper.db", tmp_path, state=True)
    missing = tmp_path / "nonexistent.sqlite"
    with pytest.raises(SystemExit) as exc:
        desk.main(["--report", "--db", str(missing)])
    assert exc.value.code == 1 and not missing.exists()


def test_systemd_keeps_secret_paths_inaccessible_and_uses_shared_lock():
    base = Path(__file__).resolve().parents[1] / "deploy/systemd"
    service = (base / "quantcore-shadow.service").read_text(encoding="utf-8")
    timer = (base / "quantcore-shadow.timer").read_text(encoding="utf-8")
    assert "InaccessiblePaths=-/opt/quantcore/.env -/etc/quantcore" in service
    assert "EnvironmentFile=" not in service
    assert "ReadWritePaths=/opt/quantcore/data/shadow /var/lib/quantcore/market-data.lock" in service
    assert "/usr/bin/flock --wait 600 /var/lib/quantcore/market-data.lock" in service
    assert "quantcore.ops.shadow_desk --step" in service
    assert "OnCalendar=*-*-* 00,04,08,12,16,20:08:00 UTC" in timer
    assert "Persistent=true" in timer


def test_cli_step_reuses_current_bar_and_report_is_read_only(tmp_path, monkeypatch, capsys):
    source = FixtureMarket()
    path = tmp_path / "shadow.sqlite"
    # Drive a non-rebalance bar so this test isolates CLI timing and database paths.
    end = END + desk.BAR

    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return cls.fromtimestamp((end + 8 * 60_000) / 1000, tz=tz)

    monkeypatch.setattr(desk, "datetime", Clock)
    monkeypatch.setattr(desk, "PublicMarket", lambda client, cache: source)
    args = ["--step", "--db", str(path), "--collector-db", str(tmp_path / "collector.sqlite")]
    assert desk.main(args) == 0
    calls = source.calls.copy()
    assert desk.main(args) == 0
    assert source.calls == calls
    assert desk.main(["--report", "--db", str(path)]) == 0
    text = capsys.readouterr().out
    assert desk.iso(end) + " ok" in text
    assert desk.iso(end) + " skip" in text
    assert all(book in text for book in desk.BOOKS)
    with closing(desk.readonly(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM shadow_equity").fetchone()[0] == 6
        assert db.execute("SELECT MIN(equity), MAX(equity) FROM shadow_equity").fetchone() == (1000., 1000.)
        assert db.execute("SELECT COUNT(*) FROM shadow_trades").fetchone()[0] == 0
