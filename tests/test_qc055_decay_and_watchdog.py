from dataclasses import replace
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import importlib.util
import json
import math
from pathlib import Path
import sqlite3
import statistics
from unittest.mock import Mock

import httpx
import pytest

from quantcore.analytics import live_decay_monitor as decay
from quantcore.ops import intraday_watchdog as watchdog


ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 4, 12, 18, tzinfo=timezone.utc)
REF = decay.Reference()


def equity(returns):
    value = 100
    points = [(NOW, value)]
    for i, ret in enumerate(returns, 1):
        value *= 1 + ret
        points.append((NOW + i * decay.BAR, value))
    return points


def book(**kwargs):
    account = watchdog.Account("Canary test", NOW - timedelta(minutes=18), 100, 0,
                               {"SOL/USDT:USDT": 1})
    return replace(account, **kwargs)


def market(**assets):
    return {asset: assets.get(asset, watchdog.Quote(100, 100, 100, 100)) for asset in watchdog.ASSETS}


def get_finding(result, kind):
    return next((x["level"] for x in result["findings"] if x["kind"] == kind), None)


def test_warmup_and_bad_history():
    points = equity([-.01] * 28)
    result = decay.assess_equity(points)
    assert result["status"] == "WARMUP"
    assert result["drawdown"] == pytest.approx(1 - .99**28)
    assert result["rolling_return_30d"] == pytest.approx(.99**28 - 1)
    assert result["longest_underwater_days"] == pytest.approx(28 / 6)
    assert result["sprt_decision"] == "INCONCLUSIVE"
    with pytest.raises(ValueError, match="consecutive"):
        decay.assess_equity(points[:3] + points[4:])


def test_healthy_sharpe_and_wald_formula():
    n = 6500
    sigma = REF.vol_ann / math.sqrt(decay.YEAR)
    mean = 1.4 * REF.vol_ann / decay.YEAR
    returns = [mean + (-1)**i * sigma for i in range(n)]
    points = equity(returns)
    warm = decay.assess_equity(points[:4])
    shift = REF.sharpe_ann / math.sqrt(decay.YEAR)
    mu = REF.sharpe_ann * REF.vol_ann / decay.YEAR
    llr = sum(-shift * (r - mu) / sigma - shift**2 / 2 for r in returns[:3])
    assert warm["sprt_llr"] == pytest.approx(llr)
    assert warm["sprt_bounds"] == pytest.approx([math.log(.1 / .95), math.log(18)])
    for length in (30, 181, 401, 2001, n + 1):
        assert decay.assess_equity(points[:length])["status"] == "GREEN"
    healthy = decay.assess_equity(points)
    assert healthy["rolling_sharpe_30d"] == pytest.approx(1.4, abs=.01)
    assert healthy["sprt_decision"] == "ACCEPT_HEALTHY"
    assert 0 < healthy["equity_percentile"] < 1


def test_decay_sharpe_yellow_red_and_wald_stop():
    shocks = [0.] * 29 + [-1.65] * 8 + [(-1)**i * .80 for i in range(6000)]
    center = statistics.fmean(shocks)
    sample_vol = statistics.stdev(shocks)
    sigma = REF.vol_ann / math.sqrt(decay.YEAR)
    returns = [sigma * ((value - center) / sample_vol - 1.5 / math.sqrt(decay.YEAR))
               for value in shocks]
    achieved = statistics.fmean(returns) / statistics.stdev(returns) * math.sqrt(decay.YEAR)
    assert achieved == pytest.approx(-1.5)
    points = equity(returns)
    sequence = [decay.assess_equity(points[:i])["status"] for i in range(30, 39)]
    assert sequence.index("GREEN") < sequence.index("YELLOW") < sequence.index("RED")
    result = decay.assess_equity(points)
    assert result["status"] == "RED"
    assert result["sprt_decision"] == "REJECT_DECAY"
    assert result["sprt_llr"] >= result["sprt_bounds"][1]
    decided = datetime.fromisoformat(result["sprt_decision_close_utc"])
    at = next(i for i, point in enumerate(points) if point[0] == decided)
    assert decay.assess_equity(points[:at])["sprt_decision"] == "INCONCLUSIVE"
    assert decay.assess_equity(points[:at+1])["sprt_llr"] == result["sprt_llr"]


@pytest.mark.parametrize(("symbol", "qty", "price", "level"), [
    ("SOL", 1, 94, "WARN"), ("SOL", 1, 90, "CRITICAL"), ("SOL", 1, 89, "CRITICAL"),
    ("SOL", -1, 89, None), ("SOL", -1, 110, "CRITICAL"),
    ("BTC", 1, 95.5, "WARN"), ("BTC", 1, 92.5, "CRITICAL"), ("ETH", -1, 104.5, "WARN"),
])
def test_held_move_direction_and_boundaries(symbol, qty, price, level):
    quotes = market(**{symbol: watchdog.Quote(price, 100, 100, 100)})
    result = watchdog.evaluate(quotes, [book(positions={f"{symbol}/USDT:USDT": qty})], NOW)
    assert get_finding(result, "held_move") == level


def test_synchronous_move_and_mark_deviation():
    for price, expected in ((96.8, "WARN"), (103.2, "WARN"), (97, None)):
        down = {asset: watchdog.Quote(price, 100, 100, 100) for asset in watchdog.ASSETS[:11]}
        assert get_finding(watchdog.evaluate(market(**down), [], NOW), "market_sync") == expected
    for mark, level in ((101.5, "WARN"), (96.5, "CRITICAL")):
        quotes = market(SOL=watchdog.Quote(100, 100, mark, 100))
        assert get_finding(watchdog.evaluate(quotes, [book()], NOW), "mark_index") == level


@pytest.mark.parametrize(("price", "level"), [(95, "WARN"), (92, "CRITICAL")])
def test_canary_drawdown_requires_recent_fully_valued_positions(price, level):
    quotes = market(SOL=watchdog.Quote(price, price, 100, 100))
    assert get_finding(watchdog.evaluate(quotes, [book(live=True)], NOW), "canary_drawdown") == level
    assert get_finding(watchdog.evaluate(quotes, [book()], NOW), "canary_drawdown") is None
    age = NOW - decay.BAR - timedelta(seconds=1)
    assert watchdog.evaluate(quotes, [book(live=True, close=age)], NOW)["level"] == "DATA_UNAVAILABLE"
    partial = watchdog.evaluate(quotes, [book(live=True, positions={"SOL/USDT": 1, "MISSING/USDT": 1})], NOW)
    assert partial["level"] == "DATA_UNAVAILABLE"
    future = watchdog.evaluate(quotes, [book(live=True, close=NOW + timedelta(seconds=1))], NOW)
    assert future["level"] == "DATA_UNAVAILABLE"


@pytest.mark.parametrize("cache_age", [0, 121])
def test_public_feed_request_shape_and_partial_data(cache_age):
    calls = []
    actual = int(NOW.timestamp() * 1000)
    anchor = int((NOW - timedelta(hours=1)).timestamp() * 1000)

    def serve(request):
        calls.append(request)
        assert request.method == "GET" and request.url.host == "open-api.bingx.com"
        endpoint = request.url.path
        if endpoint.endswith("/price"):
            rows = [{"symbol": f"{a}-USDT", "price": "94", "time": actual}
                    for a in watchdog.ASSETS]
            rows[-1]["time"] -= 300000
        elif endpoint.endswith("/premiumIndex"):
            rows = [{"symbol": f"{a}-USDT", "markPrice": "98", "indexPrice": "100", "updateTime": actual - 3600000}
                    for a in watchdog.ASSETS]
        else:
            assert endpoint.endswith("/klines")
            assert request.url.params["interval"] == "1m"
            assert int(request.url.params["startTime"]) == anchor
            assert int(request.url.params["endTime"]) == anchor + 59999
            rows = [{"time": anchor, "open": "100"}]
            if request.url.params["symbol"] == "LTC-USDT":
                rows[0]["time"] -= 60000
        return httpx.Response(200, headers={"Date": format_datetime(NOW, usegmt=True), "Age": str(cache_age)},
                              json={"code": 0, "data": rows})

    quotes = watchdog.collect_quotes(NOW, transport=httpx.MockTransport(serve))
    assert len(calls) == 14
    assert quotes["SOL"] == (watchdog.Quote(94, 100) if cache_age else watchdog.Quote(94, 100, 98, 100))
    assert quotes["TRX"].price is None and quotes["LTC"].hour_open is None
    result = watchdog.evaluate(quotes, [book()], NOW)
    assert get_finding(result, "held_move") == "WARN"
    assert result["issues"]


def test_notification_cooldown_and_guarded_exclusive_marker(tmp_path):
    sender = Mock(return_value={"sent": True})
    state = tmp_path / "data" / "watchdog_state.json"
    flag = tmp_path / "KILL_SWITCH"
    warn = market(SOL=watchdog.Quote(94, 100, 100, 100))
    red = market(SOL=watchdog.Quote(89, 100, 100, 100))

    def step(quotes, delay=0, **options):
        return watchdog.run_once(quotes, [book()], NOW + timedelta(minutes=delay), workspace=tmp_path,
                                 state=state, sender=sender, **options)

    assert step(market(), notify=True)["level"] == "OK"
    assert not state.exists() and not sender.called
    assert step(red)["notification"] == "disabled"
    assert not flag.exists() and not state.exists()
    assert step(warn, notify=True, auto_arm_kill_switch=True)["notification"] == "sent"
    assert not flag.exists()
    assert step(warn, 15, notify=True)["notification"] == "cooldown"
    assert step(red, 30, notify=True)["notification"] == "sent"
    assert step(red, 31, notify=True)["notification"] == "cooldown"
    assert step(warn, 45, notify=True)["notification"] == "cooldown"
    assert step(red, 46, notify=True)["notification"] == "sent"  # escalation with active CRITICAL cooldown
    assert step(warn, 60, notify=True)["notification"] == "sent"
    assert sender.call_count == 4 and not flag.exists()
    assert step(red, auto_arm_kill_switch=True)["kill_switch"] == "armed"
    flag.write_text("owner marker", encoding="utf-8")
    assert step(red, auto_arm_kill_switch=True)["kill_switch"] == "already_present"
    assert flag.read_text(encoding="utf-8") == "owner marker"


def test_failed_send_is_retryable_and_partial_outage_preserves_alert(tmp_path):
    sender = Mock(side_effect=[{"sent": False}, {"sent": True}])
    quotes = market(SOL=watchdog.Quote(89, 100, 100, 100))
    del quotes["TRX"]
    state = tmp_path / "watchdog_state.json"
    for notification in ("failed", "sent"):
        result = watchdog.run_once(quotes, [book()], NOW, workspace=tmp_path, state=state, notify=True, sender=sender)
        assert result["level"] == "CRITICAL" and result["issues"]
        assert result["notification"] == notification
    assert json.loads(state.read_text())["previous"] == "CRITICAL"


def create_ledger(path, *, table="snapshots", run_id="paper_tsmom_cov_vol_target", count=30):
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(f"CREATE TABLE {table}(run_id TEXT, timestamp TEXT, equity_usd REAL, cash_usd REAL, positions_json TEXT)")
    for i in range(count):
        at = NOW - timedelta(minutes=18) - (count - 1 - i) * decay.BAR
        if table == "snapshots":
            at -= decay.BAR
        conn.execute(f"INSERT INTO {table} VALUES (?, ?, ?, ?, ?)",
                     (run_id, at.isoformat(), 100., 0., json.dumps({"SOL/USDT:USDT": 1})))
    conn.commit()
    return conn


def test_offline_markdown_cli_and_wal_read_only(tmp_path, capsys):
    db = tmp_path / "book.db"
    conn = create_ledger(db)
    try:
        conn.executescript("CREATE TABLE orders (client_order_id TEXT, run_id TEXT);"
                           "CREATE TABLE fills (client_order_id TEXT, timestamp TEXT, implementation_shortfall_bps REAL);")
        for i, (days, bps) in enumerate(((45, 10), (15, 16))):
            conn.execute("INSERT INTO orders VALUES (?,?)", (str(i), "paper_tsmom_cov_vol_target"))
            conn.execute("INSERT INTO fills VALUES (?,?,?)", (str(i), (NOW - timedelta(days=days)).isoformat(), bps))
        conn.commit()
        before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
        script = importlib.util.spec_from_file_location("qc055_report", ROOT / "deploy/live_decay_report.py")
        module = importlib.util.module_from_spec(script)
        script.loader.exec_module(module)
        assert module.main(["--tier", "S2-D", "--paper-db", str(db)]) == 0
        out = capsys.readouterr().out
        assert "# 4H 策略退化体检" in out and "Paper S2-D | GREEN | 30" in out
        assert "10.0 (1) → 16.0 (1)，Δ +6.0" in out
        assert module.main(["--all", "--paper-db", str(db)]) == 0
        assert capsys.readouterr().out.count("| Paper ") == 6
        assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
        (tmp_path / "data").mkdir()
        canary = create_ledger(tmp_path / "data/quantcore_live.db", table="equity_snapshots",
                               run_id="live_canary_tsmom_multispeed_dry_run", count=2)
        try:
            assert module.main(["--canary", "--workspace", str(tmp_path)]) == 0
            assert "Canary 1A（演练） | WARMUP | 2" in capsys.readouterr().out
            books, issues = watchdog.load_accounts(tmp_path, db)
            assert [b.name for b in books] == ["Paper S2-D"] and issues
            assert books[0].close == NOW - timedelta(minutes=18)
        finally:
            canary.close()
    finally:
        conn.close()


def test_watchdog_cli_default_and_explicit_arm_are_offline(tmp_path, monkeypatch, capsys):
    quotes = market(SOL=watchdog.Quote(89, 100, 100, 100))
    monkeypatch.setattr(watchdog, "load_accounts", lambda *args: ([book()], []))
    monkeypatch.setattr(watchdog, "collect_quotes", lambda *args, **kwargs: quotes)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    monkeypatch.setattr(watchdog, "datetime", Clock)
    args = ["--workspace", str(tmp_path)]
    assert watchdog.main(args) == 0
    assert json.loads(capsys.readouterr().out)["notification"] == "disabled"
    assert not list(tmp_path.iterdir())
    assert watchdog.main(args + ["--no-notify", "--auto-arm-kill-switch"]) == 0
    assert json.loads(capsys.readouterr().out)["kill_switch"] == "armed"
    assert [p.name for p in tmp_path.iterdir()] == ["KILL_SWITCH"]


def test_systemd_run_is_read_only_for_checkout_and_uses_independent_lock():
    service = (ROOT / "deploy/systemd/quantcore-watchdog.service").read_text()
    timer = (ROOT / "deploy/systemd/quantcore-watchdog.timer").read_text()
    assert "OnCalendar=*-*-* *:03,18,33,48:00 UTC" in timer
    assert "Unit=quantcore-watchdog.service" in timer and "WantedBy=timers.target" in timer
    assert "/usr/bin/flock --nonblock /var/lib/quantcore/watchdog.lock" in service
    assert "--notify --state /var/lib/quantcore/watchdog_state.json" in service
    assert "--no-env-file" in service and "InaccessiblePaths=-/opt/quantcore/.env" in service
    assert "ProtectSystem=strict" in service and "ReadWritePaths=/var/lib/quantcore\n" in service
    assert "--auto-arm-kill-switch" not in service and "canary.env" not in service
