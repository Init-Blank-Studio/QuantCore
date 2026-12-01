"""Offline regression tests for QC-040 timing, fees and adverse execution."""
from types import SimpleNamespace

import pandas as pd
import pytest

from quantcore.research import wave4_newlist_full as q


def bar(open_price, high=None, low=None, close=None):
    return SimpleNamespace(open=open_price, high=high if high is not None else open_price,
                           low=low if low is not None else open_price,
                           close=close if close is not None else open_price)


def event(symbol="NEWUSDT", side=-1):
    return [(symbol, side, -1.0)]


def test_intrabar_stop_precedes_unprotected_50_percent_wick():
    book = q.EventBook(300.0, q.COSTS["slippage_100bps"])
    book.step(q.START, {"NEWUSDT": bar(100, 160, 95, 102)}, (), event())
    trade = book.trades[0]
    assert trade["exit_reason"] == "wick_stop"
    assert trade["raw_2x_trade_margin_breach"]
    assert trade["raw_adverse_price_fraction"] > .60
    assert trade["protected_adverse_price_fraction"] == pytest.approx(.20)
    assert book.counts["cross_liquidations"] == 0
    assert .07 < -trade["net_pct_entry_equity"] < .08
    assert book.raw_wick_drawdown > book.wick_drawdown


def test_gap_can_exhaust_shared_collateral_before_stop():
    book = q.EventBook(300.0, q.COSTS["slippage_100bps"])
    book.step(q.START, {"NEWUSDT": bar(100)}, (), event())
    eq = book.step(q.START + q.CANDLE, {"NEWUSDT": bar(450)}, (), ())
    assert eq == 0
    assert book.counts["cross_liquidations"] == 1
    assert book.counts["cross_margin_deficit"] == 1
    assert book.trades[0]["exit_reason"] == "gap_cross_liquidation"


def test_gap_stop_uses_open_instead_of_threshold():
    book = q.EventBook(300.0, q.COSTS["slippage_100bps"])
    book.step(q.START, {"NEWUSDT": bar(100)}, (), event())
    book.step(q.START + q.CANDLE, {"NEWUSDT": bar(145)}, (), ())
    trade = book.trades[0]
    assert trade["exit_reason"] == "gap_stop"
    assert trade["protected_adverse_price_fraction"] > .45
    assert book.counts["cross_liquidations"] == 0


def test_funding_posts_to_held_trade_before_time_exit():
    book = q.EventBook(300.0, (0.0, 0.0))
    end = q.START + q.HOLD
    book.step(q.START, {"NEWUSDT": bar(100)},
              [("NEWUSDT", q.START, .50)], event(side=1))
    book.step(end, {"NEWUSDT": bar(100)}, [("NEWUSDT", end, .01)], ())
    trade = book.trades[0]
    assert trade["exit_reason"] == "time_exit"
    assert trade["funding_observations"] == 1
    assert trade["funding_pnl_usd"] == pytest.approx(-1.08)
    assert trade["net_pnl_usd"] == pytest.approx(-1.08)


def test_same_bar_funding_positive_credit_not_assumed_before_stop():
    book = q.EventBook(300, (0., 0.))
    inside = q.START + pd.Timedelta(hours=2)
    book.step(q.START, {"NEWUSDT": bar(100, 122, 96)},
              [("NEWUSDT", inside, .03), ("NEWUSDT", inside, -.02)], event())
    assert book.counts["ambiguous_credit_omitted"] == 1
    assert book.trades[0]["funding_pnl_usd"] == pytest.approx(-2.16)


def test_max_three_and_18_percent_margin():
    book = q.EventBook(300, (0., 0.))
    names = ("A", "B", "C", "D")
    book.step(q.START, {s: bar(100) for s in names}, (), [(s, 1, 0) for s in names])
    assert len(book.positions) == q.MAX_OPEN
    assert book.counts["capacity_skips"] == 1
    assert all(t.qty * t.entry == pytest.approx(108) for t in book.positions.values())


def test_feature_starts_at_first_full_bar_and_ignores_later_prices():
    first = q.START + q.CANDLE
    stamps = pd.date_range(first, periods=7, freq=q.CANDLE)
    table = pd.DataFrame({"timestamp": stamps, "open": 100., "high": [150.]+[110.]*5+[10000.],
                          "close": 100.})
    fees = pd.DataFrame({"timestamp": pd.DatetimeIndex([], tz="UTC"), "funding_rate": []})
    listing = {"NEWUSDT": {"first_full_4h_open_utc": first}}
    factors = q.fixed_factors({"NEWUSDT": table}, {"NEWUSDT": fees}, listing)
    outcome = factors[q.PRIMARY].iloc[0]
    assert outcome["score"] == pytest.approx(-.50)
    assert outcome["timestamp"] == first + pd.Timedelta(days=1)


def test_no_trade_if_exit_would_exceed_sample():
    release = q.LAST - q.HOLD
    events = pd.DataFrame({"timestamp": [release], "direction": [1], "symbol": ["NEWUSDT"], "score": [3.]})
    price = pd.DataFrame({"timestamp": [release + q.CANDLE], "volume": [1.]})
    fees = pd.DataFrame({"timestamp": pd.DatetimeIndex([], tz="UTC"), "funding_rate": []})
    schedule, _, _ = q.event_inputs(events, {"NEWUSDT": price}, {"NEWUSDT": fees})
    assert not schedule
    with pytest.raises(ValueError, match="hard sample"):
        q.run_events(({}, {}, {}), 300, "taker_1x", last=q.LAST + q.CANDLE)


def test_archive_and_cache_paths_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="escaped"):
        q.cache_file(tmp_path, "../elsewhere")
    with pytest.raises(ValueError, match="outside"):
        q.zip_url("AUSDT", "price", q.CUTOFF + pd.Timedelta(seconds=1))


def test_bingx_kline_wrong_range_never_uses_payload(monkeypatch):
    end = q.CUTOFF.floor("4h")
    monkeypatch.setattr(q, "api_request", lambda *_: [{"time": int((end + q.CANDLE).timestamp() * 1000)}])
    with pytest.raises(ValueError, match="out-of-request"):
        q.bingx_bars(None, "A-USDT", end - q.CANDLE, end)
