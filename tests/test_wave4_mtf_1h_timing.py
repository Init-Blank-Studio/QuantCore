"""Offline tests for frozen-clock timing, next opens and hard cutoff."""
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.research import wave4_mtf_1h_timing as q

COIN = "BTC/USDT:USDT"


def archive(rows):
    handle = BytesIO()
    with ZipFile(handle, "w") as file:
        file.writestr("BTCUSDT.csv", "\n".join(",".join(map(str, row)) for row in rows))
    return handle.getvalue()


def line(stamp, opening):
    return [int(stamp.timestamp() * 1000), opening, 102, 98, 101, 2, 0, 0, 0, 0, 0, 0]


def tape(index, price=100., rates=None):
    stamp = q.START + q.HOUR * index
    return stamp, {COIN: price}, {COIN: price}, {COIN: (price, price * .99, price * 1.01)}, rates


def helpers(tmp_path, arm, schedule):
    risk = RiskConfig(initial_capital_usd=1000, allow_short=True, min_order_notional_usd=1.)
    return q.HourBook(risk, VenueCostConfig(taker_fee=0, slippage_bps=0), None, arm, schedule, tmp_path)


def flags(*, rsi=None, on=None, under=None, long_shock=None):
    return {COIN: {"rsi": rsi or [50.] * 12, "on_ema": on or [True] * 12,
                   "under_ema": under or [False] * 12, "long_shock": long_shock or [0] * 12,
                   "short_shock": [0] * 12}}


def test_final_partition_discards_23h_before_price_parse():
    start = q.LAST.normalize().replace(day=1)
    raw = archive([line(q.LAST, 100), line(q.LAST + q.HOUR, "forbidden-price")])
    result = q.parse_hours(raw, *q.bounds(start))
    assert result["timestamp"].tolist() == [q.LAST]
    with pytest.raises(ValueError, match="invalid monthly"):
        q.bounds(q.LAST + pd.offsets.MonthBegin(normalize=True))


def test_cache_must_remain_inside_isolation(tmp_path):
    with pytest.raises(ValueError, match="escaped"):
        q.cache_path(tmp_path, "../../forbidden", q.START)


def test_close_indicator_only_available_on_following_open():
    stamps = q.GRID[:60]
    frame = pd.DataFrame({"close": np.arange(60) + 10., "high": np.arange(60) + 11.,
                          "low": np.arange(60) + 9.}, index=stamps)
    before = q.indicators(frame)
    frame.loc[stamps[40]:, "close"] = 1.
    after = q.indicators(frame)
    pd.testing.assert_frame_equal(before.iloc[:41], after.iloc[:41])
    assert after["rsi"].iloc[41] < before["rsi"].iloc[41]
    assert after["long_shock"].iloc[41] == 1


def test_indicators_restart_on_missing_candle():
    stamps = q.GRID[:55]
    frame = pd.DataFrame({"close": np.arange(55) + 20., "high": np.arange(55) + 21.,
                          "low": np.arange(55) + 19.}, index=stamps)
    frame.iloc[25] = np.nan
    output = q.indicators(frame)
    assert np.isnan(output["rsi"].iloc[26:41]).all()
    assert output["rsi"].iloc[41] == 100
    assert output["long_shock"].iloc[26:40].eq(0).all()


def test_rsi_waits_for_neutral_and_keeps_real_favorable_move(tmp_path):
    book = helpers(tmp_path, "MTF-T1", {q.START: {COIN: .20}})
    data = flags(rsi=[72, 66, 65])
    for i, price in enumerate((100, 103, 105)):
        book.step(i, tape(i, price), data, False)
    assert [f.timestamp for f in book.ledger.fills] == [q.START + 2 * q.HOUR]
    assert book.records[0]["relative_improvement_bps"] == pytest.approx(-500)
    assert q.timing_summary(book.records)["missed_at_least_100bps_count"] == 1


def test_ema_reversal_exit_immediate_even_while_entry_waits(tmp_path):
    book = helpers(tmp_path, "MTF-T2", {q.START: {COIN: .20}, q.START + 4 * q.HOUR: {COIN: -.20}})
    data = flags(under=[False] * 5 + [True])
    for i in range(6):
        book.step(i, tape(i), data, False)
        if i == 4:
            assert book.ledger.position_qty(COIN) == pytest.approx(0)
    assert book.ledger.position_qty(COIN) < 0
    assert [f.timestamp.hour for f in book.ledger.fills] == [0, 4, 5]
    assert len(book.records) == 1


def test_atr_keeps_first_entry_and_halves_only_once_until_frozen_rebalance(tmp_path):
    book = helpers(tmp_path, "MTF-T3", {q.START: {COIN: .20}})
    data = flags(long_shock=[0, 1, 1, 1])
    book.step(0, tape(0), data, False)
    initial = book.ledger.position_qty(COIN)
    for i in range(1, 4):
        book.step(i, tape(i), data, False)
    assert initial > 0
    assert book.ledger.position_qty(COIN) == pytest.approx(initial / 2)
    assert book.counts["atr_halves_filled"] == 1


def test_funding_charges_held_size_before_time_aligned_exit(tmp_path):
    book = helpers(tmp_path, "4H", {q.START: {COIN: .20}, q.START + 8 * q.HOUR: {COIN: 0.}})
    data = flags()
    book.step(0, tape(0, rates={COIN: .5}), data, False)
    book.step(8, tape(8, rates={COIN: .01}), data, False)
    assert book.ledger.position_qty(COIN) == 0
    assert book.ledger.funding_observed_settlements == 1
    assert book.ledger.total_funding_usd == pytest.approx(-2)


def test_frozen_declared_open_fills_without_hour_filter(tmp_path):
    stamp = q.START + q.HOUR * 4
    book = helpers(tmp_path, "4H", {stamp: {COIN: .20}})
    for i in range(8):
        book.step(i, tape(i), {}, False)
    fill, = book.ledger.fills
    assert fill.timestamp == stamp
    assert fill.decision_price == pytest.approx(100)


def test_segment_metrics_preserves_boundary_return_and_utc_slices():
    equity = pd.Series(1000., index=q.GRID)
    equity.loc[pd.Timestamp("2023-01-01T00:00:00Z"):] = 1100.
    result = q.segment_metrics(equity, q.PortfolioLedger(1000), 1000.)
    assert result["2022 熊"]["return"] == 0
    assert result["2023 震荡"]["return"] == pytest.approx(.10)
    assert result["2024–2025 牛震"]["return"] == 0


def test_frozen_same_open_trim_and_atr_trim_have_unique_order_ids(tmp_path):
    t = q.START + 4 * q.HOUR
    book = helpers(tmp_path, "MTF-T3", {q.START: {COIN: .30}, t: {COIN: .20}})
    data = flags(long_shock=[0, 0, 0, 0, 1])
    for i in range(5):
        book.step(i, tape(i), data, False)
    same_open = [f for f in book.ledger.fills if f.timestamp == t]
    assert len(same_open) == 2
    assert len({f.client_order_id for f in same_open}) == 2
    assert book.ledger.position_qty(COIN) == pytest.approx(1.0)


def test_daily_archive_fills_only_missing_monthly_observations(tmp_path):
    month = q.cache_path(tmp_path, COIN, q.START)
    day = q.daily_path(tmp_path, COIN, q.START)
    day.parent.mkdir(parents=True)
    for path, values in ((month, [line(q.START, 100), line(q.START + 2 * q.HOUR, 101)]),
                         (day, [line(q.START, 99), line(q.START + q.HOUR, 102)])):
        q.parse_hours(archive(values), q.START, q.START + 2 * q.HOUR).to_parquet(path, index=False)
    hours, coverage = q.load_hours(tmp_path, [COIN])
    assert hours[COIN]["open"].tolist() == [100, 102, 101]
    assert coverage[COIN]["daily_rows_recovered"] == 1


def test_common_tape_independent_4h_engine_matches_at_declared_opens(tmp_path):
    hours = pd.DataFrame({"timestamp": q.GRID[:15], "open": 100., "high": 102., "low": 98.,
                          "close": 100., "volume": 10.})
    tape4h = q.four_hour_tape({COIN: hours})
    assert tape4h[COIN]["timestamp"].tolist() == list(q.GRID[:12:4])
    spec = {"id": "test-frozen", "risk": RiskConfig(), "costs": VenueCostConfig()}
    schedule = {q.GRID[0]: {}, q.GRID[4]: {COIN: .20}, q.GRID[8]: {COIN: 0.}}
    native = q.same_tape_reference(tape4h, {}, spec, tmp_path, schedule, 2)
    risk, costs = q.settings(spec, q.RESEARCH_CAPITAL, 2, False)
    book = q.HourBook(risk, costs, None, "4H", schedule, tmp_path)
    marks = pd.Series([book.step(i, tape(i), {}, False) for i in range(12)], index=q.GRID[:12])
    assert q.calibration(native, marks, book.ledger.fills)["certified"]
