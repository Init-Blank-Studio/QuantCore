"""Synthetic-only tests for QC-035 timestamp, IC/HAC and missing-data contracts."""

import math

import httpx
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from quantcore.data import alt_signals_feed as feed
from quantcore.research import wave4_alt_ic_screen as qc


def signals(index, rv=None, symbol="T"):
    values = np.arange(len(index), dtype=float) if rv is None else rv
    return pd.DataFrame({"timestamp": index, "symbol": symbol, "score": values})


def test_spearman_ic_and_hand_calculated_bartlett_hac():
    stamps = pd.date_range(feed.START, periods=5, freq="4h")
    joined = signals(stamps, [1, 2, 1, 4, 5]).assign(forward=[3, 1, 2, 5, 4])
    result = qc.rank_ic(joined, "time", 12)
    assert result["ic"] == pytest.approx(spearmanr(joined.score, joined.forward).statistic)
    assert result["n"] == 5 and result["hac_lag_4h"] >= 2
    values = np.array([1.0, -0.5, 0.9, -1.4])
    expected_variance = float(values @ values + values[1:] @ values[:-1])
    assert qc.nw_t(values, stamps[:4], 0.1, 1) == pytest.approx(0.1 / (math.sqrt(expected_variance) / 4))
    # Gap remains an empty calendar slot. It must not be contracted into lag one.
    times = stamps.delete(2)
    assert qc.nw_t(values, times, 0.1, 1) != pytest.approx(qc.nw_t(values, stamps[:4], 0.1, 1))


def test_cross_section_ic_is_mean_of_valid_timestamp_ranks():
    t = feed.START
    p = [(t, f"S{i}", i, i) for i in range(5)]
    p += [(t + feed.CANDLE, f"S{i}", i, -i) for i in range(5)]
    p += [(t + 2 * feed.CANDLE, f"S{i}", i, i) for i in range(4)]
    frame = pd.DataFrame(p, columns=["timestamp", "symbol", "score", "forward"])
    result = qc.rank_ic(frame, "panel", 4)
    assert result["n"] == 2 and result["ic"] == pytest.approx(0)
    assert qc.rank_ic(frame.iloc[-4:], "panel", 4)["ic"] is None


def test_cutoff_terminal_and_exact_open_pairs():
    index = pd.DatetimeIndex(pd.to_datetime(["2025-05-31T12:00Z", "2025-05-31T16:00Z"], utc=True))
    prices = {"T": pd.Series([100., 110., 400.], index=pd.date_range(index[1], periods=3, freq="4h"))}
    labeled = qc.label_returns(signals(index), prices, 4)
    assert len(labeled) == 1
    assert labeled["terminal"].iloc[0] == pd.Timestamp("2025-05-31T20:00Z")
    assert labeled["forward"].iloc[0] == pytest.approx(.10)
    assert qc.label_returns(signals(index), {"T": prices["T"].drop(index=index[1])}, 4)["forward"].isna().all()
    with pytest.raises(ValueError, match="future"):
        qc.label_returns(signals(pd.DatetimeIndex([pd.Timestamp("2025-06-08T00:00Z")])), prices, 4)


def test_quantiles_do_not_see_future_or_same_time_listing_peer():
    times = pd.date_range(feed.START, periods=80, freq="4h")
    initial = signals(times, np.cos(np.arange(len(times))))
    prefix = qc.causal_positions(initial.iloc[:70], "time")
    altered = initial.copy()
    altered.loc[70:, "score"] = 1e6
    pd.testing.assert_frame_equal(prefix, qc.causal_positions(altered, "time").iloc[:70])
    hist = signals(times[:12])
    rows = pd.concat([hist, signals(times[12:13], [50], "B"),
                      signals(times[12:13], [9], "C")], ignore_index=True)
    found = qc.causal_positions(rows, "listing")
    assert found.query("symbol == 'B'").direction.iloc[0] == 1
    assert found.query("symbol == 'C'").direction.iloc[0] == 1


def test_funding_overlap_and_missing_alt_venue_do_not_fill():
    grid = pd.date_range(feed.START, periods=5, freq="8h")
    s = "BTC/USDT:USDT"
    b = pd.DataFrame({"timestamp": grid, "funding_rate": .0004})
    alt = pd.DataFrame({"timestamp": grid.delete(2), "funding_rate": .0002})
    rows, counts = qc.funding_features({s: b}, {s: alt}, {s: None}, [s])
    assert counts[s] == {"paired_any": 4, "paired_both": 0}
    assert len(rows["cross_venue_funding_extreme"]) == 4
    assert rows["cross_venue_funding_spread"]["score"].tolist() == pytest.approx([-.0002] * 4)


def test_deribit_checks_publication_not_candle_open_and_okx_empty():
    calls = []
    end = feed.CUTOFF
    start = end.floor("D")
    raw_time = end.floor("h")
    previous = raw_time - pd.Timedelta(hours=1)

    def fake(req):
        calls.append(req.url.path)
        if "volatility" in req.url.path:
            assert int(req.url.params["end_timestamp"]) == feed.ms(end)
            return httpx.Response(200, json={"result": {"continuation": None, "data": [
                [feed.ms(previous), 30, 31, 29, 30], [feed.ms(raw_time), 29, 30, 29, 29],
            ]}})
        return httpx.Response(200, json={"code": "0", "data": []})

    with httpx.Client(transport=httpx.MockTransport(fake)) as client:
        public = feed.PublicClient(client, pace=0)
        assert feed.dvol_month(public, "BTC", start, end)["timestamp"].tolist() == [raw_time]
        assert feed.okx_history(public, "BTC", start, end) is None
    assert len(calls) == 2


def test_okx_index_filters_next_month_from_bounded_metadata():
    from io import BytesIO
    from zipfile import ZipFile

    start = feed.CUTOFF.floor("D").replace(day=1)

    def fixture(req):
        assert int(req.url.params["end"]) == feed.ms(feed.CUTOFF)
        def item(month):
            filename = f"BTC-USDT-SWAP-fundingrates-2025-{month}.zip"
            return {"filename": filename, "url": f"https://static.okx.com/cdn/okex/traderecords/"
                                                f"swaprates/monthly/2025{month}/{filename}?v=1001"}
        return httpx.Response(200, json={"code": "0", "data": [{"details": [
            {"instFamily": "BTC-USDT", "groupDetails": [item("05"), item("06")]}]}]})

    with httpx.Client(transport=httpx.MockTransport(fixture)) as client:
        urls = feed.okx_archive_index(feed.PublicClient(client, pace=0), ["BTC"], start, feed.CUTOFF)
    assert tuple(urls) == (("BTC", start),)
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("fixture.csv", f"instrument_name,funding_rate,funding_time\n"
                         f"BTC-USDT-SWAP,0.0001,{feed.ms(start)}\n")
    decoded = feed.okx_archive_rows(stream.getvalue(), "BTC", start, feed.CUTOFF)
    assert decoded["funding_rate"].tolist() == [0.0001]


def test_isolated_cache_preserves_cutoff_and_refuses_other_folder(tmp_path, monkeypatch):
    stamp = feed.START
    f = pd.DataFrame({"timestamp": [stamp], "dvol": [40.]})
    feed.save(tmp_path, "dvol/BTC/test.parquet", f)
    expected = tmp_path / "data/alt_signals/dvol/BTC/test.parquet"
    assert expected.is_file()
    assert feed.load(tmp_path, "dvol/BTC/test.parquet")["dvol"].tolist() == [40.]
    with pytest.raises(ValueError, match="escapes"):
        feed.save(tmp_path, "../derivatives/test.parquet", f)
    beyond = pd.Timestamp("2025-06-08T00:00Z")

    def malicious(path, *, filters):
        assert path == expected and ("timestamp", "<=", feed.CUTOFF.to_pydatetime()) in filters
        return pd.DataFrame({"timestamp": [beyond], "dvol": [40.]})

    monkeypatch.setattr(pd, "read_parquet", malicious)
    with pytest.raises(ValueError, match="out-of-window"):
        feed.load(tmp_path, "dvol/BTC/test.parquet")


def test_assess_reports_insufficient_data_and_implausible_edge_safely():
    stamps = pd.date_range(feed.START, periods=65, freq="4h")
    f = signals(stamps[:62], np.sin(np.arange(62)))
    prices = {"T": pd.Series(np.linspace(100, 100.05, len(stamps)), index=stamps)}
    nav = pd.Series(np.linspace(1000, 1001, len(stamps)), index=stamps)
    [result] = qc.assess("T", "DVOL", "T", "4h", "time", f, prices, (4,), nav)
    assert result["verdict"] == "FAIL" and result["forward_abs_move_ic"] is not None
    assert result["trades"] > 0 and result["gross_edge_bps"] < 30
    [missing] = qc.assess("U", "DVOL", "T", "4h", "time", qc.empty_signal(), prices, (4,), nav)
    assert missing["reason"] == "NO_DATA" and missing["gross_edge_bps"] is None
