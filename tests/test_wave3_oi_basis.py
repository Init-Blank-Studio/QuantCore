"""Local tests for the QC-027 archives, causal factors and bounded replays."""

from io import BytesIO
from zipfile import ZipFile

import httpx
import numpy as np
import pandas as pd
import pytest

from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.data import derivatives_feed as feed
from quantcore.research import wave3_oi_basis as study

T = pd.Timestamp("2025-05-01T00:00:00Z")
BTC = "BTC/USDT:USDT"


def zipped(text):
    stream = BytesIO()
    with ZipFile(stream, "w") as file:
        file.writestr("fixture.csv", text)
    return stream.getvalue()


def epoch(stamp, units):
    return stamp.value // (1_000_000 if units == "ms" else 1_000)


@pytest.mark.parametrize("unit,header", [
    ("ms", ""),
    ("us", ",".join(feed.CANDLE_COLUMNS).replace("timestamp", "open_time") + "\n"),
])
def test_parse_klines_ms_us_and_cutoff(unit, header):
    times = [feed.CUTOFF.floor("4h") - feed.BAR, feed.CUTOFF.floor("4h"),
             pd.Timestamp("2025-06-08T00:00:00Z")]
    rows = "\n".join(f"{epoch(t, unit)},100,105,98,101,20,0,2000,10,12,1200,0" for t in times)
    frame = feed.parse_klines(zipped(header + rows), times[0], feed.CUTOFF)
    assert frame["timestamp"].tolist() == times[:1]
    assert frame.iloc[0]["taker_buy_volume"] == 12
    assert frame.iloc[0]["quote_volume"] == 2000


def test_parse_funding_and_open_interest_reject_mismatches():
    funding = feed.parse_funding(zipped(
        f"calc_time,funding_interval_hours,last_funding_rate\n{epoch(T, 'ms')},8,-0.0002\n"
    ), T, T + pd.Timedelta(hours=8))
    assert funding["funding_rate"].tolist() == [-0.0002]
    metrics = zipped(
        "create_time,symbol,sum_open_interest,sum_open_interest_value,count_long_short_ratio\n"
        "2025-05-01 00:00:00,BTCUSDT,100,2000,1.2\n"
        "2025-05-01 00:05:00,BTCUSDT,102,2100,1.1\n"
        "2025-05-01 00:10:00,BTCUSDT,,2200,0\n"
    )
    parsed = feed.parse_metrics(metrics, T, T + pd.Timedelta(hours=23), "BTCUSDT")
    assert tuple(parsed["open_interest"].iloc[:2]) == (100, 102)
    assert pd.isna(parsed["open_interest"].iloc[2]) and pd.isna(parsed["long_short_ratio"].iloc[2])
    with pytest.raises(ValueError, match="symbol mismatch"):
        feed.parse_metrics(metrics, T, T + pd.Timedelta(hours=23), "ETHUSDT")


def candles(index, close, buyer=0.60):
    values = np.asarray(close)
    return pd.DataFrame({
        "timestamp": index, "open": values, "high": values * 1.01, "low": values * 0.99, "close": values,
        "volume": 100.0, "quote_volume": 100 * values,
        "taker_buy_volume": 100 * buyer,
    })


def simple_inputs(index):
    fast = np.arange(len(index))
    spot = candles(index, 100 + np.sin(fast / 3))
    perp = candles(index, spot["close"] * (1 + 0.002 * np.cos(fast / 7)))
    rates = pd.DataFrame({"timestamp": index[index.hour % 8 == 0], "funding_rate": 0.0001})
    oi = pd.DataFrame({"timestamp": index, "open_interest": 200 + fast,
                       "open_interest_quote": 2000 + fast, "long_short_ratio": 1.5})
    return spot, perp, rates, oi


def test_feature_prefix_invariance_and_no_missing_fill():
    index = pd.date_range(T, periods=100, freq="4h", tz="UTC")
    inputs = list(simple_inputs(index))
    inputs[0] = inputs[0].drop(index=55)
    inputs[3] = inputs[3].drop(index=55)
    split = index[68]
    full = study.feature_frame(*inputs, index[0], index[-1])
    prefix = study.feature_frame(*(x.loc[x["timestamp"] <= split] for x in inputs), index[0], split)
    pd.testing.assert_frame_equal(full.loc[:split], prefix)
    expected_basis = (inputs[1].at[2, "close"] - inputs[0].at[2, "close"]) / inputs[0].at[2, "close"]
    assert full.at[index[2], "basis"] == pytest.approx(expected_basis)
    assert full.at[index[2], "perp_taker_buy_ratio"] == pytest.approx(0.60)
    assert full.at[index[2], "perp_spot_vol_ratio"] == pytest.approx(1 + expected_basis)
    assert pd.isna(full.at[index[55], "basis"])
    assert pd.isna(full.at[index[55], "open_interest"])
    assert pd.isna(full.at[index[60], "oi_change"])
    assert study.signals(full).loc[index[55]].eq(0).all()


def test_oi_uses_no_after_timestamp_and_stops_using_old_quotes():
    grid = pd.date_range(T, periods=3, freq="4h", tz="UTC")
    raw = pd.DataFrame({"timestamp": [grid[0], grid[1] + pd.Timedelta(minutes=1)],
                        "open_interest": [10, 999], "open_interest_quote": [100, 9999],
                        "long_short_ratio": [1, 2]})
    aligned = study.oi_at_open(raw, grid)
    assert aligned["open_interest"].iloc[0] == 10
    assert aligned["open_interest"].iloc[1:].isna().all()


def test_strict_oos_and_bounded_cache_guard(tmp_path, monkeypatch):
    outside = pd.Timestamp("2025-06-08T00:00:00Z")
    with pytest.raises(ValueError, match="outside"):
        feed.guard_window(feed.START, outside)
    with pytest.raises(ValueError, match="outside"):
        feed.archive_path("oi", BTC, "2025-06-08")
    with pytest.raises(ValueError, match="out-of-window"):
        feed.guard_frame(pd.DataFrame({"timestamp": [outside]}))
    start, end = feed.month_ranges(T)[0]
    path = feed.cache_path(tmp_path, "oi", BTC, start)
    path.parent.mkdir(parents=True)
    original = pd.DataFrame({"timestamp": [start, outside]})
    original.to_parquet(path)
    content, counts = feed.fetch_month(None, tmp_path, "oi", BTC, start, end)
    assert content["timestamp"].tolist() == [start]
    assert counts == {"cached": 1}

    def leaked(p, *, filters):
        assert p == path and ("timestamp", "<=", end.to_pydatetime()) in filters
        return original

    monkeypatch.setattr(feed.pd, "read_parquet", leaked)
    with pytest.raises(ValueError, match="outside"):
        feed.fetch_month(None, tmp_path, "oi", BTC, start, outside)
    with pytest.raises(ValueError, match="out-of-window"):
        feed.fetch_month(None, tmp_path, "oi", BTC, start, end)


def test_backoff_and_bingx_probe_never_exports_quote_values():
    attempts = []

    def handler(request):
        attempts.append(request.url.path)
        assert request.method == "GET"
        assert "x-bx-apikey" not in request.headers
        if len(attempts) == 1:
            return httpx.Response(200, json={"code": 100410})
        return httpx.Response(200, json={"code": 0, "data": {"openInterest": "private-fixture-value"}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = feed.PublicClient(http, pace=0, sleep=lambda _: None)
        result = feed.capability(client)
    assert len(attempts) == 6
    assert result["oi"]["field_flags"]["openInterest"]
    assert "private-fixture-value" not in str(result)


def test_archive_inventory_uses_only_pre_cutoff_prefixes():
    seen = []

    def handler(request):
        prefix = request.url.params["prefix"]
        seen.append(prefix.rsplit("metrics-", 1)[-1])
        names = [f"{prefix}-01.zip", f"{prefix}-03.zip"] if prefix.endswith("2025-05") else []
        content = "<ListBucketResult>" + "".join(f"<Contents><Key>{n}</Key></Contents>" for n in names)
        return httpx.Response(200, text=content + "</ListBucketResult>")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        found = feed.inventory(feed.PublicClient(http, pace=0), BTC)
    assert seen[-1] == "2025-05" and "2025" not in seen
    assert found["first_archive_date"] == "2025-05-01"
    assert found["last_archive_date"] == "2025-05-03"
    assert found["unlisted_daily_archives"] == 1


def test_synthetic_replay_and_attribution(tmp_path):
    index = pd.date_range("2024-08-01", periods=490, freq="4h", tz="UTC")
    symbols = (BTC, "ETH/USDT:USDT", "SOL/USDT:USDT")
    frames = {kind: {} for kind in feed.KINDS}
    for n, symbol in enumerate(symbols):
        for kind, table in zip(feed.KINDS, simple_inputs(index), strict=True):
            frames[kind][symbol] = table.copy()
        frames["perp"][symbol]["close"] *= np.exp(n * 0.0002 * np.arange(len(index)))
    spec = {"id": "qc027_fixture", "symbols": symbols, "risk": RiskConfig(allow_short=True),
            "costs": VenueCostConfig()}
    report = study.study(frames, spec, index[0], index[370], index[-1], tmp_path)
    assert len(report["trial_records"]) == 20
    assert set(report["verdicts"]) == set(study.CANDIDATES)
    assert report["coverage"][BTC]["oi"]["missing_pct"] == 0
    ranking = report["common_window_ranking"]
    assert set(ranking) == set(study.CANDIDATES)
    for name in study.CANDIDATES:
        result = report["results"][name]["taker_2x"]
        row = result["standalone"]["全可用窗口"]
        assert row["price_pnl_usd"] + row["funding_usd"] - row["execution_cost_usd"] == pytest.approx(
            row["net_pnl_usd"], abs=1e-6,
        )
        assert "netted_60_40" in result and "correlation" in result
    assert "## 淘汰" in study.render(report)
