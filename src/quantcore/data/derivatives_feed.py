"""Bounded public Binance derivatives archives and capability-only BingX checks."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import re
from threading import Lock
import time
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import httpx
import numpy as np
import pandas as pd

ARCHIVE = "https://data.binance.vision/data/"
BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BINGX = "https://open-api.bingx.com"
CUTOFF = pd.Timestamp("2025-05-31T23:59:59Z")
START = pd.Timestamp("2020-08-01T00:00:00Z")
OI_START = pd.Timestamp("2024-06-01T00:00:00Z")
BAR = pd.Timedelta(hours=4)
KINDS = ("spot", "perp", "funding", "oi")
CANDLE_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "closed_at",
                  "quote_volume", "trade_count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
PRICE_COLUMNS = ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume"]


def guard_window(start, end):
    if not START <= start <= end <= CUTOFF:
        raise ValueError("QC-027 requested data outside its sample-in window")


def guard_frame(frame, start=START, end=CUTOFF):
    guard_window(start, end)
    stamps = pd.to_datetime(frame["timestamp"], utc=True)
    if stamps.isna().any() or not stamps.between(start, end).all() or stamps.duplicated().any():
        raise ValueError("QC-027 source contains out-of-window or duplicate observations")
    return frame.assign(timestamp=stamps).sort_values("timestamp").reset_index(drop=True)


def _csv(payload, **kwargs):
    with ZipFile(BytesIO(payload)) as archive:
        files = [member for member in archive.namelist() if member.endswith(".csv")]
        if len(files) != 1:
            raise ValueError("Expected exactly one CSV member")
        with archive.open(files[0]) as stream:
            return pd.read_csv(stream, **kwargs)


def _epoch(values):
    ms = pd.to_numeric(values, errors="raise").astype("int64")
    microseconds = ms.where(ms >= 10**15, ms * 1000)
    return pd.to_datetime(microseconds, unit="us", utc=True)


def parse_klines(payload, start, end):
    guard_window(start, end)
    raw = _csv(payload, header=None, names=CANDLE_COLUMNS, dtype=str)
    raw = raw.loc[~raw["timestamp"].str.lower().isin(("open_time", "open time"))]
    output = raw[["timestamp", *PRICE_COLUMNS]].copy()
    output["timestamp"] = _epoch(output["timestamp"])
    output[PRICE_COLUMNS] = output[PRICE_COLUMNS].apply(pd.to_numeric, errors="raise")
    eligible = output["timestamp"].between(start, end) & (output["timestamp"] + BAR <= CUTOFF)
    output = guard_frame(output.loc[eligible], start, end)
    valid = (
        np.isfinite(output[PRICE_COLUMNS]).all(axis=1)
        & output[["open", "high", "low", "close"]].gt(0).all(axis=1)
        & output[["volume", "quote_volume", "taker_buy_volume"]].ge(0).all(axis=1)
        & output["taker_buy_volume"].le(output["volume"] + 1e-8)
        & output["timestamp"].eq(output["timestamp"].dt.floor("4h"))
    )
    if not valid.all():
        raise ValueError("Invalid 4H candle price, volume or timestamp")
    return output


def parse_funding(payload, start, end):
    guard_window(start, end)
    raw = _csv(payload)
    output = pd.DataFrame({"timestamp": _epoch(raw["calc_time"]).dt.floor("s"),
                           "funding_rate": pd.to_numeric(raw["last_funding_rate"], errors="raise")})
    output = guard_frame(output.loc[output["timestamp"].between(start, end)], start, end)
    if not np.isfinite(output["funding_rate"]).all():
        raise ValueError("Invalid funding settlement")
    return output


def parse_metrics(payload, start, end, symbol):
    guard_window(start, end)
    raw = _csv(payload)
    if not raw["symbol"].eq(symbol).all():
        raise ValueError("Metrics archive symbol mismatch")
    output = pd.DataFrame({
        "timestamp": pd.to_datetime(raw["create_time"], utc=True),
        "open_interest": pd.to_numeric(raw["sum_open_interest"], errors="coerce"),
        "open_interest_quote": pd.to_numeric(raw["sum_open_interest_value"], errors="coerce"),
        "long_short_ratio": pd.to_numeric(raw["count_long_short_ratio"], errors="coerce"),
    })
    output = output.loc[output["timestamp"].between(start, end)]
    # Some daily files repeat a timestamp. Conflicting observations are missing.
    output = output.drop_duplicates()
    output = output.loc[~output["timestamp"].duplicated(keep=False)]
    for column in ("open_interest", "open_interest_quote", "long_short_ratio"):
        output[column] = output[column].where(np.isfinite(output[column]) & output[column].gt(0))
    return guard_frame(output, start, end)


def archive_symbol(symbol):
    name = symbol.split(":")[0].replace("/", "")
    if not re.fullmatch("[A-Z0-9]+USDT", name):
        raise ValueError("Unsupported USD-M archive symbol")
    return name


def archive_path(kind, symbol, period):
    if kind not in KINDS:
        raise ValueError("Unsupported archive kind")
    cadence = "daily" if kind == "oi" else "monthly"
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}" if kind == "oi" else r"\d{4}-\d{2}", period):
        raise ValueError("Invalid archive period")
    month = pd.Timestamp(period[:7] + "-01", tz="UTC")
    guard_window(month if kind != "oi" else pd.Timestamp(period, tz="UTC"), CUTOFF)
    venue = "spot" if kind == "spot" else "futures/um"
    group = {"spot": "klines", "perp": "klines", "funding": "fundingRate", "oi": "metrics"}[kind]
    name = archive_symbol(symbol)
    suffix = "4h" if group == "klines" else group
    interval = "/4h" if group == "klines" else ""
    return f"{venue}/{cadence}/{group}/{name}{interval}/{name}-{suffix}-{period}.zip"


class PublicClient:
    def __init__(self, client, *, pace=0.035, attempts=4, sleep=time.sleep):
        self.client = client
        self.pace = pace
        self.attempts = attempts
        self.sleep = sleep
        self.lock = Lock()
        self.next_request = 0.0

    def get(self, url, *, params=None, allow_missing=False, bingx=False):
        for attempt in range(self.attempts):
            with self.lock:
                wait = self.next_request - time.monotonic()
                if wait > 0:
                    self.sleep(wait)
                self.next_request = time.monotonic() + self.pace
            retry = False
            try:
                response = self.client.get(url, params=params)
                if response.status_code == 404 and allow_missing:
                    return None
                retry = response.status_code in {418, 429, 500, 502, 503, 504}
                payload = None
                if not retry:
                    response.raise_for_status()
                    if not bingx:
                        return response.content
                    payload = response.json()
                    retry = str(payload.get("code")) == "100410"
                    if not retry:
                        return payload
                retry_after = response.headers.get("Retry-After", "")
                suggested = min(60, int(retry_after)) if retry_after.isdecimal() else 0
            except httpx.TransportError:
                suggested = 0
            delay = max(0.5 * 2**attempt, suggested)
            if suggested or retry:
                with self.lock:
                    self.next_request = max(self.next_request, time.monotonic() + delay)
            if attempt + 1 < self.attempts:
                self.sleep(delay)
        raise RuntimeError("Public endpoint exhausted bounded retries")


def month_ranges(start):
    return [(stamp, min(stamp + pd.offsets.MonthBegin() - pd.Timedelta(seconds=1), CUTOFF))
            for stamp in pd.date_range(start, CUTOFF, freq="MS", tz="UTC")]


def cache_path(root, kind, symbol, start):
    if kind not in KINDS:
        raise ValueError("Unsupported cache kind")
    return root / kind / archive_symbol(symbol) / f"{start:%Y-%m}.parquet"


def fetch_month(client, root, kind, symbol, start, end):
    guard_window(start, end)
    path = cache_path(root, kind, symbol, start)
    if path.is_file():
        frame = pd.read_parquet(path, filters=[("timestamp", ">=", start.to_pydatetime()),
                                               ("timestamp", "<=", end.to_pydatetime())])
        return guard_frame(frame, start, end), {"cached": 1}
    counts = Counter()
    chunks = []
    days = pd.date_range(start, end.floor("D"), freq="D") if kind == "oi" else [start]
    for day in days:
        period = day.strftime("%Y-%m-%d" if kind == "oi" else "%Y-%m")
        try:
            payload = client.get(ARCHIVE + archive_path(kind, symbol, period), allow_missing=True)
        except (httpx.HTTPError, RuntimeError):
            counts["request_failed"] += 1
            continue
        if payload is None:
            counts["archive_not_found"] += 1
            continue
        if kind == "oi":
            day_end = min(end, day + pd.Timedelta(days=1, seconds=-1))
            chunk = parse_metrics(payload, day, day_end, archive_symbol(symbol))
        elif kind == "funding":
            chunk = parse_funding(payload, start, end)
        else:
            chunk = parse_klines(payload, start, end)
        chunks.append(chunk)
        counts["fetched"] += 1
    frame = guard_frame(pd.concat(chunks, ignore_index=True), start, end) if chunks else None
    if frame is not None and not counts["request_failed"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            frame.to_parquet(handle, index=False)
    return frame, dict(counts)


def inventory(client, symbol):
    """Check first/last daily OI object using S3 prefixes strictly within permitted years/months."""
    name = archive_symbol(symbol)
    prefix = f"data/futures/um/daily/metrics/{name}/{name}-metrics-"
    keys = []
    for suffix in ("2020", "2021", "2022", "2023", "2024", *(f"2025-{m:02}" for m in range(1, 6))):
        payload = client.get(BUCKET, params={"list-type": 2, "prefix": prefix + suffix, "max-keys": 1000})
        listing = ET.fromstring(payload)
        keys.extend(row.text for row in listing.findall(".//{*}Key") if row.text and row.text.endswith(".zip"))
    dates = sorted({key[len(prefix):-4] for key in keys
                    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", key[len(prefix):-4])
                    and "2020-08-01" <= key[len(prefix):-4] <= "2025-05-31"})
    first, last = (dates[0], dates[-1]) if dates else (None, None)
    return {"first_archive_date": first, "last_archive_date": last, "listed_daily_archives": len(dates),
            **inventory_gap(first, last, len(dates))}


def inventory_gap(first, last, count):
    days = (pd.Timestamp(last) - pd.Timestamp(first)).days + 1 if first and last else 0
    return {"calendar_days_between_endpoints": days,
            "unlisted_daily_archives": days - count,
            "unlisted_pct": 100 * (1 - count / days) if days else None}


def load_sources(client, root, symbols, workers):
    tasks = [(kind, s, start, end) for kind in KINDS for s in symbols
             for start, end in month_ranges(OI_START if kind == "oi" else START)]
    frames, downloads = {k: {} for k in KINDS}, {k: {} for k in KINDS}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_month, client, root, *task) for task in tasks]
        chunks = {(kind, symbol): [] for kind in KINDS for symbol in symbols}
        for i, ((kind, symbol, _, _), future) in enumerate(zip(tasks, futures, strict=True), 1):
            frame, counts = future.result()
            downloads[kind].setdefault(symbol, Counter()).update(counts)
            if frame is not None:
                chunks[kind, symbol].append(frame)
            if i % 144 == 0:
                print(f"QC-027 archive partitions {i}/{len(tasks)}", flush=True)
        jobs = {s: pool.submit(inventory, client, s) for s in symbols}
        archives = {}
        for symbol, future in jobs.items():
            try:
                archives[symbol] = future.result()
            except (httpx.HTTPError, RuntimeError, ET.ParseError) as exc:
                archives[symbol] = {"inventory_error": type(exc).__name__}
    for (kind, symbol), parts in chunks.items():
        frames[kind][symbol] = guard_frame(pd.concat(parts, ignore_index=True)) if parts else None
    return frames, downloads, archives


def capability(client):
    """Record only field availability. Current public values never enter historical cache or replay."""
    endpoints = {
        "oi": ("/openApi/swap/v2/quote/openInterest", {"symbol": "BTC-USDT"}, ("openInterest",)),
        "perp_ticker": ("/openApi/swap/v2/quote/ticker", {"symbol": "BTC-USDT"}, ("lastPrice", "volume", "quoteVolume")),
        "spot_ticker": ("/openApi/spot/v1/ticker/24hr", {"symbol": "BTC-USDT"}, ("lastPrice", "volume", "quoteVolume")),
        "mark_price": ("/openApi/swap/v2/quote/premiumIndex", {"symbol": "BTC-USDT"}, ("markPrice", "indexPrice")),
        "trade_side_volume": ("/openApi/swap/v2/quote/trades", {"symbol": "BTC-USDT", "limit": 5},
                              ("qty", "isBuyerMaker")),
    }
    output = {}
    for name, (route, params, fields) in endpoints.items():
        try:
            packet = client.get(BINGX + route, params=params, bingx=True)
            value = packet.get("data") or {}
            item = value[0] if isinstance(value, list) and value else value
            actual = sorted(item) if isinstance(item, dict) and str(packet.get("code")) == "0" else []
            output[name] = {"route": route, "code": packet.get("code"),
                            "field_flags": {field: field in actual for field in fields}, "field_names": actual}
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            output[name] = {"route": route, "error": type(exc).__name__}
    return output


def main():
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 25), default=16)
    args = parser.parse_args()
    symbols = tuple(yaml.safe_load(Path("configs/universe.yaml").read_text(encoding="utf-8"))["top12_swap"])
    with httpx.Client(timeout=12.0, trust_env=False, limits=httpx.Limits(max_connections=args.workers)) as http:
        _, downloads, inventories = load_sources(PublicClient(http), Path("data/derivatives"), symbols, args.workers)
        print(json.dumps({"downloads": downloads, "oi_archive_inventory": inventories}, ensure_ascii=False))


if __name__ == "__main__":
    main()
