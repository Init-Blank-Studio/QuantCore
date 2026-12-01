"""QC-035 public, date-bounded alternate signal data and listing cohorts."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import httpx
import numpy as np
import pandas as pd
import yaml

from quantcore.data.derivatives_feed import (
    ARCHIVE, BUCKET, CUTOFF, PublicClient, _csv, _epoch, parse_funding, parse_klines,
)

START = pd.Timestamp("2021-01-01T00:00:00Z")
LAST_LISTING = pd.Timestamp("2025-04-30T23:59:59Z")
CACHE = Path("data/alt_signals")
DERIBIT = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
BYBIT = "https://api.bybit.com/v5/market/funding/history"
OKX = "https://www.okx.com/api/v5/public/funding-rate-history"
BINGX_CONTRACTS = "https://open-api.bingx.com/openApi/swap/v2/quote/contracts"
FUTURE_PREFIX = "data/futures/um/monthly/klines/"
CANDLE = pd.Timedelta(hours=4)
HOUR = pd.Timedelta(hours=1)
COHORT_TARGET = 42
DISCOVERY_BATCH = 32
MAX_DISCOVERY = 160


def ms(stamp):
    return int(stamp.value // 1_000_000)


def guard(start, end):
    if not START <= start <= end <= CUTOFF:
        raise ValueError("QC-035 source outside the authorized window")


def checked(frame, start=START, end=CUTOFF):
    guard(start, end)
    stamps = pd.to_datetime(frame["timestamp"], utc=True)
    if stamps.isna().any() or stamps.duplicated().any() or not stamps.between(start, end).all():
        raise ValueError("QC-035 out-of-window or duplicate source observation")
    return frame.assign(timestamp=stamps).sort_values("timestamp").reset_index(drop=True)


def isolated_path(root, relative):
    root = root.resolve()
    folder = root / CACHE
    dest = folder / relative
    if folder.resolve() != folder or dest.resolve() != dest or not dest.is_relative_to(folder):
        raise ValueError("QC-035 path escapes alt_signals")
    return dest


def save(root, name, frame):
    path = isolated_path(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        checked(frame).to_parquet(file, index=False)


def load(root, name, start=START, end=CUTOFF):
    guard(start, end)
    path = isolated_path(root, name)
    if not path.is_file():
        return None
    frame = pd.read_parquet(path, filters=[("timestamp", ">=", start.to_pydatetime()),
                                           ("timestamp", "<=", end.to_pydatetime())])
    return checked(frame, start, end)


def payload(client, url, params):
    return json.loads(client.get(url, params=params))


def dvol_month(client, coin, start, end):
    guard(start, end)
    data = {}
    cursor = start
    while cursor <= end:
        rows = payload(client, DERIBIT, {"currency": coin, "resolution": "3600",
                                        "start_timestamp": ms(cursor), "end_timestamp": ms(end)})
        if "error" in rows:
            raise ValueError("Deribit rejected bounded request")
        result = rows["result"]
        for stamp, opening, high, low, close in result["data"]:
            ts = pd.to_datetime(stamp, unit="ms", utc=True)
            available = ts + HOUR
            if cursor <= ts <= end and available <= CUTOFF and np.isfinite(close) and close > 0:
                data[available] = close
        token = result.get("continuation")
        if not token:
            break
        next_cursor = pd.to_datetime(int(token), unit="ms", utc=True)
        if next_cursor <= cursor or next_cursor > end:
            break
        cursor = next_cursor
    if not data:
        return None
    out = pd.DataFrame(sorted(data.items()), columns=("timestamp", "dvol"))
    return checked(out)


def rates_packet(rows, stamp_name, rate_name, start, end):
    guard(start, end)
    stamps = pd.to_datetime([int(row[stamp_name]) for row in rows], unit="ms", utc=True)
    values = np.asarray([float(row[rate_name]) for row in rows], dtype=float)
    out = pd.DataFrame({"timestamp": stamps, "funding_rate": values})
    if len(out) and out["timestamp"].gt(end).any():
        raise ValueError("Venue returned observations after the bounded request")
    out = out.loc[out["timestamp"].ge(start) & np.isfinite(out["funding_rate"])]
    return checked(out.drop_duplicates().drop_duplicates(subset="timestamp", keep=False), start, end)


def bybit_range(client, name, start, end):
    guard(start, end)
    if end - start >= pd.Timedelta(days=66):
        raise ValueError("Bybit page is too wide for the 8H query")
    packet = payload(client, BYBIT, {"category": "linear", "symbol": name,
                                     "startTime": ms(start), "endTime": ms(end), "limit": 200})
    if str(packet["retCode"]) != "0":
        raise RuntimeError(f"bybit_retCode_{packet['retCode']}")
    return rates_packet(packet["result"]["list"], "fundingRateTimestamp", "fundingRate", start, end)


def okx_history(client, base, start, end):
    cursor = ms(end) + 1
    pieces = []
    for _ in range(125):
        packet = payload(client, OKX, {"instId": f"{base}-USDT-SWAP", "after": cursor, "limit": 100})
        if str(packet["code"]) != "0":
            raise RuntimeError(f"okx_code_{packet['code']}")
        rows = packet.get("data") or []
        if not rows:
            break
        chunk_end = min(end, pd.to_datetime(cursor - 1, unit="ms", utc=True))
        pieces.append(rates_packet(rows, "fundingTime", "realizedRate", start, chunk_end))
        new = min(int(row["fundingTime"]) for row in rows)
        if new >= cursor or new <= ms(start):
            break
        cursor = new
    return checked(pd.concat(pieces, ignore_index=True), start, end) if pieces else None


def source_status(exc):
    return f"HTTP_{exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError) else (
        str(exc) if isinstance(exc, RuntimeError) and re.fullmatch(r"(?:bybit_retCode|okx_code)_-?\d+", str(exc))
        else type(exc).__name__
    )


def monthly_intervals():
    return [(s, min(s + pd.offsets.MonthBegin() - pd.Timedelta(seconds=1), CUTOFF))
            for s in pd.date_range(START, CUTOFF, freq="MS")]


def pull_time_series(root, public, slow, symbols, workers):
    jobs = []
    months = monthly_intervals()
    for coin in ("BTC", "ETH"):
        for start, end in months:
            jobs.append(("dvol", coin, f"dvol/{coin}/{start:%Y-%m}.parquet",
                         lambda coin=coin, a=start, b=end: dvol_month(slow, coin, a, b)))
    for symbol in symbols:
        base = symbol.split("/")[0]
        for first, last in zip(months[::2], months[1::2], strict=False):
            start, end = first[0], last[1]
            jobs.append(("bybit", base, f"bybit/{base}/{start:%Y-%m}.parquet",
                         lambda b=base, a=start, z=end: bybit_pages(public, b + "USDT", a, z)))
        if len(months) % 2:
            start, end = months[-1]
            jobs.append(("bybit", base, f"bybit/{base}/{start:%Y-%m}.parquet",
                         lambda b=base, a=start, z=end: bybit_pages(public, b + "USDT", a, z)))
        jobs.append(("okx", base, f"okx/{base}/history.parquet", lambda b=base: okx_history(slow, b, START, CUTOFF)))
    stats = {source: {} for source in ("dvol", "bybit", "okx")}

    def run(job):
        _, _, file, get = job
        if isolated_path(root, file).exists():
            return "cached"
        try:
            frame = get()
            if frame is None or frame.empty:
                return "empty"
            save(root, file, frame)
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError) as exc:
            return source_status(exc)
        return "fetched"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run, j): j[:2] for j in jobs}
        for i, done in enumerate(as_completed(futures), 1):
            source, symbol = futures[done]
            stats[source].setdefault(symbol, Counter())[done.result()] += 1
            if i % 120 == 0:
                print(f"QC-035 signal archives {i}/{len(jobs)}", flush=True)
    return stats


def bybit_pages(client, name, start, end):
    pieces = []
    cursor = start
    while cursor <= end:
        through = min(end, cursor + pd.Timedelta(days=30, seconds=-1))
        newest = through
        while newest >= cursor:
            page = bybit_range(client, name, cursor, newest)
            pieces.append(page)
            if len(page) < 200:
                break
            newest = page["timestamp"].min() - pd.Timedelta(milliseconds=1)
        cursor = through + pd.Timedelta(seconds=1)
    return checked(pd.concat(pieces, ignore_index=True), start, end)


def market_names(client):
    """Only undated archive directory names; independent of today's exchange listings."""
    query = {"list-type": 2, "prefix": FUTURE_PREFIX, "delimiter": "/", "max-keys": 1000}
    names = set()
    for _ in range(20):
        rows = ET.fromstring(client.get(BUCKET, params=query))
        for parent in rows.findall(".//{*}CommonPrefixes"):
            path = parent.findtext("{*}Prefix", default="")
            name = path.removeprefix(FUTURE_PREFIX).strip("/")
            if re.fullmatch(r"[A-Z0-9]+USDT", name):
                names.add(name)
        token = rows.findtext("{*}NextContinuationToken")
        if not token:
            break
        query["continuation-token"] = token
    return sorted(names, key=lambda s: hashlib.sha256(f"QC-035-frozen-cohort:{s}".encode()).hexdigest())


def first_month(client, name):
    prefix = f"{FUTURE_PREFIX}{name}/4h/{name}-4h-"
    for part in ("2019", "2020", "2021", "2022", "2023", "2024", "2025-01", "2025-02", "2025-03", "2025-04"):
        raw = ET.fromstring(client.get(BUCKET, params={"list-type": 2, "prefix": prefix + part, "max-keys": 2}))
        keys = [node.text for node in raw.findall(".//{*}Key") if node.text and node.text.endswith(".zip")]
        if keys:
            stamp = pd.Timestamp(keys[0][len(prefix):-4] + "-01", tz="UTC")
            return stamp if START <= stamp <= LAST_LISTING else None
    return None


def listing_archives(client, name, month):
    segments, rates = [], []
    launch = None
    pfx = f"{ARCHIVE}futures/um/"
    for index in range(3):
        start = month + pd.offsets.MonthBegin(index) if index else month
        if start > CUTOFF or (launch is not None and start > launch + pd.Timedelta(days=39)):
            break
        end = min(start + pd.offsets.MonthBegin() - pd.Timedelta(seconds=1), CUTOFF)
        price_zip = client.get(f"{pfx}monthly/klines/{name}/4h/{name}-4h-{start:%Y-%m}.zip", allow_missing=True)
        fund_zip = client.get(f"{pfx}monthly/fundingRate/{name}/{name}-fundingRate-{start:%Y-%m}.zip", allow_missing=True)
        if price_zip is not None:
            bars = parse_klines(price_zip, start, end)
            if launch is None and not bars.empty:
                day = bars["timestamp"].iloc[0].floor("D")
                mins = client.get(f"{pfx}daily/klines/{name}/1m/{name}-1m-{day:%Y-%m-%d}.zip", allow_missing=True)
                if mins is None:
                    return None, "launch_minute_missing"
                records = _csv(mins, header=None, dtype=str, usecols=[0, 5])
                records = records[pd.to_numeric(records[0], errors="coerce").notna() &
                                  pd.to_numeric(records[5], errors="coerce").gt(0)]
                if records.empty:
                    return None, "launch_trade_not_verified"
                # A nonzero-volume 1m trade bar is an upper-resolution public proxy for first trading.
                launch = _epoch(records[0]).min()
                if not START <= launch <= LAST_LISTING or launch.floor("4h") != bars["timestamp"].iloc[0]:
                    return None, "launch_resolution_mismatch"
            segments.append(bars)
        if fund_zip is not None:
            rates.append(parse_funding(fund_zip, start, end))
    if launch is None or not segments:
        return None, "opening_archives_missing"
    available = launch.ceil("4h")
    bars = checked(pd.concat(segments, ignore_index=True))
    funds = (checked(pd.concat(rates, ignore_index=True)) if rates else pd.DataFrame(
        {"timestamp": pd.DatetimeIndex([], tz="UTC"), "funding_rate": pd.Series(dtype=float)},
    ))
    required = pd.date_range(available, available + pd.Timedelta(days=30) - CANDLE, freq=CANDLE)
    settle = pd.date_range(available.ceil("8h"), (available + pd.Timedelta(days=7) - pd.Timedelta(seconds=1)).floor("8h"),
                           freq="8h")
    quality = {"complete_first_30d_4h": bool(required.isin(bars["timestamp"]).all()),
               "complete_first_7d_8h_funding": bool(settle.isin(funds["timestamp"]).all())}
    return (launch, bars.loc[bars["timestamp"].ge(available)], funds.loc[funds["timestamp"].ge(available)], quality), None


def pull_listings(root, client, workers):
    names = market_names(client)
    selected, audited = {}, {}
    samples = names[:MAX_DISCOVERY]

    def get(name):
        try:
            first = first_month(client, name)
            return listing_archives(client, name, first) if first is not None else (None, "no_eligible_month")
        except (httpx.HTTPError, ValueError, KeyError, RuntimeError) as exc:
            return None, source_status(exc)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(samples), DISCOVERY_BATCH):
            group = samples[i:i + DISCOVERY_BATCH]
            for name, (entry, why) in zip(group, pool.map(get, group), strict=True):
                if entry is None:
                    audited[name] = why
                    continue
                launched, price, rates, quality = entry
                for field, frame in (("price", price), ("funding", rates)):
                    relative = f"listing/{name}/{field}.parquet"
                    if not isolated_path(root, relative).exists():
                        save(root, relative, frame)
                selected[name] = {**quality, "first_trade_minute_utc": launched.isoformat(),
                                  "first_full_4h_open_utc": launched.ceil("4h").isoformat(),
                                  "ohlcv_rows": len(price), "funding_rows": len(rates)}
                audited[name] = "included"
                if len(selected) == COHORT_TARGET:
                    break
            print(f"QC-035 listing cohort {len(selected)}/{COHORT_TARGET}; inspected {len(audited)}", flush=True)
            if len(selected) == COHORT_TARGET:
                break
    return {"selected": selected, "audit": audited, "archive_symbol_namespace_count": len(names)}


def capabilities(client):
    """Current endpoint access only. No live observations enter the research cache."""
    routes = {
        "deribit_index_structure": ("https://www.deribit.com/api/v2/public/get_index_price_names", {}),
        "bybit_instrument_structure": ("https://api.bybit.com/v5/market/instruments-info",
                                       {"category": "linear", "symbol": "BTCUSDT"}),
        "okx_instrument_structure": ("https://www.okx.com/api/v5/public/instruments",
                                     {"instType": "SWAP", "instId": "BTC-USDT-SWAP"}),
        "bingx_new_contract_structure": (BINGX_CONTRACTS, {}),
    }
    out = {}
    for key, (url, params) in routes.items():
        try:
            obj = payload(client, url, params)
            data = obj.get("result") if "result" in obj else obj.get("data")
            if isinstance(data, dict) and isinstance(data.get("list"), list):
                data = data["list"]
            fields = sorted(data[0]) if isinstance(data, list) and data and isinstance(data[0], dict) else []
            out[key] = {"http": 200, "venue_code": obj.get("code", obj.get("retCode", 0)), "fields": fields}
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            out[key] = {"error": source_status(exc)}
    return out


def acquire(root, symbols, workers):
    manifest = isolated_path(root, "manifest.json")
    if manifest.exists():
        raise FileExistsError("QC-035 alt_signals manifest already exists")
    with httpx.Client(timeout=12, trust_env=False, limits=httpx.Limits(max_connections=workers)) as http:
        archive = PublicClient(http, pace=0.035)
        series = PublicClient(http, pace=0.09)
        slow = PublicClient(http, pace=0.22)
        status = pull_time_series(root, series, slow, symbols, workers)
        cohorts = pull_listings(root, archive, workers)
        probe = capabilities(slow)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as file:
        json.dump({"source_status": status, "listings": cohorts, "live_capabilities": probe,
                   "cutoff_utc": CUTOFF.isoformat()}, file, indent=2)
    print("QC-035 alternate source cache complete", flush=True)


OKX_ARCHIVE_INDEX = "https://www.okx.com/api/v5/public/market-data-history"
OKX_ARCHIVE_START = pd.Timestamp("2022-03-01T00:00:00Z")


def okx_archive_index(client, bases, start, end):
    guard(start, end)
    packet = payload(client, OKX_ARCHIVE_INDEX, {
        "module": "3", "instType": "SWAP", "instFamilyList": ",".join(s + "-USDT" for s in bases),
        "dateAggrType": "monthly", "begin": ms(start), "end": ms(end),
    })
    if str(packet["code"]) != "0":
        raise RuntimeError(f"okx_code_{packet['code']}")
    found = {}
    for batch in packet.get("data") or []:
        for record in batch.get("details", []):
            base = record.get("instFamily", "").removesuffix("-USDT")
            if base not in bases:
                continue
            for file in record.get("groupDetails", []):
                name = re.fullmatch(rf"{re.escape(base)}-USDT-SWAP-fundingrates-(\d{{4}}-\d{{2}})\.zip",
                                    file.get("filename", ""))
                if not name:
                    continue
                month = pd.Timestamp(name[1] + "-01", tz="UTC")
                # This API may announce the next month in metadata. Never fetch its data.
                if not start <= month <= end or month > CUTOFF:
                    continue
                url = file.get("url", "")
                expected = (f"https://static.okx.com/cdn/okex/traderecords/swaprates/monthly/{month:%Y%m}/"
                            f"{file['filename']}")
                if not re.fullmatch(re.escape(expected) + r"(?:\?v=\d+)?", url):
                    raise ValueError("Unexpected OKX archive host or data path")
                found[base, month] = url
    return found


def okx_archive_rows(payload_bytes, base, start, end):
    frame = _csv(payload_bytes)
    if not frame["instrument_name"].eq(base + "-USDT-SWAP").all():
        raise ValueError("OKX archive instrument mismatch")
    rows = frame.rename(columns={"funding_time": "ts", "funding_rate": "rate"}).to_dict("records")
    return rates_packet(rows, "ts", "rate", start, end)


def recover_sources(root, symbols, workers):
    first_marker = isolated_path(root, "recovery_sources.json")
    marker = isolated_path(root, "recovery_sources_retry.json") if first_marker.exists() else first_marker
    if marker.exists():
        raise FileExistsError("QC-035 source recovery and retry already recorded")
    stats = {"okx_archive": {}, "dvol_retry": {}}
    bases = [s.split("/")[0] for s in symbols]
    with httpx.Client(timeout=12, trust_env=False, limits=httpx.Limits(max_connections=workers)) as http:
        archive = PublicClient(http, pace=.045)
        index = PublicClient(http, pace=.45)
        for coin in ("BTC", "ETH"):
            coin_stats = {}
            for start, end in monthly_intervals():
                name = f"dvol/{coin}/{start:%Y-%m}.parquet"
                if isolated_path(root, name).exists():
                    continue
                try:
                    frame = dvol_month(index, coin, start, end)
                    if frame is not None and not frame.empty:
                        save(root, name, frame)
                        coin_stats[start.strftime("%Y-%m")] = "recovered"
                    else:
                        coin_stats[start.strftime("%Y-%m")] = "empty"
                except (httpx.HTTPError, RuntimeError, ValueError, KeyError) as exc:
                    coin_stats[start.strftime("%Y-%m")] = source_status(exc)
            stats["dvol_retry"][coin] = coin_stats
        requested = {}
        index_errors = []
        cursor = OKX_ARCHIVE_START
        while cursor <= CUTOFF:
            through = min(cursor + pd.offsets.MonthBegin(8) - pd.Timedelta(seconds=1), CUTOFF)
            for i in range(0, len(bases), 2):
                batch = bases[i:i + 2]
                if not batch:
                    continue
                try:
                    requested.update(okx_archive_index(index, batch, cursor, through))
                except (httpx.HTTPError, RuntimeError, ValueError, KeyError) as exc:
                    index_errors.append({"start": cursor.isoformat(), "symbols": batch, "error": source_status(exc)})
            cursor = through + pd.Timedelta(seconds=1)

        def fetch_one(item):
            (base, month), url = item
            key = f"okx/{base}/{month:%Y-%m}.parquet"
            try:
                if isolated_path(root, key).exists():
                    return base, "cached"
                end = min(month + pd.offsets.MonthBegin() - pd.Timedelta(seconds=1), CUTOFF)
                frame = okx_archive_rows(archive.get(url), base, month, end)
                if frame.empty:
                    return base, "empty"
                save(root, key, frame)
                return base, "fetched"
            except (httpx.HTTPError, RuntimeError, ValueError, KeyError) as exc:
                return base, source_status(exc)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(fetch_one, item) for item in requested.items()]
            for i, done in enumerate(as_completed(jobs), 1):
                base, outcome = done.result()
                stats["okx_archive"].setdefault(base, Counter())[outcome] += 1
                if i % 120 == 0:
                    print(f"QC-035 OKX bounded archives {i}/{len(jobs)}", flush=True)
        stats["okx_archive_index_errors"] = index_errors
    with marker.open("x", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)
    print("QC-035 alternate source recovery recorded", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--launch-audit-only", action="store_true")
    mode.add_argument("--recover-sources", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    if args.launch_audit_only:
        target = isolated_path(root, "launch_verified.json")
        if target.exists():
            parser.error("QC-035 verified cohort already exists")
        with httpx.Client(timeout=12, trust_env=False, limits=httpx.Limits(max_connections=args.workers)) as http:
            cohort = pull_listings(root, PublicClient(http, pace=0.035), args.workers)
        with target.open("x", encoding="utf-8") as file:
            json.dump(cohort, file, indent=2)
        return
    symbols = yaml.safe_load((root / "configs/universe.yaml").read_text(encoding="utf-8"))["top12_swap"]
    if args.recover_sources:
        recover_sources(root, symbols, args.workers)
        return
    acquire(root, symbols, args.workers)


if __name__ == "__main__":
    main()
