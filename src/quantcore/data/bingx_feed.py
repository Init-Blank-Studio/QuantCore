"""Raw multi-timeframe OHLCV and funding rate downloader for BingX via CCXT."""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import ccxt
import pandas as pd

from quantcore.data.store import TIMEFRAME_SECONDS, ParquetStore, ValidationReport


logger = logging.getLogger(__name__)
RETRYABLE_ERRORS = (ccxt.NetworkError, ccxt.RequestTimeout, ccxt.RateLimitExceeded, ccxt.OperationFailed)
MAX_ATTEMPTS = 4


class BingXFeed:
    """Public read-only BingX historical & live OHLCV / funding feed."""

    def __init__(self, store: ParquetStore | None = None) -> None:
        self.store = store or ParquetStore(Path("data"))
        self.exchange = ccxt.bingx({"enableRateLimit": True, "timeout": 20000})
        self._markets_loaded = False
        self._last_funding_request = float("-inf")

    def ensure_markets(self) -> dict:
        if not self._markets_loaded:
            self.exchange.load_markets()
            self._markets_loaded = True
        return self.exchange.markets

    def fetch_ohlcv_range(
        self,
        symbol: str,
        timeframe: str,
        start_utc: str,
        end_utc: str | None = None,
        limit_per_call: int = 500,
    ) -> pd.DataFrame:
        """Paginate raw OHLCV bars from start_utc up to last fully closed bar before end_utc."""
        self.ensure_markets()
        if timeframe not in TIMEFRAME_SECONDS:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        step_ms = TIMEFRAME_SECONDS[timeframe] * 1000

        start_ms = int(pd.to_datetime(start_utc, utc=True).timestamp() * 1000)
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        end_ms = int(pd.to_datetime(end_utc, utc=True).timestamp() * 1000) if end_utc else now_ms
        # Only keep strictly closed bars (open_time + step_ms <= end_ms)
        last_closed_open_ms = ((end_ms // step_ms) - 1) * step_ms

        rows: list[list[float]] = []
        cursor = start_ms
        stall_guard = 0

        while cursor <= last_closed_open_ms:
            batch = None
            for attempt in range(MAX_ATTEMPTS):
                try:
                    batch = self.exchange.fetch_ohlcv(
                        symbol,
                        timeframe=timeframe,
                        since=cursor,
                        limit=limit_per_call,
                    )
                    break
                except RETRYABLE_ERRORS:
                    if attempt == MAX_ATTEMPTS - 1:
                        raise
                    time.sleep(1.5 * 2 ** attempt)

            if not batch:
                # Advance window if early history before coin listing returned empty
                if not rows and cursor < last_closed_open_ms:
                    cursor += step_ms * limit_per_call
                    stall_guard += 1
                    if stall_guard > 40:
                        break
                    continue
                break

            # Filter to strictly closed bars in range
            batch = [r for r in batch if start_ms <= int(r[0]) <= last_closed_open_ms]
            if not batch:
                break

            rows.extend(batch)
            last_ts = int(batch[-1][0])
            next_cursor = last_ts + step_ms
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            if len(batch) < 2 and cursor > last_closed_open_ms:
                break
            time.sleep(0.05)

        if not rows:
            raise RuntimeError(f"No OHLCV data returned for {symbol} {timeframe} from {start_utc}")

        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
        df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        return df

    def sync_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start_utc: str = "2022-01-01",
        *, repair_from_utc: pd.Timestamp | None = None,
    ) -> ValidationReport:
        """Incrementally update local Parquet OHLCV store for a symbol/timeframe."""
        path = self.store.ohlcv_path("bingx", symbol, timeframe)
        existing: pd.DataFrame | None = None
        fetch_start = start_utc
        if path.exists():
            existing = self.store.load_ohlcv("bingx", symbol, timeframe)
            if not existing.empty:
                step_sec = TIMEFRAME_SECONDS[timeframe]
                next_ts = existing["timestamp"].iloc[-1] + pd.Timedelta(seconds=step_sec)
                fetch_start = next_ts.isoformat()
                if repair_from_utc is not None and repair_from_utc < next_ts:
                    cached_grid = pd.date_range(repair_from_utc, next_ts, freq=pd.Timedelta(seconds=step_sec), inclusive="left")
                    missing = cached_grid.difference(pd.DatetimeIndex(existing["timestamp"]))
                    if len(missing):
                        fetch_start = missing[0].isoformat()

        try:
            new_df = self.fetch_ohlcv_range(symbol, timeframe, start_utc=fetch_start)
        except RuntimeError:
            if existing is not None and not existing.empty:
                return self.store.save_ohlcv("bingx", symbol, timeframe, existing)
            raise

        if existing is not None and not existing.empty:
            combined = pd.concat([existing, new_df], ignore_index=True)
        else:
            combined = new_df
        return self.store.save_ohlcv("bingx", symbol, timeframe, combined)

    def _fetch_funding_page(
        self, symbol: str, limit: int, end: int | None, *, probe_backoff_seconds: float = 0.0,
    ) -> list[dict]:
        params = {} if end is None else {"endTime": end}
        for attempt in range(MAX_ATTEMPTS):
            delay = 1.05 - (time.monotonic() - self._last_funding_request)
            if delay > 0:
                time.sleep(delay)
            if attempt == 0 and probe_backoff_seconds > 0:
                time.sleep(probe_backoff_seconds)
            self._last_funding_request = time.monotonic()
            try:
                return self.exchange.fetch_funding_rate_history(symbol, limit=limit, params=params)
            except RETRYABLE_ERRORS:
                if attempt == MAX_ATTEMPTS - 1:
                    raise
                time.sleep(1.5 * 2 ** attempt)
        raise AssertionError("unreachable")

    def _repair_funding_grid(
        self, symbol: str, start: int, fetched: dict[int, float], cached: dict[int, float],
    ) -> tuple[int, int, str | None]:
        """Ask for small pages around holes left by the main pagination pass."""
        step = 8 * 60 * 60 * 1000
        first = ((start + step - 1) // step) * step
        missing = set(range(first, max(fetched) + 1, step)) - fetched.keys() - cached.keys()
        pages = added = 0
        try:
            while missing and pages < 20:
                deadline = max(missing)
                page = self._fetch_funding_page(symbol, 100, deadline)
                pages += 1
                rates = self._funding_page_rates(page, deadline)
                present = missing.intersection(rates)
                added += len(present)
                fetched.update({ts: rate for ts, rate in rates.items() if ts >= start})
                # A successful page covers its observed interval. If it starts after the
                # requested slot or is empty, probe the next earlier unresolved slot.
                earliest = min(rates, default=deadline)
                missing = {ts for ts in missing if ts < earliest}
        except (ccxt.BaseError, ValueError, TypeError) as exc:
            logger.warning("BingX public funding gap repair %s: %s: %s", symbol, type(exc).__name__, exc)
            return pages, added, type(exc).__name__
        return pages, added, None

    @staticmethod
    def _funding_page_rates(batch: list[dict], end: int | None) -> dict[int, float]:
        return {
            int(item["timestamp"]): float(item["fundingRate"])
            for item in batch
            if item.get("timestamp") is not None and item.get("fundingRate") is not None
            and math.isfinite(float(item["fundingRate"]))
            and (end is None or int(item["timestamp"]) <= end)
        }

    def sync_recent_funding(self, symbol: str, limit: int = 20) -> int:
        """Merge one latest page of valid 8h settlements into the local cache."""
        self.ensure_markets()
        batch = self._fetch_funding_page(symbol, limit, end=None)
        settled = {}
        now_ms = time.time_ns() // 1_000_000
        for item in batch:
            try:
                stamp = int(item["timestamp"])
                rate = float(item["fundingRate"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if 0 < stamp <= now_ms and stamp % 28_800_000 == 0 and math.isfinite(rate):
                settled[stamp] = rate

        existing = self.store.load_funding("bingx", symbol)
        if not settled:
            return len(existing) if existing is not None else 0
        fresh = pd.DataFrame({
            "timestamp": pd.to_datetime(list(settled), unit="ms", utc=True),
            "funding_rate": list(settled.values()),
        })
        if existing is not None and not existing.empty:
            fresh = pd.concat([existing, fresh], ignore_index=True)
        latest = fresh.drop_duplicates("timestamp", keep="last")
        return self.store.save_funding("bingx", symbol, latest)

    def sync_funding_history(
        self,
        symbol: str,
        start_utc: str = "2023-07-01",
        limit_per_call: int = 1000,
        *,
        probe_backoff_seconds: float = 0.5,
    ) -> dict:
        """Fetch settled rates backwards, keeping observable fetch and cache coverage distinct."""
        start_ms = int(pd.to_datetime(start_utc, utc=True).timestamp() * 1000)
        end_cursor = None
        fetched = {}
        diagnostic = dict(stop_reason="exhausted", error_type=None, error_msg=None)
        try:
            self.ensure_markets()
            last_page_short = False
            for _ in range(80):
                for attempt in range(3):
                    batch = self._fetch_funding_page(
                        symbol, limit_per_call, end_cursor,
                        probe_backoff_seconds=probe_backoff_seconds if attempt or last_page_short else 0.0,
                    )
                    page = self._funding_page_rates(batch, end_cursor)
                    if page:
                        break
                if not page:
                    if last_page_short:
                        diagnostic["stop_reason"] = "short_page"
                    break
                last_page_short = len(batch) < limit_per_call
                oldest = min(page)
                fetched.update({ts: rate for ts, rate in page.items() if ts >= start_ms})
                if oldest <= start_ms:
                    diagnostic["stop_reason"] = "reached_start"
                    break
                end_cursor = oldest - 1
        except (ccxt.BaseError, ValueError, TypeError) as exc:
            diagnostic.update(stop_reason="exception", error_type=type(exc).__name__, error_msg=str(exc))
            logger.warning("BingX public funding sync %s: %s: %s", symbol, type(exc).__name__, exc)

        existing = self.store.load_funding("bingx", symbol)
        records = dict(zip(
            (int(ts.timestamp() * 1000) for ts in existing["timestamp"]),
            existing["funding_rate"],
        )) if existing is not None and not existing.empty else {}
        pages, added, repair_error = (0, 0, None)
        if fetched and diagnostic["stop_reason"] == "reached_start":
            pages, added, repair_error = self._repair_funding_grid(symbol, start_ms, fetched, records)
        diagnostic.update(gap_repair_pages=pages, gap_repair_added=added, gap_repair_error=repair_error)
        records.update(fetched)
        if fetched:
            history = pd.DataFrame(sorted(records.items()), columns=["timestamp", "funding_rate"])
            history["timestamp"] = pd.to_datetime(history["timestamp"], unit="ms", utc=True)
            self.store.save_funding("bingx", symbol, history)
        diagnostic.update(
            rows=sum(ts >= start_ms for ts in records),
            fetched_rows=len(fetched),
            fetched_start_utc=pd.to_datetime(min(fetched), unit="ms", utc=True).isoformat() if fetched else None,
            fetched_end_utc=pd.to_datetime(max(fetched), unit="ms", utc=True).isoformat() if fetched else None,
        )
        return diagnostic
