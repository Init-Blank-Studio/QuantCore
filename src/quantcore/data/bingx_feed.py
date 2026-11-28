"""Raw multi-timeframe OHLCV and funding rate downloader for BingX via CCXT."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import ccxt
import pandas as pd

from quantcore.data.store import TIMEFRAME_SECONDS, ParquetStore, ValidationReport


class BingXFeed:
    """Public read-only BingX historical & live OHLCV / funding feed."""

    def __init__(self, store: ParquetStore | None = None) -> None:
        self.store = store or ParquetStore(Path("data"))
        self.exchange = ccxt.bingx({"enableRateLimit": True, "timeout": 20000})
        self._markets_loaded = False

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

        start_ms = int(pd.Timestamp(start_utc, tz="UTC").timestamp() * 1000)
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        end_ms = int(pd.Timestamp(end_utc, tz="UTC").timestamp() * 1000) if end_utc else now_ms
        # Only keep strictly closed bars (open_time + step_ms <= end_ms)
        last_closed_open_ms = ((end_ms // step_ms) - 1) * step_ms

        rows: list[list[float]] = []
        cursor = start_ms
        stall_guard = 0

        while cursor <= last_closed_open_ms:
            batch = None
            for attempt in range(3):
                try:
                    batch = self.exchange.fetch_ohlcv(
                        symbol,
                        timeframe=timeframe,
                        since=cursor,
                        limit=limit_per_call,
                    )
                    break
                except (ccxt.NetworkError, ccxt.RequestTimeout, ccxt.RateLimitExceeded):
                    if attempt == 2:
                        raise
                    time.sleep(1.5 * (attempt + 1))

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

    def sync_funding_history(
        self,
        symbol: str,
        start_utc: str = "2023-07-01",
        limit_per_call: int = 100,
    ) -> int:
        """Download historical 8h funding rates for a BingX perpetual swap via backward endTime pagination."""
        self.ensure_markets()
        start_ms = int(pd.Timestamp(start_utc, tz="UTC").timestamp() * 1000)
        end_cursor: int | None = None
        records: dict[int, float] = {}

        # Merge with any existing cached funding data to avoid re-downloading
        existing = self.store.load_funding("bingx", symbol)
        if existing is not None and not existing.empty:
            for ts, rate in zip(existing["timestamp"], existing["funding_rate"]):
                records[int(pd.Timestamp(ts).timestamp() * 1000)] = float(rate)

        for page in range(80):  # Up to ~8,000 8h intervals (~7+ years)
            if end_cursor is not None and end_cursor < start_ms:
                break
            req_params = {} if page == 0 else {"endTime": end_cursor}
            try:
                batch = self.exchange.fetch_funding_rate_history(
                    symbol,
                    limit=limit_per_call,
                    params=req_params,
                )
            except Exception:
                break
            if not batch:
                break

            min_ts_in_batch: int | None = None
            for item in batch:
                ts = item.get("timestamp")
                rate = item.get("fundingRate")
                if ts is None or rate is None:
                    continue
                ts_i = int(ts)
                if min_ts_in_batch is None or ts_i < min_ts_in_batch:
                    min_ts_in_batch = ts_i
                if ts_i >= start_ms:
                    records[ts_i] = float(rate)

            if min_ts_in_batch is None or (end_cursor is not None and min_ts_in_batch >= end_cursor):
                break
            if min_ts_in_batch <= start_ms or len(batch) < limit_per_call:
                break
            end_cursor = min_ts_in_batch - 1000
            time.sleep(0.05)

        if not records:
            return 0
        rows = [{"timestamp": ts, "funding_rate": rate} for ts, rate in sorted(records.items())]
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        return self.store.save_funding("bingx", symbol, df)
