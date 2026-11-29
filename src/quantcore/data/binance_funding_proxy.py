"""Public Binance USD-M rate cache for QC-009 sample-in research."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd

from quantcore.data.store import ParquetStore


PROXY_VENUE = "binance_proxy"
PROXY_START = pd.Timestamp("2023-06-01", tz="UTC")
IS_CUTOFF = pd.Timestamp("2025-05-31T23:59:59+00:00")


def validate_proxy_funding(frame: pd.DataFrame) -> pd.DataFrame:
    """Reject contamination and retain only observations on the 8h UTC grid."""
    rates = frame[["timestamp", "funding_rate"]].copy()
    rates["timestamp"] = pd.to_datetime(rates["timestamp"], utc=True, format="mixed")
    if rates["timestamp"].isna().any() or (rates["timestamp"] > IS_CUTOFF).any():
        raise ValueError(f"Binance proxy timestamp outside the sample-in cutoff {IS_CUTOFF}")
    rates["funding_rate"] = rates["funding_rate"].astype(float)
    if not np.isfinite(rates["funding_rate"]).all():
        raise ValueError("Binance proxy contains non-finite funding rates")
    # Recorded settlement timestamps may carry a sub-second venue offset.
    rates = rates.sort_values("timestamp", kind="stable")
    rates["timestamp"] = rates["timestamp"].dt.floor("s")
    on_grid = rates["timestamp"] == rates["timestamp"].dt.floor("8h")
    rates = rates.loc[on_grid & (rates["timestamp"] >= PROXY_START)]
    return rates.drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def load_binance_funding_proxy(store: ParquetStore, symbol: str) -> pd.DataFrame:
    frame = store.load_funding(PROXY_VENUE, symbol)
    if frame is None:
        raise FileNotFoundError(f"Missing proxy cache: {store.funding_path(PROXY_VENUE, symbol)}")
    return validate_proxy_funding(frame)


def download_binance_funding_proxy(
    symbols: Iterable[str], *, data_root: Path = Path("data"),
    start_utc: str = "2023-06-01", end_utc: str = "2025-05-31T23:59:59+00:00",
) -> dict[str, int]:
    """Explicit public download, paginated by raw exchange timestamp in milliseconds."""
    start = pd.to_datetime(start_utc, utc=True)
    end = pd.to_datetime(end_utc, utc=True)
    if not PROXY_START <= start <= end <= IS_CUTOFF:
        raise ValueError("Requested Binance proxy window exceeds the QC-009 bounds")
    exchange = ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "future"}})
    store = ParquetStore(data_root)
    end_ms = end.value // 1_000_000
    counts: dict[str, int] = {}
    for symbol in dict.fromkeys(symbols):
        cursor = start.value // 1_000_000
        rows: dict[int, float] = {}
        while cursor <= end_ms:
            page = exchange.fetch_funding_rate_history(
                symbol, since=cursor, limit=1000, params={"endTime": end_ms},
            )
            if not page:
                break
            last_ms = max(int(row["timestamp"]) for row in page)
            if last_ms < cursor:
                raise RuntimeError(f"Binance funding cursor did not advance for {symbol}")
            for row in page:
                stamp = int(row["timestamp"])
                if cursor <= stamp <= end_ms:
                    rows[stamp] = float(row["fundingRate"])
            cursor = last_ms + 1
        frame = pd.DataFrame({
            "timestamp": pd.to_datetime(list(rows), unit="ms", utc=True),
            "funding_rate": list(rows.values()),
        })
        clean = validate_proxy_funding(frame)
        if clean.empty:
            raise ValueError(f"No 8h Binance proxy settlements in range for {symbol}")
        counts[symbol] = store.save_funding(PROXY_VENUE, symbol, clean)
    return counts
