"""Local Parquet data store with strict OHLCV integrity validation (zero fabrication)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


@dataclass(frozen=True)
class ValidationReport:
    rows: int
    start_utc: str
    end_utc: str
    gap_count: int
    max_gap_bars: int


def sanitize_symbol(symbol: str) -> str:
    """Convert CCXT symbol like BTC/USDT:USDT to filesystem-safe filename."""
    return symbol.replace("/", "_").replace(":", "__")


def validate_ohlcv(df: pd.DataFrame, timeframe: str, allow_gaps: bool = True) -> ValidationReport:
    """Validate OHLCV DataFrame integrity; raise on corruption, report gaps explicitly."""
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")
    if df.empty:
        raise ValueError("OHLCV DataFrame is empty")

    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError("Timestamps are not monotonically increasing")
    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps detected")

    numeric_cols = ["open", "high", "low", "close", "volume"]
    if df[numeric_cols].isna().any().any():
        raise ValueError("NaN values detected in OHLCV data")
    if not np.isfinite(df[numeric_cols].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values detected in OHLCV data")

    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Non-positive OHLC prices detected")
    if (df["volume"] < 0).any():
        raise ValueError("Negative volume detected")
    if (df["high"] < df[["open", "close"]].max(axis=1) - 1e-12).any():
        raise ValueError("OHLC invariant violated: high < max(open, close)")
    if (df["low"] > df[["open", "close"]].min(axis=1) + 1e-12).any():
        raise ValueError("OHLC invariant violated: low > min(open, close)")

    step_sec = TIMEFRAME_SECONDS.get(timeframe)
    gap_count = 0
    max_gap_bars = 0
    if step_sec is not None and len(df) > 1:
        diffs = df["timestamp"].astype("int64").diff().dropna() / 1e9  # seconds if datetime64[ns]
        # Handle ms/s/datetime64 flexibly
        if pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
            diffs_sec = df["timestamp"].diff().dropna().dt.total_seconds()
        else:
            diffs_sec = df["timestamp"].diff().dropna() / 1000.0
        gaps = diffs_sec[diffs_sec > step_sec * 1.01]
        gap_count = int(len(gaps))
        if gap_count > 0:
            max_gap_bars = int(round((gaps.max() / step_sec) - 1))
            if not allow_gaps:
                raise ValueError(f"Found {gap_count} timestamp gaps (max {max_gap_bars} missing bars)")

    start_ts = pd.Timestamp(df["timestamp"].iloc[0], tz="UTC") if df["timestamp"].iloc[0].tzinfo is None else df["timestamp"].iloc[0]
    end_ts = pd.Timestamp(df["timestamp"].iloc[-1], tz="UTC") if df["timestamp"].iloc[-1].tzinfo is None else df["timestamp"].iloc[-1]
    return ValidationReport(
        rows=len(df),
        start_utc=start_ts.isoformat(),
        end_utc=end_ts.isoformat(),
        gap_count=gap_count,
        max_gap_bars=max_gap_bars,
    )


class ParquetStore:
    """Local Parquet cache for OHLCV bars, funding rates, and Polymarket datasets."""

    def __init__(self, root: Path = Path("data")) -> None:
        self.root = root

    def ohlcv_path(self, exchange: str, symbol: str, timeframe: str) -> Path:
        market_dir = "swap" if ":" in symbol else "spot"
        return self.root / "ohlcv" / exchange / market_dir / f"{sanitize_symbol(symbol)}_{timeframe}.parquet"

    def funding_path(self, exchange: str, symbol: str) -> Path:
        return self.root / "funding" / exchange / f"{sanitize_symbol(symbol)}_funding.parquet"

    def save_ohlcv(self, exchange: str, symbol: str, timeframe: str, df: pd.DataFrame) -> ValidationReport:
        clean = df.copy()
        clean["timestamp"] = pd.to_datetime(clean["timestamp"], utc=True)
        clean = clean.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        report = validate_ohlcv(clean, timeframe=timeframe, allow_gaps=True)
        path = self.ohlcv_path(exchange, symbol, timeframe)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        clean.to_parquet(tmp, index=False)
        tmp.replace(path)
        return report

    def load_ohlcv(self, exchange: str, symbol: str, timeframe: str) -> pd.DataFrame:
        path = self.ohlcv_path(exchange, symbol, timeframe)
        if not path.exists():
            raise FileNotFoundError(f"Cached OHLCV not found: {path}")
        df = pd.read_parquet(path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        validate_ohlcv(df, timeframe=timeframe, allow_gaps=True)
        return df

    def save_funding(self, exchange: str, symbol: str, df: pd.DataFrame) -> int:
        clean = df.copy()
        clean["timestamp"] = pd.to_datetime(clean["timestamp"], utc=True)
        clean = clean.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        path = self.funding_path(exchange, symbol)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        clean.to_parquet(tmp, index=False)
        tmp.replace(path)
        return len(clean)

    def load_funding(self, exchange: str, symbol: str) -> pd.DataFrame | None:
        path = self.funding_path(exchange, symbol)
        if not path.exists():
            return None
        df = pd.read_parquet(path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df
