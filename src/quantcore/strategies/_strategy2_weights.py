"""Shared causal windows and inverse-volatility sizing for QC-015 prototypes."""

from __future__ import annotations

import numpy as np
import pandas as pd


BAR_NS = np.timedelta64(4, "h")


def causal_frame(frame, bar_ts: pd.Timestamp):
    """Accept both engine views and timestamped DataFrames, including future rows."""
    if not isinstance(frame, pd.DataFrame):
        return frame  # The engine already supplies a read-only causal view.
    stamps = frame["timestamp"] if "timestamp" in frame else frame.index
    return frame.loc[pd.to_datetime(stamps, utc=True) <= bar_ts]


def recent_bars(frame, bar_ts: pd.Timestamp, count: int, *columns: str):
    frame = causal_frame(frame, bar_ts)
    if len(frame) < count:
        return None
    stamps = frame.index if isinstance(frame, pd.DataFrame) and "timestamp" not in frame else frame["timestamp"]
    times = stamps.to_numpy(dtype="datetime64[ns]")[-count:]
    if times[-1] != bar_ts.to_datetime64() or not (np.diff(times) == BAR_NS).all():
        return None
    return tuple(frame[column].to_numpy(dtype=float)[-count:] for column in columns)


def realized_vol(closes: np.ndarray, bars: int) -> float:
    return float(np.diff(np.log(closes[-(bars + 1):])).std(ddof=1))


def capped_inverse_vol(vol: dict[str, float], budget: float, cap: float) -> dict[str, float]:
    """Fill the available budget proportionally, redistributing any capped excess."""
    inverse = {symbol: 1.0 / sigma for symbol, sigma in vol.items() if sigma > 1e-12}
    weights = {}
    remaining = min(budget, len(inverse) * cap)
    while inverse and remaining > 1e-12:
        total = sum(inverse.values())
        scaled = {symbol: remaining * value / total for symbol, value in inverse.items()}
        capped = [symbol for symbol, weight in scaled.items() if weight > cap]
        if not capped:
            weights.update(scaled)
            break
        for symbol in capped:
            weights[symbol] = cap
            remaining -= cap
            del inverse[symbol]
    return weights
