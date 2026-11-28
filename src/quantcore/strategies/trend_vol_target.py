"""Sleeve A: Multi-Horizon Trend Following + Realized Volatility Targeting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantcore.strategies.base import BaseStrategy


class TrendVolTargetStrategy(BaseStrategy):
    """Multi-lookback trend ensemble scaled inversely by realized volatility.

    Supports both Spot (allow_short=False) and Perpetual Swap (allow_short=True).
    """

    def __init__(
        self,
        *,
        name: str = "trend_vol_target",
        lookbacks: tuple[int, ...] = (12, 36, 72, 168),  # in bars (e.g. 2d, 6d, 12d, 28d on 4h)
        vol_lookback: int = 42,
        target_ann_vol: float = 0.45,
        bars_per_year: float = 2190.0,  # 365 * 6 for 4H bars
        allow_short: bool = False,
        max_weight_per_asset: float = 0.50,
    ) -> None:
        self.name = name
        self.lookbacks = lookbacks
        self.vol_lookback = vol_lookback
        self.target_ann_vol = target_ann_vol
        self.bars_per_year = bars_per_year
        self.allow_short = allow_short
        self.max_weight_per_asset = max_weight_per_asset

    def compute_targets(
        self,
        history: dict[str, pd.DataFrame],
        bar_ts: pd.Timestamp,
    ) -> dict[str, float]:
        symbols = sorted(history.keys())
        if not symbols:
            return {}
        n_syms = len(symbols)
        targets: dict[str, float] = {}
        min_bars = max(max(self.lookbacks), self.vol_lookback) + 2

        for sym in symbols:
            df = history[sym]
            if len(df) < min_bars:
                targets[sym] = 0.0
                continue
            closes = df["close"].to_numpy(dtype=float)
            last_px = closes[-1]

            # Multi-horizon trend vote: return sign + Donchian midpoint breakout
            votes: list[float] = []
            for lb in self.lookbacks:
                past_px = closes[-1 - lb]
                ret = (last_px / past_px) - 1.0
                window = closes[-lb:]
                hi = float(np.max(window))
                lo = float(np.min(window))
                mid = 0.5 * (hi + lo)
                if ret > 0 and last_px > mid:
                    votes.append(1.0)
                elif ret < 0 and last_px < mid:
                    votes.append(-1.0 if self.allow_short else 0.0)
                else:
                    votes.append(0.0)

            signal = float(np.mean(votes))
            if not self.allow_short and signal < 0.0:
                signal = 0.0

            # Realized volatility scaling
            log_rets = np.diff(np.log(closes[-(self.vol_lookback + 1) :]))
            vol = float(np.std(log_rets, ddof=1) * np.sqrt(self.bars_per_year))
            if not np.isfinite(vol) or vol < 0.05:
                vol = 0.50

            vol_scalar = min(1.5, self.target_ann_vol / vol)
            w = (signal * vol_scalar) / n_syms
            w = max(-self.max_weight_per_asset, min(self.max_weight_per_asset, w))
            targets[sym] = float(w)

        return targets
