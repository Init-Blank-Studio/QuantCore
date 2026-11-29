"""S2-A: volatility compression followed by a Donchian breakout."""

from __future__ import annotations

import pandas as pd

from quantcore.strategies._strategy2_weights import capped_inverse_vol, realized_vol, recent_bars
from quantcore.strategies.base import BaseStrategy


class VolSqueezeBreakoutStrategy(BaseStrategy):
    name = "vol_squeeze_breakout"
    short_vol_bars = 18
    long_vol_bars = 180
    breakout_bars = 36
    exit_bars = 18
    entry_ratio = 0.80
    exit_ratio = 1.60
    max_weight = 0.25
    max_gross = 1.20
    backtest_history_bars = long_vol_bars + 1

    def __init__(self) -> None:
        self.direction: dict[str, int] = {}

    def compute_targets(self, history, bar_ts: pd.Timestamp) -> dict[str, float]:
        directions, vol = {}, {}
        for symbol in sorted(history):
            bars = recent_bars(history[symbol], bar_ts, self.backtest_history_bars, "close", "high", "low")
            if bars is None:
                continue
            close, high, low = bars
            slow = realized_vol(close, self.long_vol_bars)
            if slow <= 1e-12:
                continue
            ratio = realized_vol(close, self.short_vol_bars) / slow
            midpoint = (high[-self.exit_bars:].max() + low[-self.exit_bars:].min()) / 2
            direction = self.direction.get(symbol, 0)
            if direction:
                if ratio > self.exit_ratio or direction * (close[-1] - midpoint) <= 0:
                    direction = 0
            elif ratio < self.entry_ratio:
                if close[-1] > high[-self.breakout_bars - 1:-1].max():
                    direction = 1
                elif close[-1] < low[-self.breakout_bars - 1:-1].min():
                    direction = -1
            if direction:
                directions[symbol] = direction
                vol[symbol] = slow
        self.direction = directions
        sizing = capped_inverse_vol(vol, self.max_gross, self.max_weight)
        return {symbol: directions.get(symbol, 0) * sizing.get(symbol, 0.0) for symbol in sorted(history)}
