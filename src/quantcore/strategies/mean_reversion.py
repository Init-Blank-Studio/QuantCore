"""Sleeve C: Regime-Filtered Short-Term Mean-Reversion (4H) + Multi-Strategy Allocator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantcore.strategies.base import BaseStrategy


class RegimeMeanReversionStrategy(BaseStrategy):
    """Buys sharp oversold pullbacks inside healthy macro uptrends (and optionally fades
    parabolic spikes in downtrends when allow_short=True). Low correlation to trend."""

    def __init__(
        self,
        *,
        name: str = "regime_mean_reversion",
        regime_ema_bars: int = 180,  # ~30d on 4H
        z_lookback: int = 24,        # ~4d on 4H
        entry_z: float = 1.75,
        allow_short: bool = False,
        max_weight_per_asset: float = 0.25,
    ) -> None:
        self.name = name
        self.regime_ema_bars = regime_ema_bars
        self.z_lookback = z_lookback
        self.entry_z = entry_z
        self.allow_short = allow_short
        self.max_weight_per_asset = max_weight_per_asset

    def compute_targets(
        self,
        history: dict[str, pd.DataFrame],
        bar_ts: pd.Timestamp,
    ) -> dict[str, float]:
        symbols = sorted(history.keys())
        targets = {sym: 0.0 for sym in symbols}
        min_bars = max(self.regime_ema_bars, self.z_lookback) + 5

        active_signals: dict[str, float] = {}
        for sym in symbols:
            df = history[sym]
            if len(df) < min_bars:
                continue
            closes = df["close"].to_numpy(dtype=float)
            alpha = 2.0 / (self.regime_ema_bars + 1.0)
            ema_win = closes[-min(len(closes), self.regime_ema_bars * 3) :]
            weights = (1.0 - alpha) ** np.arange(len(ema_win) - 1, -1, -1, dtype=float)
            regime_ma = float(np.dot(ema_win, weights) / np.sum(weights))

            win = closes[-self.z_lookback :]
            mu = float(np.mean(win))
            sd = float(np.std(win, ddof=1))
            if sd <= 1e-12:
                continue
            z = (closes[-1] - mu) / sd

            # Long dip only in uptrend (price > regime_ma * 0.96)
            if closes[-1] > regime_ma * 0.96 and z <= -self.entry_z:
                strength = min(1.0, abs(z) / (self.entry_z * 1.5))
                active_signals[sym] = strength
            elif self.allow_short and closes[-1] < regime_ma * 1.04 and z >= self.entry_z:
                strength = min(1.0, abs(z) / (self.entry_z * 1.5))
                active_signals[sym] = -strength

        if not active_signals:
            return targets

        n_active = max(2, len(active_signals))
        for sym, sig in active_signals.items():
            w = sig / n_active
            targets[sym] = max(-self.max_weight_per_asset, min(self.max_weight_per_asset, w))
        return targets


class PortfolioAllocator(BaseStrategy):
    """Combines multiple orthogonal strategy sleeves with Fractional Kelly / weight caps."""

    def __init__(
        self,
        sleeves: list[tuple[BaseStrategy, float]],
        *,
        name: str = "multi_sleeve_allocator",
        kelly_fraction: float = 1.0,
    ) -> None:
        if not sleeves:
            raise ValueError("PortfolioAllocator requires at least one sleeve")
        self.sleeves = sleeves
        self.name = name
        self.kelly_fraction = kelly_fraction

    def compute_targets(
        self,
        history: dict[str, pd.DataFrame],
        bar_ts: pd.Timestamp,
    ) -> dict[str, float]:
        combined: dict[str, float] = {sym: 0.0 for sym in history.keys()}
        for strategy, sleeve_weight in self.sleeves:
            sub = strategy.compute_targets(history, bar_ts)
            for sym, w in sub.items():
                combined[sym] = combined.get(sym, 0.0) + (sleeve_weight * w * self.kelly_fraction)
        return combined
