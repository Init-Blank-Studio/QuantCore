"""S2-D: retain the frozen 1A direction and apply a portfolio-level risk scalar."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantcore.strategies._strategy2_weights import causal_frame, recent_bars
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy


class CovVolTargetTSMOMStrategy(BaseStrategy):
    name = "tsmom_cov_vol_target"
    covariance_bars = 90
    shrinkage = 0.30
    target_portfolio_ann_vol = 0.25
    max_scale = 1.50
    max_weight = 0.30
    max_gross = 1.20
    backtest_history_bars = MultiSpeedTSMOMStrategy.backtest_history_bars

    def __init__(self) -> None:
        self.base = MultiSpeedTSMOMStrategy()

    def compute_targets(self, history, bar_ts: pd.Timestamp) -> dict[str, float]:
        causal = {symbol: causal_frame(frame, bar_ts) for symbol, frame in history.items()}
        raw = self.base.compute_targets(causal, bar_ts)
        active = {symbol: weight for symbol, weight in raw.items() if weight}
        if not active:
            return raw
        returns = []
        for symbol in active:
            bars = recent_bars(causal[symbol], bar_ts, self.covariance_bars + 1, "close")
            if bars is None:
                return dict.fromkeys(raw, 0.0)  # No covariance estimate on stale or unaligned data.
            close, = bars
            returns.append(close[1:] / close[:-1] - 1)

        weights = np.array(list(active.values()))
        sample = np.atleast_2d(np.cov(returns, ddof=1))
        covariance = (1 - self.shrinkage) * sample + self.shrinkage * np.diag(np.diag(sample))
        variance = max(0.0, float(weights @ covariance @ weights))
        volatility = np.sqrt(variance * 6 * 365)
        scale = min(
            self.max_scale, self.max_weight / float(np.abs(weights).max()),
            self.max_gross / float(np.abs(weights).sum()),
        )
        if volatility > 0:
            scale = min(scale, self.target_portfolio_ann_vol / volatility)
        return {symbol: float(weight * scale) for symbol, weight in raw.items()}
