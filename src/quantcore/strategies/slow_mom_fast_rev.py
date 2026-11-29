"""QC-009 Family 1B: slow trend exposure with symmetric pullback timing."""

import numpy as np
import pandas as pd

from quantcore.strategies.trend_vol_target import TrendVolTargetStrategy


class SlowMomentumFastReversalStrategy(TrendVolTargetStrategy):
    backtest_history_bars = 362
    fast_window = 24
    extreme_z = 2.0
    pullback_multiplier = 1.5
    overheated_multiplier = 0.5

    def __init__(self) -> None:
        super().__init__(
            name="slow_mom_fast_rev", lookbacks=(72, 168, 360), allow_short=True,
        )

    def compute_targets(self, history: dict[str, pd.DataFrame], bar_ts: pd.Timestamp) -> dict[str, float]:
        targets = super().compute_targets(history, bar_ts)
        for symbol, weight in targets.items():
            if weight == 0:
                continue
            prices = history[symbol]["close"].to_numpy(dtype=float)[-self.fast_window:]
            sigma = float(prices.std(ddof=1))
            if sigma <= 1e-12:
                continue
            aligned_z = float(np.sign(weight) * (prices[-1] - prices.mean()) / sigma)
            if aligned_z > 0.0:
                chase = min(1.0, aligned_z / self.extreme_z)
                targets[symbol] = weight * (1.0 - (1.0 - self.overheated_multiplier) * chase)
            elif aligned_z < 0.0:
                targets[symbol] = float(np.clip(
                    weight * self.pullback_multiplier, -self.max_weight_per_asset, self.max_weight_per_asset,
                ))
        return targets
