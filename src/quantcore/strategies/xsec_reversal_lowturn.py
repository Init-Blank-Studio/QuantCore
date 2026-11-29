"""S2-B: fade extreme multi-day cross-sectional returns."""

from __future__ import annotations

import pandas as pd

from quantcore.strategies._strategy2_weights import capped_inverse_vol, realized_vol, recent_bars
from quantcore.strategies.base import BaseStrategy


class CrossSectionReversalLowTurnStrategy(BaseStrategy):
    name = "xsec_reversal_lowturn"
    momentum_bars = 30
    vol_bars = 42
    z_threshold = 1.25
    slots = 3
    max_weight = 0.25
    max_gross = 1.00
    rebalance_every_n_bars = 18
    deadband = 0.06
    backtest_history_bars = vol_bars + 1

    def compute_targets(self, history, bar_ts: pd.Timestamp) -> dict[str, float]:
        targets = dict.fromkeys(sorted(history), 0.0)
        scores, vol = {}, {}
        for symbol in targets:
            bars = recent_bars(history[symbol], bar_ts, self.backtest_history_bars, "close")
            if bars is None:
                continue
            close, = bars
            sigma = realized_vol(close, self.vol_bars)
            if sigma > 1e-12:
                scores[symbol] = (close[-1] / close[-self.momentum_bars - 1] - 1) / sigma
                vol[symbol] = sigma
        if len(scores) < 2:
            return targets
        cross_section = pd.Series(scores, dtype=float)
        spread = float(cross_section.std(ddof=0))
        if spread <= 1e-12:
            return targets
        z = (cross_section - cross_section.mean()) / spread
        longs = z[z <= -self.z_threshold].sort_values(kind="stable").index[:self.slots]
        shorts = z[z >= self.z_threshold].sort_values(ascending=False, kind="stable").index[:self.slots]

        # Match both legs at the capacity of the smaller leg. With only one
        # eligible side, use at most half gross and never manufacture an offset.
        budget = self.max_gross / 2
        if len(longs) and len(shorts):
            budget = min(budget, len(longs) * self.max_weight, len(shorts) * self.max_weight)
        for side, symbols in ((1, longs), (-1, shorts)):
            weights = capped_inverse_vol({symbol: vol[symbol] for symbol in symbols}, budget, self.max_weight)
            targets.update({symbol: side * weight for symbol, weight in weights.items()})
        return targets
