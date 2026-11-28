"""Sleeve B: Cross-Sectional Risk-Adjusted Momentum Rotation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantcore.strategies.base import BaseStrategy


class CrossSectionalMomentumStrategy(BaseStrategy):
    """Concentrated rotation into top-K risk-adjusted momentum leaders.

    - In spot mode (allow_short=False): holds top_k assets with positive absolute momentum,
      moving to cash when no assets show positive trend.
    - In swap mode (allow_short=True): also shorts bottom_k weakest laggards when they have
      negative absolute trend (market-neutral / directional tilt).
    """

    def __init__(
        self,
        *,
        name: str = "cross_momentum",
        fast_lookback: int = 36,   # 6d on 4H
        slow_lookback: int = 120,  # 20d on 4H
        vol_lookback: int = 42,
        top_k: int = 3,
        bottom_k: int = 0,
        allow_short: bool = False,
        target_gross: float = 1.0,
        bars_per_year: float = 2190.0,
    ) -> None:
        self.name = name
        self.fast_lookback = fast_lookback
        self.slow_lookback = slow_lookback
        self.vol_lookback = vol_lookback
        self.top_k = top_k
        self.bottom_k = bottom_k if allow_short else 0
        self.allow_short = allow_short
        self.target_gross = target_gross
        self.bars_per_year = bars_per_year

    def compute_targets(
        self,
        history: dict[str, pd.DataFrame],
        bar_ts: pd.Timestamp,
    ) -> dict[str, float]:
        min_bars = max(self.slow_lookback, self.vol_lookback) + 2
        scored: list[tuple[str, float, float, float]] = []  # (sym, score, abs_mom, ann_vol)

        for sym, df in sorted(history.items()):
            if len(df) < min_bars:
                continue
            closes = df["close"].to_numpy(dtype=float)
            ret_fast = (closes[-1] / closes[-1 - self.fast_lookback]) - 1.0
            ret_slow = (closes[-1] / closes[-1 - self.slow_lookback]) - 1.0
            abs_mom = 0.5 * ret_fast + 0.5 * ret_slow
            log_rets = np.diff(np.log(closes[-(self.vol_lookback + 1) :]))
            ann_vol = float(np.std(log_rets, ddof=1) * np.sqrt(self.bars_per_year))
            if not np.isfinite(ann_vol) or ann_vol < 0.05:
                continue
            score = abs_mom / ann_vol
            scored.append((sym, score, abs_mom, ann_vol))

        targets = {sym: 0.0 for sym in history.keys()}
        if not scored:
            return targets

        scored.sort(key=lambda x: x[1], reverse=True)

        # Long leg: top_k with positive absolute momentum
        longs = [item for item in scored[: self.top_k] if item[2] > 0.0]
        # Short leg (optional): bottom_k with negative absolute momentum
        shorts: list[tuple[str, float, float, float]] = []
        if self.allow_short and self.bottom_k > 0:
            shorts = [item for item in scored[-self.bottom_k :] if item[2] < 0.0]

        n_legs = (1 if longs else 0) + (1 if shorts else 0)
        if n_legs == 0:
            return targets

        # Inverse-volatility weighting within each leg
        leg_budget = self.target_gross / (2.0 if (self.allow_short and self.bottom_k > 0) else 1.0)
        if longs:
            inv_vols = [1.0 / item[3] for item in longs]
            inv_sum = sum(inv_vols)
            # Scale by fraction of slots filled so weak markets naturally de-risk
            fill_ratio = len(longs) / max(1, self.top_k)
            for (sym, _, _, _), iv in zip(longs, inv_vols):
                targets[sym] = leg_budget * fill_ratio * (iv / inv_sum)

        if shorts:
            inv_vols = [1.0 / item[3] for item in shorts]
            inv_sum = sum(inv_vols)
            fill_ratio = len(shorts) / max(1, self.bottom_k)
            for (sym, _, _, _), iv in zip(shorts, inv_vols):
                targets[sym] -= leg_budget * fill_ratio * (iv / inv_sum)

        return targets
