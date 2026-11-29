"""S2-C: fade crowded perpetuals only after prices stop confirming."""

from __future__ import annotations

import pandas as pd

from quantcore.strategies._strategy2_weights import capped_inverse_vol, realized_vol, recent_bars
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.funding_carry_xsec import SettledFunding


class FundingExtremeContrarianStrategy(BaseStrategy):
    name = "funding_extreme_contrarian"
    short_rate = 0.35
    long_rate = -0.15
    normal_low = -0.05
    normal_high = 0.15
    momentum_bars = 6
    vol_bars = 42
    max_weight = 0.25
    max_gross = 1.00
    rebalance_every_n_bars = 12
    backtest_history_bars = vol_bars + 1

    def __init__(self, settled: SettledFunding) -> None:
        self.settled = settled
        self.direction: dict[str, int] = {}

    def compute_targets(self, history, bar_ts: pd.Timestamp) -> dict[str, float]:
        rates = self.settled.annualized_before(bar_ts)
        last_settlement = (bar_ts - pd.Timedelta(nanoseconds=1)).floor("8h")
        scheduled = pd.date_range(end=last_settlement, periods=3, freq="8h")
        directions, vol = {}, {}
        for symbol in sorted(history.keys() & rates.keys()):
            if not scheduled.isin(self.settled.rates[symbol].index).all():
                continue
            bars = recent_bars(history[symbol], bar_ts, self.backtest_history_bars, "close")
            if bars is None:
                continue
            close, = bars
            sigma = realized_vol(close, self.vol_bars)
            if sigma <= 1e-12:
                continue
            rate = rates[symbol]
            if self.normal_low < rate < self.normal_high:
                continue
            recent = close[-self.momentum_bars - 1:-1]
            direction = self.direction.get(symbol, 0)
            if rate >= self.short_rate and (close[-1] <= recent.max()):
                direction = -1
            elif rate <= self.long_rate and close[-1] >= recent[0] and close[-1] > recent[-1]:
                direction = 1
            if direction:
                directions[symbol] = direction
                vol[symbol] = sigma
        self.direction = directions
        sizing = capped_inverse_vol(vol, self.max_gross, self.max_weight)
        return {symbol: directions.get(symbol, 0) * sizing.get(symbol, 0.0) for symbol in sorted(history)}
