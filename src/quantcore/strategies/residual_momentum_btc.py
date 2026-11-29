"""QC-009 Family 3: BTC-factor residual momentum with a BTC hedge."""

from __future__ import annotations

import pandas as pd

from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.funding_carry_xsec import BAR, BTC_SWAP, inverse_vol_leg


class BTCResidualMomentumStrategy(BaseStrategy):
    name = "residual_momentum_btc"
    beta_window = 180
    momentum_windows = (36, 120)
    slots = 3

    def __init__(self, prices: dict[str, pd.DataFrame]) -> None:
        closes = pd.concat(
            {symbol: frame.set_index("timestamp")["close"] for symbol, frame in sorted(prices.items())},
            axis=1,
        ).sort_index().asfreq("4h")
        returns = closes.pct_change(fill_method=None)
        self.features: dict[str, pd.DataFrame] = {}
        if BTC_SWAP not in returns:
            return
        btc = returns[BTC_SWAP]
        variance = btc.rolling(self.beta_window).var()
        for symbol in returns.columns.drop(BTC_SWAP):
            asset = returns[symbol]
            # At row t beta sees only returns ending at t-1. Each historical
            # residual is also constructed with its own contemporaneous lagged beta.
            beta = (asset.rolling(self.beta_window).cov(btc) / variance.where(variance > 1e-12)).shift(1)
            residual = asset - beta * btc
            fast, slow = (residual.rolling(window) for window in self.momentum_windows)
            fast_vol = fast.std()
            slow_vol = slow.std()
            score = 0.5 * (
                fast.mean() / fast_vol.where(fast_vol > 1e-12)
                + slow.mean() / slow_vol.where(slow_vol > 1e-12)
            )
            self.features[symbol] = pd.DataFrame({
                "beta": beta,
                "score": score.shift(1),
                "vol": slow_vol.shift(1),
            })

    def signals_at_open(self, bar_ts: pd.Timestamp) -> dict[str, tuple[float, float, float]]:
        signals = {}
        for symbol, features in self.features.items():
            if bar_ts in features.index:
                beta, score, vol = features.loc[bar_ts, ["beta", "score", "vol"]]
                if pd.notna(beta) and pd.notna(score) and pd.notna(vol) and vol > 1e-12:
                    signals[symbol] = (float(beta), float(score), float(vol))
        return signals

    def compute_targets(self, history: dict[str, pd.DataFrame], bar_ts: pd.Timestamp) -> dict[str, float]:
        targets = {symbol: 0.0 for symbol in sorted(history)}
        if BTC_SWAP not in targets:
            return targets
        signals = self.signals_at_open(bar_ts + BAR)
        ranked = sorted((symbol for symbol in targets if symbol in signals), key=lambda s: (signals[s][1], s))
        slots = min(self.slots, len(ranked) // 2)
        if not slots:
            return targets
        vol = {symbol: values[2] for symbol, values in signals.items()}
        long_leg = inverse_vol_leg(ranked[-slots:], vol)
        short_leg = inverse_vol_leg(ranked[:slots], vol)
        targets.update({symbol: 0.5 * weight for symbol, weight in long_leg.items()})
        targets.update({symbol: -0.5 * weight for symbol, weight in short_leg.items()})
        targets[BTC_SWAP] = -sum(targets[symbol] * signals[symbol][0] for symbol in (*long_leg, *short_leg))
        gross = sum(abs(weight) for weight in targets.values())
        return {symbol: weight / gross for symbol, weight in targets.items()}
