"""QC-009 Family 2A: cross-sectional funding carry from completed settlements."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantcore.strategies.base import BaseStrategy


BAR = pd.Timedelta(hours=4)
BTC_SWAP = "BTC/USDT:USDT"


class SettledFunding:
    lookback = pd.Timedelta(hours=24)
    settlements_per_year = 3 * 365

    def __init__(self, funding: dict[str, pd.DataFrame]) -> None:
        self.rates = {
            symbol: frame.set_index("timestamp")["funding_rate"].sort_index()
            for symbol, frame in funding.items()
        }

    def annualized_before(self, bar_ts: pd.Timestamp) -> dict[str, float]:
        """Use exactly three scheduled observations in [bar_ts - 24h, bar_ts)."""
        annualized = {}
        for symbol, rates in self.rates.items():
            lower = rates.index.searchsorted(bar_ts - self.lookback, side="left")
            upper = rates.index.searchsorted(bar_ts, side="left")
            if upper - lower == 3:
                annualized[symbol] = float(rates.iloc[lower:upper].mean() * self.settlements_per_year)
        return annualized


def inverse_vol_leg(symbols: list[str], vol: dict[str, float]) -> dict[str, float]:
    inverse = {symbol: 1.0 / vol[symbol] for symbol in symbols}
    total = sum(inverse.values())
    return {symbol: value / total for symbol, value in inverse.items()}


class FundingCarryCrossSectionStrategy(BaseStrategy):
    name = "funding_carry_xsec"
    short_threshold = 0.05
    slots = 3
    risk_window = 42

    def __init__(self, settled: SettledFunding) -> None:
        self.settled = settled

    def targets_at_open(
        self, history: dict[str, pd.DataFrame], bar_ts: pd.Timestamp,
    ) -> dict[str, float]:
        targets = {symbol: 0.0 for symbol in sorted(history)}
        window = self.risk_window + 1
        if BTC_SWAP not in history or len(history[BTC_SWAP]) < window:
            return targets
        btc_times = history[BTC_SWAP]["timestamp"].to_numpy(dtype="datetime64[ns]")[-window:]
        if btc_times[-1] != bar_ts.to_datetime64() - np.timedelta64(4, "h"):
            return targets
        if not (np.diff(btc_times) == np.timedelta64(4, "h")).all():
            return targets
        btc = np.diff(np.log(history[BTC_SWAP]["close"].to_numpy(dtype=float)[-window:]))
        btc = btc - btc.mean()
        variance = float(btc @ btc)
        if variance <= 1e-12:
            return targets

        annualized = self.settled.annualized_before(bar_ts)
        vol, beta = {}, {}
        for symbol in targets:
            if symbol not in annualized or len(history[symbol]) < window:
                continue
            times = history[symbol]["timestamp"].to_numpy(dtype="datetime64[ns]")[-window:]
            if not np.array_equal(times, btc_times):
                continue
            returns = np.diff(np.log(history[symbol]["close"].to_numpy(dtype=float)[-window:]))
            sigma = float(returns.std(ddof=1))
            if sigma > 1e-12:
                vol[symbol] = sigma
                beta[symbol] = float((returns - returns.mean()) @ btc / variance)

        ranked = sorted(vol, key=lambda symbol: (annualized[symbol], symbol))
        shorts = sorted(ranked, key=lambda symbol: (-annualized[symbol], symbol))
        shorts = [symbol for symbol in shorts if annualized[symbol] > self.short_threshold][:self.slots]
        longs = [symbol for symbol in ranked if symbol not in shorts][:self.slots]
        if not longs or not shorts:
            return targets

        long_leg, short_leg = inverse_vol_leg(longs, vol), inverse_vol_leg(shorts, vol)
        long_beta = sum(weight * beta[symbol] for symbol, weight in long_leg.items())
        short_beta = sum(weight * beta[symbol] for symbol, weight in short_leg.items())
        if long_beta <= 0 or short_beta <= 0:
            return targets
        # Solve L * beta_long = S * beta_short with unit target gross.
        beta_sum = long_beta + short_beta
        targets.update({symbol: weight * short_beta / beta_sum for symbol, weight in long_leg.items()})
        targets.update({symbol: -weight * long_beta / beta_sum for symbol, weight in short_leg.items()})
        return targets

    def compute_targets(self, history: dict[str, pd.DataFrame], bar_ts: pd.Timestamp) -> dict[str, float]:
        return self.targets_at_open(history, bar_ts + BAR)
