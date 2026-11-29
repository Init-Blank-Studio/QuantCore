"""Price attribution for next-open execution and close-marked benchmarks."""

from collections.abc import Mapping

import pandas as pd


def bar_price_pnl(
    previous_positions: Mapping[str, float],
    closing_positions: Mapping[str, float],
    previous_closes: Mapping[str, float],
    opens: Mapping[str, float],
    closes: Mapping[str, float],
) -> tuple[float, float, dict[str, float]]:
    """Split the overnight gap and intrabar move at the open execution price."""
    long_pnl = short_pnl = 0.0
    by_symbol = {}
    for symbol in sorted(previous_positions.keys() | closing_positions.keys()):
        opening = opens[symbol]
        before = previous_positions.get(symbol, 0.0)
        after = closing_positions.get(symbol, 0.0)
        gap = before * (opening - previous_closes[symbol]) if before else 0.0
        intrabar = after * (closes[symbol] - opening)
        long_pnl += (gap if before > 0 else 0.0) + (intrabar if after > 0 else 0.0)
        short_pnl += (gap if before < 0 else 0.0) + (intrabar if after < 0 else 0.0)
        by_symbol[symbol] = gap + intrabar
    return long_pnl, short_pnl, by_symbol


def equal_weight_daily_returns(closes: pd.DataFrame, initial_prices: pd.Series) -> pd.Series:
    """Reset equal weights at each day boundary using the preceding day's closing marks."""
    daily = closes.resample("1D").last()
    previous = daily.shift(1)
    if not daily.empty:
        previous.iloc[0] = initial_prices
    return (daily / previous - 1.0).mean(axis=1, skipna=False)
