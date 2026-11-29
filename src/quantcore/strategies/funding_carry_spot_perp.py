"""QC-009 Family 2B: paired spot/perpetual funding cash accounting."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantcore.strategies.funding_carry_xsec import SettledFunding


@dataclass(frozen=True)
class LegCosts:
    fee_bps: float
    slippage_bps: float

    def execution_cost(self, qty_delta: float, price: float) -> float:
        # A buy slips up, a sell slips down. Fees apply to the slipped fill.
        slip = self.slippage_bps / 10_000.0
        fill_price = price * (1.0 + slip if qty_delta > 0 else 1.0 - slip)
        return abs(qty_delta) * (price * slip + fill_price * self.fee_bps / 10_000.0)


class SpotPerpCarryModel:
    name = "funding_carry_spot_perp"
    slots = 3
    entry_threshold = 0.12
    exit_threshold = 0.03
    leg_capital_fraction = 0.5

    def __init__(self, settled: SettledFunding) -> None:
        self.settled = settled

    def membership_at_open(
        self, held: dict[str, float], symbols: list[str], bar_ts: pd.Timestamp,
    ) -> set[str]:
        annualized = self.settled.annualized_before(bar_ts)
        kept = {
            symbol for symbol in held
            if symbol not in annualized or annualized[symbol] >= self.exit_threshold
        }
        candidates = [
            symbol for symbol in symbols
            if symbol not in kept and annualized.get(symbol, 0.0) > self.entry_threshold
        ]
        candidates.sort(key=lambda symbol: (-annualized[symbol], symbol))
        return kept.union(candidates[:self.slots - len(kept)])

    def run(
        self, prices: dict[str, pd.DataFrame], *, start: pd.Timestamp, end: pd.Timestamp,
        initial_equity: float, spot_cost: LegCosts, perp_cost: LegCosts,
    ) -> pd.DataFrame:
        """Use one common reference price so matched spot and perp price PnL cancels exactly."""
        opens = pd.concat(
            {symbol: frame.set_index("timestamp")["open"] for symbol, frame in sorted(prices.items())},
            axis=1,
        ).sort_index().loc[start:end]
        closes = {symbol: frame.set_index("timestamp")["close"] for symbol, frame in prices.items()}
        equity = initial_equity
        held: dict[str, float] = {}
        rows = []
        for ts, prices_at_open in opens.iterrows():
            market = prices_at_open.dropna().to_dict()
            funding, costs, turnover, fills, missing = 0.0, 0.0, 0.0, 0, 0
            settlement = ts == ts.floor("8h")
            for symbol, qty in held.items():
                if settlement:
                    rates = self.settled.rates.get(symbol)
                    if symbol in market and rates is not None and ts in rates.index:
                        funding += qty * market[symbol] * float(rates.at[ts])
                    else:
                        missing += 1
            equity += funding
            members = self.membership_at_open(held, list(market) if equity > 0.0 else [], ts)
            if equity <= 0.0:
                members.clear()
            if members != set(held) and set(held) <= market.keys():
                per_asset = equity * self.leg_capital_fraction / len(members) if members else 0.0
                target = {symbol: per_asset / market[symbol] for symbol in sorted(members)}
                for symbol in sorted(set(held) | members):
                    delta = target.get(symbol, 0.0) - held.get(symbol, 0.0)
                    if abs(delta) <= 1e-12:
                        continue
                    price = market[symbol]
                    costs += spot_cost.execution_cost(delta, price) + perp_cost.execution_cost(-delta, price)
                    turnover += 2.0 * abs(delta) * price
                    fills += 2
                held = target
            if ts == opens.index[-1]:
                # Close both legs at the predeclared end of the evaluation window.
                for symbol, qty in held.items():
                    if ts not in closes[symbol].index:
                        raise ValueError(f"Missing paired terminal close for {symbol} at {ts}")
                    price = float(closes[symbol].at[ts])
                    costs += spot_cost.execution_cost(-qty, price) + perp_cost.execution_cost(qty, price)
                    turnover += 2.0 * qty * price
                    fills += 2
                held.clear()
            equity -= costs
            rows.append({
                "timestamp": ts, "equity_usd": equity, "turnover_usd": turnover,
                "execution_cost_usd": costs, "funding_usd": funding, "fills": fills,
                "missing_held_settlements": missing, "net_exposure": 0.0,
            })
        return pd.DataFrame(rows)
