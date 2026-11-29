"""QC-009 fixed Top-12 sample-in strategy comparison and split selection."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm
import yaml

from quantcore.analytics.attribution import bar_price_pnl, equal_weight_daily_returns
from quantcore.analytics.metrics import append_trial_registry, configuration_hash, deflated_sharpe_ratio
from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.data.binance_funding_proxy import IS_CUTOFF, PROXY_VENUE, validate_proxy_funding
from quantcore.data.store import ParquetStore, validate_ohlcv
from quantcore.engine.runner import PortfolioEngine
from quantcore.execution.simulated import SimulatedBroker
from quantcore.research.tier_comparison import build_tier_specs, tier_configuration
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.funding_carry_spot_perp import LegCosts, SpotPerpCarryModel
from quantcore.strategies.funding_carry_xsec import BTC_SWAP, FundingCarryCrossSectionStrategy, SettledFunding
from quantcore.strategies.mean_reversion import PortfolioAllocator
from quantcore.strategies.residual_momentum_btc import BTCResidualMomentumStrategy
from quantcore.strategies.slow_mom_fast_rev import SlowMomentumFastReversalStrategy
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy


WARMUP_START = pd.Timestamp("2023-01-01", tz="UTC")
IS_START = pd.Timestamp("2023-07-01", tz="UTC")
S2_START = pd.Timestamp("2024-02-20", tz="UTC")
S3_START = pd.Timestamp("2024-10-10", tz="UTC")
PERIODS = {
    "IS": (IS_START, IS_CUTOFF),
    "S1": (IS_START, S2_START - pd.Timedelta(seconds=1)),
    "S2": (S2_START, S3_START - pd.Timedelta(seconds=1)),
    "S3": (S3_START, IS_CUTOFF),
}
FAMILY = {
    "tsmom_multispeed": "1", "slow_mom_fast_rev": "1",
    "funding_carry_xsec": "2", "funding_carry_spot_perp": "2",
    "residual_momentum_btc": "3",
}
MAIN_FAMILY = {name: family for name, family in FAMILY.items() if name != SpotPerpCarryModel.name}
COMBO_WINDOW = 60
COMBO_THIRD_MAX_CORRELATION = 0.50
MAKER_LABEL = "仅作限价执行层升级参考，不参与淘汰，未建模成交率"
PROXY_LABEL = "Family 2 使用 Binance 跨所资金费率代理，仅用于机制可行性检验"


@dataclass(frozen=True)
class InSamplePanel:
    ohlcv: dict[str, pd.DataFrame]
    proxy_funding: dict[str, pd.DataFrame]
    bingx_funding: dict[str, pd.DataFrame]


def _guard_timestamps(frame: pd.DataFrame) -> pd.DataFrame:
    clean = frame.copy()
    clean["timestamp"] = pd.to_datetime(clean["timestamp"], utc=True, format="mixed")
    if clean["timestamp"].isna().any() or (clean["timestamp"] > IS_CUTOFF).any():
        raise ValueError(f"Timestamp outside the QC-009 sample-in cutoff {IS_CUTOFF}")
    return clean.loc[clean["timestamp"] >= WARMUP_START].sort_values("timestamp").reset_index(drop=True)


def _read_sample_parquet(path: Path) -> pd.DataFrame:
    # Apply predicates before materializing rows from caches shared with the holdout.
    return pq.read_table(path, filters=[
        ("timestamp", ">=", WARMUP_START.to_pydatetime()),
        ("timestamp", "<=", IS_CUTOFF.to_pydatetime()),
    ]).to_pandas()


def load_in_sample_panel(
    workspace_root: Path = Path("."), *,
    ohlcv: dict[str, pd.DataFrame] | None = None,
    proxy_funding: dict[str, pd.DataFrame] | None = None,
    bingx_funding: dict[str, pd.DataFrame] | None = None,
) -> InSamplePanel:
    """Load local sample rows or reject any injected panel with out-of-window data."""
    if ohlcv is None:
        store = ParquetStore(workspace_root / "data")
        config = yaml.safe_load((workspace_root / "configs/universe.yaml").read_text(encoding="utf-8"))
        symbols = config["top12_swap"]
        ohlcv = {symbol: _read_sample_parquet(store.ohlcv_path("bingx", symbol, "4h")) for symbol in symbols}
        if proxy_funding is None:
            proxy_funding = {
                symbol: _read_sample_parquet(store.funding_path(PROXY_VENUE, symbol)) for symbol in symbols
            }
        if bingx_funding is None:
            paths = {symbol: store.funding_path("bingx", symbol) for symbol in symbols}
            bingx_funding = {symbol: _read_sample_parquet(path) for symbol, path in paths.items() if path.is_file()}

    prices = {symbol: _guard_timestamps(frame) for symbol, frame in sorted(ohlcv.items())}
    proxy = {symbol: validate_proxy_funding(frame) for symbol, frame in sorted((proxy_funding or {}).items())}
    bingx = {symbol: _guard_timestamps(frame) for symbol, frame in sorted((bingx_funding or {}).items())}
    if not prices:
        raise ValueError("QC-009 requires a nonempty OHLCV panel")
    for frame in prices.values():
        validate_ohlcv(frame, "4h")
        if (frame["timestamp"] != frame["timestamp"].dt.floor("4h")).any():
            raise ValueError("OHLCV timestamps must align to the UTC 4h grid")
    for frame in bingx.values():
        frame["funding_rate"] = frame["funding_rate"].astype(float)
        if not np.isfinite(frame["funding_rate"]).all() or frame["timestamp"].duplicated().any():
            raise ValueError("Invalid BingX funding observations in the sample")
    return InSamplePanel(prices, proxy, bingx)


def _validate_study_span(ohlcv: dict[str, pd.DataFrame], *, local_cache: bool) -> None:
    if BTC_SWAP not in ohlcv:
        raise ValueError("QC-009 requires BTC/USDT:USDT as the market factor")
    btc = ohlcv[BTC_SWAP]["timestamp"]
    if btc.iloc[-1] < IS_START:
        raise ValueError("QC-009 requires OHLCV in the trading period")
    if local_cache and (btc.iloc[0] > IS_START or btc.iloc[-1] != IS_CUTOFF.floor("4h")):
        raise ValueError("The local BTC 4h cache does not cover both QC-009 evaluation endpoints")


@dataclass
class Evaluation:
    equity: pd.Series
    activity: pd.DataFrame
    initial_equity: float
    funding_usd: float
    funding_fallback: dict[str, Any]
    price_pnl_by_symbol: dict[str, float] | None = None

    def daily_returns(self) -> pd.Series:
        daily = self.equity.resample("1D").last().dropna()
        previous = daily.shift(1, fill_value=self.initial_equity)
        return daily / previous - 1.0

    def summary(self, period: str) -> dict[str, Any]:
        start, end = PERIODS[period]
        daily = self.daily_returns().loc[start:end]
        if daily.empty:
            return {"sharpe": None, "days": 0, "fills": 0}
        bars = self.equity.loc[start:end]
        prior_equity = self.equity.loc[self.equity.index < bars.index[0]]
        start_equity = float(prior_equity.iloc[-1]) if len(prior_equity) else self.initial_equity
        peak = bars.cummax().clip(lower=start_equity)
        activity = self.activity.loc[start:end]
        turnover = float(activity["turnover_usd"].sum()) * 365 / (len(daily) * float(bars.mean()))
        total_return = float(bars.iloc[-1]) / start_equity
        cost = float(activity["execution_cost_usd"].sum())
        funding = float(activity["funding_usd"].sum())
        net_pnl = float(bars.iloc[-1]) - start_equity
        price_pnl = net_pnl - funding + cost if self.price_pnl_by_symbol is not None else 0.0
        gross_pnl = net_pnl + cost
        return {
            "sharpe": _sharpe(daily), "days": len(daily), "fills": int(activity["fills"].sum()),
            "return_pct": 100 * (total_return - 1.0),
            "max_drawdown_pct": float((1.0 - bars / peak).max()) * 100,
            "ann_turnover_x": turnover,
            "net_pnl_usd": net_pnl,
            "funding_usd": funding,
            "execution_cost_usd": cost,
            "price_pnl_usd": price_pnl,
            "long_price_pnl_usd": float(activity["long_price_pnl_usd"].sum()) if self.price_pnl_by_symbol is not None else None,
            "short_price_pnl_usd": float(activity["short_price_pnl_usd"].sum()) if self.price_pnl_by_symbol is not None else None,
            "long_position_bar_pct": float(activity["long_held"].mean()) * 100 if self.price_pnl_by_symbol is not None else None,
            "short_position_bar_pct": float(activity["short_held"].mean()) * 100 if self.price_pnl_by_symbol is not None else None,
            "cost_pct_of_gross_pnl": 100 * cost / gross_pnl if gross_pnl > 0 else None,
        }


def _sharpe(daily: pd.Series) -> float:
    vol = float(daily.std(ddof=1))
    return float(daily.mean() / vol * np.sqrt(365)) if len(daily) > 1 and vol > 1e-12 else 0.0


def _psr(daily: pd.Series) -> float | None:
    values = daily.to_numpy(dtype=float)
    sigma = float(values.std()) if len(values) else 0.0
    if len(values) < 10 or sigma <= 1e-12:
        return None
    score = float(values.mean() / sigma)
    moments = (values - values.mean()) / sigma
    variance = 1 - float(np.mean(moments**3)) * score + (float(np.mean(moments**4)) - 1) * score**2 / 4
    return float(norm.cdf(score * np.sqrt(len(values) - 1) / np.sqrt(variance))) if variance > 0 else None


def _engine_attribution(panel, snapshots, funding, default_rate):
    prices = {
        symbol: {ts: (opening, close) for ts, opening, close in frame[["timestamp", "open", "close"]].itertuples(
            index=False, name=None,
        )}
        for symbol, frame in panel.ohlcv.items()
    }
    rates = {symbol: frame.set_index("timestamp")["funding_rate"].to_dict() for symbol, frame in funding.items()}
    previous_positions, previous_closes = {}, {}
    rows, by_symbol = [], {}
    observed = estimated = 0
    for snap in snapshots:
        timestamp = pd.Timestamp(snap.timestamp)
        symbols = previous_positions.keys() | snap.positions.keys()
        opens, closes = {}, {}
        cashflow = 0.0
        for symbol in sorted(symbols):
            candle = prices[symbol].get(timestamp)
            if candle is None:
                opens[symbol] = closes[symbol] = previous_closes[symbol]
                continue
            opens[symbol], closes[symbol] = candle
            carried = previous_positions.get(symbol, 0.0)
            if timestamp.hour % 8 == 0 and carried:
                observed_rate = rates.get(symbol, {}).get(timestamp)
                if observed_rate is None:
                    estimated += 1
                else:
                    observed += 1
                rate = default_rate if observed_rate is None else observed_rate
                cashflow -= carried * opens[symbol] * rate
        long_pnl, short_pnl, bar_by_symbol = bar_price_pnl(
            previous_positions, snap.positions, previous_closes, opens, closes,
        )
        for symbol, value in bar_by_symbol.items():
            by_symbol[symbol] = by_symbol.get(symbol, 0.0) + value
        quantities = (*previous_positions.values(), *snap.positions.values())
        rows.append((timestamp, cashflow, long_pnl, short_pnl, any(q > 0 for q in quantities), any(q < 0 for q in quantities)))
        previous_positions, previous_closes = snap.positions, closes
    activity = pd.DataFrame(rows, columns=[
        "timestamp", "funding_usd", "long_price_pnl_usd", "short_price_pnl_usd", "long_held", "short_held",
    ]).set_index("timestamp")
    return activity, by_symbol, {"observed_held_settlements": observed, "missing_held_settlements": estimated}


def _engine_evaluation(
    panel: InSamplePanel, strategy: BaseStrategy, risk: RiskConfig,
    costs: VenueCostConfig, funding_source: str, workspace_root: Path,
) -> Evaluation:
    proxy = funding_source == "binance_proxy"
    engine = PortfolioEngine(
        run_id=strategy.name, strategy=strategy, risk_config=risk, broker=SimulatedBroker(costs),
        is_swap=True, workspace_root=workspace_root,
        default_funding_rate_8h=0.0 if proxy else costs.funding_rate_8h_default,
    )
    funding = panel.proxy_funding if proxy else panel.bingx_funding
    result = engine.run_backtest(
        panel.ohlcv, start_utc=IS_START.isoformat(), end_utc=IS_CUTOFF.isoformat(),
        funding_data=funding,
        fresh_opens_only=True,
    )
    fills = result.ledger.fills
    if any(pd.Timestamp(fill.timestamp) < IS_START for fill in fills):
        raise AssertionError("QC-009 warmup generated a fill")
    equity = result.snapshots.set_index("timestamp")["equity_usd"]
    activity = pd.DataFrame(
        [
            (
                pd.Timestamp(fill.timestamp), fill.qty * fill.decision_price,
                fill.fee_usd + fill.qty * abs(fill.fill_price - fill.decision_price), 1,
            )
            for fill in fills
        ],
        columns=["timestamp", "turnover_usd", "execution_cost_usd", "fills"],
    ).set_index("timestamp")
    activity = activity.groupby(level=0).sum().reindex(equity.index, fill_value=0)
    attribution, by_symbol, coverage = _engine_attribution(
        panel, result.ledger.snapshots, funding, engine.default_funding_rate_8h,
    )
    activity = activity.join(attribution)
    return Evaluation(
        equity, activity, risk.initial_capital_usd, result.ledger.total_funding_usd,
        {**engine.funding_fallback, "coverage": coverage}, by_symbol,
    )


def _paired_evaluation(
    panel: InSamplePanel, model: SpotPerpCarryModel, initial_equity: float,
    spot_cost: LegCosts, perp_cost: LegCosts,
) -> Evaluation:
    paired = model.run(
        panel.ohlcv, start=IS_START, end=IS_CUTOFF,
        initial_equity=initial_equity, spot_cost=spot_cost, perp_cost=perp_cost,
    ).set_index("timestamp")
    if (paired.loc[paired.index < IS_START, "fills"] != 0).any():
        raise AssertionError("QC-009 warmup generated a paired fill")
    return Evaluation(
        paired["equity_usd"], paired, initial_equity, float(paired["funding_usd"].sum()),
        {"missing_held_settlements": int(paired["missing_held_settlements"].sum())},
    )


def _cost_tiers(base: VenueCostConfig) -> dict[str, tuple[VenueCostConfig, LegCosts]]:
    return {
        "taker_1x": (base, LegCosts(10.0, 5.0)),
        "taker_2x": (base.model_copy(update={"cost_multiplier": 2.0}), LegCosts(20.0, 10.0)),
        "maker_reference": (
            base.model_copy(update={"taker_fee": 0.0002, "slippage_bps": 0.0}),
            LegCosts(2.0, 0.0),
        ),
    }


def _perp_leg_cost(costs: VenueCostConfig) -> LegCosts:
    return LegCosts(
        costs.taker_fee * costs.cost_multiplier * 10_000,
        costs.slippage_bps * costs.cost_multiplier,
    )


def _correlation(returns: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    corr = returns.corr(min_periods=2)
    return {
        row: {
            col: float(corr.at[row, col]) if pd.notna(corr.at[row, col]) else None
            for col in corr.columns
        }
        for row in corr.index
    }


def _qualified(sharpe_2x: float, subperiods: list[float]) -> bool:
    needed = (2 * len(subperiods) + 2) // 3
    return sharpe_2x > 0 and sum(value > 0 for value in subperiods) >= needed and min(subperiods) > -0.5


def _select_legs(
    taker_1x: pd.DataFrame, taker_2x: pd.DataFrame, *, training_carry_net: float | None = None,
) -> tuple[list[str], dict[str, Any]]:
    train_1x = taker_1x.loc[:PERIODS["S2"][1]]
    train_2x = taker_2x.loc[:PERIODS["S2"][1]]
    eligibility = {}
    for name in train_1x.columns:
        if name not in MAIN_FAMILY:
            continue
        subperiods = [_sharpe(train_1x[name].loc[slice(*PERIODS[part])]) for part in ("S1", "S2")]
        stress = _sharpe(train_2x[name])
        eligibility[name] = {
            "S1_sharpe": subperiods[0], "S2_sharpe": subperiods[1], "S1_S2_taker_2x_sharpe": stress,
            "eligible": _qualified(stress, subperiods),
        }
    if "funding_carry_xsec" in eligibility and training_carry_net is not None:
        carry = eligibility["funding_carry_xsec"]
        carry["training_carry_net_after_cost_usd"] = training_carry_net
        carry["eligible"] &= training_carry_net > 0
    corr = _correlation(train_1x[list(eligibility)])
    eligible = sorted(name for name, item in eligibility.items() if item["eligible"])
    pairs = [
        (abs(corr[left][right]), left, right)
        for left, right in combinations(eligible, 2)
        if FAMILY[left] != FAMILY[right] and corr[left][right] is not None
    ]
    legs: list[str] = []
    if pairs:
        _, left, right = min(pairs)
        legs = [left, right]
        choices = [
            (max(abs(corr[left][name]), abs(corr[right][name])), name)
            for name in eligible
            if FAMILY[name] not in {FAMILY[left], FAMILY[right]}
            and corr[left][name] is not None and corr[right][name] is not None
        ]
        if choices and min(choices)[0] <= COMBO_THIRD_MAX_CORRELATION:
            legs.append(min(choices)[1])
    return legs, {"eligibility": eligibility, "daily_correlation": corr}


def _risk_parity_returns(returns: pd.DataFrame, legs: list[str]) -> tuple[pd.Series, pd.DataFrame]:
    selected = returns[legs]
    vol = selected.rolling(COMBO_WINDOW, min_periods=COMBO_WINDOW).std().shift(1)
    available = (vol.notna() & (vol > 1e-12) & selected.notna()).all(axis=1)
    inverse = 1.0 / vol.loc[available]
    weights = (inverse.div(inverse.sum(axis=1), axis=0)).reindex(selected.index).fillna(0.0)
    portfolio = (weights * selected).sum(axis=1).loc[slice(*PERIODS["S3"])]
    return portfolio, weights.loc[portfolio.index]


def _daily_summary(daily: pd.Series) -> dict[str, Any]:
    curve = (1.0 + daily).cumprod()
    return {
        "days": len(daily), "sharpe": _sharpe(daily) if len(daily) else None,
        "return_pct": float((curve.iloc[-1] - 1.0) * 100) if len(daily) else None,
        "max_drawdown_pct": float((1.0 - curve / curve.cummax().clip(lower=1.0)).max() * 100) if len(daily) else None,
    }


def _coverage(panel: InSamplePanel, funding: dict[str, pd.DataFrame]) -> dict[str, Any]:
    result = {}
    for symbol, frame in panel.ohlcv.items():
        opens = frame["timestamp"]
        dates = opens[(opens >= IS_START) & (opens == opens.dt.floor("8h"))]
        rates = funding.get(symbol)
        observed = int(dates.isin(rates["timestamp"]).sum()) if rates is not None else 0
        result[symbol] = {"expected": len(dates), "observed": observed}
    return result


def _benchmark_summaries(panel: InSamplePanel) -> dict[str, Any]:
    opens, closes = {}, {}
    for symbol, frame in panel.ohlcv.items():
        indexed = frame.set_index("timestamp")
        opens[symbol] = indexed["open"].get(IS_START, np.nan)
        closes[symbol] = indexed["close"].loc[IS_START:IS_CUTOFF]
    marks = pd.DataFrame(closes)
    initial_prices = pd.Series(opens)
    daily_by_benchmark = {
        "benchmark_btc_bh": equal_weight_daily_returns(marks[[BTC_SWAP]], initial_prices[[BTC_SWAP]]),
        "benchmark_top12_ew": equal_weight_daily_returns(marks, initial_prices),
    }
    return {
        name: {
            part: _daily_summary(daily.loc[start:end])
            if daily.loc[start:end].notna().all() else _daily_summary(pd.Series(dtype=float))
            for part, (start, end) in PERIODS.items()
        }
        for name, daily in daily_by_benchmark.items()
    }


def _prior_trial_hashes(registry: Path) -> set[str]:
    if not registry.is_file():
        return set()
    with registry.open(encoding="utf-8") as rows:
        return {
            item["config_hash"]
            for line in rows if line.strip()
            for item in [json.loads(line)] if item.get("config_hash")
        }


def _carry_sensitivity(panel, evaluation, risk, costs, workspace_root):
    carry_name = FundingCarryCrossSectionStrategy.name
    baseline = evaluation[carry_name]["taker_1x"]
    baseline_is = baseline.summary("IS")
    leave_one_out = []
    for symbol in panel.ohlcv:
        # BTC stays available as the beta factor. Without its settlement history it cannot be traded.
        subset = InSamplePanel(
            {name: frame for name, frame in panel.ohlcv.items() if name != symbol or name == BTC_SWAP},
            {name: frame for name, frame in panel.proxy_funding.items() if name != symbol},
            {},
        )
        outcome = _engine_evaluation(
            subset, FundingCarryCrossSectionStrategy(SettledFunding(subset.proxy_funding)),
            risk.model_copy(update={"rebalance_every_n_bars": 12}), costs, "binance_proxy", workspace_root,
        )
        full = outcome.summary("IS")
        leave_one_out.append({
            "excluded_symbol": symbol,
            "baseline_symbol_price_pnl_usd": baseline.price_pnl_by_symbol.get(symbol, 0.0),
            "return_delta_pct_points": baseline_is["return_pct"] - full["return_pct"],
            "is_return_pct": full["return_pct"], "is_sharpe": full["sharpe"],
            "s3_sharpe": outcome.summary("S3")["sharpe"],
        })
    leave_one_out.sort(key=lambda row: (-row["baseline_symbol_price_pnl_usd"], row["excluded_symbol"]))

    trimmed = {}
    for name in ("tsmom_multispeed", carry_name):
        daily = evaluation[name]["taker_1x"].daily_returns()
        best = daily.nlargest(10, keep="first")
        trimmed[name] = {
            "excluded_utc_days": [timestamp.date().isoformat() for timestamp in best.index],
            "remaining_days": len(daily) - len(best),
            "original_sharpe": _sharpe(daily),
            "sharpe_without_best_10_days": _sharpe(daily.drop(best.index)),
        }

    cadence = []
    for every in (6, 12, 24):
        full = baseline_is if every == 12 else _engine_evaluation(
            panel, FundingCarryCrossSectionStrategy(SettledFunding(panel.proxy_funding)),
            risk.model_copy(update={"rebalance_every_n_bars": every}), costs, "binance_proxy", workspace_root,
        ).summary("IS")
        cadence.append({
            "rebalance_every_n_bars": every, "net_return_pct": full["return_pct"],
            "sharpe": full["sharpe"], "ann_turnover_x": full["ann_turnover_x"],
        })
    return {
        "leave_one_out": leave_one_out, "largest_price_contributor_excluded": leave_one_out[0],
        "without_best_10_days": trimmed, "rebalance_cadence": cadence,
    }


def _carry_mechanism(metrics):
    net = metrics["funding_usd"] - metrics["execution_cost_usd"]
    return {"carry_net_after_cost_usd": net, "carry_mechanism_valid": net > 0.0}


def run_strategy_bakeoff(
    workspace_root: Path = Path("."), *,
    ohlcv: dict[str, pd.DataFrame] | None = None,
    proxy_funding: dict[str, pd.DataFrame] | None = None,
    bingx_funding: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Run the fixed study once, using only bounded cached data and simulated execution."""
    registry = workspace_root / "experiments/trials.jsonl"
    historical_hashes = _prior_trial_hashes(registry)
    panel = load_in_sample_panel(
        workspace_root, ohlcv=ohlcv, proxy_funding=proxy_funding, bingx_funding=bingx_funding,
    )
    _validate_study_span(panel.ohlcv, local_cache=ohlcv is None)
    universe = list(panel.ohlcv)
    baseline = next(
        spec for spec in build_tier_specs(["BTC/USDT"], [], universe)
        if spec["id"] == "tier3a_balanced_ls_swap"
    )
    base_strategy = baseline["strategy"]
    risk = baseline["risk"]
    costs = _cost_tiers(baseline["costs"])
    settled = SettledFunding(panel.proxy_funding)
    paired = SpotPerpCarryModel(settled)
    baselines = {
        "tier3a_balanced_ls_swap": base_strategy,
        **{
            f"tier3a_{label.lower()}": PortfolioAllocator([(sleeve, budget)], name=f"tier3a_{label.lower()}")
            for label, (sleeve, budget) in zip(("Trend", "CrossMom", "MeanRev"), base_strategy.sleeves, strict=True)
        },
    }
    candidates = {
        strategy.name: strategy for strategy in (
            MultiSpeedTSMOMStrategy(), SlowMomentumFastReversalStrategy(),
            FundingCarryCrossSectionStrategy(settled), BTCResidualMomentumStrategy(panel.ohlcv),
        )
    }
    carry = candidates["funding_carry_xsec"]
    residual = candidates["residual_momentum_btc"]
    reversal = candidates["slow_mom_fast_rev"]
    parameters = {
        "tsmom_multispeed": vars(candidates["tsmom_multispeed"]),
        "slow_mom_fast_rev": {
            **vars(reversal), "fast_window": reversal.fast_window, "extreme_z": reversal.extreme_z,
            "pullback_multiplier": reversal.pullback_multiplier,
            "overheated_multiplier": reversal.overheated_multiplier,
        },
        "funding_carry_xsec": {
            "short_threshold": carry.short_threshold, "risk_window": carry.risk_window, "slots": carry.slots,
            "settled_rate_count": 3, "lookback_hours": settled.lookback.total_seconds() / 3600,
        },
        "residual_momentum_btc": {
            "beta_window": residual.beta_window, "momentum_windows": residual.momentum_windows, "slots": residual.slots,
        },
    }
    evaluation: dict[str, dict[str, Evaluation]] = {}
    trial_configs: dict[str, dict[str, Any]] = {}
    cost_config = {
        name: {"perp": asdict(_perp_leg_cost(perp)), "spot": asdict(spot)}
        for name, (perp, spot) in costs.items()
    }
    common = {
        "split": "is_bakeoff", "study": "QC-009", "symbols": universe,
        "start_utc": IS_START.isoformat(), "end_utc": IS_CUTOFF.isoformat(),
        "cost_tiers": cost_config,
    }
    for name, strategy in (baselines | candidates | {paired.name: paired}).items():
        use_proxy = name.startswith("funding_carry_")
        source = "binance_proxy" if use_proxy else "bingx"
        strategy_risk = risk
        if name == FundingCarryCrossSectionStrategy.name:
            strategy_risk = risk.model_copy(update={"rebalance_every_n_bars": 12})
        if strategy is paired:
            configuration = {
                "strategy": paired.name, "entry": paired.entry_threshold, "exit": paired.exit_threshold,
                "slots": paired.slots, "leg_capital": paired.leg_capital_fraction,
                "initial_equity": risk.initial_capital_usd, "force_end_close": True,
                "reference": "shared_bingx_perp_price",
            }
            cases = {
                cost: _paired_evaluation(panel, paired, risk.initial_capital_usd, spot, _perp_leg_cost(perp))
                for cost, (perp, spot) in costs.items()
            }
        else:
            if name in baselines:
                configuration = tier_configuration({**baseline, "id": name, "strategy": strategy})
            else:
                configuration = {
                    "strategy": parameters[name], "risk": strategy_risk.model_dump(mode="json"),
                    "is_swap": True, "backtest_history_bars": strategy.backtest_history_bars,
                }
            cases = {
                cost: _engine_evaluation(panel, strategy, strategy_risk, perp, source, workspace_root)
                for cost, (perp, _) in costs.items()
            }
        trial_configs[name] = {
            **common, "tier_id": name, "configuration": configuration, "funding_source": source,
            "funding_missing_policy": "observed_only" if use_proxy else baseline["costs"].funding_rate_8h_default,
        }
        evaluation[name] = cases

    summaries = {
        name: {
            cost: {
                **{period: case.summary(period) for period in PERIODS},
                "funding_usd": case.funding_usd, "funding_fallback": case.funding_fallback,
                **(_carry_mechanism(case.summary("IS")) if name.startswith("funding_carry_") else {}),
            }
            for cost, case in cases.items()
        }
        for name, cases in evaluation.items()
    }
    daily = {
        cost: pd.DataFrame({name: evaluation[name][cost].daily_returns() for name in MAIN_FAMILY})
        for cost in costs
    }
    carry_name = FundingCarryCrossSectionStrategy.name
    carry_train = evaluation[carry_name]["taker_1x"].activity.loc[IS_START:PERIODS["S2"][1]]
    training_carry_net = float(carry_train["funding_usd"].sum() - carry_train["execution_cost_usd"].sum())
    legs, training = _select_legs(daily["taker_1x"], daily["taker_2x"], training_carry_net=training_carry_net)
    s3_index = daily["taker_1x"].loc[slice(*PERIODS["S3"])].index
    reasons = ["2a_training_carry_net_nonpositive"] if training_carry_net <= 0 else []
    if not len(s3_index):
        legs = []
        status = "missing_s3_data"
    elif not legs:
        status = "insufficient_eligible_distinct_families"
    else:
        status = "evaluated"
    if not legs:
        reasons.append(status)
    combo: dict[str, Any] = {
        "selected_legs": legs, "training": training, "S3": {}, "status": status, "reasons": reasons,
    }
    hashes = {name: configuration_hash(config) for name, config in trial_configs.items()}
    dsr_pool = [
        name for name, cases in summaries.items()
        if name != paired.name and cases["taker_1x"]["IS"]["fills"] > 0
    ]
    n_trials = len(set(hashes[name] for name in dsr_pool) | historical_hashes)
    is_sharpes = [summaries[name]["taker_1x"]["IS"]["sharpe"] for name in dsr_pool]

    if legs:
        combo["config_hash"] = configuration_hash({
            **common, "tier_id": "split_is_risk_parity", "start_utc": S3_START.isoformat(),
            "training_end_utc": PERIODS["S2"][1].isoformat(),
            "configuration": {
                "legs": {name: hashes[name] for name in legs},
                "window_days": COMBO_WINDOW, "third_max_abs_corr": COMBO_THIRD_MAX_CORRELATION,
                "weight_lag_days": 1, "minimum_vol": 1e-12,
                "positive_training_carry_net_required": True,
            },
        })
    for cost, returns in daily.items():
        individual = {name: _daily_summary(returns.loc[s3_index, name].dropna()) for name in MAIN_FAMILY}
        best = min(
            (name for name, result in individual.items() if result["sharpe"] is not None),
            key=lambda name: (-individual[name]["sharpe"], name), default=None,
        )
        if legs:
            rp, weights = _risk_parity_returns(returns, legs)
            unallocated = int((weights.sum(axis=1) == 0).sum())
            average_weights = {name: float(weights[name].mean()) if name in legs else 0.0 for name in MAIN_FAMILY}
            summary = _daily_summary(rp) if unallocated < len(s3_index) else None
            if cost == "taker_1x" and summary:
                s3_sharpes = [
                    summaries[name][cost]["S3"]["sharpe"] for name in dsr_pool
                    if summaries[name][cost]["S3"]["fills"] > 0
                ]
                summary["psr"] = _psr(rp)
                summary["dsr"] = deflated_sharpe_ratio(rp.to_numpy(), s3_sharpes, n_trials)
        else:
            unallocated = len(s3_index)
            average_weights = dict.fromkeys(MAIN_FAMILY, 0.0)
            summary = None
        gain = summary["sharpe"] - individual[best]["sharpe"] if summary and best else None
        combo["S3"][cost] = {
            "combined": summary, "individual": individual, "best_single_by_sharpe": best,
            "sharpe_gain_vs_best_single": gain,
            "outperformed_best_single": gain > 0 if gain is not None else None,
            "unallocated_days": unallocated, "average_weights": average_weights,
        }
    if legs and combo["S3"]["taker_1x"]["combined"] is None:
        combo["status"] = "no_allocated_s3_days"
        combo["reasons"].append(combo["status"])

    individual_rows = []
    for name, cases in summaries.items():
        full = cases["taker_1x"]["IS"]
        returns = evaluation[name]["taker_1x"].daily_returns()
        if name != paired.name:
            full["psr"] = _psr(returns)
            full["dsr"] = deflated_sharpe_ratio(returns.to_numpy(), is_sharpes, n_trials) if name in dsr_pool else None
        if name in dsr_pool:
            append_trial_registry(full, trial_configs[name], registry)
        if name in MAIN_FAMILY:
            segments = [cases["taker_1x"][part]["sharpe"] or 0.0 for part in ("S1", "S2", "S3")]
            performance_pass = _qualified(cases["taker_2x"]["IS"]["sharpe"], segments)
            mechanism = _carry_mechanism(full) if name.startswith("funding_carry_") else {}
            individual_rows.append({
                "strategy": name, "family": MAIN_FAMILY[name], "config_hash": hashes[name], "costs": cases,
                "performance_passes": performance_pass, **mechanism,
                "passes": performance_pass and mechanism.get("carry_mechanism_valid", True),
            })
    individual_rows.sort(key=lambda row: (
        not row["passes"], -(row["costs"]["taker_1x"]["IS"]["dsr"] or 0.0),
        -(row["costs"]["taker_1x"]["IS"]["psr"] or 0.0), row["strategy"],
    ))
    sensitivity = [
        {
            "strategy": name, "cost_tier": cost, "ann_turnover_x": case["IS"]["ann_turnover_x"],
            "execution_cost_usd": case["IS"]["execution_cost_usd"],
            "cost_pct_of_gross_pnl": case["IS"]["cost_pct_of_gross_pnl"],
            "net_return_pct": case["IS"]["return_pct"],
        }
        for name, cases in summaries.items() for cost, case in cases.items()
    ]
    bingx_coverage = _coverage(panel, panel.bingx_funding)
    bingx_observed = sum(row["observed"] for row in bingx_coverage.values())
    held_bingx = [
        cases["taker_1x"].funding_fallback["coverage"] for name, cases in evaluation.items()
        if not name.startswith("funding_carry_")
    ]
    fallback_count = sum(item["missing_held_settlements"] for item in held_bingx)
    observed_held = sum(item["observed_held_settlements"] for item in held_bingx)
    total_held = fallback_count + observed_held
    tsmom_check = _engine_evaluation(
        panel, MultiSpeedTSMOMStrategy(), risk, costs["taker_1x"][0], "binance_proxy", workspace_root,
    )
    report = {
        "study": "QC-009", "proxy_notice": PROXY_LABEL, "maker_notice": MAKER_LABEL,
        "periods": {name: [start.isoformat(), end.isoformat()] for name, (start, end) in PERIODS.items()},
        "data": {
            "symbols": universe, "max_ohlcv_utc": max(frame["timestamp"].max() for frame in panel.ohlcv.values()).isoformat(),
            "warmup_start_utc": WARMUP_START.isoformat(), "warmup_fills": 0,
            "proxy_coverage": _coverage(panel, panel.proxy_funding),
            "bingx_funding": {
                "observed_slots": bingx_observed, "expected_slots": sum(row["expected"] for row in bingx_coverage.values()),
                "observed_held_settlements": observed_held, "fallback_held_settlements": fallback_count,
                "fallback_pct": 100.0 * fallback_count / total_held if total_held else None,
                "fallback_bps_per_8h": baseline["costs"].funding_rate_8h_default * 10_000,
            },
        },
        "cost_configuration_bps": cost_config, "n_strategy_trials": len(dsr_pool),
        "n_current_comparable_strategies": len(dsr_pool), "cumulative_n_trials": n_trials,
        "dsr_pool": dsr_pool,
        "benchmarks": _benchmark_summaries(panel),
        "tsmom_multispeed_binance_funding": {
            "strategy": "tsmom_multispeed_binance_funding",
            "funding_source": "binance_proxy",
            "held_settlements": tsmom_check.funding_fallback["coverage"],
            "bingx": summaries["tsmom_multispeed"]["taker_1x"]["IS"],
            "binance_proxy": tsmom_check.summary("IS"),
        },
        "paired_carry_mechanism": {
            "strategy": paired.name, "config_hash": hashes[paired.name], "costs": summaries[paired.name],
            **_carry_mechanism(summaries[paired.name]["taker_1x"]["IS"]),
        },
        "robustness_checks": _carry_sensitivity(panel, evaluation, risk, costs["taker_1x"][0], workspace_root),
        "tier3a_attribution": [
            {"strategy": name, "config_hash": hashes[name], "costs": summaries[name]} for name in baselines
        ],
        "family_subsamples": individual_rows,
        "turnover_sensitivity": sensitivity,
        "daily_return_correlation": _correlation(daily["taker_1x"]),
        "split_is_risk_parity": combo,
    }
    _write_bakeoff_reports(workspace_root / "reports", report)
    return report


def _format_cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _table(columns: list[str], rows: list[list[Any]]) -> list[str]:
    return [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
        *("| " + " | ".join(_format_cell(item) for item in row) + " |" for row in rows),
        "",
    ]


def _write_bakeoff_reports(report_dir: Path, report: dict[str, Any]) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    combo = report["split_is_risk_parity"]
    costs = list(report["cost_configuration_bps"])
    bingx = report["data"]["bingx_funding"]
    fallback_share = f"{bingx['fallback_pct']:g}%" if bingx["fallback_pct"] is not None else "无持仓结算"
    carry = next(row for row in report["family_subsamples"] if row["strategy"] == "funding_carry_xsec")
    carry_metrics = carry["costs"]["taker_1x"]["IS"]
    mechanism_verdict = "成立" if carry["carry_mechanism_valid"] else "证伪（资金费未覆盖执行成本）"
    lines = [
        "# QC-009 样本内策略擂台",
        "",
        f"- 样本内 BingX 结算费率观测 {bingx['observed_slots']}/{bingx['expected_slots']}。"
        f"价格策略 Taker 1x 持仓结算回退占比 {fallback_share}，"
        f"回退费率为 {bingx['fallback_bps_per_8h']:g} bps/8h"
        f"（{bingx['fallback_held_settlements']} 笔回退，{bingx['observed_held_settlements']} 笔实测）。",
        f"- {PROXY_LABEL}。Binance 代理缺失的结算不计现金流。",
        f"- 本次 DSR 同口径策略数 {report['n_current_comparable_strategies']}，"
        f"累计去重试验总数 {report['cumulative_n_trials']}。各成本档计入同一配置。",
        f"- **2A 纯 Carry 机制{mechanism_verdict}。** Taker 1x 资金费 {carry_metrics['funding_usd']:+.2f} USD，"
        f"执行成本 {carry_metrics['execution_cost_usd']:.2f} USD，资金费扣成本后 {carry['carry_net_after_cost_usd']:+.2f} USD。",
        f"- Maker 档为 2 bps 手续费、0 bps 滑点。{MAKER_LABEL}。",
        "- 2A 与 3 在目标权重层计算 Beta 对冲，风控、死区、最小名义额和价格漂移会影响实际敞口。",
        "- Top-12 采用固定名单，样本存在幸存者和选币偏差。预热成交 0 笔。",
        "",
        "## 1. Tier 3A 独立归因",
        "",
        "子腿沿用各自预算与风险约束独立回测。多空按开盘前持仓归属前收至今开，"
        "按开盘成交后持仓归属今开至今收。持仓 Bar 占比统计任一阶段有相应方向敞口的 Bar。",
        "",
    ]
    attribution_cols = ["净盈亏 USD", "资金费 USD", "价格盈亏 USD", "执行成本 USD", "多头价格盈亏 USD",
                        "空头价格盈亏 USD", "多头 Bar %", "空头 Bar %"]
    attribution_keys = ("net_pnl_usd", "funding_usd", "price_pnl_usd", "execution_cost_usd",
                        "long_price_pnl_usd", "short_price_pnl_usd", "long_position_bar_pct", "short_position_bar_pct")
    lines += _table(
        ["策略", "成本", "净收益 %", "Sharpe", "S1 Sharpe", "S2 Sharpe", "S3 Sharpe", "最大回撤 %",
         "成交笔数", *attribution_cols, "DSR", "PSR"],
        [
            [row["strategy"], cost, full["return_pct"], full["sharpe"],
             *(case[part]["sharpe"] for part in ("S1", "S2", "S3")), full["max_drawdown_pct"], full["fills"],
             *(full[key] for key in attribution_keys), full.get("dsr"), full.get("psr")]
            for row in report["tier3a_attribution"] for cost, case in row["costs"].items() for full in [case["IS"]]
        ],
    )
    lines += [
        "## 2. 永续单腿候选主排名",
        "",
        "S1 为 2023-07-01 至 2024-02-19，S2 为 2024-02-20 至 2024-10-09，"
        "S3 为 2024-10-10 至 2025-05-31。各段取连续回测的切片。",
        "",
        "通过条件为全段 Taker 2x Sharpe > 0、Taker 1x 至少两个子段 Sharpe 为正，最差子段 > -0.5。"
        "Carry 候选还须资金费扣除执行成本后为正。",
        "",
    ]
    lines += _table(
        ["家族", "策略", "成本", "净收益 %", "Sharpe", "S1 Sharpe", "S2 Sharpe", "S3 Sharpe",
         "最大回撤 %", *attribution_cols, "DSR", "PSR", "通过"],
        [
            [row["family"], row["strategy"], cost, full["return_pct"], full["sharpe"],
             *(case[part]["sharpe"] for part in ("S1", "S2", "S3")), full["max_drawdown_pct"],
             *(full[key] for key in attribution_keys), full.get("dsr"), full.get("psr"),
             row["passes"] if cost == "taker_1x" else None]
            for row in report["family_subsamples"] for cost, case in row["costs"].items() for full in [case["IS"]]
        ],
    )
    lines += ["### 大盘基准", "", "样本首根开盘建立基准。等权基准按 UTC 日末收盘重置权重。", ""]
    lines += _table(
        ["基准", "期间", "净收益 %", "Sharpe", "最大回撤 %"],
        [[name, part, row["return_pct"], row["sharpe"], row["max_drawdown_pct"]]
         for name, periods in report["benchmarks"].items() for part, row in periods.items()],
    )
    check = report["tsmom_multispeed_binance_funding"]
    check_coverage = check["held_settlements"]
    lines += [
        "### 1A Binance 代理资金费交叉验证", "",
        f"重跑实测持仓结算 {check_coverage['observed_held_settlements']} 笔，"
        f"缺失 {check_coverage['missing_held_settlements']} 笔。", "",
    ]
    lines += _table(
        ["策略", "资金费源", "资金费 USD", "净收益 %", "Sharpe"],
        [[name, source, check[source]["funding_usd"], check[source]["return_pct"], check[source]["sharpe"]]
         for name, source in [("tsmom_multispeed", "bingx"), (check["strategy"], "binance_proxy")]],
    )
    lines += [
        "## 3. 换手与成本实测", "",
        "成本占毛收益比例的分母为扣除执行成本前的盈亏（价格盈亏加资金费）。"
        "毛收益非正时留空。2B 换手计入两腿。", "",
    ]
    lines += _table(
        ["策略", "成本", "年换手倍数", "执行成本 USD", "成本占毛收益 %", "净收益 %"],
        [[row["strategy"], row["cost_tier"], row["ann_turnover_x"], row["execution_cost_usd"],
          row["cost_pct_of_gross_pnl"], row["net_return_pct"]] for row in report["turnover_sensitivity"]],
    )
    corr = report["daily_return_correlation"]
    names = list(corr)
    lines += ["## 4. 日收益相关矩阵", "", "全样本 Taker 1x Pearson 相关性。", ""]
    lines += _table(["策略", *names], [[name, *(corr[name][other] for other in names)] for name in names])
    lines += [
        "## 5. S1+S2 选腿与 S3 风险平价验证", "",
        "选腿要求 S1、S2 的 Taker 1x Sharpe 各自为正且两段合计 Taker 2x Sharpe 为正。"
        "2A 还须在训练段资金费扣执行成本后为正。",
        "先选绝对相关性最低的异家族策略对。第三腿与两腿的最大绝对相关性须不超过 0.50。",
        "组合用截至前一日的 60 日波动率倒数分配。平均权重包含未分配日，组合层无额外再平衡成本。", "",
    ]
    lines += _table(
        ["策略", "S1 Sharpe", "S2 Sharpe", "S1+S2 2x Sharpe", "训练段 Carry 净额 USD", "可入选"],
        [[name, row["S1_sharpe"], row["S2_sharpe"], row["S1_S2_taker_2x_sharpe"],
          row.get("training_carry_net_after_cost_usd"), row["eligible"]]
         for name, row in combo["training"]["eligibility"].items()],
    )
    reason_text = {
        "2a_training_carry_net_nonpositive": "2A 训练段资金费扣除执行成本后非正",
        "insufficient_eligible_distinct_families": "合格且相关性可估的异家族腿不足两条",
        "missing_s3_data": "缺少 S3 数据",
        "no_allocated_s3_days": "Taker 1x 的 S3 无可分配日",
    }
    lines += [
        "入选策略为 " + ("、".join(combo["selected_legs"]) or "无") + "。",
        *[f"- {reason_text[reason]}。" for reason in combo["reasons"]],
        "",
    ]
    lines += _table(
        ["S3 成本档", "组合净收益 %", "组合 Sharpe", "最佳单策略", "单策略 Sharpe", "Sharpe 增益",
         "未分配天数 (unallocated_days)", "平均权重"],
        [[cost, (row["combined"] or {}).get("return_pct"), (row["combined"] or {}).get("sharpe"),
          row["best_single_by_sharpe"], row["individual"].get(row["best_single_by_sharpe"], {}).get("sharpe"),
          row["sharpe_gain_vs_best_single"], row["unallocated_days"],
          "、".join(f"{name} {weight:.2%}" for name, weight in row["average_weights"].items())]
         for cost in costs for row in [combo["S3"][cost]]],
    )
    lines += [
        "## 6. 2B 零基差期现资金费机制检验", "",
        "期现两腿用同一 BingX 永续参考价、等量反向，价格盈亏恒为 0。"
        "结果含两腿的开平仓成本，未扣无风险利率，不含基差、借贷或抵押品成本。", "",
    ]
    lines += _table(
        ["成本", "期间", "净收益 %", "Sharpe", "资金费 USD", "执行成本 USD", "资金费扣成本 USD"],
        [[cost, part, row["return_pct"], row["sharpe"], row["funding_usd"], row["execution_cost_usd"],
          _carry_mechanism(row)["carry_net_after_cost_usd"]]
         for cost, results in report["paired_carry_mechanism"]["costs"].items()
         for part in PERIODS for row in [results[part]] if row["days"]],
    )
    sensitivity = report["robustness_checks"]
    largest = sensitivity["largest_price_contributor_excluded"]
    lines += [
        "## 7. 敏感度与稳健性核查（只读证伪，不调参）", "",
        "### 2A 逐币剔除", "",
        f"最大单币价格贡献者为 **{largest['excluded_symbol']}**。剔除后样本内净收益 "
        f"{_format_cell(largest['is_return_pct'])}%，Sharpe {_format_cell(largest['is_sharpe'])}，"
        f"S3 Sharpe {_format_cell(largest['s3_sharpe'])}。剔除 BTC 时仍使用其价格序列估计 Beta。", "",
    ]
    lines += _table(
        ["剔除币种", "基线单币价格盈亏 USD", "全段净收益 %", "全段 Sharpe", "S3 Sharpe", "收益降幅（百分点）"],
        [[row["excluded_symbol"], row["baseline_symbol_price_pnl_usd"], row["is_return_pct"], row["is_sharpe"],
          row["s3_sharpe"], row["return_delta_pct_points"]] for row in sensitivity["leave_one_out"]],
    )
    lines += ["### 剔除各策略收益最高的 10 个交易日", ""]
    lines += _table(
        ["策略", "原 Sharpe", "剔除后 Sharpe", "剩余交易日数"],
        [[name, row["original_sharpe"], row["sharpe_without_best_10_days"], row["remaining_days"]]
         for name, row in sensitivity["without_best_10_days"].items()],
    )
    lines += ["### 2A 调仓节奏", ""]
    lines += _table(
        ["调仓间隔（Bar）", "净收益 %", "Sharpe", "年换手倍数"],
        [[row["rebalance_every_n_bars"], row["net_return_pct"], row["sharpe"], row["ann_turnover_x"]]
         for row in sensitivity["rebalance_cadence"]],
    )
    lines += ["### Binance 代理结算覆盖", ""]
    lines += _table(
        ["币种", "观测期数", "预期期数"],
        [[name, row["observed"], row["expected"]] for name, row in report["data"]["proxy_coverage"].items()],
    )
    (report_dir / "strategy_bakeoff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (report_dir / "strategy_bakeoff.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
