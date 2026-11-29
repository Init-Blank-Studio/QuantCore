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

from quantcore.analytics.metrics import append_trial_registry, configuration_hash, deflated_sharpe_ratio
from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.data.binance_funding_proxy import IS_CUTOFF, load_binance_funding_proxy, validate_proxy_funding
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
            proxy_funding = {symbol: load_binance_funding_proxy(store, symbol) for symbol in symbols}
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
        return {
            "sharpe": _sharpe(daily), "days": len(daily), "fills": int(activity["fills"].sum()),
            "return_pct": 100 * (total_return - 1.0),
            "max_drawdown_pct": float((1.0 - bars / peak).max()) * 100,
            "ann_turnover_x": turnover,
            "execution_cost_usd": float(activity["execution_cost_usd"].sum()),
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
    result = engine.run_backtest(
        panel.ohlcv, start_utc=IS_START.isoformat(), end_utc=IS_CUTOFF.isoformat(),
        funding_data=panel.proxy_funding if proxy else panel.bingx_funding,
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
    return Evaluation(
        equity, activity, risk.initial_capital_usd, result.ledger.total_funding_usd, engine.funding_fallback,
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
    taker_1x: pd.DataFrame, taker_2x: pd.DataFrame,
) -> tuple[list[str], dict[str, Any]]:
    train_1x = taker_1x.loc[:PERIODS["S2"][1]]
    train_2x = taker_2x.loc[:PERIODS["S2"][1]]
    eligibility = {}
    for name in train_1x.columns:
        subperiods = [_sharpe(train_1x[name].loc[slice(*PERIODS[part])]) for part in ("S1", "S2")]
        stress = _sharpe(train_2x[name])
        eligibility[name] = {
            "S1_sharpe": subperiods[0], "S2_sharpe": subperiods[1], "S1_S2_taker_2x_sharpe": stress,
            "eligible": _qualified(stress, subperiods),
        }
    corr = _correlation(train_1x)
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
    available = (vol.notna() & (vol > 1e-12)).all(axis=1)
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


def _coverage(panel: InSamplePanel) -> dict[str, Any]:
    result = {}
    for symbol, frame in panel.ohlcv.items():
        opens = frame["timestamp"]
        dates = opens[(opens >= IS_START) & (opens == opens.dt.floor("8h"))]
        rates = panel.proxy_funding.get(symbol)
        observed = int(dates.isin(rates["timestamp"]).sum()) if rates is not None else 0
        result[symbol] = {"expected": len(dates), "observed": observed}
    return result


def run_strategy_bakeoff(
    workspace_root: Path = Path("."), *,
    ohlcv: dict[str, pd.DataFrame] | None = None,
    proxy_funding: dict[str, pd.DataFrame] | None = None,
    bingx_funding: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Run the fixed study once, using only bounded cached data and simulated execution."""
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
            }
            for cost, case in cases.items()
        }
        for name, cases in evaluation.items()
    }
    daily = {
        cost: pd.DataFrame({name: evaluation[name][cost].daily_returns() for name in FAMILY})
        for cost in costs
    }
    legs, training = _select_legs(daily["taker_1x"], daily["taker_2x"])
    combo_name = "split_is_risk_parity"
    combo: dict[str, Any] = {"selected_legs": legs, "training": training, "S3": {}}
    if legs and daily["taker_1x"].loc[slice(*PERIODS["S3"])].empty:
        legs.clear()
        combo["status"] = "missing_s3_data"
    if legs:
        trial_configs[combo_name] = {
            **common, "tier_id": combo_name, "start_utc": S3_START.isoformat(),
            "training_end_utc": PERIODS["S2"][1].isoformat(),
            "configuration": {
                "legs": {name: configuration_hash(trial_configs[name]) for name in legs},
                "window_days": COMBO_WINDOW, "third_max_abs_corr": COMBO_THIRD_MAX_CORRELATION,
                "weight_lag_days": 1, "minimum_vol": 1e-12,
            },
        }
    hashes = {name: configuration_hash(config) for name, config in trial_configs.items()}
    n_trials = len(set(hashes.values()))
    is_sharpes = [item["taker_1x"]["IS"]["sharpe"] for item in summaries.values()]

    if legs:
        combo["config_hash"] = hashes[combo_name]
        for cost, returns in daily.items():
            rp, weights = _risk_parity_returns(returns, legs)
            individual = {name: _daily_summary(returns.loc[rp.index, name]) for name in FAMILY}
            ranked = sorted(
                (name for name in FAMILY if individual[name]["sharpe"] is not None),
                key=lambda name: (-individual[name]["sharpe"], name),
            )
            best = ranked[0] if ranked else None
            summary = _daily_summary(rp)
            combo["S3"][cost] = {
                "combined": summary, "individual": individual, "best_single_by_sharpe": best,
                "sharpe_gain_vs_best_single": summary["sharpe"] - individual[best]["sharpe"] if best else None,
                "outperformed_best_single": summary["sharpe"] > individual[best]["sharpe"] if best else None,
                "unallocated_days": int((weights.sum(axis=1) == 0).sum()),
                "average_weights": {
                    name: float(weights[name].mean()) if len(weights) else None for name in legs
                },
            }
            if cost == "taker_1x":
                s3_sharpes = [
                    metrics[cost]["S3"]["sharpe"] for metrics in summaries.values()
                    if metrics[cost]["S3"]["sharpe"] is not None
                ]
                summary["psr"] = _psr(rp)
                summary["dsr"] = deflated_sharpe_ratio(rp.to_numpy(), s3_sharpes, n_trials)
    else:
        combo.setdefault("status", "insufficient_eligible_distinct_families")

    registry = workspace_root / "experiments/trials.jsonl"
    individual_rows = []
    for name, cases in summaries.items():
        full = cases["taker_1x"]["IS"]
        returns = evaluation[name]["taker_1x"].daily_returns()
        full["psr"] = _psr(returns)
        full["dsr"] = deflated_sharpe_ratio(returns.to_numpy(), is_sharpes, n_trials)
        append_trial_registry(full, trial_configs[name], registry)
        if name in FAMILY:
            segments = [cases["taker_1x"][part]["sharpe"] or 0.0 for part in ("S1", "S2", "S3")]
            individual_rows.append({
                "strategy": name, "family": FAMILY[name], "config_hash": hashes[name], "costs": cases,
                "passes": _qualified(cases["taker_2x"]["IS"]["sharpe"], segments),
            })
    if legs:
        append_trial_registry(combo["S3"]["taker_1x"]["combined"], trial_configs[combo_name], registry)
    individual_rows.sort(key=lambda row: (
        not row["passes"], -(row["costs"]["taker_1x"]["IS"]["dsr"] or 0.0),
        -(row["costs"]["taker_1x"]["IS"]["psr"] or 0.0), row["strategy"],
    ))
    sensitivity = []
    for name, cases in summaries.items():
        for cost, case in cases.items():
            perp = cost_config[cost]["perp"]
            spot = cost_config[cost]["spot"]
            marginal = perp["fee_bps"] + perp["slippage_bps"]
            if name == paired.name:
                marginal = 0.5 * (marginal + spot["fee_bps"] + spot["slippage_bps"])
            sensitivity.append({
                "strategy": name, "cost_tier": cost, "ann_turnover_x": case["IS"]["ann_turnover_x"],
                "annual_bps_saved_per_10x_lower_turnover": 10 * marginal,
            })

    report = {
        "study": "QC-009", "proxy_notice": PROXY_LABEL, "maker_notice": MAKER_LABEL,
        "periods": {name: [start.isoformat(), end.isoformat()] for name, (start, end) in PERIODS.items()},
        "data": {
            "symbols": universe, "max_ohlcv_utc": max(frame["timestamp"].max() for frame in panel.ohlcv.values()).isoformat(),
            "warmup_start_utc": WARMUP_START.isoformat(), "warmup_fills": 0, "proxy_coverage": _coverage(panel),
        },
        "cost_configuration_bps": cost_config, "n_strategy_trials": n_trials,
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
    lines = [
        "# QC-009 样本内策略擂台",
        "",
        f"- {PROXY_LABEL}。",
        f"- Maker 档 2 bps 手续费、0 bps 滑点。{MAKER_LABEL}。",
        "- Tier 3A 及其他价格策略采用样本内 BingX 资金费率，缺失时使用已登记的 0.8 bps/8h 回退。"
        "Carry 缺失的结算现金流按未观测处理，单币缺少三期观测时不产生该币的新信号。",
        "- 2B 两腿使用同一 BingX 永续参考价和等量相反头寸，计入开平仓费用，样本末已平仓。"
        "该模型不含现货与永续基差变动、借贷和抵押品成本。",
        "- 2A 与 3 的 Beta 对冲在目标权重层计算，风控、死区、最小名义额和价格漂移会影响实际敞口。",
        "- Top-12 币池来自当前固定名单，结果存在幸存者和选币偏差。",
        f"- 预热成交 {report['data']['warmup_fills']} 笔。当前运行配置去重试验数 {report['n_strategy_trials']}，"
        "各成本档计入同一试验。",
        "",
        "## 1. Tier 3A 独立归因",
        "",
        "子腿独立运行，沿用 Tier 3A 中各自的预算和风控。子腿结果不可直接相加。",
        "",
    ]
    lines += _table(
        ["策略", "成本", "净收益 %", "Sharpe", "最大回撤 %", "成交笔数", "资金费 USD"],
        [
            [
                item["strategy"], cost, case["IS"]["return_pct"], case["IS"]["sharpe"],
                case["IS"]["max_drawdown_pct"], case["IS"]["fills"], case["funding_usd"],
            ]
            for item in report["tier3a_attribution"] for cost, case in item["costs"].items()
        ],
    )
    lines += [
        "## 2. 各原型三段表现",
        "",
        "S1 为 2023-07-01 至 2024-02-19，S2 为 2024-02-20 至 2024-10-09，"
        "S3 为 2024-10-10 至 2025-05-31。各段取连续回测的切片。",
        "",
        "通过条件为全段 Taker 2x Sharpe > 0、主评档至少两个子段 Sharpe 为正，且最差子段 > -0.5。",
        "",
    ]
    lines += _table(
        [
            "家族", "策略", "成本", "全段 Sharpe", "S1 Sharpe", "S2 Sharpe", "S3 Sharpe",
            "净收益 %", "最大回撤 %", "DSR", "PSR", "通过",
        ],
        [
            [
                item["family"], item["strategy"], cost, case["IS"]["sharpe"],
                *(case[part]["sharpe"] for part in ("S1", "S2", "S3")),
                case["IS"]["return_pct"], case["IS"]["max_drawdown_pct"],
                case["IS"].get("dsr"), case["IS"].get("psr"),
                item["passes"] if cost == "taker_1x" else None,
            ]
            for item in report["family_subsamples"] for cost, case in item["costs"].items()
        ],
    )
    lines += ["## 3. 换手 × 成本敏感度", "", "节省值按单边名义成交额线性估算。2B 换手含两腿。", ""]
    lines += _table(
        ["策略", "成本", "年换手倍数", "每降低 10x 年换手节省的年化 bps"],
        [
            [row["strategy"], row["cost_tier"], row["ann_turnover_x"], row["annual_bps_saved_per_10x_lower_turnover"]]
            for row in report["turnover_sensitivity"]
        ],
    )
    corr = report["daily_return_correlation"]
    names = list(corr)
    lines += ["## 4. 日收益相关矩阵", "", "全样本 Taker 1x Pearson 相关性。", ""]
    lines += _table(["策略", *names], [[name, *(corr[name][other] for other in names)] for name in names])
    lines += [
        "## 5. S1+S2 选腿与 S3 风险平价验证",
        "",
        "选腿要求 S1、S2 主评 Sharpe 各自为正且两段合计 Taker 2x Sharpe 为正。"
        "在不同家族中寻找绝对相关性最低的一对；第三腿与两腿的最大绝对相关性须不超过 0.50。",
        "组合逐日用截至前一日的 60 日波动率倒数分配子策略净收益。子策略已扣除交易成本，"
        "组合层未计另行划拨资金的成本。",
        "",
    ]
    lines += _table(
        ["策略", "S1 Sharpe", "S2 Sharpe", "S1+S2 2x Sharpe", "可入选"],
        [
            [name, item["S1_sharpe"], item["S2_sharpe"], item["S1_S2_taker_2x_sharpe"], item["eligible"]]
            for name, item in combo["training"]["eligibility"].items()
        ],
    )
    if combo["selected_legs"]:
        lines += ["入选策略为 " + "、".join(combo["selected_legs"]) + "。", ""]
        lines += _table(
            ["S3 成本档", "组合净收益 %", "组合 Sharpe", "最佳单策略", "单策略 Sharpe", "Sharpe 增益", "跑赢"],
            [
                [
                    cost, item["combined"]["return_pct"], item["combined"]["sharpe"], item["best_single_by_sharpe"],
                    item["individual"].get(item["best_single_by_sharpe"], {}).get("sharpe"),
                    item["sharpe_gain_vs_best_single"], item["outperformed_best_single"],
                ]
                for cost in costs for item in [combo["S3"][cost]]
            ],
        )
    else:
        lines += ["符合条件且来自不同家族的组合未能在 S3 形成可报告结果。", ""]
    lines += ["### Binance 代理结算覆盖", ""]
    lines += _table(
        ["币种", "观测期数", "预期期数"],
        [[name, item["observed"], item["expected"]] for name, item in report["data"]["proxy_coverage"].items()],
    )
    (report_dir / "strategy_bakeoff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (report_dir / "strategy_bakeoff.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
