"""QC-015 fixed two-era offline research and orthogonal sleeve audit."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quantcore.analytics.metrics import append_trial_registry
from quantcore.data.binance_funding_proxy import PROXY_VENUE, validate_proxy_funding
from quantcore.data.store import ParquetStore, validate_ohlcv
from quantcore.research.live_readiness_1a import (
    HIST_END, HIST_START, HIST_TRADE, HIST_WINDOWS, IS_START, IS_WARMUP, _registered_config, _run,
)
from quantcore.research.strategy_bakeoff import _table
from quantcore.research.validate_1a import BAR, CANDIDATE, FINGERPRINT, _costs, _performance, attribute_engine_run
from quantcore.strategies.funding_carry_xsec import SettledFunding
from quantcore.strategies.funding_extreme_contrarian import FundingExtremeContrarianStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy
from quantcore.strategies.vol_squeeze_breakout import VolSqueezeBreakoutStrategy
from quantcore.strategies.xsec_reversal_lowturn import CrossSectionReversalLowTurnStrategy


BINGX_CUTOFF = pd.Timestamp("2025-05-31T23:59:59Z")
TRIAL_SPLIT = "is_strategy2_qc015"
COMBO_WINDOW = 60
VOL_FLOOR = 1e-12
ORTHOGONAL = (
    VolSqueezeBreakoutStrategy.name, CrossSectionReversalLowTurnStrategy.name, FundingExtremeContrarianStrategy.name,
)
COVARIANCE = CovVolTargetTSMOMStrategy.name
LABELS = dict(zip((CANDIDATE, *ORTHOGONAL, COVARIANCE), ("1A", "S2-A", "S2-B", "S2-C", "S2-D"), strict=True))
BASE_WINDOWS = ("A", "B")
CHOP = "2023 H1 Chop"
BEAR = "2022 Nuclear Bear"


@dataclass(frozen=True)
class Era:
    venue: str
    warmup: pd.Timestamp
    start: pd.Timestamp
    end: pd.Timestamp


ERA_A = Era("bingx", IS_WARMUP, IS_START, BINGX_CUTOFF)
ERA_B = Era("binance", HIST_START, HIST_TRADE, HIST_END)


def _bounded_cache(path: Path, era: Era) -> pd.DataFrame:
    if era.venue == "bingx" and era.end > BINGX_CUTOFF:
        raise ValueError(f"QC-015 BingX request exceeds the hard cutoff {BINGX_CUTOFF}")
    frame = pq.read_table(path, filters=[
        ("timestamp", ">=", era.warmup.to_pydatetime()), ("timestamp", "<=", era.end.to_pydatetime()),
    ]).to_pandas()
    timestamps = pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
    if era.venue == "bingx" and (timestamps > BINGX_CUTOFF).any():
        raise ValueError(f"QC-015 BingX observation exceeds the hard cutoff {BINGX_CUTOFF}")
    if timestamps.isna().any() or not timestamps.between(era.warmup, era.end).all():
        raise ValueError(f"QC-015 out-of-window observation in {path}")
    return frame.assign(timestamp=timestamps).sort_values("timestamp", kind="stable").reset_index(drop=True)


def _proxy_path(data: Path, symbol: str) -> Path:
    isolated = ParquetStore(data / "binance_proxy")
    paths = (
        isolated.funding_path(PROXY_VENUE, symbol),
        isolated.funding_path("binance", symbol),
        ParquetStore(data).funding_path(PROXY_VENUE, symbol),
    )
    return next((path for path in paths if path.is_file()), paths[0])


def _load_era(data: Path, era: Era, symbols: tuple[str, ...]):
    store = ParquetStore(data if era.venue == "bingx" else data / "binance_hist")
    prices, funding, coverage = {}, {}, {}
    expected = pd.date_range(era.start, era.end.floor("4h"), freq=BAR)
    funding_grid = pd.date_range(era.start.ceil("8h"), era.end.floor("8h"), freq="8h")
    warmup = pd.date_range(era.start - MultiSpeedTSMOMStrategy.backtest_history_bars * BAR,
                           era.start - BAR, freq=BAR)
    for symbol in symbols:
        path = store.ohlcv_path(era.venue, symbol, "4h")
        frame = _bounded_cache(path, era)
        validate_ohlcv(frame, "4h")
        timestamps = pd.DatetimeIndex(frame["timestamp"])
        needed = warmup if era.venue == "binance" else warmup[warmup >= timestamps[0]]
        if (not timestamps.equals(timestamps.floor("4h")) or expected[0] not in timestamps
                or expected[-1] not in timestamps or len(needed.difference(timestamps))):
            raise ValueError(f"{symbol}: incomplete 4H study endpoints or available warmup in {path}")
        prices[symbol] = frame

        path = _proxy_path(data, symbol) if era.venue == "bingx" else store.funding_path(era.venue, symbol)
        rates = _bounded_cache(path, era)
        if era.venue == "bingx":
            rates = validate_proxy_funding(rates)
        else:
            stamps = rates["timestamp"].dt.floor("s")
            rates = rates.assign(timestamp=stamps).loc[stamps.eq(stamps.dt.floor("8h"))].copy()
            rates["funding_rate"] = rates["funding_rate"].astype(float)
        if rates["timestamp"].duplicated().any() or not np.isfinite(rates["funding_rate"]).all():
            raise ValueError(f"{symbol}: duplicate or invalid settlement observations in {path}")
        actual = pd.DatetimeIndex(rates["timestamp"])
        observed = len(actual.intersection(funding_grid))
        if not observed:
            raise ValueError(f"{symbol}: no observed 8H settlements in the trading window in {path}")
        funding[symbol] = rates
        coverage[symbol] = {
            "missing_price_bars": len(expected.difference(timestamps)), "observed_rate_rows": observed,
            "missing_rate_rows": len(funding_grid) - observed,
        }
    return prices, funding, coverage


def _models(funding):
    return {
        CANDIDATE: MultiSpeedTSMOMStrategy,
        ORTHOGONAL[0]: VolSqueezeBreakoutStrategy,
        ORTHOGONAL[1]: CrossSectionReversalLowTurnStrategy,
        ORTHOGONAL[2]: lambda: FundingExtremeContrarianStrategy(SettledFunding(funding)),
        COVARIANCE: CovVolTargetTSMOMStrategy,
    }


def _risk(spec, strategy):
    if strategy.name == CANDIDATE:
        return spec["risk"]
    return spec["risk"].model_copy(update={
        "max_single_asset_weight": strategy.max_weight,
        "max_gross_exposure": strategy.max_gross,
        "rebalance_every_n_bars": getattr(strategy, "rebalance_every_n_bars", spec["risk"].rebalance_every_n_bars),
        "rebalance_deadband_weight": getattr(strategy, "deadband", spec["risk"].rebalance_deadband_weight),
    })


def _evaluate(prices, funding, spec, strategy, costs, era, workspace):
    result, engine = _run(
        prices, funding, spec, costs, era.start, era.end, workspace,
        strategy=strategy, risk=_risk(spec, strategy),
    )
    evaluation = attribute_engine_run(result, engine, prices, funding, spec, costs, era.start)
    observed = int(evaluation.bars["observed"].sum())
    fallback = int(evaluation.bars["fallback"].sum())
    if (observed != result.ledger.funding_observed_settlements
            or fallback != result.ledger.funding_estimated_settlements):
        raise AssertionError("QC-015 funding settlement counts did not reconcile to the ledger")
    if not math.isclose(sum(evaluation.contribution.values()), result.final_equity_usd - evaluation.initial_equity,
                        rel_tol=0, abs_tol=1e-6):
        raise AssertionError("QC-015 symbol contributions did not reconcile to net PnL")
    return evaluation


def _daily(evaluation) -> pd.Series:
    equity = evaluation.bars["equity"].resample("1D").last().dropna()
    return equity / equity.shift(1, fill_value=evaluation.initial_equity) - 1


def causal_risk_parity(returns: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Weight two sleeves using prior UTC daily returns with equal-risk startup."""
    if returns.shape[1] != 2 or not returns.index.is_unique or not returns.index.is_monotonic_increasing:
        raise ValueError("QC-015 risk parity needs two aligned sleeves on a unique chronological index")
    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("QC-015 risk parity needs finite daily returns for both sleeves")
    # Expanding history until 60 days. With fewer than two prior observations,
    # start equally; after that, zero-volatility sleeves have no risk budget.
    vol = returns.shift(1).rolling(COMBO_WINDOW, min_periods=2).std()
    active = vol > VOL_FLOOR
    inverse = 1.0 / vol.where(active)
    weights = inverse.div(inverse.sum(axis=1), axis=0).where(active, 0.0)
    weights.loc[vol.isna().all(axis=1)] = 0.5
    return (weights * returns).sum(axis=1), weights


def _daily_metrics(returns: pd.Series) -> dict:
    return _performance(returns, (1 + returns).cumprod(), 1.0)


def _combo(base, candidate, windows):
    returns = pd.concat({"1A": _daily(base), "candidate": _daily(candidate)}, axis=1)
    combined, weights = causal_risk_parity(returns)
    # Identify activity from the volatility estimate, excluding equal-weight bootstrap days.
    estimated_weights = weights.iloc[2:]
    output = {}
    for name, (start, end) in windows.items():
        sample = combined.loc[start:end]
        window_weights = weights.loc[start:end]
        active = estimated_weights.loc[start:end].gt(0).sum(axis=1)
        output[name] = {
            "baseline": _daily_metrics(returns["1A"].loc[start:end]),
            "combined": _daily_metrics(sample),
            "single_leg_days": int(active.eq(1).sum()),
            "both_active_days": int(active.eq(2).sum()),
            "both_inactive_days": int(active.eq(0).sum()),
            "bootstrap_days": len(sample) - len(active),
            "average_weights": window_weights.mean().to_dict(),
        }
    return output


def _correlation(base, candidate) -> float | None:
    x, y = _daily(base).align(_daily(candidate), join="inner")
    if len(x) < 2 or x.std() <= VOL_FLOOR or y.std() <= VOL_FLOOR:
        return None
    value = float(x.corr(y))
    return value if math.isfinite(value) else None


def _improves(combo):
    baseline, mixed = combo["baseline"], combo["combined"]
    return mixed["sharpe"] > baseline["sharpe"] or (
        mixed["max_drawdown_pct"] < baseline["max_drawdown_pct"]
        and mixed["sharpe"] >= 0.95 * baseline["sharpe"]
    )


def score_candidates(eras, diagnostics, portfolios) -> dict:
    """Apply the fixed P1–P4 gates without considering maker-reference runs."""
    scores = {}
    for name in ORTHOGONAL:
        diagnostic = diagnostics[name]
        correlation = diagnostic["correlation"]
        turnover = eras["A"][name]["taker_1x"]["Full"]["ann_turnover_x"]
        gates = {
            "P1": all(eras[era][name][cost]["Full"]["sharpe"] > 0
                      for era in BASE_WINDOWS for cost in ("taker_1x", "taker_2x")),
            "P2": all(correlation[era] is not None and correlation[era] <= 0.35 for era in BASE_WINDOWS),
            "P3": all(_improves(portfolios[name][era]) for era in BASE_WINDOWS),
            "P4": turnover is not None and turnover <= 90 and diagnostic["leave_one_out"]["sharpe"] > 0,
        }
        scores[name] = {**gates, "passed": all(gates.values())}
    return scores


def _parameters(strategy) -> dict:
    # Constants declared by each original QC-015 model, excluding data and mutable state.
    if strategy.name == CANDIDATE:
        return {**vars(strategy), "backtest_history_bars": strategy.backtest_history_bars}
    params = {key: value for key, value in vars(type(strategy)).items()
              if not key.startswith("_") and key != "name" and isinstance(value, (float, int))}
    if isinstance(strategy, FundingExtremeContrarianStrategy):
        params.update(settlement_lookback_hours=24, required_settlements=3)
    if isinstance(strategy, CovVolTargetTSMOMStrategy):
        params["base_fingerprint"] = FINGERPRINT
    return params


def _upgrade(summaries):
    rows = {}
    for era, window in (("A", "Full"), ("B", "Full"), ("B", BEAR), ("B", CHOP)):
        rows[f"{era} · {window}"] = {}
        for cost in summaries[era][CANDIDATE]:
            base = summaries[era][CANDIDATE][cost][window]
            cov = summaries[era][COVARIANCE][cost][window]
            rows[f"{era} · {window}"][cost] = {
                "baseline_sharpe": base["sharpe"], "cov_sharpe": cov["sharpe"],
                "sharpe_delta": cov["sharpe"] - base["sharpe"],
                "baseline_max_drawdown_pct": base["max_drawdown_pct"], "cov_max_drawdown_pct": cov["max_drawdown_pct"],
                "max_drawdown_delta_pct_points": cov["max_drawdown_pct"] - base["max_drawdown_pct"],
            }
    return rows


def run_strategy2_bakeoff(workspace_root: Path = Path(".")) -> dict:
    """Run fixed trials against local bounded Parquet, with no external clients or SQLite."""
    spec, historical = _registered_config(
        workspace_root / "configs/universe.yaml", workspace_root / "configs/research_freeze.yaml",
    )
    eras = {"A": ERA_A, "B": ERA_B}
    symbols = {"A": tuple(spec["symbols"]), "B": historical}
    windows = {
        "A": {"Full": (ERA_A.start, ERA_A.end)},
        "B": {"Full": (ERA_B.start, ERA_B.end), BEAR: HIST_WINDOWS[BEAR], CHOP: HIST_WINDOWS[CHOP]},
    }
    # Use only observed Binance rates in both eras. An unavailable settlement is
    # counted by the engine with zero cashflow, never as an observed value.
    costs = _costs(spec["costs"].model_copy(update={"funding_rate_8h_default": 0.0}))
    data = workspace_root / "data"
    evaluations, summaries, datasets, trials = {}, {}, {}, []
    diagnostics = {name: {"correlation": {}, "sharpe_excluding_best_10_days": {}} for name in ORTHOGONAL}
    with TemporaryDirectory() as directory:
        workspace = Path(directory)
        for key, era in eras.items():
            prices, funding, coverage = _load_era(data, era, symbols[key])
            source = "Binance funding proxy" if key == "A" else "Binance historical settlements"
            datasets[key] = {
                "venue": era.venue, "warmup_start_utc": era.warmup.isoformat(), "start_utc": era.start.isoformat(),
                "end_utc": era.end.isoformat(), "symbols": list(symbols[key]), "funding_source": source,
                "coverage": coverage,
            }
            evaluations[key], summaries[key], configs_1x = {}, {}, {}
            for name, factory in _models(funding).items():
                evaluations[key][name], summaries[key][name] = {}, {}
                for cost_name, cost in costs.items():
                    strategy = factory()
                    evaluation = _evaluate(prices, funding, spec, strategy, cost, era, workspace)
                    summaries[key][name][cost_name] = {
                        window: evaluation.summary(start, end) for window, (start, end) in windows[key].items()
                    }
                    if cost_name == "taker_1x":
                        evaluations[key][name] = evaluation
                    metadata = {
                        "study": "QC-015", "split": TRIAL_SPLIT, "era": key, "strategy": name,
                        "parameters": _parameters(strategy), "risk": _risk(spec, strategy).model_dump(),
                        "cost_tier": cost_name, "costs": cost.model_dump(), "funding_source": source,
                        "symbols": list(symbols[key]), "start_utc": era.start.isoformat(),
                        "end_utc": era.end.isoformat(), "warmup_start_utc": era.warmup.isoformat(),
                    }
                    if cost_name == "taker_1x":
                        configs_1x[name] = metadata
                    trials.append((summaries[key][name][cost_name]["Full"], metadata))
            if key == "A":
                for name in ORTHOGONAL:
                    full = evaluations[key][name]
                    excluded = min(full.contribution, key=lambda symbol: (-full.contribution[symbol], symbol))
                    subset = {symbol: frame for symbol, frame in prices.items() if symbol != excluded}
                    subset_rates = {symbol: funding[symbol] for symbol in subset}
                    model = _models(subset_rates)[name]()
                    result = _evaluate(subset, subset_rates, spec, model, costs["taker_1x"], era, workspace)
                    summary = result.summary(era.start, era.end)
                    diagnostics[name]["leave_one_out"] = {
                        "excluded_symbol": excluded, "excluded_net_contribution_usd": full.contribution[excluded],
                        "net_contribution_by_symbol_usd": full.contribution, **summary,
                    }

                    trials.append((summary, {
                        **configs_1x[name], "variant": "leave_one_out", "excluded_symbol": excluded,
                        "symbols": list(subset),
                    }))

    portfolios = {}
    for name in ORTHOGONAL:
        portfolios[name] = {}
        for era in BASE_WINDOWS:
            baseline, candidate = evaluations[era][CANDIDATE], evaluations[era][name]
            diagnostics[name]["correlation"][era] = _correlation(baseline, candidate)
            diagnostics[name]["sharpe_excluding_best_10_days"][era] = (
                summaries[era][name]["taker_1x"]["Full"]["sharpe_excluding_best_10_days"]
            )
            portfolio_windows = {era: windows[era]["Full"]}
            if era == "B":
                portfolio_windows[CHOP] = windows[era][CHOP]
            portfolios[name].update(_combo(baseline, candidate, portfolio_windows))

    report = {
        "study": "QC-015", "split": TRIAL_SPLIT, "frozen_1a_fingerprint": FINGERPRINT,
        "bingx_hard_cutoff_utc": BINGX_CUTOFF.isoformat(), "datasets": datasets, "results": summaries,
        "diagnostics": diagnostics, "portfolios": portfolios, "covariance_upgrade": _upgrade(summaries),
        "scorecard": score_candidates(summaries, diagnostics, portfolios),
        "execution_costs_bps": {
            name: {"fee": cost.taker_fee * cost.cost_multiplier * 10_000,
                   "slippage": cost.slippage_bps * cost.cost_multiplier}
            for name, cost in costs.items()
        },
        "methodology": {
            "funding_missing": "Zero cashflow, separately counted as fallback; three actual settlements required for S2-C.",
            "maker_reference": "Execution reference only; no fill-probability model or scorecard role.",
            "portfolio": "Daily independent net sleeves, weighted by prior returns; up to 60 days, expanding from "
                         "two prior observations. First two sessions are equal-weight bootstrap. All-zero volatility "
                         "maps to cash; one nonzero-volatility sleeve receives full risk weight. No incremental "
                         "cross-sleeve transfer costs. Portfolio drawdowns use daily close-to-close equity.",
            "leave_one_out": "Re-run the 1x BingX portfolio without its largest per-symbol net PnL contributor.",
        },
    }
    report_dir = workspace_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "strategy2_bakeoff.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    (report_dir / "strategy2_bakeoff.md").write_text(_render(report), encoding="utf-8")
    for metrics, metadata in trials:
        append_trial_registry(metrics, metadata, workspace_root / "experiments/trials.jsonl")
    return report


def _render(report: dict) -> str:
    lines = ["# QC-015 Strategy 2 bakeoff", "", f"Frozen 1A fingerprint: `{report['frozen_1a_fingerprint']}`",
             f"BingX hard cutoff: {report['bingx_hard_cutoff_utc']}", ""]
    lines.extend(report["methodology"].values())
    lines.append("")
    lines.extend(_table(["Execution", "Fee bps", "Slippage bps"], [
        [name, row["fee"], row["slippage"]] for name, row in report["execution_costs_bps"].items()
    ]))
    for era, data in report["datasets"].items():
        lines.extend(["", f"## Era {era} · {data['venue']}", "",
                      f"{data['start_utc']} to {data['end_utc']} · {data['funding_source']}", ""])
        lines.extend(_table(["Symbol", "Missing 4H bars", "Observed rate rows", "Missing rate rows"], [
            [symbol, row["missing_price_bars"], row["observed_rate_rows"], row["missing_rate_rows"]]
            for symbol, row in data["coverage"].items()
        ]))
        columns = {
            "return_pct": "Return %", "sharpe": "Sharpe", "max_drawdown_pct": "MaxDD %",
            "price_pnl_usd": "Price $", "funding_usd": "Funding $", "execution_cost_usd": "Exec $",
            "net_pnl_usd": "Net $", "long_price_pnl_usd": "Long price $", "short_price_pnl_usd": "Short price $",
            "long_position_bar_pct": "Long bars %", "short_position_bar_pct": "Short bars %",
            "ann_turnover_x": "Turnover x", "observed_held_settlements": "Observed",
            "fallback_held_settlements": "Fallback",
        }
        lines.extend([""] + _table(["Model", "Cost", "Window", *columns.values()], [
            [LABELS[name], cost, window, *(row[key] for key in columns)]
            for name, tiers in report["results"][era].items()
            for cost, windows in tiers.items() for window, row in windows.items()
        ]))
    lines.extend(["", "## Candidate audit", ""])
    lines.extend(_table(["Model", "Corr A", "Corr B", "Ex-best 10 Sharpe A", "Ex-best 10 Sharpe B",
                         "Excluded symbol", "Excluded net $", "Re-run return %", "Re-run net $", "Re-run Sharpe"], [
        [LABELS[name], row["correlation"]["A"], row["correlation"]["B"],
         row["sharpe_excluding_best_10_days"]["A"], row["sharpe_excluding_best_10_days"]["B"],
         row["leave_one_out"]["excluded_symbol"], row["leave_one_out"]["excluded_net_contribution_usd"],
         row["leave_one_out"]["return_pct"], row["leave_one_out"]["net_pnl_usd"], row["leave_one_out"]["sharpe"]]
        for name, row in report["diagnostics"].items()
    ]))
    lines.extend(["", "## 1A + candidate causal risk parity · taker 1x", ""])
    lines.extend(_table(["Model", "Window", "1A return %", "Combo return %", "1A Sharpe", "Combo Sharpe",
                         "1A MaxDD %", "Combo MaxDD %", "Single leg days", "Both active days", "Cash days",
                         "Bootstrap days", "Mean 1A weight", "Mean candidate weight"], [
        [LABELS[name], window, row["baseline"]["return_pct"], row["combined"]["return_pct"],
         row["baseline"]["sharpe"], row["combined"]["sharpe"], row["baseline"]["max_drawdown_pct"],
         row["combined"]["max_drawdown_pct"], row["single_leg_days"], row["both_active_days"],
         row["both_inactive_days"], row["bootstrap_days"], row["average_weights"]["1A"],
         row["average_weights"]["candidate"]]
        for name, windows in report["portfolios"].items() for window, row in windows.items()
    ]))
    lines.extend(["", "## P1–P4 scorecard", ""])
    lines.extend(_table(["Model", "P1", "P2", "P3", "P4", "Passed"], [
        [LABELS[name], *(scores[key] for key in ("P1", "P2", "P3", "P4", "passed"))]
        for name, scores in report["scorecard"].items()
    ]))
    lines.extend(["", "## S2-D covariance upgrade vs 1A", ""])
    lines.extend(_table(["Window", "Cost", "1A Sharpe", "S2-D Sharpe", "Sharpe delta", "1A MaxDD %",
                         "S2-D MaxDD %", "MaxDD delta pp"], [
        [window, cost, row["baseline_sharpe"], row["cov_sharpe"], row["sharpe_delta"],
         row["baseline_max_drawdown_pct"], row["cov_max_drawdown_pct"], row["max_drawdown_delta_pct_points"]]
        for window, tiers in report["covariance_upgrade"].items() for cost, row in tiers.items()
    ]))
    return "\n".join(lines) + "\n"
