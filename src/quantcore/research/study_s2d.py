"""QC-017: bounded offline sensitivity and execution audit of S2-D."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from quantcore.analytics.metrics import configuration_hash
from quantcore.research.live_readiness_1a import (
    DelayedEngine,
    HIST_WINDOWS,
    MICROSTRUCTURE_FILE,
    _cost_cases,
    _daily_equity,
    _json_file,
    _registered_config,
    _run,
    _table,
    _wick_audit,
)
from quantcore.research.small_capital_1a import CAPITALS, MODES, SmallCapitalBroker, _execution_metrics, symbol_min_usd
from quantcore.research.strategy2_bakeoff import BEAR, BINGX_CUTOFF, CHOP, ERA_A, ERA_B, Era, _load_era, _risk
from quantcore.research.tier_comparison import tier_configuration
from quantcore.research.validate_1a import FINGERPRINT, _performance, attribute_engine_run
from quantcore.strategies._strategy2_weights import causal_frame
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy


@dataclass(frozen=True)
class Parameters:
    target_portfolio_ann_vol: float
    cov_window: int
    shrinkage: float  # Weight on the full sample covariance in the QC-017 work order.

    def configure(self, strategy: CovVolTargetTSMOMStrategy) -> CovVolTargetTSMOMStrategy:
        strategy.target_portfolio_ann_vol = self.target_portfolio_ann_vol
        strategy.covariance_bars = self.cov_window
        # The existing strategy's attribute is the weight on the diagonal.
        strategy.shrinkage = round(1.0 - self.shrinkage, 12)
        # Make all inherited tuning constants visible to tier_configuration().
        strategy.max_scale = CovVolTargetTSMOMStrategy.max_scale
        strategy.max_weight = CovVolTargetTSMOMStrategy.max_weight
        strategy.max_gross = CovVolTargetTSMOMStrategy.max_gross
        strategy.backtest_history_bars = CovVolTargetTSMOMStrategy.backtest_history_bars
        return strategy

    def strategy(self) -> CovVolTargetTSMOMStrategy:
        return self.configure(CovVolTargetTSMOMStrategy())


REFERENCE = Parameters(0.25, 90, 0.70)
GRID = tuple(Parameters(*point) for point in product((0.20, 0.25, 0.30), (60, 90, 120), (0.50, 0.70, 0.90)))
MODE_A = next(mode for mode in MODES if mode.name == "mode_a_per_symbol_min")


class ObservedCovariance(CovVolTargetTSMOMStrategy):
    """Record pre- and post-scalar targets without changing the strategy's decisions."""

    def __init__(self) -> None:
        super().__init__()
        self.signal_rows = []

    def compute_targets(self, history, bar_ts):
        causal = {symbol: causal_frame(frame, bar_ts) for symbol, frame in history.items()}
        raw = self.base.compute_targets(causal, bar_ts)
        scaled = super().compute_targets(causal, bar_ts)
        gross = sum(abs(value) for value in raw.values())
        if gross:
            net = abs(sum(raw.values()))
            scaled_gross = sum(abs(value) for value in scaled.values())
            self.signal_rows.append((
                bar_ts, net / gross, scaled_gross / gross, gross, scaled_gross,
                net, abs(sum(scaled.values())),
            ))
        return scaled


def _study_spec(frozen: dict) -> dict:
    strategy = REFERENCE.strategy()
    return {
        **frozen, "id": strategy.name, "strategy": strategy,
        "risk": _risk(frozen, strategy),
        # Match QC-015: observed funding only, with zero cashflow on missing settlements.
        "costs": frozen["costs"].model_copy(update={"funding_rate_8h_default": 0.0}),
    }


def _metrics(result, capital: float) -> dict:
    equity, daily = _daily_equity(result, capital)
    return _performance(daily, equity, capital)


def _exposures(result, start, end) -> dict:
    bars = result.snapshots.set_index("timestamp").loc[start:end]
    return {
        "mean_gross_pct": 100 * float(bars["gross_exposure"].mean()),
        "mean_net_pct": 100 * float(bars["net_exposure"].mean()),
        "mean_absolute_net_pct": 100 * float(bars["net_exposure"].abs().mean()),
    }


def _signal_groups(rows, start, end) -> dict:
    observations = pd.DataFrame(rows, columns=[
        "timestamp", "net_over_gross", "scalar", "raw_gross_pct", "scaled_gross_pct",
        "raw_absolute_net_pct", "scaled_absolute_net_pct",
    ]).set_index("timestamp")
    observations = observations.loc[start:end] if len(observations) else observations
    ratio = observations["net_over_gross"]
    output = {}
    for name, subset in (
        ("all", observations),
        ("hedged", observations.loc[ratio <= 0.25]),
        ("intermediate", observations.loc[(ratio > 0.25) & (ratio < 0.75)]),
        ("directional", observations.loc[ratio >= 0.75]),
    ):
        means = subset.drop(columns="net_over_gross").mean()
        output[name] = {
            "active_decisions": len(subset),
            "mean_scalar": float(means["scalar"]) if len(subset) else None,
            **{key: float(value * 100) if len(subset) else None for key, value in means.items() if key != "scalar"},
        }
    return output


def _mechanism(panel, funding, frozen, spec, era: Era, windows, work):
    instrumented = REFERENCE.configure(ObservedCovariance())
    comparison = {}
    for name, model, strategy in (
        ("1A", frozen, MultiSpeedTSMOMStrategy()), ("S2-D", spec, instrumented),
    ):
        result, engine = _run(
            panel, funding, model, spec["costs"], era.start, era.end, work, strategy=strategy,
        )
        evaluation = attribute_engine_run(result, engine, panel, funding, model, spec["costs"], era.start)
        comparison[name] = {
            window: {**evaluation.summary(start, end), **_exposures(result, start, end)}
            for window, (start, end) in windows.items()
        }
        if name == "S2-D":
            audited = result
            reference_eval = evaluation
    for window, (start, end) in windows.items():
        groups = _signal_groups(instrumented.signal_rows, start, end)
        comparison["S2-D"][window]["target_decisions"] = groups
        comparison["1A"][window]["mean_target_scalar"] = 1.0
        comparison["S2-D"][window]["mean_target_scalar"] = groups["all"]["mean_scalar"]
    return comparison, audited, reference_eval


def _plateau(panel, funding, spec, era, work, reference_metrics):
    capital = spec["risk"].initial_capital_usd
    grid = []
    reference = {"taker_1x": reference_metrics}
    delayed = {}
    for point in GRID:
        row = {
            "target_portfolio_ann_vol": point.target_portfolio_ann_vol, "cov_window": point.cov_window,
            "shrinkage_sample_weight": point.shrinkage,
        }
        for case, costs in _cost_cases(spec).items():
            if point == REFERENCE and case == "taker_1x":
                metrics = reference_metrics
            else:
                result, _ = _run(panel, funding, spec, costs, era.start, era.end, work, strategy=point.strategy())
                metrics = _metrics(result, capital)
            row[case] = {"sharpe": metrics["sharpe"], "return_pct": metrics["return_pct"]}
            if point == REFERENCE:
                reference[case] = metrics
        grid.append(row)
    distributions = {}
    for case, costs in _cost_cases(spec).items():
        sample = pd.Series([row[case]["sharpe"] for row in grid])
        distributions[case] = {
            "min": float(sample.min()), "median": float(sample.median()), "max": float(sample.max()),
            "positive_count": int(sample.gt(0).sum()), "positive_pct": 100 * float(sample.gt(0).mean()),
        }
        result, _ = _run(
            panel, funding, spec, costs, era.start, era.end, work,
            strategy=REFERENCE.strategy(), engine_type=DelayedEngine,
        )
        stressed = _metrics(result, capital)
        delayed[case] = {
            "normal": reference[case], "plus_one_bar": stressed,
            "sharpe_delta": stressed["sharpe"] - reference[case]["sharpe"],
            "return_delta_pp": stressed["return_pct"] - reference[case]["return_pct"],
        }
    return {"grid": grid, "distribution": distributions, "delay": delayed}


def _leave_one_out(panel, funding, spec, era, work, reference_eval):
    runs = []
    for symbol in sorted(panel):
        subset = {key: frame for key, frame in panel.items() if key != symbol}
        rates = {key: funding[key] for key in subset}
        strategy = REFERENCE.strategy()
        result, engine = _run(subset, rates, spec, spec["costs"], era.start, era.end, work, strategy=strategy)
        audit = attribute_engine_run(result, engine, subset, rates, spec, spec["costs"], era.start)
        runs.append({
            "excluded_symbol": symbol, "original_net_contribution_usd": reference_eval.contribution[symbol],
            **audit.summary(era.start, era.end),
        })
    largest = max(runs, key=lambda row: row["original_net_contribution_usd"])
    weakest = min(runs, key=lambda row: row["sharpe"])
    return {
        "full_sharpe": reference_eval.summary(era.start, era.end)["sharpe"],
        "positive_sharpe_count": sum(row["sharpe"] > 0 for row in runs),
        "largest_net_contributor_excluded": largest,
        "weakest_sharpe_exclusion": weakest,
        "exclusions": runs,
    }


def _mode_a_replay(panel, funding, spec, costs, era, work, rules, capital, *, use_l2, historical):
    risk = spec["risk"].model_copy(update={"initial_capital_usd": capital, "min_order_notional_usd": 0})
    broker = SmallCapitalBroker(
        costs, rules, dynamic=MODE_A.dynamic, use_l2=use_l2, allow_unknown_rules=historical,
    )
    result, engine = _run(
        panel, funding, spec, costs, era.start, era.end, work,
        strategy=REFERENCE.strategy(), risk=risk, broker=broker,
    )
    return result, engine, broker, {**spec, "risk": risk}


def _small_capital(panel, funding, spec, era, windows, work, rules, floating_1x):
    historical = era.venue != "bingx"
    missing = sorted(set(panel) - rules.keys())
    if missing and not historical:
        raise ValueError(f"QC-017 BingX snapshot missing market rules for {missing}")
    capital = spec["risk"].initial_capital_usd
    costs = _cost_cases(spec)["taker_2x"]
    floating_2x, _ = _run(
        panel, funding, spec, costs, era.start, era.end, work, strategy=REFERENCE.strategy(),
    )
    baselines = {
        "bingx_l2": _daily_equity(floating_1x, capital)[1],
        "taker_2x": _daily_equity(floating_2x, capital)[1],
    }
    cases = {"taker_2x": (costs, False)}
    if not historical:
        cases = {"bingx_l2": (spec["costs"], True), **cases}
    rows = {}
    for account_size in CAPITALS:
        rows[str(account_size)] = {}
        for case, (fees, use_l2) in cases.items():
            result, engine, broker, model = _mode_a_replay(
                panel, funding, spec, fees, era, work, rules, account_size, use_l2=use_l2, historical=historical,
            )
            summary = _execution_metrics(result, broker, account_size, baselines[case])
            summary["net_pnl_usd"] = result.final_equity_usd - account_size
            if historical:
                evaluated = attribute_engine_run(result, engine, panel, funding, model, fees, era.start)
                summary["2022 Nuclear Bear"] = evaluated.summary(*windows[BEAR])
            rows[str(account_size)][case] = summary
    return {
        "mode": MODE_A.name,
        "symbols_without_bingx_rules": missing,
        "order_minimum_usd": {symbol: symbol_min_usd(rules[symbol]) for symbol in panel if symbol in rules},
        "account_cases": rows,
    }


def _study_era(data_dir: Path, era: Era, windows, symbols, frozen, spec, rules) -> dict:
    panel, funding, coverage = _load_era(data_dir, era, symbols)
    with TemporaryDirectory() as directory:
        work = Path(directory)
        comparison, audited, reference_eval = _mechanism(panel, funding, frozen, spec, era, windows, work)
        plateau = _plateau(panel, funding, spec, era, work, comparison["S2-D"]["Full"])
        wick = _wick_audit(audited, panel, spec["risk"].initial_capital_usd)
        small = _small_capital(panel, funding, spec, era, windows, work, rules, audited)
        leaveout = _leave_one_out(panel, funding, spec, era, work, reference_eval)
    return {
        "venue": era.venue, "window_utc": [era.start.isoformat(), era.end.isoformat()],
        "symbols": list(symbols), "coverage": coverage,
        "mechanism": comparison, "plateau": plateau, "wick": wick,
        "small_capital": small, "robustness": leaveout,
    }


def _aggregate_wicks(eras) -> dict:
    rows = [era["wick"] for era in eras.values()]
    margins = [row["min_margin_ratio"] for row in rows if row["min_margin_ratio"] is not None]
    drawdowns = [row["worst_intraday_dd_pct"] for row in rows if row["worst_intraday_dd_pct"] is not None]
    return {
        "maintenance_margin_ratio": 0.02, "min_margin_ratio": min(margins, default=None),
        "worst_intraday_dd_pct": max(drawdowns, default=None),
        **{key: sum(row[key] for row in rows)
           for key in ("audited_position_bars", "missing_position_bars", "simulated_liquidation_count")},
    }


def run_study_s2d(workspace_root: Path = Path(".")) -> dict:
    """Use only historically bounded local caches and a previously captured L2 snapshot."""
    frozen, historical = _registered_config(
        workspace_root / "configs/universe.yaml", workspace_root / "configs/research_freeze.yaml",
    )
    spec = _study_spec(frozen)
    configuration = tier_configuration(spec)
    data = workspace_root / "data"
    reports = workspace_root / "reports"
    microstructure = json.loads((reports / MICROSTRUCTURE_FILE).read_text(encoding="utf-8"))
    rules = microstructure["symbols"]
    eras = {}
    print("QC-017 replaying Era A and Era B independently", flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        tasks = {
            "A": pool.submit(_study_era, data, ERA_A, {"Full": (ERA_A.start, ERA_A.end)},
                             tuple(frozen["symbols"]), frozen, spec, rules),
            "B": pool.submit(_study_era, data, ERA_B, {name: HIST_WINDOWS[name] for name in ("Full", BEAR, CHOP)},
                             historical, frozen, spec, rules),
        }
        for name, task in tasks.items():
            eras[name] = task.result()
            print(f"QC-017 Era {name} complete", flush=True)
    report = {
        "study": "QC-017", "frozen_1a_fingerprint": FINGERPRINT,
        "s2d_fingerprint": configuration_hash(configuration), "s2d_configuration": configuration,
        "bingx_cutoff_utc": BINGX_CUTOFF.isoformat(),
        "l2_snapshot_utc": microstructure.get("captured_at_utc"),
        "methodology": {
            "funding": "QC-015 scope. Era A uses cached Binance proxy settlements, Era B historical Binance "
                       "settlements. Missing rates have zero cashflow and are separately counted.",
            "shrinkage": "Grid values weight the full sample covariance. Existing strategy parameter shrinkage "
                         "weights the diagonal, so reference 0.70 sample corresponds to 0.30 diagonal.",
            "signals": "Scalar = scaled gross target / original 1A gross target at nonzero decisions. Regime "
                       "buckets use original absolute net/gross (hedged ≤25%, directional ≥75%). Caps also "
                       "affect the scalar. Portfolio exposures use held bar-close weights.",
            "delay": "Regular trades execute one extra 4H bar late. Risk exits retain their original timing.",
            "wick": "Taker 1x. Simultaneously mark post-open longs to their lows and shorts to their highs, against "
                    "a 2% maintenance threshold. Independent era peaks, no cross-era path or liquidation simulation.",
            "small_capital": "Mode A uses the greater of $7 and 110% of venue effective order minimum. Era A L2 "
                             "uses one captured five-level BingX snapshot for spread and depth throughout the "
                             "replay. Historical 2x uses fixed execution costs and current BingX steps for matching "
                             "contracts, with a $7 floor and floating sizes for others. Tracking uses a $1,000 "
                             "floating S2-D baseline at the same cost tier (fixed 1x costs for the L2 comparison).",
            "leaveout": "Rerun every one-symbol exclusion at taker 1x, recomputing 1A targets and covariance.",
        },
        "eras": eras, "wick_combined": _aggregate_wicks(eras),
    }
    _json_file(reports / "study_s2d.json", report)
    (reports / "study_s2d.md").write_text(render_report(report), encoding="utf-8")
    return report


def render_report(report: dict) -> str:
    lines = ["# QC-017 S2-D offline audit", "", f"BingX cutoff {report['bingx_cutoff_utc']}",
             f"Frozen 1A fingerprint `{report['frozen_1a_fingerprint']}`",
             f"Tested S2-D fingerprint `{report['s2d_fingerprint']}`",
             f"Captured BingX L2 timestamp {report['l2_snapshot_utc']}", ""]
    lines.extend("- " + statement for statement in report["methodology"].values())
    for name, era in report["eras"].items():
        first, last = era["window_utc"]
        lines.extend(["", f"## Era {name} · {era['venue']}", "", f"{first} to {last}", ""])
        lines.extend(_table(
            ["Window", "Model", "Return %", "Sharpe", "MaxDD %", "Target scalar", "Held gross %", "Held net %",
             "Held abs net %", "Turnover x", "Ex-best 10 Sharpe", "Held funding obs/fallback"],
            [[window, model, row["return_pct"], row["sharpe"], row["max_drawdown_pct"], row["mean_target_scalar"],
              row["mean_gross_pct"], row["mean_net_pct"], row["mean_absolute_net_pct"], row["ann_turnover_x"],
              row["sharpe_excluding_best_10_days"], f"{row['observed_held_settlements']}/{row['fallback_held_settlements']}"]
             for model, windows in era["mechanism"].items() for window, row in windows.items()],
        ))
        lines.extend(["", "### S2-D target scaling by direction balance", ""])
        lines.extend(_table(
            ["Window", "Balance", "Decisions", "Mean scalar", "Raw gross %", "Scaled gross %",
             "Raw absolute net %", "Scaled absolute net %"],
            [[window, group, row["active_decisions"], row["mean_scalar"], row["raw_gross_pct"],
              row["scaled_gross_pct"], row["raw_absolute_net_pct"], row["scaled_absolute_net_pct"]]
             for window, metrics in era["mechanism"]["S2-D"].items()
             for group, row in metrics["target_decisions"].items() if group != "all"],
        ))
        lines.extend(["", "### 27-point plateau and one-bar delay", ""])
        lines.extend(_table(
            ["Cost", "Min Sharpe", "Median", "Max", "Positive %", "Normal return %", "+4h return %",
             "Normal Sharpe", "+4h Sharpe"],
            [[case, row["min"], row["median"], row["max"], row["positive_pct"],
              era["plateau"]["delay"][case]["normal"]["return_pct"],
              era["plateau"]["delay"][case]["plus_one_bar"]["return_pct"],
              era["plateau"]["delay"][case]["normal"]["sharpe"],
              era["plateau"]["delay"][case]["plus_one_bar"]["sharpe"]]
             for case, row in era["plateau"]["distribution"].items()],
        ))
        lines.extend([""] + _table(
            ["Target annual vol", "Covariance bars", "Full covariance weight", "1x Sharpe", "2x Sharpe"],
            [[row["target_portfolio_ann_vol"], row["cov_window"], row["shrinkage_sample_weight"],
              row["taker_1x"]["sharpe"], row["taker_2x"]["sharpe"]] for row in era["plateau"]["grid"]],
        ))
        lines.extend(["", "### Mode A small-capital replay", ""])
        lines.extend(_table(
            ["Capital", "Cost", "Full return %", "Net PnL $", "Full Sharpe", "Ann. tracking error %", "Skipped %",
             "Step skips", "Depth skips", "2022 return %", "2022 Sharpe"],
            [[capital, case, row["return_pct"], row["net_pnl_usd"], row["sharpe"], row["tracking_error_pct_annual"],
              row["total_skipped_pct"], row["venue_or_step_rejections"], row["l2_depth_rejections"],
              row.get(BEAR, {}).get("return_pct"), row.get(BEAR, {}).get("sharpe")]
             for capital, cases in era["small_capital"]["account_cases"].items() for case, row in cases.items()],
        ))
        lines.extend(["", "### Full-universe robustness", ""])
        lines.extend(_table(
            ["Excluded", "Original contribution $", "Return %", "Sharpe", "Ex-best 10 Sharpe"],
            [[row["excluded_symbol"], row["original_net_contribution_usd"], row["return_pct"], row["sharpe"],
              row["sharpe_excluding_best_10_days"]] for row in era["robustness"]["exclusions"]],
        ))
    lines.extend(["", "## Intrabar wick and 2% margin", ""])
    lines.extend(_table(
        ["Scope", "Position bars", "Missing bars", "Events", "Minimum margin %", "Worst intrabar DD %"],
        [[scope, row["audited_position_bars"], row["missing_position_bars"], row["simulated_liquidation_count"],
          None if row["min_margin_ratio"] is None else 100 * row["min_margin_ratio"], row["worst_intraday_dd_pct"]]
         for scope, row in (("A", report["eras"]["A"]["wick"]), ("B", report["eras"]["B"]["wick"]),
                            ("Combined", report["wick_combined"]))],
    ))
    return "\n".join(lines) + "\n"


def main() -> None:
    report = run_study_s2d()
    print("QC-017 reports/study_s2d.md and reports/study_s2d.json")
    print("S2-D fingerprint", report["s2d_fingerprint"])


if __name__ == "__main__":
    main()
