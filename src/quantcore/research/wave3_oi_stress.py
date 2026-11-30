"""QC-030 offline robustness checks for the frozen Wave 3 OI integrations."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from quantcore.data.derivatives_feed import BAR, CUTOFF, START, guard_frame
from quantcore.research.live_readiness_1a import _daily_equity, _run, _table
from quantcore.research.validate_1a import _costs, _performance, frozen_specs
from quantcore.research.wave3_oi_basis import COST_BPS, DerivativeStrategy, feature_frame, signals
from quantcore.research.wave3_oi_fullhist import (
    BASE, BRAKE, CACHE, CANDIDATE, FULL_START, LAST_BAR, OI_Z_WINDOW, SUBWINDOWS, BlendedS2D,
    OIBrake, coverage_info, fetch_oi, guard_replay_window, load_existing, windows,
)
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy

BLEND = "BLEND-85-15"
BLEND_WEIGHTS = (0.90, 0.85, 0.80, 0.75)
BRAKE_GRID = tuple(product((1.5, 2.0, 2.5), (0.10, 0.15, 0.20)))
PRIMARY = (BLEND, BRAKE)
MIN_LOO_SHARPE = 11
MIN_PLATEAU_PASS = 0.75
MIN_DELAY_SHARPE = 0.05
SEVERE_SHARPE_DROP = -0.20
SEVERE_MAXDD_RISE = 3.0
EPS = 1e-9


def blend_name(fast_share):
    fast = round(100 * fast_share)
    return f"BLEND-{fast}-{100 - fast}"


def brake_name(z, funding):
    return f"OI-BRAKE-z{z:.1f}-funding{funding:.0%}"


def lag_oi(features):
    """Hold back only OI by one chronological 4H bar, leaving funding and basis unchanged."""
    index = features.index
    if not isinstance(index, pd.DatetimeIndex) or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("QC-030 requires a unique chronological 4H feature index")
    shifted = features.copy()
    prior_oi = features[["open_interest", "oi_change"]].reindex(index - BAR)
    shifted[["open_interest", "oi_change"]] = prior_oi.set_axis(index)
    return shifted


def brake_flags(features, z_cut, annual_rate_cut):
    oi = features["open_interest"]
    prior = oi.shift(1).rolling(OI_Z_WINDOW, min_periods=OI_Z_WINDOW)
    sigma = prior.std()
    z = (oi - prior.mean()) / sigma.where(sigma > 0)
    annual_rate = features["funding_24h"] * (3 * 365)
    return pd.DataFrame({
        "long": (z > z_cut) & (annual_rate >= annual_rate_cut),
        "short": (z > z_cut) & (annual_rate <= -annual_rate_cut),
    }, index=features.index)


def prepare(frames, symbols, end):
    for sources in frames.values():
        for frame in sources.values():
            if frame is not None:
                guard_frame(frame)
    prices, funding, features = {}, {}, {}
    for symbol in symbols:
        spot, perp, rates, oi = (frames[kind].get(symbol) for kind in ("spot", "perp", "funding", "oi"))
        if any(frame is None or frame.empty for frame in (spot, perp, rates, oi)):
            raise ValueError(f"Required derivatives cache is incomplete for {symbol}")
        perp = guard_frame(perp)
        if perp["timestamp"].gt(LAST_BAR).any():
            raise ValueError(f"Cached perpetual bar crosses the frozen close boundary for {symbol}")
        prices[symbol] = perp.loc[perp["timestamp"] <= end]
        rates = guard_frame(rates)
        funding[symbol] = rates.loc[rates["timestamp"].eq(rates["timestamp"].dt.floor("8h"))]
        features[symbol] = feature_frame(spot, perp, rates, oi, START, end)
    return prices, funding, features


def aligned_delta(reference, variant):
    ds = variant["sharpe"] - reference["sharpe"]
    dd = variant["max_drawdown_pct"] - reference["max_drawdown_pct"]
    return {
        "sharpe_delta": ds, "maxdd_delta_pp": dd,
        "return_delta_pp": variant["return_pct"] - reference["return_pct"],
        "sharpe_improved": ds > EPS, "maxdd_nonworse": dd <= EPS,
        "joint_nonworse_dd": ds > EPS and dd <= EPS,
        "joint_lower_dd": ds > EPS and dd < -EPS,
        "either_improved": ds > EPS or dd < -EPS,
        "severe": ds < SEVERE_SHARPE_DROP - EPS or dd > SEVERE_MAXDD_RISE + EPS,
    }


def snapshot_metrics(result, initial, spans):
    equity, returns = _daily_equity(result, initial)
    return {
        name: _performance(
            returns.loc[begin:end], equity.loc[begin:end],
            float(before.iloc[-1]) if (before := equity.loc[equity.index < begin]).size else initial,
        )
        for name, (begin, end) in spans.items()
    }


def evaluate(prices, funding, spec, model, cost, start, end, work, spans):
    # Identical fast-side account configuration, venue assumptions, calendar and engine to QC-029.
    risk = spec["risk"].model_copy(update={
        "max_single_asset_weight": 0.30, "max_gross_exposure": 1.20, "rebalance_every_n_bars": 6,
    })
    result, _ = _run(prices, funding, spec, cost, start, end, work, strategy=model, risk=risk)
    return snapshot_metrics(result, risk.initial_capital_usd, spans)


def summarize_model(segmented, loo, plateau, delayed, expected_regimes, expected_loo):
    regime_rows = [segmented[n] for n in expected_regimes if n in segmented]
    wins = sum(row["either_improved"] and not row["severe"] for row in regime_rows)
    sharpes = sum(row["sharpe_improved"] for row in loo.values())
    drawdowns = sum(row["maxdd_nonworse"] for row in loo.values())
    joint = sum(row["joint_nonworse_dd"] for row in loo.values())
    plateau_wins = sum(row["comparison"]["joint_nonworse_dd"] for row in plateau.values())
    rate = plateau_wins / len(plateau)
    gates = {
        "regimes": len(regime_rows) == len(expected_regimes) and wins >= 2 and not any(r["severe"] for r in regime_rows),
        "loo": len(loo) == expected_loo and sharpes >= min(MIN_LOO_SHARPE, expected_loo) and drawdowns == expected_loo,
        "plateau": rate >= MIN_PLATEAU_PASS,
        "delay": delayed["sharpe_delta"] >= MIN_DELAY_SHARPE - EPS,
    }
    return {
        "verdict": "PASS" if all(gates.values()) else "FAIL", "gates": gates,
        "regime_wins": wins, "severe_regimes": [n for n in expected_regimes if n in segmented and segmented[n]["severe"]],
        "loo_sharpe_improvements": sharpes, "loo_maxdd_nonworse": drawdowns, "loo_joint_passes": joint,
        "loo_count": len(loo), "plateau_wins": plateau_wins, "plateau_count": len(plateau),
        "plateau_pass_rate": rate, "delay_sharpe_delta": delayed["sharpe_delta"],
        "delayed_maxdd_delta_pp": delayed["maxdd_delta_pp"],
    }


def restrict(table, symbols):
    return {s: table[s] for s in symbols}


def study(frames, spec, start, end, work):
    guard_replay_window(start, end)
    symbols = tuple(spec["symbols"])
    full, rates, features = prepare(frames, symbols, end)
    choices = {s: signals(f) for s, f in features.items()}
    late = {s: lag_oi(f) for s, f in features.items()}
    late_choices = {s: signals(f) for s, f in late.items()}
    full_flags = {
        (z, threshold): {s: brake_flags(f, z, threshold) for s, f in features.items()}
        for z, threshold in BRAKE_GRID
    }
    late_flags = {s: brake_flags(f, 2.0, 0.15) for s, f in late.items()}
    nominal = spec["costs"].model_copy(update={
        "taker_fee": 0.0005, "slippage_bps": COST_BPS, "cost_multiplier": 1.0,
        "funding_rate_8h_default": 0.0,
    })
    spans = windows(start, end)
    records, results = [], {}

    for tier, cost in _costs(nominal).items():
        if tier == "maker_reference":
            continue

        def replay_case(model, name, *, scenario, subset=symbols, excluded=None, split=spans, parameters=None):
            metrics = evaluate(restrict(full, subset), restrict(rates, subset), spec, model, cost, start, end, work, split)
            records.append({
                "study": "QC-030", "split": "is_wave3_qc030", "cost_tier": tier, "scenario": scenario,
                "model": name, "excluded_symbol": excluded, "symbols": list(subset),
                "start_utc": start.isoformat(), "end_utc": end.isoformat(),
                "parameters": parameters or {}, "metrics": metrics,
            })
            return metrics

        def blend(weights, inputs):
            return BlendedS2D(blend_name(weights), weights, DerivativeStrategy(CANDIDATE, inputs))

        print(f"QC-030 {tier} regimes and plateau", flush=True)
        baseline = replay_case(CovVolTargetTSMOMStrategy(), BASE, scenario="full")
        plateau = {"blend": {}, "brake": {}}
        segmented = {BASE: {"metrics": baseline}}
        for share in BLEND_WEIGHTS:
            name = blend_name(share)
            result = replay_case(blend(share, choices), name, scenario="blend_plateau",
                                 parameters={"s2d_share": share})
            plateau["blend"][name] = {"metrics": result["全期"],
                                      "comparison": aligned_delta(baseline["全期"], result["全期"])}
            if share in (0.85, 0.80):
                segmented[name] = {"metrics": result,
                                   "comparisons": {w: aligned_delta(baseline[w], m) for w, m in result.items()}}
        for z, threshold in BRAKE_GRID:
            name = brake_name(z, threshold)
            result = replay_case(OIBrake(full_flags[z, threshold]), name, scenario="brake_plateau",
                                 parameters={"z_cut": z, "annual_funding_cut": threshold, "position_scale": 0.5})
            plateau["brake"][name] = {"metrics": result["全期"],
                                      "comparison": aligned_delta(baseline["全期"], result["全期"])}
            if (z, threshold) == (2.0, 0.15):
                segmented[BRAKE] = {"metrics": result,
                                    "comparisons": {w: aligned_delta(baseline[w], m) for w, m in result.items()}}

        full_span = {"全期": spans["全期"]}
        delay = {}
        for name, delayed_model in (
            (BLEND, blend(0.85, late_choices)), (BRAKE, OIBrake(late_flags)),
        ):
            result = replay_case(delayed_model, name, scenario="oi_delay_4h", split=full_span,
                                 parameters={"oi_lag_bars": 1})["全期"]
            delay[name] = {
                "metrics": result, "comparison": aligned_delta(baseline["全期"], result),
                "relative_to_undelayed": aligned_delta(segmented[name]["metrics"]["全期"], result),
            }

        loo = {name: {} for name in PRIMARY}
        print(f"QC-030 {tier} matched leave-one-out", flush=True)
        for index, removed in enumerate(symbols, 1):
            others = tuple(s for s in symbols if s != removed)
            ref = replay_case(CovVolTargetTSMOMStrategy(), BASE, scenario="leave_one_out",
                              subset=others, excluded=removed, split=full_span)["全期"]
            for name, model in (
                (BLEND, blend(0.85, restrict(choices, others))),
                (BRAKE, OIBrake(restrict(full_flags[2.0, 0.15], others))),
            ):
                candidate = replay_case(model, name, scenario="leave_one_out",
                                         subset=others, excluded=removed, split=full_span)["全期"]
                loo[name][removed] = {"baseline": ref, "candidate": candidate,
                                      "comparison": aligned_delta(ref, candidate)}
            if index % 4 == 0 or index == len(symbols):
                print(f"QC-030 {tier} leave-one-out {index}/{len(symbols)}", flush=True)
        results[tier] = {"segmented": segmented, "plateau": plateau, "delayed": delay, "leave_one_out": loo}

    stress = results["taker_2x"]
    grades = {
        name: summarize_model(
            stress["segmented"][name]["comparisons"],
            {s: item["comparison"] for s, item in stress["leave_one_out"][name].items()},
            stress["plateau"][family], stress["delayed"][name]["comparison"],
            tuple(SUBWINDOWS), len(symbols),
        )
        for name, family in ((BLEND, "blend"), (BRAKE, "brake"))
    }
    return {
        "study": "QC-030", "hard_cutoff_utc": CUTOFF.isoformat(), "last_bar_open_utc": end.isoformat(),
        "start_utc": start.isoformat(), "input_cache": str(CACHE),
        "coverage": coverage_info(features, frames["oi"], start, end),
        "models": results, "trial_records": records, "scorecard": grades,
        "verdict": "PASS" if any(row["verdict"] == "PASS" for row in grades.values()) else "FAIL",
        "method": {
            "cost_1x_fee_bps": 5, "cost_1x_l2_bps": COST_BPS,
            "severe_sharpe_delta_below": SEVERE_SHARPE_DROP, "severe_maxdd_delta_pp_above": SEVERE_MAXDD_RISE,
            "min_loo_sharpe_passes": MIN_LOO_SHARPE, "loo_maxdd_requires_all": True,
            "min_plateau_fraction": MIN_PLATEAU_PASS, "min_delay_sharpe_delta": MIN_DELAY_SHARPE,
        },
    }


def render(report):
    lines = [
        "# QC-030 · OI 集成反过拟合体检", "",
        f"样本起点 {report['start_utc']}，末根开盘 {report['last_bar_open_utc']}。硬截止 {report['hard_cutoff_utc']}。",
        "只读复用 QC-029 衍生品缓存。沿用 Binance 永续价格、8H 已结算资金费及 BingX Taker 5 bps + 1.14 bps 冲击。"
        "2× 同时翻倍。分段取同一次回放的连续权益。", "",
        "留一币时，候选和 S2-D 都剔除同一币。报告列严格 12/12 双指标数，裁决采用工单的 ≥11/12 Sharpe 改善，"
        "且 12/12 最大回撤不增。高原通过点须 Sharpe 提高且最大回撤不增。", "",
        "分段至少两段提高 Sharpe 或降低回撤；任何周期 Sharpe 下降超过 0.20 或最大回撤增加超过 3 个百分点，"
        "计为严重退步。+4h 延迟只后移 OI 及 OI 变化率，保留当时已知的基差、价格和结算费率。", "",
    ]
    for tier, results in report["models"].items():
        lines.extend(["", f"## {tier}", "", "### 分段对照", ""])
        lines.extend(_table(["方案", "周期", "收益 %", "Sharpe", "MaxDD %", "ΔSharpe", "ΔMaxDD pp"], [
            [name, win, m["return_pct"], m["sharpe"], m["max_drawdown_pct"], d.get("sharpe_delta"),
             d.get("maxdd_delta_pp")]
            for name, variants in results["segmented"].items() for win, m in variants["metrics"].items()
            for d in [variants.get("comparisons", {}).get(win, {})]
        ]))
        lines.extend(["", "### 留一币", ""])
        lines.extend(_table(["方案", "剔除", "基线 Sharpe", "方案 Sharpe", "基线回撤 %", "方案回撤 %", "双指标"], [
            [name, symbol, item["baseline"]["sharpe"], item["candidate"]["sharpe"],
             item["baseline"]["max_drawdown_pct"], item["candidate"]["max_drawdown_pct"],
             item["comparison"]["joint_nonworse_dd"]]
            for name, rows in results["leave_one_out"].items() for symbol, item in rows.items()
        ]))
        lines.extend(["", "### 高原与延迟", ""])
        lines.extend(_table(["方案", "范围", "收益 %", "Sharpe", "MaxDD %", "ΔSharpe", "ΔMaxDD pp", "双指标"], [
            [name, kind, m["return_pct"], m["sharpe"], m["max_drawdown_pct"], d["sharpe_delta"],
             d["maxdd_delta_pp"], d["joint_nonworse_dd"]]
            for kind, rows in (*results["plateau"].items(), ("OI +4h", results["delayed"]))
            for name, row in rows.items() for m, d in [(row["metrics"], row["comparison"])]
        ]))
    lines.extend(["", "## 2× 裁决", ""])
    lines.extend(_table(["候选", "分段改善", "LOO Sharpe", "LOO 回撤不增", "LOO 双过", "高原",
                         "+4h ΔSharpe", "裁决"], [
        [name, f"{row['regime_wins']}/3", f"{row['loo_sharpe_improvements']}/{row['loo_count']}",
         f"{row['loo_maxdd_nonworse']}/{row['loo_count']}", f"{row['loo_joint_passes']}/{row['loo_count']}",
         f"{row['plateau_wins']}/{row['plateau_count']}",
         row["delay_sharpe_delta"], row["verdict"]]
        for name, row in report["scorecard"].items()
    ]))
    lines.extend(["", f"**{report['verdict']}**", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", choices=range(1, 13), type=int, default=12)
    args = parser.parse_args()
    paths = [Path("reports/wave3_oi_stress.json"), Path("reports/wave3_oi_stress.md")]
    if any(path.exists() for path in paths):
        parser.error("QC-030 report already exists")
    spec = frozen_specs(Path("configs/universe.yaml"))[0]["tsmom_multispeed"]
    oi, counts = fetch_oi(CACHE, spec["symbols"], args.workers, download=False)
    if any(row.get("uncached") or row.get("request_failed") for row in counts.values()):
        raise ValueError("QC-030 requires the complete QC-029 monthly cache")
    frames = load_existing(CACHE, spec["symbols"])
    frames["oi"] = oi
    with TemporaryDirectory() as temp:
        report = study(frames, spec, FULL_START, LAST_BAR, Path(temp))
    report["cache_partitions"] = counts
    content = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", render(report))
    for path, text in zip(paths, content, strict=True):
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)
    print("QC-030 finished", flush=True)


if __name__ == "__main__":
    main()
