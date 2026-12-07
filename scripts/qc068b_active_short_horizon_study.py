#!/usr/bin/env python3
"""QC-068b. Offline 4H signal replay on the authorized core IS window."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

import qc057_live_utilization_and_maker_study as physical
import qc059_orthogonal_sleeve_sprint as qc
import qc061_wide_universe_x1_study as wide
from quantcore.engine.runner import PortfolioEngine

ROOT = Path(__file__).resolve().parents[1]
START, END, GRID, DAILY = qc.START, qc.END, qc.GRID, qc.DAILY
REPORT = "qc068b_active_short_horizon_study"
CAPITALS = (300, 1000)
BASE = "S2D_BASE"
EPS = 1e-12
ASSETS = {"BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "LINK", "SUI", "LTC", "TRX"}


@dataclass(frozen=True)
class Variant:
    name: str
    family: str
    gross: float
    deadband: float
    window: int = 0
    exit_window: int = 0
    atr_stop: float = 0.


VARIANTS = (
    Variant("BRK_20_10_G120", "channel", 1.2, .06, 20, 10),
    Variant("BRK_42_21_G120", "channel", 1.2, .06, 42, 21),
    Variant("BRK_42_21_G160", "channel", 1.6, .06, 42, 21),
    Variant("BRK_VOL_EXP", "volume", 1.2, .06, 24, atr_stop=2.5),
    Variant("FUND_SQUEEZE", "funding", 1., 0., atr_stop=2.5),
    Variant("SPIKE_REV_4H", "spike", 1., 0., atr_stop=2.),
    Variant("FAST_CS_3D_24H", "strength", 1.2, .06, 18),
    Variant("FAST_CS_7D_24H", "strength", 1.2, .06, 42),
)


def prior_roll(series, length, method):
    return getattr(series.shift(1).rolling(length), method)()


def zscore(current, length=84):
    mean = prior_roll(current, length, "mean")
    sd = prior_roll(current, length, "std")
    return (current - mean) / sd.where(sd > EPS)


def observed_funding(rates, symbol, index):
    # A settlement at the open of an 8H slot is observable by the close
    # of that slot's first 4H candle, including the bounded SUI supplement.
    aligned = pd.Series(
        [rates[i].get(symbol, np.nan) for i in range(0, len(index), 2)], index=index[::2],
        dtype=float,
    )
    prior = aligned.shift(1).rolling(90, min_periods=90)
    return aligned.reindex(index), prior.quantile(.95).reindex(index), prior.quantile(.05).reindex(index)


def features(frame, rates, symbol, index=GRID):
    bars = frame.set_index("timestamp").reindex(index)
    high, low, close = bars.high, bars.low, bars.close
    previous = close.shift()
    tr = pd.concat([high-low, (high-previous).abs(), (low-previous).abs()], axis=1).max(axis=1)
    atr = prior_roll(tr, 14, "mean")
    log_close = np.log(close)
    ret1 = log_close.diff()
    ret3 = log_close.diff(3)
    ret6 = log_close.diff(6)
    vol = prior_roll(ret1, 84, "std")
    fee, q95, q05 = observed_funding(rates, symbol, index)
    turnover = close * bars.volume
    spike1 = ret1 / vol.where(vol > EPS)
    spike3 = ret3 / (vol.where(vol > EPS) * math.sqrt(3))
    out = {
        "open": bars.open, "high": high, "low": low, "close": close,
        "atr": atr, "vol": vol, "turnover": turnover,
        "volume_mean": prior_roll(turnover, 24, "mean"),
        "z24": zscore(ret6), "fee": fee, "q95": q95, "q05": q05,
        "spike1": spike1, "spike3": spike3,
    }
    for n in (10, 20, 21, 24, 42):
        out[f"high{n}"] = prior_roll(high, n, "max")
        out[f"low{n}"] = prior_roll(low, n, "min")
    for n in (18, 42):
        out[f"momentum{n}"] = log_close.diff(n) / (vol.where(vol > EPS) * math.sqrt(n))
    return {key: values.to_numpy(dtype=float) for key, values in out.items()}


def invvol(names, inputs, i, gross, cap):
    """Redistribute unused capped weight only to the same eligible side."""
    remaining = sorted(names)
    weights = {}
    while remaining:
        inverse = {s: 1. / inputs[s]["vol"][i] for s in remaining}
        total = math.fsum(inverse.values())
        trial = {s: gross * inverse[s] / total for s in remaining}
        clipped = [s for s in remaining if trial[s] > cap]
        if not clipped:
            return weights | trial
        weights.update(dict.fromkeys(clipped, cap))
        gross -= cap * len(clipped)
        remaining = [s for s in remaining if s not in weights]
    return weights


def entry_signal(variant, feat, i):
    def value(key):
        return feat[key][i]

    if not (value("atr") > EPS and value("vol") > EPS):
        return None
    if variant.family in ("channel", "volume"):
        h, l, close = value(f"high{variant.window}"), value(f"low{variant.window}"), value("close")
        if variant.family == "volume" and not value("turnover") > 1.3 * value("volume_mean"):
            return None
        if close > h:
            return 1, (close - h) / value("atr")
        if close < l:
            return -1, (l - close) / value("atr")
        return None
    if variant.family == "funding":
        fee, z = value("fee"), value("z24")
        if fee > value("q95") and z > 1.5:
            return -1, z
        if fee < value("q05") and z < -1.5:
            return 1, -z
        return None
    spike = [x for x in (value("spike1"), value("spike3")) if np.isfinite(x)]
    if spike:
        shock = max(spike, key=abs)
        if abs(shock) > 2.5:
            return (-1 if shock > 0 else 1), abs(shock)
    return None


@dataclass
class ActiveLeg:
    side: int
    entered: int
    entry_price: float
    initial_atr: float
    extreme: float
    exit_requested: bool = False
    trailing_stop: float | None = None


def exit_signal(variant, leg, feat, i):
    if variant.family == "channel":
        close = feat["close"][i]
        return bool(
            close < feat[f"low{variant.exit_window}"][i] if leg.side > 0
            else close > feat[f"high{variant.exit_window}"][i]
        )
    if variant.family == "volume":
        # Test the stop anchored to the previous extreme before incorporating
        # this bar's high/low, so no intrabar path order is assumed.
        proposed = leg.extreme - leg.side * variant.atr_stop * feat["atr"][i]
        if leg.trailing_stop is not None:
            proposed = max(leg.trailing_stop, proposed) if leg.side > 0 else min(leg.trailing_stop, proposed)
        leg.trailing_stop = proposed
        stop = proposed
        hit = feat["low"][i] <= stop if leg.side > 0 else feat["high"][i] >= stop
        leg.extreme = max(leg.extreme, feat["high"][i]) if leg.side > 0 else min(leg.extreme, feat["low"][i])
        return bool(hit)
    stop = leg.entry_price - leg.side * variant.atr_stop * leg.initial_atr
    hit = feat["low"][i] <= stop if leg.side > 0 else feat["high"][i] >= stop
    return bool(hit or i - leg.entered >= 5)


class SignalBook:
    def __init__(self, variant, inputs, index=GRID):
        self.variant = variant
        self.inputs = inputs
        self.index = index
        self.legs = {}

    def after_close(self, i, positions, entered_prices):
        v = self.variant
        if v.family == "strength":
            if self.index[i].hour != 20:
                return None
            scores = {s: f[f"momentum{v.window}"][i] for s, f in self.inputs.items()}
            ranked = sorted((s for s, x in scores.items() if np.isfinite(x)), key=lambda s: (scores[s], s))
            if len(ranked) < 6:
                return {}
            longs, shorts = ranked[-3:], ranked[:3]
            return invvol(longs, self.inputs, i, .6, .45) | {
                s: -w for s, w in invvol(shorts, self.inputs, i, .6, .45).items()
            }

        removed = self.legs.keys() - positions.keys()
        for s in removed:
            del self.legs[s]
        for s, qty in positions.items():
            side = 1 if qty > 0 else -1
            if s not in self.legs or self.legs[s].side != side:
                entry = entered_prices[s]
                self.legs[s] = ActiveLeg(side, i, entry, float(self.inputs[s]["atr"][i]), entry)

        active = {}
        for s, leg in self.legs.items():
            leg.exit_requested = leg.exit_requested or exit_signal(v, leg, self.inputs[s], i)
            if not leg.exit_requested:
                active[s] = leg.side
        free = max(0, 4 - len(self.legs))
        signals = []
        if free:
            for s, feat in self.inputs.items():
                if s not in positions and (signal := entry_signal(v, feat, i)) is not None:
                    side, score = signal
                    signals.append((-score, s, side))
        fresh = {s: side for _, s, side in sorted(signals)[:free]}
        if not fresh and not removed and len(active) == len(self.legs):
            return None
        if v.family in ("funding", "spike"):
            # Event-driven sizing keeps the prescribed 25% per valid sleeve leg.
            return {s: .25 * side for s, side in (active | fresh).items()}
        return {
            s: magnitude * (active | fresh)[s]
            for s, magnitude in invvol(active.keys() | fresh.keys(), self.inputs, i, v.gross, .45).items()
        }

class FullExitRisk(qc.CausalRisk):
    """Use the existing reduce-only full-quantity path for explicit signal exits."""

    def evaluate(self, *, ledger, **kwargs):
        self.position_quantities = {s: p.qty for s, p in ledger.positions.items() if abs(p.qty) > EPS}
        return super().evaluate(ledger=ledger, **kwargs)

    def _build_orders(self, *, approved, current_weights, force_flatten, min_notional_by_symbol, **kwargs):
        exits = {}
        if not force_flatten:
            exits = {s: qty for s, qty in self.position_quantities.items()
                     if s in kwargs["prices"] and abs(approved.get(s, 0.)) <= EPS}
        ordinary = super()._build_orders(
            approved={s: w for s, w in approved.items() if s not in exits},
            current_weights=current_weights, force_flatten=force_flatten,
            min_notional_by_symbol=min_notional_by_symbol, **kwargs,
        )
        if not exits:
            return ordinary
        close_args = {**kwargs, "position_quantities": exits, "reason": "signal_flatten"}
        reductions = super()._build_orders(
            approved=dict.fromkeys(exits, 0.), current_weights=current_weights,
            force_flatten=True, min_notional_by_symbol=None, **close_args,
        )
        return [*reductions, *ordinary]


def replay(spec, config, market, lots, capital, name, *, variant=None, inputs=None, tape=None):
    opens, closes, rates, minimums = market
    base_risk = spec["risk"]
    if variant is None:
        gross, net, single, band = (
            base_risk.max_gross_exposure, base_risk.max_net_exposure,
            base_risk.max_single_asset_weight, .06,
        )
        if name != BASE:
            # A half sleeve with target gross <= 1.60 and a half frozen core
            # with target gross <= 1.20 may require up to 1.40.
            gross, net, single = max(gross, 1.4), max(net, 1.4), max(single, .45)
    else:
        gross, net, single, band = variant.gross, variant.gross, .45, variant.deadband
    cap = float(config["max_capital_usd"]) if capital == 300 else None
    trial = physical.Trial(name, capital, 2, name, band, capital_cap=cap)
    risk_config = base_risk.model_copy(update={
        "initial_capital_usd": capital, "min_order_notional_usd": 0.,
        "max_gross_exposure": gross, "max_net_exposure": net,
        "max_single_asset_weight": single, "rebalance_deadband_weight": band,
    })
    broker = physical.ReplayBroker(spec, trial, lots)
    signal_book = SignalBook(variant, inputs) if variant else None
    with TemporaryDirectory(prefix="qc068b-") as directory:
        work = Path(directory)
        engine = PortfolioEngine(run_id=name, strategy=qc.PrebuiltTargets(), risk_config=risk_config,
                                 broker=broker, workspace_root=work, is_swap=True)
        risk_type = qc.CausalRisk if name == BASE else FullExitRisk
        risk = risk_type(risk_config, work, trial, broker, float(config["min_capital_usd"]))
        engine.risk_manager = risk
        cumulative = np.empty(len(GRID), dtype=float)
        emitted = {}
        for i, t in enumerate(GRID):
            broker.minimums, broker.marks = minimums[i], opens[i]
            event = emitted.get(i) if signal_book else tape.get(i)
            risk.scheduled = event is not None
            if risk.scheduled:
                engine.pending_targets = event
            snapshot = engine.step_bar(bar_ts=t, open_prices=opens[i], close_prices=closes[i],
                                       causal_history={}, funding_rates=rates[i],
                                       min_notional_by_symbol=minimums[i])
            cumulative[i] = engine.ledger.total_funding_usd
            if signal_book and i + 1 < len(GRID):
                positions = snapshot.positions
                entry = {s: engine.ledger.positions[s].avg_entry_price for s in positions}
                next_targets = signal_book.after_close(i, positions, entry)
                if next_targets is not None:
                    # Explicit zeros keep all-flat events active in the runner.
                    emitted[i+1] = dict.fromkeys(inputs, 0.) | next_targets

    ledger = engine.ledger
    if len(ledger.snapshots) != len(GRID) or ledger.funding_estimated_settlements:
        raise ValueError(f"{name}: misaligned snapshot count or synthetic funding")
    segments, daily = qc.account_metrics(ledger, cumulative, capital)
    for key, (a, b) in qc.SEGMENTS.items():
        lo, hi = GRID.searchsorted([a, b])
        snaps = ledger.snapshots[lo:hi]
        fills = [f for f in ledger.fills if a <= f.timestamp < b]
        count = np.asarray([len(s.positions) for s in snaps])
        row = segments[key]
        row.update({
            "active_trade_days": len({f.timestamp.date() for f in fills}),
            "flat_bar_share": float(np.mean(count == 0)),
            "one_leg_bar_share": float(np.mean(count == 1)),
            "flat_or_one_leg_bar_share": float(np.mean(count <= 1)),
            "holding_day_share": float(np.mean((count.reshape(-1, 6) > 0).any(axis=1))),
            "fees_plus_slippage_usd": row["fees_usd"] + row["slippage_usd"],
            "end_equity_with_cost_addback_usd": row["end_equity_usd"] + row["fees_usd"] + row["slippage_usd"],
        })
        if row["trades"] != len(fills):
            raise ValueError(f"{name}: fill attribution mismatch")
        if not math.isclose(row["fees_usd"], .001 * math.fsum(f.fill_price * f.qty for f in fills),
                            abs_tol=1e-8, rel_tol=1e-9):
            raise ValueError(f"{name}: cost mismatch")
    if not math.isclose(float(capital * np.prod(1 + daily)), segments["FULL"]["end_equity_usd"],
                        rel_tol=1e-9):
        raise ValueError(f"{name}: daily capital compounding mismatch")
    row = {
        "segments": segments, "permanent_halt": risk.permanent_halt,
        "capital_floor_hit": risk.capital_floor_hit, "capital_sizing_cap_usd": cap,
        "cap_bars": risk.cap_bars, "physical_rejections": dict(broker.rejections),
        "observed_funding_settlements": ledger.funding_observed_settlements,
        "estimated_funding_settlements": ledger.funding_estimated_settlements,
        "target_events": len(emitted if signal_book else tape),
    }
    return row, daily, emitted


def qualifies(full, correlation):
    return (
        full["cagr"] > .20 and full["sharpe"] is not None and full["sharpe"] > 1.
        and correlation is not None and correlation < .5
    )


def compare(row, daily, anchor):
    corr = qc.correlation(daily, anchor)
    row["correlation_to_s2d_daily"] = corr
    row["qualifies_for_50_50"] = qualifies(row["segments"]["FULL"], corr)


def validate_baselines(results):
    reference = json.loads((ROOT / "reports/qc062_dvol_causal_attribution.json").read_text(encoding="utf-8"))
    sample = reference["sample"]
    if (pd.Timestamp(sample["first_open_utc"]), pd.Timestamp(sample["cutoff_exclusive_utc"])) != (START, END):
        raise ValueError("Frozen baseline source has a different date window")
    parity = {}
    for c, group in results.items():
        actual = group[BASE]["segments"]["FULL"]
        old = reference["runs"][str(c)]["BASE_A"]["metrics"]["FULL"]
        equity_error = actual["end_equity_usd"] - old["end_equity_usd"]
        fills_error = actual["trades"] - old["trades"]
        if abs(equity_error) > 1e-8 or fills_error:
            raise ValueError(f"QC-062 S2-D baseline parity failed for {c}: {equity_error}, {fills_error}")
        parity[c] = {"end_equity_error_usd": equity_error, "fill_count_delta": fills_error}
    return parity


def build():
    if len(GRID) != 6618 or len(DAILY) != 1103 or GRID[-1] + qc.BAR != END:
        raise ValueError("Unexpected IS grid")
    symbols, spec, fingerprint = wide.settings()
    if {s.split("/")[0] for s in symbols} != ASSETS or len(symbols) != 12:
        raise ValueError("Unexpected frozen universe")
    config = yaml.safe_load((ROOT / "configs/live_canary_s2d.yaml").read_text(encoding="utf-8"))
    rules, capture = physical.load_contract_rules(ROOT, symbols)
    lots = {s: physical.Lot.from_metadata(v) for s, v in rules.items()}
    candles, market, coverage = physical.load_market(
        ROOT, symbols, lots, Decimal(str(config["per_symbol_min_floor_usd"])),
        Decimal(str(config["venue_min_buffer"])),
    )
    qc.restore_real_funding(market, coverage)
    inputs = {s: features(candles[s], market[2], s) for s in symbols}
    physical.TAKER, physical.SLIP = 5., 1.14
    frozen = physical.compute_signals(spec["strategy"], candles, 6)
    anchor = {GRID.get_loc(t) + 1: w for t, w in frozen.items() if t + qc.BAR < END}
    results, daily_panel, combos, pbo = {}, {}, {}, {}
    for capital in CAPITALS:
        baseline, base_daily, _ = replay(spec, config, market, lots, capital, BASE, tape=anchor)
        baseline["correlation_to_s2d_daily"] = 1.
        results[capital] = {BASE: baseline}
        daily_panel[capital] = {BASE: base_daily}
        combos[capital] = {}
        for variant in VARIANTS:
            row, daily, tape = replay(spec, config, market, lots, capital, variant.name,
                                      variant=variant, inputs=inputs)
            compare(row, daily, base_daily)
            results[capital][variant.name] = row
            daily_panel[capital][variant.name] = daily
            if row["qualifies_for_50_50"]:
                combined, _ = qc.compose(anchor, tape, symbols, np.full(len(DAILY), .5))
                name = BASE + "|" + variant.name + "|50/50"
                combo, combo_daily, _ = replay(spec, config, market, lots, capital, name, tape=combined)
                compare(combo, combo_daily, base_daily)
                combos[capital][variant.name] = combo
                daily_panel[capital][name] = combo_daily
            print(f"{capital:4} {variant.name:20} {row['segments']['FULL']['cagr']:+.2%}", flush=True)
        pbo[capital] = qc.pbo({v.name: daily_panel[capital][v.name] for v in VARIANTS})
    return {
        "sample": {"start_inclusive": START.isoformat(), "end_exclusive": END.isoformat(),
                   "last_bar_open": GRID[-1].isoformat(), "bars": len(GRID), "days": len(DAILY)},
        "symbols": symbols, "s2d_strategy_fingerprint": fingerprint,
        "contract_rule_captured_utc": capture,
        "contract_rules": {s: {"quantity_step": str(l.step), "minimum_quantity": str(l.min_qty),
                               "minimum_notional_usd": str(l.min_cost)} for s, l in lots.items()},
        "data_coverage": coverage, "cost_per_side_bps": {"taker": 10., "slippage": 2.28},
        "variants": [vars(v) for v in VARIANTS], "anchor_parity_qc062": validate_baselines(results),
        "results": results, "combinations": combos, "cscv_pbo": pbo,
        "daily_returns_panel": {"dates": [x.date().isoformat() for x in DAILY],
                                "by_capital": {c: {k: v.tolist() for k, v in g.items()}
                                               for c, g in daily_panel.items()}},
    }


def self_check():
    index = GRID[:280]
    price = 100. + .1 * np.arange(len(index)) + np.sin(np.arange(len(index)) / 5)
    frame = pd.DataFrame({"timestamp": index, "open": price, "high": price+1, "low": price-1,
                          "close": price, "volume": np.full(len(index), 500.)})
    rates = [{"BTC": i / 1e6} if i % 2 == 0 else {} for i in range(len(index))]
    left = features(frame, rates, "BTC", index)
    split = 208
    changed = frame.copy()
    changed.loc[split:, ["open", "high", "low", "close", "volume"]] *= 10
    other_rates = rates[:split] + [{"BTC": .5} if i % 2 == 0 else {} for i in range(split, len(index))]
    right = features(changed, other_rates, "BTC", index)
    for key in left:
        np.testing.assert_array_equal(left[key][:split], right[key][:split])
    for key in ("atr", "vol", "high20", "low21", "volume_mean", "q95", "q05"):
        np.testing.assert_array_equal(left[key][split], right[key][split])
    assert np.isnan(left["q95"][178]) and np.isfinite(left["q95"][180]) and np.isnan(left["fee"][181])
    np.testing.assert_allclose(left["q95"][180], np.quantile(np.arange(0, 180, 2) / 1e6, .95))
    assert np.isnan(left["high20"][19]) and left["high20"][20] == frame.high[:20].max()
    leg = ActiveLeg(1, 0, 100., 1., 100.)
    sample = {"atr": [1.], "low": [98.], "high": [111.]}
    assert not exit_signal(VARIANTS[3], leg, sample, 0) and leg.extreme == 111.
    v = VARIANTS[5]
    leg = ActiveLeg(-1, 2, 100., 1., 100.)
    sample = {"high": [101.] * 8, "low": [99.] * 8}
    assert not exit_signal(v, leg, sample, 6) and exit_signal(v, leg, sample, 7)
    weights = invvol(["a", "b", "c"], {k: {"vol": [v]} for k, v in zip("abc", [.1, 1, 1])}, 0, 1.2, .45)
    assert max(weights.values()) <= .45 and math.isclose(sum(weights.values()), 1.2)
    assert not qualifies({"cagr": .20, "sharpe": 2}, 0.)
    assert qualifies({"cagr": .21, "sharpe": 1.1}, .1)
    rng = np.random.default_rng(68)
    assert qc.pbo({v.name: rng.normal(0, .01, 1103) for v in VARIANTS})["slices"] == 252
    print("QC-068b self-check PASS", flush=True)

def pct(value):
    return "—" if value is None else f"{value:.2%}"


def num(value):
    return "—" if value is None else f"{value:.2f}"


def render(data):
    lines = [
        "# QC-068b · 锋利短周期策略实验", "",
        "仅用 UTC 2022-06-01 至 2025-06-07，6,618 根 4H、1,103 日。"
        "每档八个原型加冻结 S2-D，共 18 本初始物理账，条件触发的 50/50 拼接另列。"
        "资金费全为实际 8H 结算费率，按开盘标记价及结算前持仓入账。单边 10 bps 佣金、2.28 bps 滑点。", "",
        "## 结论", "",
    ]
    ncombo = sum(map(len, data["combinations"].values()))
    for capital in CAPITALS:
        group = data["results"][capital]
        base = group[BASE]["segments"]["FULL"]
        best = max(VARIANTS, key=lambda v: group[v.name]["segments"]["FULL"]["cagr"])
        row = group[best.name]["segments"]["FULL"]
        active = min(VARIANTS, key=lambda v: group[v.name]["segments"]["FULL"]["flat_or_one_leg_bar_share"])
        pbo = data["cscv_pbo"][capital]["pbo"]
        lines.append(
            f"- {capital:,} USDT：原型最高净 CAGR 为 {best.name} 的 {pct(row['cagr'])}"
            f"（Sharpe {num(row['sharpe'])}），S2-D 为 {pct(base['cagr'])}"
            f"（Sharpe {num(base['sharpe'])}）。{active.name} 的空仓或单腿柱最少，"
            f"占 {pct(group[active.name]['segments']['FULL']['flat_or_one_leg_bar_share'])}。"
            f"八变体 CSCV PBO {pct(pbo)}。"
        )
    lines += [
        f"- 两档共有 {ncombo} 个本金×原型满足净 CAGR >20%、Sharpe >1.0、"
        "与 S2-D 逐日净收益相关 <0.5 的条件。达标才重跑同一账户物理净额组合。", "",
    ]
    for capital in CAPITALS:
        group = data["results"][capital]
        lines += [
            f"## {capital:,} USDT", "",
            "| 账本 | 净 CAGR | 期末净值 | Sharpe | Calmar | 最大回撤 | 平均毛敞口 | 有成交日/成交笔 | 空仓或仅一腿 | 年换手 | 年佣金/均值权益 | Y1/Y2/Y3 CAGR | 与 S2-D 日相关 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
        for name, result in group.items():
            chunks = result["segments"]
            m = chunks["FULL"]
            year = " / ".join(pct(chunks[k]["cagr"]) for k in ("Y1", "Y2", "Y3"))
            cells = [
                name, pct(m["cagr"]), f"{m['end_equity_usd']:,.2f}", num(m["sharpe"]),
                num(m["calmar"]), pct(m["max_drawdown"]), pct(m["avg_gross_exposure"]),
                f"{m['active_trade_days']} / {m['trades']:,}", pct(m["flat_or_one_leg_bar_share"]),
                num(m["annual_turnover"]) + "×", pct(m["annual_fee_share_of_mean_equity"]),
                year, num(result["correlation_to_s2d_daily"]),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines += [
            "", "| 账本 | 净损益 | 价格损益（执行成本前） | 8H 资金费 | 佣金 | 滑点 | 风控 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for name, result in group.items():
            m = result["segments"]["FULL"]
            status = "资本下限、永久停机" if result["capital_floor_hit"] else (
                "永久停机" if result["permanent_halt"] else f"{m['halted_bars']} 根停机柱"
            )
            parts = [m["end_equity_usd"] - capital, m["price_pnl_before_execution_usd"],
                     m["funding_pnl_usd"], m["fees_usd"], m["slippage_usd"]]
            lines.append("| " + " | ".join([name, *(f"{v:+,.2f}" for v in parts), status]) + " |")
        candidates = [r["segments"]["FULL"] for name, r in group.items() if name != BASE]
        negative = [m for m in candidates if m["end_equity_usd"] < capital]
        fee_flips = [m for m in negative if m["end_equity_usd"] + m["fees_usd"] >= capital]
        execution_flips = [m for m in negative if m["end_equity_with_cost_addback_usd"] >= capital]
        lines += [
            "", f"八个原型中 {len(negative)} 个净亏损。沿已成交路径静态回加佣金，"
            f"其中 {len(fee_flips)} 个至少回到本金；回加佣金及滑点后为 {len(execution_flips)} 个。"
            "该归因固定交易路径和风控状态，无法推断零成本重新回放会取得的收益。", "",
        ]
        for name, combo in data["combinations"][capital].items():
            m = combo["segments"]["FULL"]
            base = group[BASE]["segments"]["FULL"]
            lines += [
                f"- {name} 与 S2-D 50/50：净 CAGR {pct(m['cagr'])}（基准 {pct(base['cagr'])}），"
                f"期末 {m['end_equity_usd']:,.2f} USDT，Sharpe {num(m['sharpe'])}"
                f"（基准 {num(base['sharpe'])}），最大回撤 {pct(m['max_drawdown'])}"
                f"（基准 {pct(base['max_drawdown'])}），Calmar {num(m['calmar'])}。"
            ]
        lines.append("")
    coverage = data["data_coverage"]
    lines += [
        "## 回放与统计口径", "",
        "- 价格复用样本内 Binance 历史及既有 BingX 尾段拼接。复用既有 21 条 SUI "
        "真实 Binance 结算补项。可交易 8H 时隙实际费率缺失 "
        f"{sum(x['missing_8h_funding_rows'] for x in coverage.values())}。禁止样本窗外预热，"
        "币种上市前不交易。按本地归档的合约步长、最小量和动态最小名义额成交。"
        "这些合约门槛是快照口径，历史逐时变更未知。", "",
        "- 入场用该根收盘与前序通道比较。ATR 为此前 14 根平均真实波幅。"
        "实现波动率为此前 84 根（14 日）4H 对数收益标准差。三根冲击使用 √3 时间缩放，"
        "同根两种冲击冲突时取标准化绝对值更大的方向。放量成交额使用收盘×缓存成交量近似。"
        "突破按超越通道的 ATR 倍数选新腿，持有组合按波动率倒数调权。"
        "快频强弱在 UTC 日结按 3D/7D 波动率标准化动量排序，两侧各 60% 目标毛敞口。", "",
        "- 资金费策略在可当前确认的每个 8H 结算后检查，前 90 个真实结算计算分位，"
        "24H 收益 z 分数用前 84 个 4H 观测上的 24H 收益。反转两型单腿目标 25%，"
        "仅在入退事件调仓，价格止损以实际入场价和当时此前 ATR 为参考。"
        "6 根持仓期到点关闭。所有策略与止损由闭合柱确认、下一根开盘执行，"
        "明确退场的腿按到达执行时的实际持仓和合约步长走只减仓全平，不受新开仓最低额限制。"
        "盘中高低点只用于判定止损触发，无盘中触价成交，也无 K 线内清算路径。"
        "放量追踪止损基于此前极值，先检查既有门槛再处理当前极值。", "",
        "- 保留既有软/硬回撤、日损、冷却及 150 USDT 资本下限风控。沿同口径仅 300 档"
        "用 350 USDT 仓位本金上限；1,000 档是研究账户。各原型按自身目标毛敞口设置方向风险上限，"
        "短周期截面目标两侧中性，成交后因手数、拒单与死区可偏离。"
        "资金费和插针两型使用事件驱动的零死区，其余原型 6%。", "",
        "- 50/50 使用冻结 S2-D 目标和同本金原型当时可得的目标事件，先净额再走同一账户的步长、"
        "最小额及 6% 死区。止损状态来自各原型自身的物理账路径。"
        "有成交日按 UTC 日期去重，空仓与单腿按 4H 收盘非零仓位计算；"
        "年换手和年佣金为成交名义额或佣金除以平均权益再年化。"
        "Y1、Y2 为 6 月起的完整周年，Y3 到 2025-06-07。", "",
        "- CSCV 每档只纳入八个原型，不含冻结基准或条件组合。用 1,100 个交易日历日"
        "的净日收益分成 10 个等长块，丢弃最后 3 日，252 个 5/5 互补切分，"
        "训练选 Sharpe 最高者并核对互补片排名。PBO 衡量本轮搜索，所有数据仍属研究样本内。"
        "两档基准期末权益和笔数与 QC-062 实测基准一致。", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        return
    json_path = ROOT / "reports" / f"{REPORT}.json"
    md = json_path.with_suffix(".md")
    if json_path.exists() or md.exists():
        raise FileExistsError("QC-068b reports already exist")
    started = perf_counter()
    data = build()
    data["elapsed_seconds"] = perf_counter() - started
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    markdown = render(data)
    with json_path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(encoded + "\n")
    with md.open("x", encoding="utf-8", newline="\n") as out:
        out.write(markdown)
    assert json.loads(json_path.read_text(encoding="utf-8"))["sample"] == data["sample"]
    assert md.read_text(encoding="utf-8") == markdown
    print(f"QC-068b complete in {data['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
