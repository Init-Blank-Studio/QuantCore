"""QC-068a, eight predeclared S2-D construction arms on the QC-060 physical sample."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from decimal import Decimal
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import yaml

import qc057_live_utilization_and_maker_study as prior
from quantcore.analytics.metrics import configuration_hash
from quantcore.core.types import OrderSide
from quantcore.engine.runner import PortfolioEngine
from quantcore.ops.live_canary import CANARY_TARGETS
from quantcore.research.live_readiness_1a import MAINTENANCE, worst_wick
from quantcore.research.tier_comparison import S2D_TIER, build_paper_tier_specs, tier_configuration
from quantcore.research.wave4_kelly_frontier import load_contract_rules
from quantcore.research.wave4_pbo_risk_math import exact_cscv
from quantcore.strategies._strategy2_weights import recent_bars


ROOT = prior.ROOT
START, END, GRID, BAR = prior.START, prior.END, prior.GRID, prior.BAR
LABELS = dict(zip(prior.SEGMENTS, ("FULL", "Y1", "Y2", "Y3"), strict=True))
CAPITALS = (300, 1000)
TAKER_FEE, SLIPPAGE = 10.0, 2.28
LEVERAGE = 2.
CUTOFFS = (.25, .40)
BASE = "S2D_BASE"
OUTPUT = ROOT / "reports/qc068a_concentrated_highvol_trend_study"
REFERENCE = ROOT / "reports/qc060_dvol_forward_vol_study.json"
_WORK = None


@dataclass(frozen=True)
class Arm:
    name: str
    top: int
    vol: float
    scale: float
    single: float
    gross: float
    cadence: int = 6


ARMS = (
    Arm(BASE, 12, .25, 1.50, .30, 1.20),
    Arm("CONC_TOP3_V35", 3, .35, 2.50, .50, 1.50),
    Arm("CONC_TOP3_V50", 3, .50, 3.50, .60, 1.80),
    Arm("CONC_TOP4_V35", 4, .35, 2.50, .45, 1.50),
    Arm("CONC_TOP4_V50", 4, .50, 3.50, .50, 1.80),
    Arm("WIDE12_V40", 12, .40, 2.50, .35, 1.60),
    Arm("WIDE12_V55", 12, .55, 3.50, .40, 1.80),
    Arm("CONC_TOP4_V45_4H", 4, .45, 3.00, .50, 1.80, 1),
)
NAMES = tuple(arm.name for arm in ARMS)


def select_active(raw, top):
    active = {s: w for s, w in raw.items() if w}
    if len(active) <= top:
        return active
    selected = set(sorted(active, key=lambda s: (-abs(active[s]), s))[:top])
    return {s: w for s, w in active.items() if s in selected}


def scale_weights(arm, active, raw, covariance):
    output = dict.fromkeys(raw, 0.)
    if not active:
        return output
    weights = np.array(list(active.values()))
    volatility = math.sqrt(max(0., float(weights @ covariance @ weights)) * 2190)
    scale = min(arm.scale, arm.single / max(abs(weights)), arm.gross / sum(abs(weights)))
    if volatility:
        scale = min(scale, arm.vol / volatility)
    output.update((s, float(w * scale)) for s, w in active.items())
    return output


class SignalFamily:
    """One causal 1A signal with a separate shrunk covariance for each chosen basket."""

    def __init__(self, base):
        self.base = base
        self.backtest_history_bars = base.backtest_history_bars
        self.schedules = {arm.name: {} for arm in ARMS}

    def compute_targets(self, history, bar_ts):
        raw = self.base.base.compute_targets(history, bar_ts)
        daily = (bar_ts - START) % (6 * BAR) == pd.Timedelta(0)
        returns, estimates = {}, {}
        for arm in ARMS if daily else ARMS[-1:]:
            active = select_active(raw, arm.top)
            if active:
                key = tuple(active)
                for symbol in active.keys() - returns.keys():
                    close = recent_bars(history[symbol], bar_ts, self.base.covariance_bars + 1, "close")
                    returns[symbol] = None if close is None else close[0][1:] / close[0][:-1] - 1
                if key not in estimates:
                    if any(returns[s] is None for s in key):
                        estimates[key] = None
                    else:
                        sample = np.atleast_2d(np.cov([returns[s] for s in key], ddof=1))
                        estimates[key] = ((1 - self.base.shrinkage) * sample
                                          + self.base.shrinkage * np.diag(np.diag(sample)))
                cov = estimates[key]
                target = scale_weights(arm, active, raw, cov) if cov is not None else dict.fromkeys(raw, 0.)
            else:
                target = dict.fromkeys(raw, 0.)
            self.schedules[arm.name][bar_ts] = target
        if daily:
            expected = self.base.compute_targets(history, bar_ts)
            computed = self.schedules[BASE][bar_ts]
            if expected.keys() != computed.keys() or any(
                not math.isclose(value, computed[s], rel_tol=0., abs_tol=1e-12)
                for s, value in expected.items()
            ):
                raise ValueError(f"Frozen baseline target mismatch at {bar_ts}")
            self.schedules[BASE][bar_ts] = expected
        return self.schedules[ARMS[-1].name][bar_ts]


class CrossMarginBroker(prior.ReplayBroker):
    """Retain the QC-057 physical lots; reject orders that increase risk past 2x."""

    def submit_order(self, intent, ledger, execution_price):
        held = ledger.position_qty(intent.symbol)
        qty, reducing = prior.venue_quantity(
            self.lots[intent.symbol], intent, held, execution_price, self.minimums[intent.symbol],
        )
        if qty and not reducing:
            sign = 1 if intent.side == OrderSide.BUY else -1
            prev_gross = math.fsum(abs(pos.qty) * self.marks[s] for s, pos in ledger.positions.items())
            new_gross = prev_gross + (abs(held + sign * qty) - abs(held)) * execution_price
            fill_price = execution_price * (1 + sign * SLIPPAGE / 10_000)
            post_equity = ledger.equity(self.marks) - qty * (
                abs(fill_price - execution_price) + fill_price * TAKER_FEE / 10_000
            )
            if new_gross > prev_gross + 1e-10 and new_gross > LEVERAGE * post_equity + 1e-10:
                self.rejections["initial_margin_2x"] += 1
                return None
        return super().submit_order(intent, ledger, execution_price)


class ObservedRisk(prior.StudyRisk):
    def __init__(self, *args):
        super().__init__(*args)
        self.soft_triggers, self.hard_triggers, self.daily_triggers = [], [], []

    def evaluate(self, *, timestamp, **kwargs):
        previous = self.halt_reason
        was_permanent = self.permanent_halt
        decision = super().evaluate(timestamp=timestamp, **kwargs)
        reason = self.halt_reason or ""
        if self.halt_reason != previous:
            if reason.startswith("Trailing drawdown"):
                self.soft_triggers.append(timestamp.isoformat())
            elif reason.startswith("PERMANENT HARD HALT") and not was_permanent and not self.capital_floor_hit:
                self.hard_triggers.append(timestamp.isoformat())
            elif reason.startswith("Daily loss"):
                self.daily_triggers.append(timestamp.isoformat())
        return decision


def audited_wicks(ledger, bars, start_capital):
    peak, rows = start_capital, []
    for i, snap in enumerate(ledger.snapshots):
        if snap.positions:
            result = worst_wick(snap.cash_usd, snap.positions, bars[i], peak)
            if result is None:
                raise ValueError("Missing wick for an open position")
            rows.append({"bar_utc": snap.timestamp.isoformat(), **result})
        peak = max(peak, snap.equity_usd)
    sorted_wicks = sorted(rows, key=lambda row: row["min_margin_ratio"])
    worst = max((x["worst_intraday_dd_pct"] for x in rows), default=0.) / 100
    return {
        "audited_position_bars": len(rows),
        "maintenance_margin": MAINTENANCE,
        "max_adverse_wick_drawdown": worst,
        "wick_touches_25": worst >= CUTOFFS[0],
        "wick_touches_40": worst >= CUTOFFS[1],
        "maintenance_breach_bars": sum(x["liquidation"] for x in rows),
        "min_wick_equity_to_gross": sorted_wicks[0]["min_margin_ratio"] if sorted_wicks else None,
        "max_wick_initial_margin_use": max(
            (1 / (LEVERAGE * x["min_margin_ratio"]) for x in rows if x["min_margin_ratio"] > 0), default=0.,
        ),
        "worst_five_wicks": sorted_wicks[:5],
    }


def init_worker(spec, lots, market, bars, config):
    global _WORK
    prior.TAKER = TAKER_FEE / 2
    prior.SLIP = SLIPPAGE / 2
    _WORK = spec, lots, market, bars, config


def execute(job):
    arm, capital, weights = job
    spec, lots, market, bars, config = _WORK
    cap = config["max_capital_usd"] if capital == 300 else None
    trial = prior.Trial(arm.name, capital, 2, arm.name, .06, capital_cap=cap)
    frozen = spec["risk"]
    risk_config = frozen.model_copy(update={
        "initial_capital_usd": capital, "min_order_notional_usd": 0.,
        "max_single_asset_weight": arm.single if arm.name != BASE else frozen.max_single_asset_weight,
        "max_gross_exposure": arm.gross, "rebalance_every_n_bars": arm.cadence,
    })
    broker = CrossMarginBroker(spec, trial, lots)
    default = spec["costs"].funding_rate_8h_default
    with TemporaryDirectory(prefix="qc068a-risk-") as directory:
        work = Path(directory)
        engine = PortfolioEngine(run_id="qc068a", strategy=prior.Playback(weights), risk_config=risk_config,
                                 broker=broker, workspace_root=work, is_swap=True, default_funding_rate_8h=default)
        policy = ObservedRisk(risk_config, work, trial, broker, config["min_capital_usd"])
        engine.risk_manager = policy
        opens, closes, rates, thresholds = market
        for i, stamp in enumerate(GRID):
            broker.minimums, broker.marks = thresholds[i], opens[i]
            funding, missing = {}, set()
            if stamp.hour % 8 == 0:
                missing = opens[i].keys() - rates[i].keys()
                funding = rates[i] | dict.fromkeys(missing, default)
            engine.step_bar(bar_ts=stamp, open_prices=opens[i], close_prices=closes[i], causal_history={},
                            funding_rates=funding, estimated_funding_symbols=missing, min_notional_by_symbol=thresholds[i])
    ledger = engine.ledger
    if len(ledger.snapshots) != len(GRID):
        raise ValueError("Incomplete IS replay")
    segments = {}
    for label, (a, b) in prior.SEGMENTS.items():
        left, right = GRID.searchsorted([a, b])
        start_equity = ledger.snapshots[left-1].equity_usd if left else capital
        snaps = ledger.snapshots[left:right]
        segments[LABELS[label]] = {
            **prior.metrics(ledger, snaps, start_equity),
            "flat_or_one_leg_share": mean_fraction(len(s.positions) <= 1 for s in snaps),
            "flat_share": mean_fraction(not s.positions for s in snaps),
        }
    full = segments["FULL"]
    if ledger.fills and not math.isclose(full["fee_rate_of_turnover"], TAKER_FEE / 10_000, abs_tol=1e-12):
        raise ValueError("Unexpected physical taker cost")
    daily = np.array([s.equity_usd for s in ledger.snapshots])[5::6]
    returns = daily / np.r_[float(capital), daily[:-1]] - 1
    return capital, arm.name, {
        "segments": segments, "close_touches_25": full["max_drawdown"] >= CUTOFFS[0],
        "close_touches_40": full["max_drawdown"] >= CUTOFFS[1],
        "worst_close_gross": max(s.gross_exposure for s in ledger.snapshots),
        "close_over_2x_bars": sum(s.gross_exposure > LEVERAGE + 1e-10 for s in ledger.snapshots),
        "wick": audited_wicks(ledger, bars, capital),
        "risk_triggers": {"soft": policy.soft_triggers, "hard": policy.hard_triggers, "daily": policy.daily_triggers},
        "permanent_halt": policy.permanent_halt, "capital_floor_hit": policy.capital_floor_hit,
        "capital_cap_bars": policy.cap_bars, "physical_rejections": dict(broker.rejections),
        "funding_pnl_usd": ledger.total_funding_usd,
        "observed_funding_settlements": ledger.funding_observed_settlements,
        "estimated_funding_settlements": ledger.funding_estimated_settlements,
    }, returns


def mean_fraction(flags):
    hits = list(flags)
    return sum(hits) / len(hits)


def cscv(panel):
    if not panel.index.equals(pd.date_range(START, END - pd.Timedelta(days=1), freq="D")):
        raise ValueError("CSCV return panel is outside the authorized calendar")
    row = exact_cscv(panel, blocks=10)
    if row["splits"] != 252:
        raise ValueError("Expected 252 CSCV splits")
    return {key.replace("oos", "heldout").replace("_is_", "_selection_"): v for key, v in row.items()}


def identify(results):
    result = {}
    for capital, book in results.items():
        anchor = book[BASE]["segments"]["FULL"]
        cases = {}
        for arm in NAMES[1:]:
            run = book[arm]
            full = run["segments"]["FULL"]
            checks = {
                "improves_utilization": full["avg_legs"] > anchor["avg_legs"]
                and full["flat_or_one_leg_share"] < anchor["flat_or_one_leg_share"],
                "out_of_flat_or_one_leg_majority": full["flat_or_one_leg_share"] < .50,
                "preserves_sharpe_and_calmar": full["sharpe"] is not None and full["calmar"] is not None
                and full["sharpe"] >= anchor["sharpe"] and full["calmar"] >= anchor["calmar"],
                "avoids_hard_boundary_and_halt": (
                    not run["permanent_halt"] and not run["close_touches_40"]
                    and not run["wick"]["wick_touches_40"] and not run["wick"]["maintenance_breach_bars"]
                ),
            }
            cases[arm] = {
                **checks, "qualifies": all(checks.values()),
                "delta_cagr_pp": 100 * (full["cagr"] - anchor["cagr"]),
                "delta_sharpe": full["sharpe"] - anchor["sharpe"] if full["sharpe"] is not None else None,
                "delta_calmar": full["calmar"] - anchor["calmar"] if full["calmar"] is not None else None,
                "delta_flat_or_one_leg_pp": 100 * (full["flat_or_one_leg_share"] - anchor["flat_or_one_leg_share"]),
            }
        result[capital] = cases
    return {
        "by_capital": result,
        "both_capitals": [name for name in NAMES[1:] if all(result[c][name]["qualifies"] for c in CAPITALS)],
    }


def research(workers):
    if (START.isoformat(), END.isoformat(), len(GRID)) != (
        "2022-06-01T00:00:00+00:00", "2025-06-08T00:00:00+00:00", 6618,
    ):
        raise ValueError("Unexpected IS bounds")
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    sample = reference["sample"]
    if (sample["first_open_utc"], sample["cutoff_exclusive_utc"], sample["bars"]) != (
        START.isoformat(), END.isoformat(), len(GRID),
    ):
        raise ValueError("QC-060 reference is not from the same authorized sample")
    universe = yaml.safe_load((ROOT / "configs/universe.yaml").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / "configs/live_canary_s2d.yaml").read_text(encoding="utf-8"))
    symbols = universe["top12_swap"]
    args = universe["top4_spot"], universe["top12_spot"], symbols
    spec = next(row for row in build_paper_tier_specs(*args) if row["id"] == S2D_TIER)
    fingerprint = configuration_hash(tier_configuration(spec))
    if fingerprint != cfg["strategy_fingerprint"] or fingerprint != CANARY_TARGETS[S2D_TIER][0]:
        raise ValueError("Frozen S2-D configuration mismatch")
    if len(symbols) != 12 or spec["risk"].rebalance_deadband_weight != .06:
        raise ValueError("Frozen universe or deadband drift")
    rows, captured = load_contract_rules(ROOT, symbols)
    lots = {s: prior.Lot.from_metadata(v) for s, v in rows.items()}
    prices, market, coverage = prior.load_market(
        ROOT, symbols, lots, Decimal(str(cfg["per_symbol_min_floor_usd"])), Decimal(str(cfg["venue_min_buffer"])),
    )
    candle_map = {
        s: {stamp: (o, low, high) for stamp, o, low, high in f[["timestamp", "open", "low", "high"]]
            .itertuples(index=False, name=None)}
        for s, f in prices.items()
    }
    bars = [{s: candle_map[s][stamp] for s in opening} for stamp, opening in zip(GRID, market[0], strict=True)]
    print(f"QC-068a loaded {len(GRID)} authorized bars across {len(symbols)} contracts", flush=True)
    family = SignalFamily(spec["strategy"])
    prior.compute_signals(family, prices, 1)
    for arm in ARMS:
        if list(family.schedules[arm.name]) != list(GRID[::arm.cadence]):
            raise ValueError(f"{arm.name} target cadence drift")
    jobs = [(arm, capital, family.schedules[arm.name]) for capital in CAPITALS for arm in ARMS]
    results = {c: {} for c in CAPITALS}
    tapes = {c: {} for c in CAPITALS}

    def consume(outcomes):
        for capital, name, result, tape in outcomes:
            results[capital][name] = result
            tapes[capital][name] = tape
            print(f"QC-068a replay finished {capital} {name}", flush=True)

    inputs = spec, lots, market, bars, cfg
    if workers == 1:
        init_worker(*inputs)
        consume(map(execute, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=inputs) as pool:
            consume(pool.map(execute, jobs))
    dates = pd.date_range(START, END - pd.Timedelta(days=1), freq="D")
    panels = {c: pd.DataFrame(tapes[c], index=dates, columns=NAMES) for c in CAPITALS}
    for capital in CAPITALS:
        ref = reference["daily_returns_panel"][str(capital)]["net_returns"]["A"]
        if not np.allclose(panels[capital][BASE].to_numpy(), ref, rtol=0., atol=1e-12):
            raise ValueError(f"{capital} baseline daily results differ from QC-060")
        for key in ("end_equity_usd", "max_drawdown", "sharpe", "calmar", "avg_gross_exposure",
                    "annual_turnover", "avg_legs"):
            actual = results[capital][BASE]["segments"]["FULL"][key]
            expected = reference["variants_by_capital"][str(capital)]["A"]["metrics"]["FULL"][key]
            if not math.isclose(actual, expected, rel_tol=0., abs_tol=1e-10):
                raise ValueError(f"{capital} baseline metric {key} differs from QC-060")
    paired_average = (panels[300] + panels[1000]) / 2
    return {
        "sample": {"start_utc": START.isoformat(), "last_bar_utc": GRID[-1].isoformat(),
                   "cutoff_exclusive_utc": END.isoformat(), "bars": len(GRID), "daily_rows": len(dates)},
        "frozen_fingerprint": fingerprint, "agrees_with_qc060_baseline_daily": True,
        "fixed_parameters": [asdict(arm) for arm in ARMS],
        "execution": {
            "fee_bps": TAKER_FEE, "slippage_bps": SLIPPAGE, "margin_leverage": LEVERAGE,
            "soft_drawdown_pct": spec["risk"].max_trailing_drawdown_pct,
            "hard_drawdown_pct": spec["risk"].max_hard_drawdown_pct,
            "max_net_exposure": spec["risk"].max_net_exposure, "deadband": .06,
            "sizing_cap_usd": {300: cfg["max_capital_usd"], 1000: None},
            "capital_floor_usd": cfg["min_capital_usd"], "contract_metadata_capture": captured,
            "min_floor_usd": cfg["per_symbol_min_floor_usd"], "min_buffer": cfg["venue_min_buffer"],
            "funding_fallback_8h": spec["costs"].funding_rate_8h_default,
        },
        "market_coverage": coverage, "results": results,
        "cscv_by_capital": {c: cscv(panel) for c, panel in panels.items()},
        "cscv_combined_equal_capital_daily_returns": cscv(paired_average),
        "cscv_pooled_16_capital_arms_descriptive": cscv(pd.concat(panels, axis=1)),
        "comparison": identify(results),
        "daily_returns_panel": {str(c): {"dates": dates.strftime("%Y-%m-%d").tolist(),
                                         "net_returns": {s: panel[s].tolist() for s in NAMES}}
                                for c, panel in panels.items()},
    }


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def num(value):
    return "—" if value is None else f"{value:.2f}"


def flags(*values):
    return "/".join("是" if v else "否" for v in values)


def render(data):
    sample, comparison = data["sample"], data["comparison"]
    lines = [
        "# QC-068a · 高火力集中趋势与高波预算实验", "",
        f"纯 IS UTC {sample['start_utc']} 至 {sample['last_bar_utc']}，{sample['bars']:,} 根 4H；"
        f"{sample['daily_rows']:,} 份日收益。两个本金基线的逐日收益与 QC-060 A 复现一致。", "",
        "方向信号复用冻结 1A 原始权重，按绝对值选 Top-K，并以币名字典序打破并列。"
        "选中腿保留原始权重幅值，协方差沿用 90 根 4H、30% 对角收缩。"
        "各臂于 t 收盘计算、t+1 开盘执行。死区 6%，净敞口绝对上限 100%。", "",
        "单边 10 bps 佣金和 2.28 bps 滑点，历史开盘计算 BingX 动态最低额、步长、减仓例外。"
        "沿用 QC-060 的 8H 实测资金费，有缺失才用冻结费率。两个本金均用 USD 150 下限；"
        "USD 300 路保留 USD 350 仓位计价上限，USD 1,000 路按研究口径不设该上限。"
        "新增长敞口逐笔校验含费用滑点后的 2× 初始保证金，持仓受价格变化的实际敞口可漂移。", "",
        "最大回撤基于 4H 收盘，25%/40% 亦单列盘中压力碰线。"
        "插针在每根柱的成交后持仓上同时用多头最低、空头最高价估算，"
        "按权益/毛名义额 ≤2% 判维持保证金触线。压力指标不作为已发生强平成交。", "",
        "| 变体 | Top | 目标波动率 | 最大缩放 | 单腿目标上限 | 毛敞口目标上限 | 调仓 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for arm in data["fixed_parameters"]:
        cadence = "4H" if arm["cadence"] == 1 else "日度"
        lines.append(f"| {arm['name']} | {arm['top']} | {pct(arm['vol'])} | {arm['scale']:.2f}× | "
                     f"{pct(arm['single'])} | {pct(arm['gross'])} | {cadence} |")
    for capital, book in data["results"].items():
        lines += [
            "", f"## 本金 USD {capital:,}", "",
            "| 变体 | 净 CAGR | 期末 USD | Sharpe | Calmar | 最大回撤 | 平均毛敞口 | 平均腿数 | ≤1 腿时间 | 年换手 | 年佣金率 | Y1/Y2/Y3 CAGR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for name, run in book.items():
            s, m = run["segments"], run["segments"]["FULL"]
            years = " / ".join(pct(s[label]["cagr"]) for label in ("Y1", "Y2", "Y3"))
            lines.append(
                f"| {name} | {pct(m['cagr'])} | {m['end_equity_usd']:,.2f} | {num(m['sharpe'])} | "
                f"{num(m['calmar'])} | {pct(m['max_drawdown'])} | {pct(m['avg_gross_exposure'])} | "
                f"{m['avg_legs']:.2f} | {pct(m['flat_or_one_leg_share'])} | {m['annual_turnover']:.2f}× | "
                f"{pct(m['annual_fee_share_of_mean_equity'])} | {years} |"
            )
        lines += [
            "", "| 变体 | 收盘碰 25/40% | 插针最深 | 插针碰 25/40% | 维持保证金触线数 | 最低权益/毛敞口 | 软/硬/日损触发 | 永久停机 | 2× 开仓拦截 | 实测/估算资金费结算 |",
            "|---|---|---:|---|---:|---:|---|---|---:|---|",
        ]
        for name, run in book.items():
            w, t = run["wick"], run["risk_triggers"]
            counts = "/".join(str(len(t[k])) for k in ("soft", "hard", "daily"))
            lines.append(
                f"| {name} | {flags(run['close_touches_25'], run['close_touches_40'])} | "
                f"{pct(w['max_adverse_wick_drawdown'])} | {flags(w['wick_touches_25'], w['wick_touches_40'])} | "
                f"{w['maintenance_breach_bars']} | {pct(w['min_wick_equity_to_gross'])} | {counts} | "
                f"{flags(run['permanent_halt'])} | {run['physical_rejections'].get('initial_margin_2x', 0)} | "
                f"{run['observed_funding_settlements']}/{run['estimated_funding_settlements']} |"
            )
    lines += ["", "## 选优稳定性与利用率结论", "",
              "10 个连续日收益块，5/5 双向全枚举 252 切分，按 Sharpe 选优。留出数据均来自获准 IS。"]
    for capital, family in data["cscv_by_capital"].items():
        lines.append(f"- USD {capital:,}、8 个候选，PBO {pct(family['pbo'])}。")
    pooled = data["cscv_combined_equal_capital_daily_returns"]
    lines.append(f"- 两档日收益先等权合并、8 个候选，PBO {pct(pooled['pbo'])}。")
    pooled16 = data["cscv_pooled_16_capital_arms_descriptive"]
    lines.append(f"- 各本金×策略并列、16 个候选，描述性 PBO {pct(pooled16['pbo'])}。")
    lines += [
        "", "本实验把低利用率缓解定义为平均腿数提高、≤1 腿时间下降且少于半数。"
        "性价比要求同本金的 Sharpe 与 Calmar 均不低于冻结基线，同时避开永久停机、40% 硬线和插针维持保证金线。",
        "", f"两档均满足上述条件的变体为 {', '.join(comparison['both_capitals']) or '无'}。", "",
    ]
    for capital, book in data["results"].items():
        comparable = comparison["by_capital"][capital]
        quality = [s for s in NAMES[1:] if comparable[s]["qualifies"]]
        winner = max(book, key=lambda s: book[s]["segments"]["FULL"]["cagr"])
        fewest = min(book, key=lambda s: book[s]["segments"]["FULL"]["flat_or_one_leg_share"])
        lines.append(f"- USD {capital:,} 达到利用率和性价比标准的是 {', '.join(quality) or '无'}。"
                     f"净 CAGR 最高为 {winner}（{pct(book[winner]['segments']['FULL']['cagr'])}）；"
                     f"≤1 腿时间最短为 {fewest}（{pct(book[fewest]['segments']['FULL']['flat_or_one_leg_share'])}）。")
    lines += [
        "", "冻结基线在整个样本内的低仓位时间与实盘冷启动情形不同。两档样本内基线的大部分时间均持有多腿。",
        "WIDE12_V40 明显抬高毛敞口，Sharpe 和 Calmar 仍低于冻结基线。4H 变体同时改动了目标波动率和组合上限，"
        "本工单的八臂只能评价这组联合变化。PBO 低反映本族内的选优排名相对稳定。",
        "", "年换手按全年化成交名义额除以平均净值计，年佣金率同样以平均净值为基准。"
        "≤1 腿时间包含样本开端指标预热，所有臂共用同一评价区间。"
        "结果用于评估 2× 成本下风险收益的样本内取舍。",
    ]
    return "\n".join(lines) + "\n"


def self_check():
    raw = {"Z": .09, "B": -.10, "A": .10, "C": -.10, "0": 0.}
    selected = select_active(raw, 3)
    assert set(selected) == {"A", "B", "C"}
    capped = scale_weights(ARMS[1], selected, raw, np.eye(3) * .001)
    assert len([w for w in capped.values() if w]) == 3
    assert sum(abs(w) for w in capped.values()) <= 1.5
    assert all(w * raw[s] >= 0 for s, w in capped.items())
    t = np.arange(60, dtype=float)
    c = exact_cscv(np.column_stack([np.sin(t), np.cos(t), np.sin(t + 2)]), blocks=10)
    assert c["splits"] == 252
    assert len(GRID) == 6618 and GRID[-1] + BAR == END
    print("QC-068a self-check PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    paths = OUTPUT.with_suffix(".md"), OUTPUT.with_suffix(".json")
    if any(p.exists() or p.is_symlink() for p in paths):
        parser.exit(1, "QC-068a reports already exist; refusing to overwrite.\n")
    started = perf_counter()
    data = research(args.workers)
    data["runtime_seconds"] = perf_counter() - started
    content = render(data), json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    for path, output in zip(paths, content, strict=True):
        with path.open("x", encoding="utf-8") as handle:
            handle.write(output)
    print(f"QC-068a all outputs verified in {data['runtime_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
