"""QC-029 bounded full-history OI extension and frozen S3-B2 replay."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pandas as pd

from quantcore.data.derivatives_feed import (
    BAR, CUTOFF, START, PublicClient, cache_path, fetch_month, guard_frame, month_ranges,
)
from quantcore.research.live_readiness_1a import _table
from quantcore.research.strategy2_wave2 import summary
from quantcore.research.study_s2e_combo import net_targets
from quantcore.research.validate_1a import _costs, frozen_specs
from quantcore.research.wave3_oi_basis import (
    COST_BPS, DerivativeStrategy, audit_coverage, dependencies, feature_frame, replay, signals,
)
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy


FULL_START = pd.Timestamp("2021-12-01T00:00:00Z")
SUI_START = pd.Timestamp("2023-05-03T00:00:00Z")
LAST_BAR = pd.Timestamp("2025-05-31T16:00:00Z")
SUI = "SUI/USDT:USDT"
CACHE = Path("data/derivatives")


def oi_partitions(symbols):
    return [(symbol, max(month, SUI_START) if symbol == SUI else month, end)
            for month, end in month_ranges(FULL_START)
            for symbol in symbols if symbol != SUI or end >= SUI_START]


def fetch_oi(root, symbols, workers, *, download=True):
    frames = {symbol: [] for symbol in symbols}
    counts = {symbol: Counter() for symbol in symbols}
    tasks = oi_partitions(symbols)
    with httpx.Client(timeout=12, trust_env=False, limits=httpx.Limits(max_connections=workers)) as http:
        client = PublicClient(http, pace=0.025)

        def partition(symbol, start, end):
            path = cache_path(root, "oi", symbol, start)
            if not download and not path.is_file():
                return None, {"uncached": 1}
            # The QC-027 loader pushes the cutoff down before reading and creates files exclusively.
            frame, stats = fetch_month(client, root, "oi", symbol, start, end)
            if stats.get("request_failed"):
                frame, stats = fetch_month(client, root, "oi", symbol, start, end)
            return frame, stats

        with ThreadPoolExecutor(max_workers=workers) as pool:
            active = {pool.submit(partition, *task): task[0] for task in tasks}
            for index, completed in enumerate(as_completed(active), 1):
                symbol = active[completed]
                frame, stats = completed.result()
                if frame is not None and not frame.empty:
                    frames[symbol].append(frame)
                counts[symbol].update(stats)
                if index % 60 == 0 or index == len(tasks):
                    print(f"QC-029 OI partitions {index}/{len(tasks)}", flush=True)
    return {s: guard_frame(pd.concat(p, ignore_index=True), FULL_START, CUTOFF) if p else None
            for s, p in frames.items()}, counts


def load_existing(root, symbols):
    """Read only previously authorized derivatives partitions. No network fallback for these legs."""
    frames = {kind: {} for kind in ("spot", "perp", "funding")}
    for kind, tables in frames.items():
        for symbol in symbols:
            parts = []
            for start, end in month_ranges(START):
                if cache_path(root, kind, symbol, start).is_file():
                    frame, _ = fetch_month(None, root, kind, symbol, start, end)
                    parts.append(frame)
            tables[symbol] = guard_frame(pd.concat(parts, ignore_index=True)) if parts else None
    return frames


BASE = "S2-D"
CANDIDATE = "S3-B2"
BRAKE = "S2-D-OI-BRAKE"
BLENDS = {"BLEND-85-15": 0.85, "BLEND-80-20": 0.80}
OI_Z_WINDOW = 42
OI_Z_TRIGGER = 2.0
ANNUAL_FUNDING_TRIGGER = 0.15
FUNDING_GRID_PER_YEAR = 3 * 365
SUBWINDOWS = {
    "2022 熊市": (pd.Timestamp("2022-01-01T00:00:00Z"), pd.Timestamp("2022-12-31T23:59:59Z")),
    "2023 震荡": (pd.Timestamp("2023-01-01T00:00:00Z"), pd.Timestamp("2023-12-31T23:59:59Z")),
    "2024–2025 牛震": (pd.Timestamp("2024-01-01T00:00:00Z"), LAST_BAR),
}


def guard_replay_window(start, end):
    if not FULL_START <= start <= end <= LAST_BAR or end + BAR > CUTOFF:
        raise ValueError("QC-029 replay outside the frozen full-history window")


def crowding_flags(features):
    oi = features["open_interest"]
    previous = oi.shift(1).rolling(OI_Z_WINDOW, min_periods=OI_Z_WINDOW)
    mean, sigma = previous.mean(), previous.std()
    z = (oi - mean) / sigma.where(sigma > 0)
    annualized = features["funding_24h"] * FUNDING_GRID_PER_YEAR
    return pd.DataFrame({
        "long": (z > OI_Z_TRIGGER) & (annualized >= ANNUAL_FUNDING_TRIGGER),
        "short": (z > OI_Z_TRIGGER) & (annualized <= -ANNUAL_FUNDING_TRIGGER),
    }, index=features.index)


class BlendedS2D(BaseStrategy):
    rebalance_every_n_bars = 6
    backtest_history_bars = CovVolTargetTSMOMStrategy.backtest_history_bars

    def __init__(self, name, share, slow, *, fast=None):
        self.name = name
        self.share = share
        self.fast = CovVolTargetTSMOMStrategy() if fast is None else fast
        self.slow = slow
        self.anchor = self.bucket = None
        self.slow_targets = {}

    def compute_targets(self, history, bar_ts):
        if self.anchor is None:
            self.anchor = bar_ts
        bucket = (bar_ts - self.anchor) // (BAR * self.slow.rebalance_every_n_bars)
        if self.bucket != bucket:
            self.slow_targets = self.slow.compute_targets(history, bar_ts)
            self.bucket = bucket
        return net_targets(self.fast.compute_targets(history, bar_ts), self.slow_targets, self.share)


class OIBrake(BaseStrategy):
    name = BRAKE
    rebalance_every_n_bars = 6
    backtest_history_bars = CovVolTargetTSMOMStrategy.backtest_history_bars

    def __init__(self, crowding, *, fast=None):
        self.fast = CovVolTargetTSMOMStrategy() if fast is None else fast
        self.crowding = crowding
        self.activations = Counter()

    def compute_targets(self, history, bar_ts):
        targets = self.fast.compute_targets(history, bar_ts)
        adjusted = {}
        for symbol, weight in targets.items():
            sign = "long" if weight > 0 else "short"
            flags = self.crowding.get(symbol)
            if weight and flags is not None and flags[sign].get(bar_ts, False):
                weight *= 0.50
                self.activations[symbol, sign] += 1
            adjusted[symbol] = weight
        return adjusted


def windows(start, end):
    out = {"全期": (start, end)}
    for label, (left, right) in SUBWINDOWS.items():
        beginning, finish = max(start, left), min(end, right)
        if beginning <= finish:
            out[label] = (beginning, finish)
    return out


def coverage_info(features, raw_metrics, start, end):
    full = pd.date_range(start, end, freq=BAR)
    coverage = {}
    for symbol, frame in features.items():
        eligible_start = max(start, SUI_START) if symbol == SUI else start
        eligible = full[full >= eligible_start]
        observed = frame.index[frame["open_interest"].notna()]
        raw = raw_metrics.get(symbol)
        first_day, last_day = eligible_start.floor("D"), end.floor("D")
        raw_days = pd.DatetimeIndex(raw["timestamp"].dt.floor("D").unique()) if raw is not None else []
        expected_dates = pd.date_range(first_day, last_day, freq="D")
        missing_dates = expected_dates.difference(raw_days)
        coverage[symbol] = {
            "source": "Binance Vision USD-M daily metrics",
            "eligible_start_utc": eligible_start.isoformat(),
            "raw_observed_days": len(expected_dates) - len(missing_dates),
            "raw_expected_days_to_cutoff": len(expected_dates),
            "missing_raw_dates": [stamp.strftime("%Y-%m-%d") for stamp in missing_dates],
            "full_grid": audit_coverage(observed, full),
            "since_listing_grid": audit_coverage(observed, eligible),
        }
    return coverage


def grade(results, expected_windows):
    stress = results["taker_2x"]
    core = stress[CANDIDATE]["windows"]
    weak = [n for n in expected_windows
            if n not in core or core[n]["return_pct"] <= 0 or core[n]["sharpe"] <= 0]
    base = stress[BASE]["windows"]["全期"]
    variants = {}
    for name in (*BLENDS, BRAKE):
        mixed = stress[name]["windows"]["全期"]
        ds = mixed["sharpe"] - base["sharpe"]
        dd = mixed["max_drawdown_pct"] - base["max_drawdown_pct"]
        variants[name] = {"delta_sharpe": ds, "delta_maxdd_pp": dd,
                          "improves_both": ds > 1e-9 and dd < -1e-9}
    return {
        "verdict": "FINAL PASS" if not weak and any(v["improves_both"] for v in variants.values()) else "FINAL FAIL",
        "failed_standalone_windows": weak,
        "integrations": variants,
    }


def study(frames, spec, start, end, work):
    guard_replay_window(start, end)
    for sources in frames.values():
        for frame in sources.values():
            if frame is not None:
                guard_frame(frame)
    symbols = tuple(spec["symbols"])
    pnl_panel = {}
    features = {}
    settled = {}
    for symbol in symbols:
        spot, perp, funding, oi = (frames[kind].get(symbol) for kind in ("spot", "perp", "funding", "oi"))
        if perp is None or perp.empty:
            raise ValueError(f"No cached perpetual bars for {symbol}")
        if oi is None or oi.empty:
            raise ValueError(f"No real OI records for {symbol}")
        perp = guard_frame(perp)
        if (perp["timestamp"] > LAST_BAR).any():
            raise ValueError(f"Perpetual bar crosses the frozen close boundary for {symbol}")
        pnl_panel[symbol] = perp.loc[perp["timestamp"] <= end]
        if funding is not None:
            funding = guard_frame(funding)
            settled[symbol] = funding.loc[funding["timestamp"].eq(funding["timestamp"].dt.floor("8h"))]
        features[symbol] = feature_frame(spot, perp, funding, oi, START, end)
    coverage = coverage_info(features, frames["oi"], start, end)
    choices = {symbol: signals(frame) for symbol, frame in features.items()}
    crowding = {symbol: crowding_flags(frame) for symbol, frame in features.items()}
    costs = spec["costs"].model_copy(update={
        "taker_fee": 0.0005, "slippage_bps": COST_BPS, "cost_multiplier": 1.0,
        "funding_rate_8h_default": 0.0,
    })
    spans = windows(start, end)
    results, trials = {}, []
    for tier, cost in _costs(costs).items():
        if tier == "maker_reference":
            continue
        models = {
            BASE: CovVolTargetTSMOMStrategy(),
            CANDIDATE: DerivativeStrategy(CANDIDATE, choices),
            **{name: BlendedS2D(name, share, DerivativeStrategy(CANDIDATE, choices))
               for name, share in BLENDS.items()},
            BRAKE: OIBrake(crowding),
        }
        results[tier] = {}
        baseline = None
        for name, model in models.items():
            print(f"QC-029 replay {tier} {name}", flush=True)
            evaluation = replay(pnl_panel, settled, spec, model, cost, start, end, work)
            if name == BASE:
                baseline = evaluation
            metrics = {key: summary(evaluation, left, right) for key, (left, right) in spans.items()}
            correlations = {
                key: dependencies(baseline, evaluation, left, right)
                for key, (left, right) in spans.items()
            } if name != BASE else {}
            row = {"windows": metrics, "correlation_vs_s2d": correlations}
            if isinstance(model, OIBrake):
                row["active_target_counts"] = {
                    symbol: {sign: model.activations[symbol, sign] for sign in ("long", "short")}
                    for symbol in symbols
                }
            results[tier][name] = row
            trials.append({
                "study": "QC-029", "split": "is_wave3_qc029", "model": name, "cost_tier": tier,
                "start_utc": start.isoformat(), "end_utc": end.isoformat(), "metrics": metrics,
            })
    return {
        "study": "QC-029", "hard_cutoff_utc": CUTOFF.isoformat(), "last_bar_open_utc": end.isoformat(),
        "start_utc": start.isoformat(), "coverage": coverage, "models": results, "trial_records": trials,
        "verdict": grade(results, ("2022 熊市", "2023 震荡")),
        "method": {"oi_max_staleness_minutes": 5, "oi_z_previous_bars": OI_Z_WINDOW,
                   "oi_z_trigger": OI_Z_TRIGGER, "annual_funding_trigger": ANNUAL_FUNDING_TRIGGER,
                   "fee_bps_1x": 5.0, "l2_impact_bps_1x": COST_BPS, "fast_shares": BLENDS},
    }


def render(report):
    lines = [
        "# QC-029 · Wave 3 OI 全历史复核", "",
        f"OI 回放自 {report['start_utc']} 至最后开盘标签 {report['last_bar_open_utc']}。"
        f"全部档案数据硬截止 {report['hard_cutoff_utc']}。", "",
        "直接调用 QC-027 中冻结的 S3-B2 信号和仓位逻辑。OI 用开盘时刻之前或同刻最多 5 分钟内的真实快照，"
        "缺口保留。沿用 Binance USD-M 价格和真实 8H 网格资金费，按此前 BingX 5 bps 费率加 1.14 bps 冲击；"
        "2× 同时翻倍。没有观测的结算现金流记零并独立计数。", "",
        "合流在单账户净额下单。快腿每 6 根更新，慢腿每 12 根更新，中间保持上次目标。"
        "刹车器用过去 42 根 OI 的均值和样本标准差，当前 OI 的 Z-score 必须大于 2，"
        "且最近三期已结算资金费年化至少 +15%（多头）或至多 −15%（空头），才将对应 S2-D 目标减半。"
        "缺数据保持原目标。刹车维持原方向，减仓和恢复仍可能产生换手。", "",
        "## OI 覆盖率", "",
    ]
    lines.extend(_table(["币种", "首根 UTC", "末根 UTC", "实测 4H", "全期应有", "全期缺失 %",
                         "可用期应有", "可用期缺失 %", "有原始记录日", "应有原始日"], [
        [symbol, full["start_utc"], full["end_utc"], full["rows"], full["expected"], full["missing_pct"],
         row["since_listing_grid"]["expected"], row["since_listing_grid"]["missing_pct"],
         row["raw_observed_days"], row["raw_expected_days_to_cutoff"]]
        for symbol, row in report["coverage"].items() for full in [row["full_grid"]]
    ]))
    lines.extend(["", "SUI 的可用期自 2023-05-03 起。全期覆盖分母计入上市前空缺。", ""])
    for symbol, row in report["coverage"].items():
        if row["missing_raw_dates"]:
            lines.append(f"- {symbol} 缺原始日报日期 {'、'.join(row['missing_raw_dates'])}。")
    lines.extend(["", "## 收益与归因", ""])
    fields = {"return_pct": "累计 %", "sharpe": "Sharpe", "max_drawdown_pct": "MaxDD %",
              "ann_turnover_x": "年换手", "fills": "成交", "long_price_pnl_usd": "多头 USD",
              "short_price_pnl_usd": "空头 USD", "funding_usd": "资金费 USD",
              "execution_cost_usd": "执行成本 USD", "net_pnl_usd": "净损益 USD"}
    lines.extend(_table(["成本", "策略", "窗口", *fields.values()], [
        [tier, name, window, *(m[k] for k in fields)]
        for tier, models in report["models"].items() for name, row in models.items()
        for window, m in row["windows"].items()
    ]))
    lines.extend(["", "## 与 S2-D 的相关性", ""])
    lines.extend(_table(["成本", "策略", "窗口", "4H", "日", "回撤 ≥5% 时 4H", "回撤根数"], [
        [tier, name, window, m["bar_4h_corr"], m["daily_corr"], m["base_drawdown_5pct_bar_corr"],
         m["base_drawdown_5pct_bars"]]
        for tier, models in report["models"].items() for name, row in models.items()
        for window, m in row["correlation_vs_s2d"].items()
    ]))
    lines.extend(["", "## 终审", "",
                  "2022 和 2023 的 2× 单跑累计收益和 Sharpe 都须为正，且至少一种集成同时提高全期 2× Sharpe 并降低 MaxDD。", "",
                  f"**{report['verdict']['verdict']}**。S3-B2 单跑未过窗口为 "
                  f"{'、'.join(report['verdict']['failed_standalone_windows']) or '无'}。", ""])
    lines.extend(_table(["集成", "2× Sharpe 差", "2× MaxDD 差 pp", "同时改善"], [
        [name, row["delta_sharpe"], row["delta_maxdd_pp"], row["improves_both"]]
        for name, row in report["verdict"]["integrations"].items()
    ]))
    lines.extend(["", "刹车逐币触发次数及 10 次策略与成本重放的窗口详情均保存在 JSON。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--download-only", action="store_true")
    modes.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    spec = frozen_specs(Path("configs/universe.yaml"))[0]["tsmom_multispeed"]
    symbols = tuple(spec["symbols"])
    oi, downloads = fetch_oi(CACHE, symbols, args.workers, download=not args.cache_only)
    if args.download_only:
        print(json.dumps(downloads, ensure_ascii=False))
        return
    frames = load_existing(CACHE, symbols)
    frames["oi"] = oi
    with TemporaryDirectory() as temp:
        output = study(frames, spec, FULL_START, LAST_BAR, Path(temp))
    output["oi_fetch_partitions"] = downloads
    for path, text in (
        (Path("reports/wave3_oi_fullhist.json"), json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2) + "\n"),
        (Path("reports/wave3_oi_fullhist.md"), render(output)),
    ):
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)
    print("QC-029 finished", flush=True)


if __name__ == "__main__":
    main()
