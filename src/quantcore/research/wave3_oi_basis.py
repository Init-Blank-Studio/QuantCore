"""QC-027 fixed basis, open-interest and taker-flow prototypes with sample-in attribution."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import numpy as np
import pandas as pd

from quantcore.data.derivatives_feed import (
    BAR, CUTOFF, OI_START, START, PublicClient, capability, guard_frame, guard_window, load_sources,
)
from quantcore.research.live_readiness_1a import _run
from quantcore.research.strategy2_bakeoff import _daily
from quantcore.research.strategy2_wave2 import summary
from quantcore.research.strategy_bakeoff import _table
from quantcore.research.study_s2e_combo import net_targets
from quantcore.research.validate_1a import _costs, attribute_engine_run, frozen_specs
from quantcore.strategies._strategy2_weights import capped_inverse_vol, realized_vol, recent_bars
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy

CANDIDATES = ("S3-B1", "S3-B2", "S3-B3")
BASELINE = "S2-D"
OI_TOLERANCE = pd.Timedelta(minutes=5)
RISK_BARS = 42
COST_BPS = 1.14
SUBWINDOWS = {
    "2022 熊市": (pd.Timestamp("2022-01-01T00:00:00Z"), pd.Timestamp("2022-12-31T23:59:59Z")),
    "2023 震荡": (pd.Timestamp("2023-01-01T00:00:00Z"), pd.Timestamp("2023-06-30T23:59:59Z")),
    "2024–2025 牛市": (pd.Timestamp("2024-01-01T00:00:00Z"), CUTOFF),
}


def regular_grid(start, end):
    guard_window(start, end)
    return pd.date_range(start.ceil("4h"), end.floor("4h"), freq=BAR)


def on_grid(frame, grid):
    if frame is None:
        return pd.DataFrame(index=grid)
    return guard_frame(frame).set_index("timestamp").reindex(grid)


def fraction(numerator, denominator):
    return numerator / denominator.where(denominator.gt(0))


def oi_at_open(frame, grid):
    columns = ["open_interest", "open_interest_quote", "long_short_ratio"]
    if frame is None:
        return pd.DataFrame(index=grid, columns=columns, dtype=float)
    # Retain the actual backward snapshot from at most five minutes earlier; never interpolate.
    source = guard_frame(frame).rename(columns={"timestamp": "observed_at"})
    joined = pd.merge_asof(
        pd.DataFrame({"timestamp": grid}), source, left_on="timestamp", right_on="observed_at",
        direction="backward", tolerance=OI_TOLERANCE,
    )
    return joined.set_index("timestamp")[columns]


def settled_mean(frame, grid):
    if frame is None:
        return pd.Series(np.nan, index=grid)
    rates = guard_frame(frame).set_index("timestamp")["funding_rate"]
    rates = rates.loc[rates.index == rates.index.floor("8h")]
    exact = rates.reindex(grid)
    expected = pd.Series(grid.hour % 8 == 0, index=grid)
    count = exact.notna().astype(int).rolling(6, min_periods=6).sum().shift(1)
    total = exact.where(expected, 0.0).rolling(6, min_periods=6).sum().shift(1)
    return (total / 3).where(count.eq(3))


def feature_frame(spot, perp, funding, oi, start=START, end=CUTOFF):
    grid = regular_grid(start, end)
    spot_bars, perp_bars = on_grid(spot, grid), on_grid(perp, grid)
    feature = pd.DataFrame(index=grid)
    for label, bars in (("spot", spot_bars), ("perp", perp_bars)):
        if "volume" not in bars:
            continue
        feature[f"{label}_taker_buy_ratio"] = fraction(bars["taker_buy_volume"], bars["volume"])
        for span in (6, 24):
            buy = bars["taker_buy_volume"].rolling(span, min_periods=span).sum()
            volume = bars["volume"].rolling(span, min_periods=span).sum()
            feature[f"{label}_flow_{span}"] = fraction(buy, volume)
    if "close" in spot_bars and "close" in perp_bars:
        feature["basis"] = fraction(perp_bars["close"] - spot_bars["close"], spot_bars["close"])
        feature["perp_spot_vol_ratio"] = fraction(perp_bars["quote_volume"], spot_bars["quote_volume"])
        basis_slow = feature["basis"].shift(1).rolling(42, min_periods=42)
        feature["basis_z"] = fraction(feature["basis"] - basis_slow.median(), basis_slow.std())
        feature["basis_change"] = feature["basis"].rolling(6, min_periods=6).mean().diff(6)
        normal = feature["perp_spot_vol_ratio"].shift(1).rolling(42, min_periods=42).median()
        feature["volume_surge"] = fraction(feature["perp_spot_vol_ratio"], normal)
        feature["price_change"] = perp_bars["close"].pct_change(periods=6, fill_method=None)
    feature["funding_24h"] = settled_mean(funding, grid)
    feature = feature.join(oi_at_open(oi, grid))
    consecutive = feature["open_interest"].notna().rolling(7, min_periods=7).sum().eq(7)
    feature["oi_change"] = feature["open_interest"].pct_change(periods=6, fill_method=None).where(consecutive)
    # The 20:00 cutoff-day candle closes after the approved timestamp.
    return feature.loc[feature.index + BAR <= CUTOFF]


def signals(features):
    """Fixed predeclared entry conditions, with missing features producing zero targets."""
    columns = ("basis_z", "funding_24h", "oi_change", "price_change", "perp_flow_6",
               "perp_flow_24", "volume_surge", "basis_change")
    frame = features.reindex(columns=columns)
    z, rate, oi, price, flow6, flow24, volume, basis_change = (frame[c] for c in columns)
    return pd.DataFrame({
        "S3-B1": np.select([(z <= -1.25) & (rate <= 0), (z >= 1.25) & (rate >= 0)], [1, -1], default=0),
        "S3-B2": np.select([(oi <= -0.05) & (z <= -1.5),
                            (oi >= 0.08) & (price >= 0.03) & (z >= 1.5) & (rate >= 0)], [1, -1], default=0),
        "S3-B3": np.select([(flow6 >= 0.53) & (flow24 >= 0.53) & (volume >= 1.25) & (basis_change >= 0),
                            (flow6 <= 0.47) & (flow24 <= 0.47) & (volume >= 1.25) & (basis_change <= 0)],
                           [1, -1], default=0),
    }, index=features.index)


class DerivativeStrategy(BaseStrategy):
    backtest_history_bars = RISK_BARS + 1
    rebalance_every_n_bars = 12
    deadband = 0.06

    def __init__(self, name, choices):
        self.name = name
        self.choices = choices

    def compute_targets(self, history, bar_ts):
        targets = dict.fromkeys(sorted(history), 0.0)
        vol, directions = {}, {}
        for symbol in targets:
            direction = self.choices[symbol][self.name].get(bar_ts, 0)
            if not direction:
                continue
            bars = recent_bars(history[symbol], bar_ts, self.backtest_history_bars, "close")
            if bars is not None:
                vol[symbol] = realized_vol(bars[0], RISK_BARS)
                directions[symbol] = int(direction)
        weights = capped_inverse_vol(vol, 1.0, 0.25)
        targets.update({s: weights[s] * directions[s] for s in weights})
        return targets


class CombinedS2D(BaseStrategy):
    rebalance_every_n_bars = 6
    backtest_history_bars = CovVolTargetTSMOMStrategy.backtest_history_bars

    def __init__(self, slow):
        self.name = f"S2-D+{slow.name}"
        self.fast = CovVolTargetTSMOMStrategy()
        self.slow = slow
        self.anchor = self.bucket = None
        self.slow_targets = {}

    def compute_targets(self, history, bar_ts):
        if self.anchor is None:
            self.anchor = bar_ts
        bucket = (bar_ts - self.anchor) // (BAR * self.slow.rebalance_every_n_bars)
        if bucket != self.bucket:
            self.slow_targets = self.slow.compute_targets(history, bar_ts)
            self.bucket = bucket
        return net_targets(self.fast.compute_targets(history, bar_ts), self.slow_targets, 0.60)


def audit_coverage(stamps, expected):
    actual = pd.DatetimeIndex(stamps).intersection(expected)
    return {"start_utc": actual[0].isoformat() if len(actual) else None,
            "end_utc": actual[-1].isoformat() if len(actual) else None,
            "rows": len(actual), "expected": len(expected),
            "missing_pct": 100 * (1 - len(actual) / len(expected)) if len(expected) else None}


def coverage_table(frames, features, start, oi_start, end):
    grid = regular_grid(start, end)
    grid = grid[grid + BAR <= CUTOFF]
    oi_grid = grid[grid >= oi_start]
    out = {}
    for symbol, frame in features.items():
        row = {}
        for kind in ("spot", "perp", "funding"):
            source = frames[kind].get(symbol)
            expected = grid[grid.hour % 8 == 0] if kind == "funding" else grid
            row[kind] = audit_coverage(source["timestamp"] if source is not None else [], expected)
        for kind, column, expected in (
            ("basis", "basis", grid), ("perp_flow", "perp_taker_buy_ratio", grid),
            ("spot_flow", "spot_taker_buy_ratio", grid), ("oi", "open_interest", oi_grid),
            ("long_short_ratio", "long_short_ratio", oi_grid),
        ):
            row[kind] = audit_coverage(frame.index[frame[column].notna()] if column in frame else [], expected)
        out[symbol] = row
    return out


def replay(panel, funding, spec, strategy, costs, start, end, work):
    guard_window(start, end)
    is_factor = isinstance(strategy, DerivativeStrategy)
    risk_settings = {"max_single_asset_weight": 0.25 if is_factor else 0.30,
                     "max_gross_exposure": 1.0 if is_factor else 1.20,
                     "rebalance_every_n_bars": getattr(strategy, "rebalance_every_n_bars", 6)}
    if is_factor:
        risk_settings["rebalance_deadband_weight"] = strategy.deadband
    risk = spec["risk"].model_copy(update=risk_settings)
    result, engine = _run(panel, funding, spec, costs, start, end, work, strategy=strategy, risk=risk)
    evaluated = attribute_engine_run(result, engine, panel, funding, spec, costs, start)
    if not math.isclose(sum(evaluated.contribution.values()), result.final_equity_usd - evaluated.initial_equity,
                        abs_tol=1e-6, rel_tol=0):
        raise AssertionError("QC-027 attribution does not reconcile")
    evaluated.bars["net_exposure"] = [snap.net_exposure for snap in result.ledger.snapshots]
    return evaluated


def windows(start, end):
    result = {"全可用窗口": (start, end)}
    for key, (left, right) in SUBWINDOWS.items():
        first, last = max(start, left), min(end, right)
        if last - first >= pd.Timedelta(days=14):
            result[key] = (first, last)
    return result


def metrics(evaluation, start, end):
    return {key: summary(evaluation, left, right) for key, (left, right) in windows(start, end).items()}


def correlation(x, y):
    x, y = x.align(y, join="inner")
    if len(x) < 2 or x.std() < 1e-8 or y.std() < 1e-8:
        return None
    value = float(x.corr(y))
    return value if math.isfinite(value) else None


def dependencies(base, candidate, start, end):
    benchmark = base.bars["equity"]
    drawdown = 1 - benchmark / benchmark.cummax().clip(lower=base.initial_equity)
    a = (benchmark / benchmark.shift(1, fill_value=base.initial_equity) - 1).loc[start:end]
    other = candidate.bars["equity"]
    b = (other / other.shift(1, fill_value=candidate.initial_equity) - 1).loc[start:end]
    underwater = drawdown.loc[start:end].ge(0.05)
    return {
        "bar_4h_corr": correlation(a, b),
        "daily_corr": correlation(_daily(base).loc[start:end], _daily(candidate).loc[start:end]),
        "base_drawdown_5pct_bar_corr": correlation(a[underwater], b[underwater]),
        "base_drawdown_5pct_bars": int(underwater.sum()),
    }


def study(frames, spec, start, oi_start, end, work):
    guard_window(start, end)
    guard_window(oi_start, end)
    for datasets in frames.values():
        for frame in datasets.values():
            if frame is not None:
                guard_frame(frame, start, end)
    symbols = tuple(spec["symbols"])
    panel = {symbol: guard_frame(frames["perp"][symbol], start, end)
             for symbol in symbols if frames["perp"].get(symbol) is not None}
    if len(panel) < 2 or not any(not frame.empty for frame in panel.values()):
        raise ValueError("Insufficient public perpetual candles for a replay")
    end = min(end, max(frame["timestamp"].max() for frame in panel.values() if not frame.empty))
    features = {
        s: feature_frame(*(frames[kind].get(s) for kind in ("spot", "perp", "funding", "oi")), start, end)
        for s in symbols
    }
    coverage = coverage_table(frames, features, start, oi_start, end)
    choices = {s: signals(feature) for s, feature in features.items()}
    rates = {}
    for s in panel:
        frame = frames["funding"].get(s)
        if frame is not None:
            rates[s] = frame.loc[frame["timestamp"].eq(frame["timestamp"].dt.floor("8h"))]
    published = spec["costs"].model_copy(update={
        "taker_fee": 0.0005, "slippage_bps": COST_BPS, "cost_multiplier": 1.0,
        "funding_rate_8h_default": 0.0,
    })
    tiers = {name: c for name, c in _costs(published).items() if name in {"taker_1x", "taker_2x"}}
    starts = {name: oi_start if name == "S3-B2" else start for name in CANDIDATES}
    # Count observations, not trade decisions; empty OI is explicitly untestable.
    valid_oi = sum(row["oi"]["rows"] for row in coverage.values())
    trials, baseline, results = [], {}, {name: {} for name in CANDIDATES}
    for tier, cost in tiers.items():
        for first in sorted(set(starts.values())):
            run = replay(panel, rates, spec, CovVolTargetTSMOMStrategy(), cost, first, end, work)
            baseline[tier, first] = run
            trials.append(trial(BASELINE, tier, first, end, metrics(run, first, end)))
        for name in CANDIDATES:
            first = starts[name]
            if name == "S3-B2" and not valid_oi:
                results[name][tier] = {"status": "DATA_UNAVAILABLE"}
                continue
            print(f"QC-027 replay {tier} {name}, plus S2-D combination", flush=True)
            standalone = replay(panel, rates, spec, DerivativeStrategy(name, choices), cost, first, end, work)
            mixed = replay(panel, rates, spec, CombinedS2D(DerivativeStrategy(name, choices)), cost, first, end, work)
            ref = baseline[tier, first]
            common = (standalone if first == oi_start else
                      replay(panel, rates, spec, DerivativeStrategy(name, choices), cost, oi_start, end, work))
            stand_metrics = metrics(standalone, first, end)
            combo_metrics = metrics(mixed, first, end)
            ref_metrics = metrics(ref, first, end)
            common_summary = summary(common, oi_start, end)
            diagnostics = {
                window: dependencies(ref, standalone, left, right)
                for window, (left, right) in windows(first, end).items()
            }
            results[name][tier] = {
                "status": "EVALUATED", "start_utc": first.isoformat(), "end_utc": end.isoformat(),
                "standalone": stand_metrics, "baseline": ref_metrics, "netted_60_40": combo_metrics,
                "correlation": diagnostics, "common_window": common_summary,
            }
            trials.append(trial(name, tier, first, end, stand_metrics))
            trials.append(trial(f"S2-D+{name}", tier, first, end, combo_metrics))
            if first != oi_start:
                trials.append(trial(name, tier, oi_start, end, {"全可用窗口": common_summary},
                                    variant="common_window"))
    verdicts = {}
    for name, row in results.items():
        stress = row["taker_2x"]
        if stress["status"] != "EVALUATED":
            verdicts[name] = {"verdict": "FAIL", "reason": "OI data unavailable"}
            continue
        single, base, combo = (stress[k]["全可用窗口"] for k in ("standalone", "baseline", "netted_60_40"))
        edge = single["return_pct"] > 0 and single["sharpe"] > 0
        ds = combo["sharpe"] - base["sharpe"]
        dd = combo["max_drawdown_pct"] - base["max_drawdown_pct"]
        incremental = ds >= -1e-9 and dd <= 1e-9 and (ds > 1e-9 or dd < -1e-9)
        verdicts[name] = {
            "verdict": "PASS" if edge and incremental else "FAIL",
            "positive_at_2x": edge, "non_dilutive_combo": incremental,
            "combo_2x_sharpe_delta": ds, "combo_2x_maxdd_delta_pp": dd,
        }
    ranking = sorted(
        (name for name in CANDIDATES if results[name]["taker_2x"]["status"] == "EVALUATED"),
        key=lambda name: (-results[name]["taker_2x"]["common_window"]["sharpe"], name),
    )
    return {
        "study": "QC-027", "requested_start_utc": start.isoformat(), "hard_cutoff_utc": CUTOFF.isoformat(),
        "last_replay_bar_utc": end.isoformat(), "oi_download_start_utc": oi_start.isoformat(),
        "results": results, "coverage": coverage, "common_window_ranking": ranking,
        "verdicts": verdicts, "trial_records": trials,
        "execution": {"price_and_funding": "Binance USD-M archive; funding cash flows on engine's 8H UTC grid",
                      "taker_1x_fee_bps": 5, "taker_1x_impact_bps": COST_BPS},
    }


def trial(name, tier, start, end, summaries, *, variant="main"):
    return {"strategy": name, "cost_tier": tier, "variant": variant, "split": "is_wave3_qc027",
            "start_utc": start.isoformat(), "end_utc": end.isoformat(), "metrics": summaries}


def render(report):
    lines = [
        "# QC-027 · Wave 3 OI、基差与主动成交失衡", "",
        f"硬截止 {report['hard_cutoff_utc']}。最后回放的 4H 开盘标签为 {report['last_replay_bar_utc']}。"
        "去掉截止日 20:00 的 K 线，因为收盘在截止后。所有研究记录仅存此报告配套 JSON。", "",
        "信号及回放价格来自 Binance Vision 现货、USD-M 永续，成本套用 BingX 每边 5 bps 费率及 "
        "QC-016 的 1.14 bps L2 冲击。2× 同时翻倍。缺失资金费结算现金流计零并计数；信号要求真实结算，"
        "不填补缺值。资金费和归因沿用引擎的 8H UTC 结算网格。", "",
        "OI 月度档案抽查未发现。日包清单核查早期深度，实拉连续最近 12 个月。"
        "滚动窗要求足额观测。OI 读取对应 4H 开盘时刻前最多 5 分钟内的实测 OI，撮合按下一根开盘。"
        "跌破完整观察要求时发零目标。", "",
        "## 数据覆盖", "",
        "K 线/基差/主动流按全需求区间 4H 网格；OI/多空比按实际下载窗口 4H 网格。"
        "缺失包括未上市阶段。固定 Top-12 回溯带有存活筛选，早期可交易币数随上市增加。", "",
        "[Binance 公共档案字段定义](https://github.com/binance/binance-public-data#data-information)", "",
    ]
    cols = ("spot", "perp", "basis", "perp_flow", "spot_flow", "funding", "oi", "long_short_ratio")
    lines.extend(_table(["合约", *cols], [
        [symbol, *(rows[key]["missing_pct"] for key in cols)] for symbol, rows in report["coverage"].items()
    ]))
    lines.extend(["", "### 每币每源起止与覆盖缺口", ""])
    lines.extend(_table(["合约", "来源/特征", "首根 UTC", "末根 UTC", "观测", "期望", "缺失 %"], [
        [symbol, key, row["start_utc"], row["end_utc"], row["rows"], row["expected"], row["missing_pct"]]
        for symbol, rows in report["coverage"].items() for key, row in rows.items()
    ]))
    lines.extend(["", "### Binance Vision OI 日包清单", ""])
    lines.extend(_table(["合约", "最早日包", "最晚日包", "档案数", "区间缺包 %", "不可达"], [
        [symbol, row.get("first_archive_date"), row.get("last_archive_date"),
         row.get("listed_daily_archives"), row.get("unlisted_pct"), row.get("inventory_error")]
        for symbol, row in report.get("oi_archive_inventory", {}).items()
    ]))
    lines.extend(["", "### BingX 公开能力探测", "",
                  "仅记录字段可用性，即时价格和 OI 数值未进入研究。逐笔成交的买卖主动方需自行聚合；"
                  "Binance 历史原生 Taker 成交量口径用于本次回放。", "",
                  "[BingX 公共永续行情接口](https://github.com/BingX-API/api-ai-skills/blob/main/skills/swap-market/api-reference.md)", ""])
    for key, row in report.get("bingx_capability", {}).items():
        flags = ", ".join(f"{field}={'有' if found else '无'}" for field, found in row.get("field_flags", {}).items())
        lines.append(f"- {key} · {flags or row.get('error', '无字段')}（code={row.get('code', '—')}）")
    lines.extend(["", "## 固定原型", "",
                  "- S3-B1。42 根基差滚动中枢偏离 ±1.25 个标准差，要求前 24 小时已结算资金费同向补偿。",
                  "- S3-B2。24 小时 OI 跌 5% 且深度贴水做多；OI 涨 8%、价格涨 3%、极端升水且资金费非负做空。",
                  "- S3-B3。6/24 根主动买盘占比同时偏离 53%/47%，永续/现货成交额比至少为前期中位数 1.25 倍，基差趋势同向。",
                  "- 原型每 12 根更新，死区 0.06。反波动率配权、单币 0.25、总敞口 1.00。合流挂 60% S2-D、40% 原型，"
                  "每 6 根评估总目标，原型仍按 12 根更新；账户单币 0.30、总敞口 1.20。", ""])
    fields = {"return_pct": "累计 ％", "sharpe": "Sharpe", "max_drawdown_pct": "MaxDD ％",
              "ann_turnover_x": "年换手", "long_price_pnl_usd": "多头 USD", "short_price_pnl_usd": "空头 USD",
              "funding_usd": "资金费 USD", "execution_cost_usd": "执行 USD", "net_pnl_usd": "净损益 USD"}
    lines.extend(["## 收益和归因", ""])
    lines.extend(_table(["原型", "模式", "成本", "窗口", *fields.values()], [
        [name, mode, tier, window, *(row[k] for k in fields)]
        for name, tiers in report["results"].items() for tier, evaluated in tiers.items()
        if evaluated["status"] == "EVALUATED"
        for mode in ("standalone", "baseline", "netted_60_40")
        for window, row in evaluated[mode].items()
    ]))
    lines.extend(["", "## 与 S2-D 的相关性", ""])
    lines.extend(_table(["原型", "成本", "窗口", "4H", "UTC 日", "S2-D 回撤 ≥5% 时 4H", "回撤根数"], [
        [name, tier, window, row["bar_4h_corr"], row["daily_corr"],
         row["base_drawdown_5pct_bar_corr"], row["base_drawdown_5pct_bars"]]
        for name, tiers in report["results"].items() for tier, evaluated in tiers.items()
        if evaluated["status"] == "EVALUATED" for window, row in evaluated["correlation"].items()
    ]))
    order = "、".join(report["common_window_ranking"]) or "无"
    lines.extend(["", "## 淘汰", "", f"共同 OI 样本窗口 2× Sharpe 排序为 {order}。",
                  "PASS 要求 2× 单跑累计收益及 Sharpe 都为正，并且合流 Sharpe 与最大回撤均无劣化、至少一项改善。", ""])
    lines.extend(_table(["原型", "共同期 2× Sharpe", "共同期成交", "裁决", "2× 单跑正",
                         "2× 合流通过", "Sharpe 差", "MaxDD 差 pp"], [
        [name, report["results"][name]["taker_2x"].get("common_window", {}).get("sharpe"),
         report["results"][name]["taker_2x"].get("common_window", {}).get("fills"),
         row["verdict"], row.get("positive_at_2x"), row.get("non_dilutive_combo"),
         row.get("combo_2x_sharpe_delta"), row.get("combo_2x_maxdd_delta_pp")]
        for name, row in report["verdicts"].items()
    ]))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 25), default=16)
    args = parser.parse_args()
    output = [Path("reports/wave3_oi_basis.json"), Path("reports/wave3_oi_basis.md")]
    if any(path.exists() for path in output):
        parser.error("QC-027 reports already exist")
    specs, _ = frozen_specs(Path("configs/universe.yaml"))
    spec = specs["tsmom_multispeed"]
    with httpx.Client(timeout=12.0, trust_env=False,
                      limits=httpx.Limits(max_connections=args.workers)) as http:
        client = PublicClient(http)
        frames, downloads, inventories = load_sources(client, Path("data/derivatives"), spec["symbols"], args.workers)
        live_capability = capability(client)
    with TemporaryDirectory() as tmp:
        report = study(frames, spec, START, OI_START, CUTOFF, Path(tmp))
    report.update(downloads=downloads, oi_archive_inventory=inventories, bingx_capability=live_capability)
    for path, content in zip(output, (json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False), render(report)),
                             strict=True):
        with path.open("x", encoding="utf-8") as handle:
            handle.write(content)
    print("QC-027 finished", flush=True)


if __name__ == "__main__":
    main()
