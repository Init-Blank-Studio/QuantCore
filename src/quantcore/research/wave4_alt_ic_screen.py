"""QC-035 fixed Spearman/HAC, decay and 30 bps screen for public alternate signals."""

from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from quantcore.data.alt_signals_feed import CACHE, CANDLE, CUTOFF, START, checked, isolated_path, load
from quantcore.research.live_readiness_1a import _table
from quantcore.research.validate_1a import frozen_specs
from quantcore.research.wave3_oi_basis import COST_BPS, DerivativeStrategy, signals
from quantcore.research.wave3_oi_fullhist import (
    CANDIDATE, FULL_START, LAST_BAR, BlendedS2D, fetch_oi, load_existing,
)
from quantcore.research.wave3_oi_stress import prepare
from quantcore.research.live_readiness_1a import _run

BTC = "BTC/USDT:USDT"
ETH = "ETH/USDT:USDT"
TOP12 = "Top12-EW"
HORIZONS = (4, 12, 24, 72)
EDGE_BPS = 30.0
TIME_QUANTILE_WINDOW = pd.Timedelta(days=180)
MIN_TIME_HISTORY = 42
MIN_LISTING_HISTORY = 12
MIN_PANEL = 5


def read_group(root, relative):
    files = sorted(isolated_path(root, relative).glob("*.parquet"))
    pieces = [load(root, p.relative_to(isolated_path(root, ""))) for p in files]
    return checked(pd.concat(pieces, ignore_index=True)) if pieces else None


def coverage(frame, expected):
    series = pd.DatetimeIndex(frame["timestamp"] if frame is not None else [], tz="UTC")
    known = expected.intersection(series)
    return {"first_utc": known[0].isoformat() if len(known) else None,
            "last_utc": known[-1].isoformat() if len(known) else None,
            "observations": len(known), "possible": len(expected),
            "missing_pct": 100 * (1 - len(known) / len(expected)) if len(expected) else None}


def dvol_features(hourly, prices, hours):
    freq = f"{hours}h"
    dvol, rv = {}, {}
    for symbol in (BTC, ETH):
        table = hourly[symbol]
        if table is None:
            continue
        prices_4h = prices[symbol].set_index("timestamp")["close"]
        closes = prices_4h.set_axis(prices_4h.index + CANDLE)
        returns = np.log(closes.reindex(pd.date_range(START, CUTOFF.floor("4h"), freq="4h"))).diff()
        rv_4h = 100 * math.sqrt(365 * 6) * returns.rolling(30 * 6, min_periods=30 * 6).std()
        window = table.set_index("timestamp")["dvol"].resample(freq, label="right", closed="right")
        dvol[symbol] = window.last().where(window.count().eq(hours)).loc[:CUTOFF]
        rv[symbol] = rv_4h.reindex(dvol[symbol].index)
    result = {}
    for symbol, values in dvol.items():
        name = symbol.split("/")[0]
        n = 30 * 24 // hours
        prior = values.shift(1).rolling(n, min_periods=n)
        std = prior.std()
        result[f"{name}_DVOL_Z"] = (values - prior.mean()) / std.where(std > 0)
        result[f"{name}_VRP"] = values - rv[symbol]
    if BTC in dvol and ETH in dvol:
        result["ETH_MINUS_BTC_DVOL"] = dvol[BTC] - dvol[ETH]
    return result


def funding_features(binance, bybit, okx, symbols):
    output = {"cross_venue_funding_spread": [], "cross_venue_funding_extreme": [],
              "binance_funding_matched": [], "binance_funding_extreme_matched": []}
    grid = pd.date_range(START, CUTOFF.floor("8h"), freq="8h")
    overlap = {}
    for symbol in symbols:
        others = pd.DataFrame(index=grid)
        for name, venue in (("bybit", bybit), ("okx", okx)):
            rows = venue[symbol]
            if rows is not None:
                stamps = rows["timestamp"].dt.floor("s")
                pairs = rows.assign(timestamp=stamps)
                pairs = pairs.loc[~pairs["timestamp"].duplicated(keep=False)]
                others[name] = pairs.set_index("timestamp")["funding_rate"].reindex(grid)
        base = binance.get(symbol)
        if base is None or not len(others.columns):
            overlap[symbol] = {"paired_any": 0, "paired_both": 0}
            continue
        baseline = base.set_index("timestamp")["funding_rate"].reindex(grid)
        peer = others.mean(axis=1)
        matched = baseline.notna() & peer.notna()
        extremes = (baseline.ge(0.0001) & others.ge(0.0001).any(axis=1)) | (
            baseline.le(-0.0001) & others.le(-0.0001).any(axis=1)
        )
        overlap[symbol] = {"paired_any": int(matched.sum()),
                           "paired_both": int((matched & others.notna().sum(axis=1).eq(2)).sum())}
        factors = {
            "cross_venue_funding_spread": -(baseline - peer).where(matched),
            "cross_venue_funding_extreme": (-(baseline + peer) / 2).where(matched & extremes),
            "binance_funding_matched": -baseline.where(matched),
            "binance_funding_extreme_matched": -baseline.where(matched & extremes),
        }
        for name, series in factors.items():
            output[name].append(as_signal(series, symbol))
    return {name: pd.concat(parts, ignore_index=True) if parts else empty_signal()
            for name, parts in output.items()}, overlap


def as_signal(series, symbol):
    useful = series.dropna()
    return pd.DataFrame({"timestamp": useful.index, "symbol": symbol, "score": useful.to_numpy()})


def empty_signal():
    return pd.DataFrame({"timestamp": pd.DatetimeIndex([], tz="UTC"),
                         "symbol": pd.Series(dtype=str), "score": pd.Series(dtype=float)})


def listing_features(prices, funding, cohort):
    result = {"listing_day1_peak_giveback": [], "listing_week1_funding_extreme": [], "listing_volatility_cooling": []}
    for symbol, metadata in cohort.items():
        first = pd.Timestamp(metadata["first_full_4h_open_utc"])
        bars = prices[symbol].set_index("timestamp")
        rates = funding[symbol].set_index("timestamp")["funding_rate"]
        day1 = first + pd.Timedelta(days=1)
        first_bars = bars.loc[first:day1 - CANDLE]
        if len(first_bars) == 6:
            retracement = (first_bars["high"].max() - first_bars["close"].iloc[-1]) / first_bars["open"].iloc[0]
            result["listing_day1_peak_giveback"].append((day1, symbol, -retracement))
        week = first + pd.Timedelta(days=7)
        expected = pd.date_range(first.ceil("8h"), (week - pd.Timedelta(seconds=1)).floor("8h"), freq="8h")
        settled = rates.reindex(expected)
        if len(settled) and settled.notna().all():
            result["listing_week1_funding_extreme"].append((week, symbol, -settled.loc[settled.abs().idxmax()]))
        closes = bars["close"]
        closed = closes.set_axis(closes.index + CANDLE).reindex(
            pd.date_range(first + CANDLE, first + pd.Timedelta(days=30), freq=CANDLE),
        )
        returns = np.log(closed).diff()
        vol = returns.rolling(18, min_periods=18).std()
        cooling = vol.shift(18) - vol
        for stamp in pd.date_range(week, first + pd.Timedelta(days=30), freq="D"):
            value = cooling.at[stamp]
            if math.isfinite(value):
                result["listing_volatility_cooling"].append((stamp, symbol, value))
    return {name: pd.DataFrame(values, columns=["timestamp", "symbol", "score"]) if values else empty_signal()
            for name, values in result.items()}


def label_returns(factors, prices, horizon):
    if horizon <= 0 or horizon % 4:
        raise ValueError("QC-035 invalid forward horizon")
    if factors.empty:
        return factors.assign(entry=pd.NaT, terminal=pd.NaT, forward=np.nan)
    guard_stamps(factors["timestamp"])
    # Forecasts are known at timestamp. Trade at the next strictly later 4H open.
    frame = factors.copy()
    frame["entry"] = frame["timestamp"].dt.floor("4h") + CANDLE
    frame["terminal"] = frame["entry"] + pd.Timedelta(hours=horizon)
    frame = frame.loc[frame["terminal"].le(CUTOFF)].copy()
    output = []
    for symbol, group in frame.groupby("symbol", sort=False):
        if symbol == TOP12:
            forward = pd.DataFrame({
                s: marks.reindex(group["terminal"]).to_numpy() / marks.reindex(group["entry"]).to_numpy() - 1
                for s, marks in prices.items()
            }).mean(axis=1, skipna=False).to_numpy()
        else:
            marks = prices.get(symbol)
            if marks is None:
                continue
            forward = marks.reindex(group["terminal"]).to_numpy() / marks.reindex(group["entry"]).to_numpy() - 1
        output.append(group.assign(forward=forward))
    return (pd.concat(output, ignore_index=True).replace([np.inf, -np.inf], np.nan)
            if output else frame.assign(forward=np.nan))


def guard_stamps(values):
    stamps = pd.DatetimeIndex(values)
    if stamps.isna().any() or (stamps < START).any() or (stamps > CUTOFF).any():
        raise ValueError("QC-035 future or unapproved signal timestamps")


def rank_arrays(scores, outcomes):
    x = pd.Series(scores).rank().to_numpy(dtype=float)
    y = pd.Series(outcomes).rank().to_numpy(dtype=float)
    sx, sy = x.std(), y.std()
    if len(x) < 3 or min(sx, sy) <= 1e-12:
        return None
    return (x - x.mean()) / sx, (y - y.mean()) / sy


def nw_t(values, dates, estimate, bandwidth):
    """Bartlett HAC over 4H timestamp clusters, with calendar gaps retained."""
    if len(values) < 3:
        return None
    slots = (pd.DatetimeIndex(dates) - START) // CANDLE
    origin = int(slots.min())
    series = np.bincount(np.asarray(slots - origin, dtype=int), weights=values)
    variance = float(series @ series)
    for lag in range(1, min(bandwidth, len(series) - 1) + 1):
        variance += 2 * (1 - lag / (bandwidth + 1)) * float(series[lag:] @ series[:-lag])
    se = math.sqrt(max(variance, 0)) / len(values)
    return estimate / se if se > 1e-12 else None


def rank_ic(frame, kind, horizon):
    valid = frame.dropna(subset=["score", "forward"]).sort_values("timestamp")
    overlap = max(0, horizon // 4 - 1)
    if kind == "panel":
        groups = valid.groupby("timestamp")
        ranks = groups[["score", "forward"]].rank()
        stamps = valid["timestamp"]
        ranked = ranks - ranks.groupby(stamps).transform("mean")
        a, b = ranked["score"], ranked["forward"]
        counts = groups.size()
        xy = (a * b).groupby(stamps).sum()
        norm = np.sqrt((a * a).groupby(stamps).sum() * (b * b).groupby(stamps).sum())
        collected = (xy / norm.where(norm.gt(0))).loc[counts.ge(MIN_PANEL)].dropna()
        if collected.empty:
            return {"ic": None, "t": None, "n": 0, "rows": len(valid), "hac_lag_4h": overlap}
        dates, values = collected.index, collected.to_numpy()
        estimate = float(values.mean())
        influence = values - estimate
    else:
        ranks = rank_arrays(valid["score"], valid["forward"]) if len(valid) >= 3 else None
        if ranks is None:
            return {"ic": None, "t": None, "n": len(valid), "rows": len(valid), "hac_lag_4h": overlap}
        x, y = ranks
        estimate = float(np.mean(x * y))
        influence = x * y - 0.5 * estimate * (x * x + y * y)
        dates = valid["timestamp"]
    n = len(influence)
    bandwidth = max(overlap, int(4 * (n / 100) ** (2 / 9)))
    return {"ic": estimate, "t": nw_t(influence, dates, estimate, bandwidth), "n": n,
            "rows": len(valid), "hac_lag_4h": bandwidth}


def causal_positions(factors, kind):
    decisions = factors.loc[factors["score"].notna()].sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    directions = pd.Series(0, index=decisions.index, dtype=int)
    history_times, history_values = [], []
    left = 0
    for stamp, rows in decisions.groupby("timestamp", sort=True):
        if kind == "panel":
            if len(rows) >= MIN_PANEL and rows["score"].nunique() > 1:
                size = max(1, len(rows) // 5)
                ranked = rows.sort_values(["score", "symbol"])
                directions.loc[ranked.index[:size]] = -1
                directions.loc[ranked.index[-size:]] = 1
            continue
        minimum = MIN_LISTING_HISTORY if kind == "listing" else MIN_TIME_HISTORY
        if kind != "listing":
            while left < len(history_times) and history_times[left] < stamp - TIME_QUANTILE_WINDOW:
                left += 1
        prior = history_values[left:]
        if len(prior) >= minimum:
            low, high = np.quantile(prior, [0.2, 0.8])
            if low < high:
                directions.loc[rows.index] = np.select(
                    [rows["score"] <= low, rows["score"] >= high], [-1, 1], default=0,
                )
        history_times.extend([stamp] * len(rows))
        history_values.extend(rows["score"])
    return decisions.assign(direction=directions)


def correlation(a, b):
    pair = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(pair) < 3 or (pair.std() <= 1e-12).any():
        return {"pairs": len(pair), "corr": None}
    value = float(pair["a"].corr(pair["b"]))
    return {"pairs": len(pair), "corr": value if math.isfinite(value) else None}


def compatibility(trades, equity):
    if trades.empty:
        return {key: {"pairs": 0, "corr": None} for key in ("full", "dd3", "dd5")}
    selected = trades.groupby("timestamp")[["signed_return", "entry", "terminal"]].agg(
        signed_return=("signed_return", "mean"), entry=("entry", "first"), terminal=("terminal", "first"),
    )
    start = equity.reindex(selected["entry"]).to_numpy()
    finish = equity.reindex(selected["terminal"]).to_numpy()
    reference = pd.Series(finish / start - 1, index=selected.index)
    dd = (1 - equity / equity.cummax()).reindex(selected["entry"]).to_numpy()
    return {
        "full": correlation(selected["signed_return"], reference),
        "dd3": correlation(selected["signed_return"].where(dd >= .03), reference),
        "dd5": correlation(selected["signed_return"].where(dd >= .05), reference),
    }


def assess(name, family, target, frequency, kind, features, quotes, horizons, equity):
    fixed = causal_positions(features, kind)
    trials = []
    for horizon in horizons:
        joined = label_returns(fixed, quotes, horizon)
        core = rank_ic(joined, kind, horizon)
        years = {str(y): rank_ic(frame, kind, horizon) for y, frame in joined.groupby(joined["timestamp"].dt.year)}
        present = [(int(y), row["ic"]) for y, row in years.items() if row["ic"] is not None]
        slope = float(np.polyfit(*zip(*present), 1)[0]) if len(present) >= 2 else None
        early = [v for y, v in present if y in (2021, 2022)]
        recent = [v for y, v in present if y in (2024, 2025)]
        decay = bool(early and recent and np.mean(early) > 0 and np.mean(recent) <= 0.2 * np.mean(early))
        fills = joined.loc[joined["direction"].ne(0) & joined["forward"].notna()].copy()
        fills["signed_return"] = fills["forward"] * fills["direction"]
        gross = 10_000 * float(fills["signed_return"].mean()) if len(fills) else None
        reason = ("NO_DATA" if core["ic"] is None or gross is None else
                  "EDGE_LT_30_BPS" if gross < EDGE_BPS else
                  "LATE_DECAY" if decay else "NONPOSITIVE_IC" if core["ic"] <= 0 else "PASS")
        risk_ic = None
        if family == "DVOL":
            risk_sign = -1 if name == "ETH_MINUS_BTC_DVOL" else 1
            risk_panel = joined.assign(score=risk_sign * joined["score"], forward=joined["forward"].abs())
            risk_ic = rank_ic(risk_panel, kind, horizon)
        trials.append({
            "source": family, "factor": name, "target": target, "frequency": frequency, "horizon_hours": horizon,
            "ic": core, "forward_abs_move_ic": risk_ic, "annual_ic": years, "annual_ic_slope": slope, "late_decay": decay,
            "gross_edge_bps": gross, "gross_30bps_gap": gross - EDGE_BPS if gross is not None else None,
            "trades": len(fills), "long_trades": int(fills["direction"].eq(1).sum()),
            "short_trades": int(fills["direction"].eq(-1).sum()),
            "complement": compatibility(fills, equity), "verdict": "PASS" if reason == "PASS" else "FAIL",
            "reason": reason, "latest_forward_end": (joined.loc[joined["forward"].notna(), "terminal"].max().isoformat()
                                                       if joined["forward"].notna().any() else None),
        })
    return trials


def existing_panel(workspace):
    from quantcore.research.wave3_oi_fullhist import CACHE as DERIVATIVE_CACHE

    spec = frozen_specs(workspace / "configs/universe.yaml")[0]["tsmom_multispeed"]
    symbols = tuple(spec["symbols"])
    root = workspace / DERIVATIVE_CACHE
    frames = load_existing(root, symbols)
    oi, counts = fetch_oi(root, symbols, 12, download=False)
    if any(v.get("uncached") for v in counts.values()):
        raise ValueError("Missing bounded QC-029 OI reference data")
    frames["oi"] = oi
    panel, rates, features = prepare(frames, symbols, LAST_BAR)
    costs = spec["costs"].model_copy(update={"taker_fee": 0.0005, "slippage_bps": COST_BPS,
                                               "cost_multiplier": 2.0, "funding_rate_8h_default": 0.0})
    risk = spec["risk"].model_copy(update={"max_single_asset_weight": .30, "max_gross_exposure": 1.2,
                                          "rebalance_every_n_bars": 6})
    model = BlendedS2D("BLEND-85-15", 0.85, DerivativeStrategy(CANDIDATE, {s: signals(f) for s, f in features.items()}))
    with TemporaryDirectory() as work:
        result, _ = _run(panel, rates, spec, costs, FULL_START, LAST_BAR, Path(work), strategy=model, risk=risk)
    equity = result.snapshots.set_index("timestamp")["equity_usd"]
    equity.index += CANDLE
    return symbols, panel, rates, equity


def run(workspace):
    manifest = json.loads(isolated_path(workspace, "manifest.json").read_text(encoding="utf-8"))
    if manifest["cutoff_utc"] != CUTOFF.isoformat():
        raise ValueError("QC-035 wrong isolated source cutoff")
    symbols, panel, rates, equity = existing_panel(workspace)
    prices = {s: checked(f.loc[f["timestamp"].ge(START)]).set_index("timestamp")["open"] for s, f in panel.items()}
    hourly = {s: read_group(workspace, f"dvol/{s.split('/')[0]}") for s in (BTC, ETH)}
    venues = {v: {s: read_group(workspace, f"{v}/{s.split('/')[0]}") for s in symbols} for v in ("bybit", "okx")}
    alternate = isolated_path(workspace, "launch_verified.json")
    launch_audit = json.loads(alternate.read_text(encoding="utf-8")) if alternate.exists() else manifest["listings"]
    cohort = {s: {**v, "first_full_4h_open_utc":
                  (pd.Timestamp(v["first_trade_minute_utc"]).floor("4h") + CANDLE).isoformat()}
              for s, v in launch_audit["selected"].items()}
    listing_prices = {s: load(workspace, f"listing/{s}/price.parquet") for s in cohort}
    listing_funding = {s: load(workspace, f"listing/{s}/funding.parquet") for s in cohort}
    listing_quotes = {s: f.set_index("timestamp")["open"] for s, f in listing_prices.items()}
    grid_1h = pd.date_range(START + pd.Timedelta(hours=1), CUTOFF.floor("h"), freq="h")
    grid_8h = pd.date_range(START, CUTOFF.floor("8h"), freq="8h")
    coverage_data = {
        "dvol": {s: coverage(f, grid_1h) for s, f in hourly.items()},
        **{v: {s: coverage(f, grid_8h) for s, f in rows.items()} for v, rows in venues.items()},
        "binance": {s: coverage(rates.get(s), grid_8h) for s in symbols},
    }
    trials = []
    for hours in (4, 24):
        features = dvol_features(hourly, panel, hours)
        for name in ("BTC_DVOL_Z", "ETH_DVOL_Z", "BTC_VRP", "ETH_VRP", "ETH_MINUS_BTC_DVOL"):
            series = features.get(name, pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")))
            for target in (BTC, ETH, TOP12):
                trials.extend(assess(name, "DVOL", target, f"{hours}h", "time", as_signal(series, target),
                                     prices, HORIZONS, equity))
        print(f"QC-035 DVOL {hours}h screen complete", flush=True)
    cross, overlaps = funding_features(rates, venues["bybit"], venues["okx"], symbols)
    for name, f in cross.items():
        trials.extend(assess(name, "Funding", "Top12 cross-section", "8h", "panel", f, prices, HORIZONS, equity))
    for name, f in listing_features(listing_prices, listing_funding, cohort).items():
        trials.extend(assess(name, "Listings", "New listings", "event", "listing", f, listing_quotes,
                             (*HORIZONS, 168), equity))
    passing = [t for t in trials if t["verdict"] == "PASS" and not t["factor"].startswith("binance_funding_")]
    strong = sorted(passing, key=lambda x: (-(x["ic"]["t"] or 0), -x["gross_edge_bps"]))
    shortlist = []
    for row in strong:
        if not any(item["source"] == row["source"] for item in shortlist):
            shortlist.append({k: row[k] for k in ("source", "factor", "target", "frequency", "horizon_hours", "ic",
                                                  "gross_edge_bps", "trades", "complement")})
        if len(shortlist) == 2:
            break
    recovery = isolated_path(workspace, "recovery_sources.json")
    retried = isolated_path(workspace, "recovery_sources_retry.json")
    repaired = {"initial": json.loads(recovery.read_text(encoding="utf-8")) if recovery.exists() else {},
                "retry": json.loads(retried.read_text(encoding="utf-8")) if retried.exists() else {}}
    return {
        "study": "QC-035", "cutoff_utc": CUTOFF.isoformat(), "coverage": coverage_data,
        "pairing_by_symbol": overlaps, "trial_records": trials, "shortlist": shortlist,
        "source_status": manifest["source_status"], "source_recovery": repaired,
        "listing_cohort": {**launch_audit, "selected": cohort},
        "archive_complete_cohort_count": sum(row["complete_first_30d_4h"] and row["complete_first_7d_8h_funding"]
                                            for row in cohort.values()),
        "live_capabilities": manifest["live_capabilities"],
    }


def display_table(report):
    rows = [
        "# QC-035 · 非 K 线替代数据 IC 速筛", "",
        f"全部信号和前瞻终点硬截止 {report['cutoff_utc']}。本轮仅做 IC、衰减与成本速筛。", "",
        "方向事前固定。DVOL Z 和 VRP 较高主要测试恐慌后的反弹，ETH-BTC 隐波差越大取越低的方向评分。"
        "跨所用 Binance 减其他所平均的反向差，费率极端要求至少两所同号且每期达到 1 bp。"
        "普通割裂与极端样本都各测同样本的反向单所 Binance 对照。首日回吐越多评分越低，首周极端资金费取反，波动回落越多评分越高。", "",
        "信号发布后下一根 4H 开盘起计前瞻。时序和新币采用全局 Spearman，资金费截面采用逐时 Spearman 的均值。"
        "HAC 用实际 4H 日历聚类、Bartlett 权重，带宽至少包含收益重叠。缺失不插值。", "",
        "毛利为每笔方向化前瞻收益等权平均。截面当时取两端五分位，时序用此前 180 天，新币用此前事件的五分位，"
        "阈值只用当时已知评分。小于 30 bps、非正正向 IC、无法评估或 2024–2025 的正向 IC 不及 2021–2022 的 20% 均淘汰。"
        "HAC 作为强弱证据，名单按 HAC t 值排列，仅保留最多两个数据源。", "",
        "DVOL 另以未来绝对涨跌的 Rank IC 衡量波动体制，方向成本闸刀仍只看有方向收益。", "",
        "与 BLEND-85-15 对比用同一持有区间的重叠收益，在 2× 费用下计算 4H 复合权益变化。"
        "回撤分组取成交前已知的权益状态。Top-12 等权目标要求十二币起止同时可见。", "",
        "## 源覆盖", "",
    ]
    rows.extend(_table(["源", "币", "开始 UTC", "结束 UTC", "有效", "期望", "缺失 %"], [
        [source, symbol, row["first_utc"], row["last_utc"], row["observations"], row["possible"], row["missing_pct"]]
        for source, symbols in report["coverage"].items() for symbol, row in symbols.items()
    ]))
    rows.extend(["", "OKX 常规历史端点在本样本返回空；官方有界月包用于补足。只下载文件名在截止月及之前的月包。 [OKX 官方市场历史数据](https://www.okx.com/docs-v5/en/#public-data-rest-api-get-historical-market-data)",
                 "Bybit 走公开、按上下界切分的历史费率请求。 [Bybit 历史费率](https://bybit-exchange.github.io/docs/v5/market/history-fund-rate)",
                 "", "## 跨所同步样本", ""])
    rows.extend(_table(["币", "Binance + 至少一所", "三所都可用"], [
        [s, r["paired_any"], r["paired_both"]] for s, r in report["pairing_by_symbol"].items()
    ]))
    rows.extend(["", "## 新币真实档案样本", "",
                 "按档案币种名称固定哈希顺序抽样，使用有日期上限的最早归档，不用当前在售列表。"
                 "上线代理为首个有成交量的 1 分钟档案，测量从严格晚于该分钟标签的下一根 4H 开盘起算。 [Binance 公开市场档案](https://github.com/binance/binance-public-data#data-information) "
                 "主样本不按未来 30 天是否连续筛选。每个因子只要求当时已经结束的观察窗完整，前瞻终点缺失单独剔除。", ""])
    rows.extend(_table(["新币", "首笔可见分钟", "首根完整 4H 开盘", "4H 行数", "资金费行数"], [
        [name, item["first_trade_minute_utc"], item["first_full_4h_open_utc"], item["ohlcv_rows"], item["funding_rows"]]
        for name, item in report["listing_cohort"]["selected"].items()
    ]))
    rows.extend(["", "## IC、年度衰减与 30 bps 闸刀", ""])
    rows.extend(_table(["源", "因子", "目标", "频率", "前瞻 h", "IC", "HAC t", "IC 样本", "年度 IC",
                        "年斜率", "毛利 bps", "交易数", "未来绝对涨跌 IC", "BLEND 全期", "DD≥3%", "DD≥5%", "裁决"], [
        [r["source"], r["factor"], r["target"], r["frequency"], r["horizon_hours"], r["ic"]["ic"], r["ic"]["t"],
         r["ic"]["n"], "; ".join(f"{year} {item['ic']:.4f}" for year, item in r["annual_ic"].items()
                                if item["ic"] is not None),
         r["annual_ic_slope"], r["gross_edge_bps"], r["trades"], (r["forward_abs_move_ic"] or {}).get("ic"),
         r["complement"]["full"]["corr"],
         r["complement"]["dd3"]["corr"], r["complement"]["dd5"]["corr"], r["reason"]]
        for r in report["trial_records"]
    ]))
    rows.extend(["", "## 公开接口与运维", "",
                 "接口只检验无密钥结构；当前返回值不进入研究。Deribit 需维护小时数据及收盘对齐；"
                 "Bybit/OKX 需核查各币资金费频率、结算时间和免费保留期。"
                 "BingX 合约接口可发现当前挂牌字段，历史上市时间仍需归档证据。", ""])
    rows.extend(_table(["接口", "HTTP/错误", "交易所代码", "字段"], [
        [name, row.get("http", row.get("error")), row.get("venue_code"), ", ".join(row.get("fields", []))]
        for name, row in report["live_capabilities"].items()
    ]))
    rows.extend(["", "## 下一轮名单", ""])
    rows.extend(_table(["源", "因子", "目标", "频率", "前瞻 h", "IC", "HAC t", "毛利 bps", "交易数"], [
        [r["source"], r["factor"], r["target"], r["frequency"], r["horizon_hours"], r["ic"]["ic"],
         r["ic"]["t"], r["gross_edge_bps"], r["trades"]] for r in report["shortlist"]
    ]))
    if not report["shortlist"]:
        rows.append("没有通过的候选。")
    return "\n".join(rows) + "\n"


def main():
    root = Path.cwd()
    report = run(root)
    files = (
        (root / "reports/wave4_alt_ic_screen.json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
        (root / "reports/wave4_alt_ic_screen.md", display_table(report)),
    )
    for path, content in files:
        with path.open("x", encoding="utf-8") as file:
            file.write(content)
    print("QC-035 screen complete", flush=True)


if __name__ == "__main__":
    main()
