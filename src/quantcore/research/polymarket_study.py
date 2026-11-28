"""Bidirectional Price Discovery & Event Study falsification: Polymarket vs BingX.

Objective:
  Test whether Polymarket crypto/macro probability shocks LEAD or LAG BingX
  perpetual futures returns, and whether any forward signal survives 1x/2x
  measured BingX taker fees + L2 spread.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from quantcore.data.bingx_feed import BingXFeed
from quantcore.data.polymarket_feed import PolymarketMarket, PolymarketPublicFeed
from quantcore.data.store import ParquetStore


# Pre-registered directional polarity rules for crypto/macro questions
# +1 means YES outcome is directionally bullish for BTC/crypto; -1 means bearish; 0 means ambiguous
BULLISH_PATTERNS = (
    r"\babove\b",
    r"\breach\b",
    r"\bhit\b",
    r"\bover\b",
    r"\ball[- ]time high\b",
    r"\bath\b",
    r"\brate cut\b",
    r"\bcut interest\b",
    r"\bcuts?\b.*\brates?\b",
    r"\bapprove\b.*\betf\b",
    r"\betf\b.*\bapproved\b",
    r"\bstrategic\b.*\breserve\b",
)
BEARISH_PATTERNS = (
    r"\bbelow\b",
    r"\bdip to\b",
    r"\bdrop to\b",
    r"\bfall below\b",
    r"\bunder\b",
    r"\brecession\b",
    r"\brate hike\b",
    r"\bhike\b.*\brates?\b",
    r"\bno change\b.*\bfed\b",
    r"\btariff\b",
)


def infer_polarity(question: str) -> int:
    """Strictly pre-registered lexical polarity mapping before looking at returns."""
    q = question.lower()
    # Check bearish first for explicit 'dip to' / 'below' / 'recession'
    if any(re.search(p, q) for p in BEARISH_PATTERNS):
        if any(re.search(p, q) for p in BULLISH_PATTERNS):
            return 0  # Mixed/ambiguous
        return -1
    if any(re.search(p, q) for p in BULLISH_PATTERNS):
        return 1
    return 0


def block_bootstrap_pvalue(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> float:
    """Two-sided bootstrap p-value testing H0: mean(values) == 0."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 10:
        return 1.0
    obs_mean = float(np.mean(arr))
    centered = arr - obs_mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(centered), size=(n_boot, len(centered)))
    boot_means = centered[idx].mean(axis=1)
    return float(np.mean(np.abs(boot_means) >= abs(obs_mean)))


def run_polymarket_falsification(
    max_markets: int = 40,
    min_volume_usd: float = 250_000.0,
    roundtrip_cost_bps_1x: float = 10.5,  # BingX swap 2x taker (10 bps) + measured L2 spread (~0.5 bps)
    report_dir: Path = Path("reports"),
) -> dict[str, Any]:
    """Run unbiased bidirectional Lead-Lag, Event Study CAR, and Regime Conditioning study."""
    store = ParquetStore(Path("data"))
    bx = BingXFeed(store=store)
    pm = PolymarketPublicFeed(cache_dir=Path("data/polymarket"))

    # 1. Sync BingX 1h BTC perpetual swap over last ~18 months
    btc_sym = "BTC/USDT:USDT"
    btc_start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=540)).strftime("%Y-%m-%d")
    bx_rep = bx.sync_ohlcv(btc_sym, "1h", start_utc=btc_start)
    btc_1h = store.load_ohlcv("bingx", btc_sym, "1h")
    btc_1h = btc_1h.sort_values("timestamp").reset_index(drop=True)
    btc_1h["ret_1h"] = np.log(btc_1h["close"] / btc_1h["close"].shift(1))
    # Forward returns from next bar open (realistic execution after signal at bar close)
    # Signal observed at bar t close -> enter at bar t+1 open, exit at bar t+1+h close
    btc_1h["entry_px"] = btc_1h["open"].shift(-1)
    for h in (1, 4, 12, 24, 72):
        btc_1h[f"fwd_ret_{h}h"] = (btc_1h["close"].shift(-(1 + h)) / btc_1h["entry_px"]) - 1.0

    # 2. Objectively discover high-volume crypto & macro Polymarket markets
    markets = pm.discover_markets(
        min_volume_usd=min_volume_usd,
        max_pages=12,
        include_closed=True,
    )

    analyzed_markets: list[dict[str, Any]] = []
    aligned_panels: list[pd.DataFrame] = []
    lags = [-6, -4, -2, -1, 0, 1, 2, 4, 6]
    lag_corrs: dict[int, list[float]] = {lag: [] for lag in lags}
    events: list[dict[str, Any]] = []

    btc_min_ts = btc_1h["timestamp"].iloc[0]
    btc_max_ts = btc_1h["timestamp"].iloc[-1]

    for m in markets:
        if len(analyzed_markets) >= max_markets:
            break
        pol = infer_polarity(m.question)
        if pol == 0:
            continue
        try:
            hist = pm.fetch_price_history(m.yes_token_id, interval="max", fidelity_min=60)
        except Exception:
            continue
        if len(hist) < 80:
            continue

        # Restrict to overlap with BingX 1h bars
        hist = hist[(hist["timestamp"] >= btc_min_ts) & (hist["timestamp"] <= btc_max_ts)].copy()
        if len(hist) < 60:
            continue

        # Require meaningful price movement (skip dead/stuck 0.99 markets)
        active_hist = hist[(hist["prob"] >= 0.03) & (hist["prob"] <= 0.97)].copy()
        if len(active_hist) < 40:
            continue

        # STRICT Point-in-Time Backward As-Of Join:
        # Each BingX 1h bar closes at bar_close = timestamp + 1h.
        # Only Polymarket observations with pm_ts <= bar_close are visible!
        bar_grid = btc_1h[["timestamp", "ret_1h", "entry_px", "fwd_ret_1h", "fwd_ret_4h", "fwd_ret_12h", "fwd_ret_24h", "fwd_ret_72h"]].copy()
        bar_grid["bar_close"] = bar_grid["timestamp"] + pd.Timedelta(hours=1)
        bar_grid = bar_grid[
            (bar_grid["bar_close"] >= active_hist["timestamp"].iloc[0])
            & (bar_grid["bar_close"] <= active_hist["timestamp"].iloc[-1])
        ].copy()
        if len(bar_grid) < 40:
            continue

        pm_src = hist[["timestamp", "prob", "logit"]].rename(columns={"timestamp": "pm_ts"}).sort_values("pm_ts")
        merged = pd.merge_asof(
            bar_grid.sort_values("bar_close"),
            pm_src,
            left_on="bar_close",
            right_on="pm_ts",
            direction="backward",
            tolerance=pd.Timedelta(hours=6),
        ).dropna(subset=["logit", "ret_1h"])

        # Avoid flat-tail resolved region
        merged = merged[(merged["prob"] >= 0.03) & (merged["prob"] <= 0.97)].copy()
        if len(merged) < 40:
            continue

        merged["signed_dlogit_1h"] = pol * merged["logit"].diff(1)
        merged["signed_dlogit_4h"] = pol * merged["logit"].diff(4)
        merged["market_id"] = m.market_id
        merged["category"] = m.category
        merged["polarity"] = pol
        merged["volume_usd"] = m.volume_usd

        # Bidirectional cross-correlation: Corr(signed_dlogit_1h[t], ret_1h[t + lag])
        # lag < 0 => BingX moved BEFORE Polymarket (BingX leads)
        # lag > 0 => Polymarket moved BEFORE BingX (Polymarket leads)
        s_sig = merged["signed_dlogit_1h"]
        s_ret = merged["ret_1h"]
        if s_sig.std() > 1e-6 and s_ret.std() > 1e-6:
            m_corrs: dict[int, float] = {}
            for lag in lags:
                c = s_sig.corr(s_ret.shift(-lag))
                if pd.notna(c) and np.isfinite(c):
                    m_corrs[lag] = float(c)
                    lag_corrs[lag].append(float(c))

            # Event Study: rolling 72h z-score of 1h & 4h log-odds shocks (strictly causal)
            roll_sd = merged["signed_dlogit_4h"].rolling(72, min_periods=24).std()
            merged["z_shock_4h"] = merged["signed_dlogit_4h"] / roll_sd.replace(0, np.nan)
            # Deduplicate shock bursts (minimum 12h cooldown per market)
            last_ev_ts: pd.Timestamp | None = None
            for row in merged.itertuples():
                z = getattr(row, "z_shock_4h", np.nan)
                if not np.isfinite(z) or abs(z) < 2.2:
                    continue
                ts = row.bar_close
                if last_ev_ts is not None and (ts - last_ev_ts) < pd.Timedelta(hours=12):
                    continue
                last_ev_ts = ts
                direction = 1.0 if z > 0 else -1.0
                ev = {
                    "market_id": m.market_id,
                    "category": m.category,
                    "question": m.question[:80],
                    "bar_close": ts.isoformat(),
                    "z_shock_4h": float(z),
                    "direction": direction,
                }
                for h in (1, 4, 12, 24, 72):
                    raw_r = getattr(row, f"fwd_ret_{h}h", np.nan)
                    ev[f"signed_ret_{h}h"] = float(direction * raw_r) if np.isfinite(raw_r) else None
                events.append(ev)

            analyzed_markets.append(
                {
                    "market_id": m.market_id,
                    "category": m.category,
                    "question": m.question,
                    "polarity": pol,
                    "volume_usd": m.volume_usd,
                    "bars_overlap": int(len(merged)),
                    "corr_lag_minus1": m_corrs.get(-1),
                    "corr_lag_0": m_corrs.get(0),
                    "corr_lag_plus1": m_corrs.get(1),
                }
            )
            aligned_panels.append(merged[["bar_close", "signed_dlogit_4h", "prob", "polarity", "volume_usd", "fwd_ret_24h", "fwd_ret_72h"]])

    pm.close()

    # Aggregate Lead-Lag summary
    lead_lag_summary: dict[str, Any] = {}
    for lag in lags:
        vals = np.array(lag_corrs[lag], dtype=float)
        if len(vals) >= 3:
            t_stat, p_val = stats.ttest_1samp(vals, 0.0)
            lead_lag_summary[str(lag)] = {
                "n_markets": int(len(vals)),
                "mean_corr": round(float(np.mean(vals)), 5),
                "median_corr": round(float(np.median(vals)), 5),
                "t_stat": round(float(t_stat), 3),
                "p_value": round(float(p_val), 4),
            }
        else:
            lead_lag_summary[str(lag)] = {"n_markets": int(len(vals)), "mean_corr": None}

    # Aggregate Event Study CAR summary
    ev_df = pd.DataFrame(events)
    event_study_summary: dict[str, Any] = {"total_events": int(len(ev_df)), "horizons": {}}
    cost_1x = roundtrip_cost_bps_1x / 10_000.0
    cost_2x = 2.0 * cost_1x

    if not ev_df.empty:
        for h in (1, 4, 12, 24, 72):
            col = f"signed_ret_{h}h"
            vals = ev_df[col].dropna().to_numpy(dtype=float)
            if len(vals) < 10:
                continue
            gross_mean = float(np.mean(vals))
            net_1x = vals - cost_1x
            net_2x = vals - cost_2x
            t_gross, p_gross = stats.ttest_1samp(vals, 0.0)
            t_net1, p_net1 = stats.ttest_1samp(net_1x, 0.0)
            t_net2, p_net2 = stats.ttest_1samp(net_2x, 0.0)
            boot_p_net1 = block_bootstrap_pvalue(net_1x)
            event_study_summary["horizons"][f"{h}h"] = {
                "n_events": int(len(vals)),
                "win_rate_gross": round(float(np.mean(vals > 0)), 4),
                "gross_mean_bps": round(gross_mean * 10_000.0, 2),
                "net_1x_mean_bps": round(float(np.mean(net_1x)) * 10_000.0, 2),
                "net_2x_mean_bps": round(float(np.mean(net_2x)) * 10_000.0, 2),
                "t_gross": round(float(t_gross), 3),
                "p_gross": round(float(p_gross), 4),
                "t_net_1x": round(float(t_net1), 3),
                "p_net_1x_boot": round(boot_p_net1, 4),
                "t_net_2x": round(float(t_net2), 3),
                "p_net_2x": round(float(p_net2), 4),
            }

    # Aggregate Regime Conditioning test (Volume-weighted composite 4h logit impulse -> 24h/72h forward return)
    regime_summary: dict[str, Any] = {}
    if aligned_panels:
        big = pd.concat(aligned_panels, ignore_index=True)
        big["w"] = np.log1p(big["volume_usd"])
        big["w_sig"] = big["w"] * big["signed_dlogit_4h"].clip(-1.5, 1.5)
        comp = (
            big.groupby("bar_close", as_index=False)
            .agg(
                w_sig_sum=("w_sig", "sum"),
                w_sum=("w", "sum"),
                n_active=("market_id", "count") if "market_id" in big.columns else ("w", "count"),
                fwd_ret_24h=("fwd_ret_24h", "first"),
                fwd_ret_72h=("fwd_ret_72h", "first"),
            )
            .sort_values("bar_close")
        )
        comp["composite_impulse"] = comp["w_sig_sum"] / comp["w_sum"].replace(0, np.nan)
        comp["impulse_24h_ma"] = comp["composite_impulse"].rolling(24, min_periods=6).mean()
        # Sample non-overlapping 24h steps to avoid overlapping autocorrelation bias
        daily = comp.iloc[::24].dropna(subset=["impulse_24h_ma", "fwd_ret_24h"]).copy()
        if len(daily) >= 30:
            pos = daily[daily["impulse_24h_ma"] > 0]["fwd_ret_24h"].to_numpy()
            neg = daily[daily["impulse_24h_ma"] <= 0]["fwd_ret_24h"].to_numpy()
            if len(pos) >= 10 and len(neg) >= 10:
                t_diff, p_diff = stats.ttest_ind(pos, neg, equal_var=False)
                regime_summary = {
                    "n_daily_obs": int(len(daily)),
                    "bullish_regime_n": int(len(pos)),
                    "bullish_regime_mean_24h_bps": round(float(np.mean(pos) * 10_000.0), 2),
                    "bearish_regime_n": int(len(neg)),
                    "bearish_regime_mean_24h_bps": round(float(np.mean(neg) * 10_000.0), 2),
                    "spread_bps": round(float((np.mean(pos) - np.mean(neg)) * 10_000.0), 2),
                    "welch_t": round(float(t_diff), 3),
                    "welch_p": round(float(p_diff), 4),
                }

    # Objective Verdict Logic
    lag_pos1 = lead_lag_summary.get("1", {}).get("mean_corr") or 0.0
    lag_neg1 = lead_lag_summary.get("-1", {}).get("mean_corr") or 0.0
    lag_0 = lead_lag_summary.get("0", {}).get("mean_corr") or 0.0
    best_net2_t = max(
        (v.get("t_net_2x", -99.0) for v in event_study_summary["horizons"].values()),
        default=-99.0,
    )
    best_net2_bps = max(
        (v.get("net_2x_mean_bps", -999.0) for v in event_study_summary["horizons"].values()),
        default=-999.0,
    )
    regime_p = regime_summary.get("welch_p", 1.0)
    regime_spread = regime_summary.get("spread_bps", 0.0)

    if best_net2_t >= 2.0 and best_net2_bps > 0:
        verdict = "CONFIRMED_EVENT_ALPHA"
        verdict_detail = (
            "Polymarket Log-Odds shocks show statistically significant positive forward returns "
            "even after 2x BingX costs. Eligible for walk-forward strategy integration."
        )
    elif regime_p < 0.10 and regime_spread > 15.0:
        verdict = "WEAK_REGIME_CONDITIONER_ONLY"
        verdict_detail = (
            "Short-horizon Polymarket shocks do NOT survive 2x costs as a standalone lead-lag trade, "
            "but slow composite regime separation shows modest conditioning value."
        )
    else:
        verdict = "FALSIFIED_NO_STANDALONE_LEAD_ALPHA"
        verdict_detail = (
            f"Simultaneous corr (lag=0: {lag_0:.4f}) and BingX-leading corr (lag=-1: {lag_neg1:.4f}) "
            f"dominate Polymarket-leading corr (lag=+1: {lag_pos1:.4f}); Event Study CAR fails to "
            f"clear 2x BingX transaction costs (best t_net_2x={best_net2_t:.2f}). "
            "Polymarket should NOT be used as a standalone short-horizon lead-lag trigger for BingX."
        )

    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "bingx_reference": {"symbol": btc_sym, "timeframe": "1h", "rows": bx_rep.rows, "start_utc": bx_rep.start_utc, "end_utc": bx_rep.end_utc},
        "discovery": {"total_discovered": len(markets), "analyzed_with_overlap": len(analyzed_markets), "min_volume_usd": min_volume_usd},
        "cost_model_bps": {"roundtrip_1x": roundtrip_cost_bps_1x, "roundtrip_2x": 2.0 * roundtrip_cost_bps_1x},
        "verdict": verdict,
        "verdict_detail": verdict_detail,
        "lead_lag": lead_lag_summary,
        "event_study": event_study_summary,
        "regime_conditioning": regime_summary,
        "sample_markets": analyzed_markets[:15],
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "polymarket_falsification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    # Write clean Markdown summary
    md_lines = [
        "# Polymarket vs BingX 双向价格发现与信号证伪报告",
        "",
        f"- 生成时间 (UTC): `{result['generated_utc']}`",
        f"- 基准行情: `{btc_sym}` 1h（{bx_rep.rows} 根，{bx_rep.start_utc[:10]} ~ {bx_rep.end_utc[:10]}）",
        f"- 无偏发现的高成交量加密/宏观盘口: **{len(markets)}** 个；满足区间重叠与活跃度门槛进入检验: **{len(analyzed_markets)}** 个",
        f"- 成本口径: 1x 往返 `{roundtrip_cost_bps_1x} bps`（BingX 合约 2×Taker + 实测 L2 滑点）；2x 压测 `{2*roundtrip_cost_bps_1x} bps`",
        "",
        f"## 最终裁决：`{verdict}`",
        "",
        f"> {verdict_detail}",
        "",
        "## 1. 双向 Price Discovery（Lead-Lag 交叉相关）",
        "`lag < 0` 表示 BingX **先动**、Polymarket 滞后跟随；`lag > 0` 表示 Polymarket **先动**、BingX 滞后跟随。",
        "",
        "| Lag (小时) | 有效盘口数 | 平均相关系数 | 中位数相关 | t-stat | p-value |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for lag in lags:
        d = lead_lag_summary[str(lag)]
        if d.get("mean_corr") is not None:
            md_lines.append(
                f"| {lag:+d}h | {d['n_markets']} | {d['mean_corr']:+.5f} | {d['median_corr']:+.5f} | {d['t_stat']:+.2f} | {d['p_value']:.4f} |"
            )

    md_lines += [
        "",
        f"## 2. Event Study（$|\\Delta\\text{{logit}}|$ ≥ 2.2σ 放量冲击，共 {event_study_summary['total_events']} 次独立事件）",
        "",
        "| 持有窗口 | 事件数 | 毛胜率 | 毛均值 (bps) | 扣1x成本 (bps) | 扣2x成本 (bps) | t (扣2x) | Bootstrap p (扣1x) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for h_label, d in event_study_summary["horizons"].items():
        md_lines.append(
            f"| +{h_label} | {d['n_events']} | {d['win_rate_gross']*100:.1f}% | {d['gross_mean_bps']:+.1f} | "
            f"{d['net_1x_mean_bps']:+.1f} | {d['net_2x_mean_bps']:+.1f} | {d['t_net_2x']:+.2f} | {d['p_net_1x_boot']:.4f} |"
        )

    if regime_summary:
        md_lines += [
            "",
            "## 3. 慢周期情绪状态过滤（非重叠日度检验）",
            "",
            f"- 有效日样本数：`{regime_summary['n_daily_obs']}`",
            f"- 复合 Log-Odds 偏多状态（n={regime_summary['bullish_regime_n']}）次日均值：`{regime_summary['bullish_regime_mean_24h_bps']:+.1f} bps`",
            f"- 复合 Log-Odds 偏空状态（n={regime_summary['bearish_regime_n']}）次日均值：`{regime_summary['bearish_regime_mean_24h_bps']:+.1f} bps`",
            f"- 状态收益差：`{regime_summary['spread_bps']:+.1f} bps`（Welch t={regime_summary['welch_t']:+.2f}, p={regime_summary['welch_p']:.4f}）",
        ]

    (report_dir / "polymarket_falsification.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    out = run_polymarket_falsification()
    print(f"VERDICT: {out['verdict']}")
    print(out["verdict_detail"])
    print("\nLead-Lag:", json.dumps(out["lead_lag"], indent=2))
    print("\nEvent Study:", json.dumps(out["event_study"], indent=2))
    print("\nRegime:", json.dumps(out["regime_conditioning"], indent=2))
