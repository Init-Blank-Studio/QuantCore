#!/usr/bin/env python3
"""QC-078b: Dynamic Top-40 Signal-Level Alpha Fusion & Volatility-Managed Scaling.

Strictly IS-only: 2022-05-01 .. 2025-05-31 UTC (asserted <= 2025-06-07T23:59:59Z).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import qc075_taker_n40_study as q75
import qc076a_four_engine_netted_100pct as q76a
import qc077_five_engine_super_portfolio as q77

OUT_JSON = ROOT / "reports/qc078b_top40_alpha_fusion.json"
START_UTC = pd.Timestamp("2022-05-01", tz="UTC")
END_UTC = pd.Timestamp("2025-05-31", tz="UTC")
HARD_MAX_UTC = pd.Timestamp("2025-06-07", tz="UTC")

MIN_ORDER_USD = 10.0
MAINT_MARGIN = 0.05
COSTS_BPS = (2.00, 3.00, 4.00)
EPS = 1e-12


def cs_pct(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, pct=True)


def compute_features(
    close_df: pd.DataFrame,
    qv_df: pd.DataFrame,
    tbq_df: pd.DataFrame,
    fund_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build strictly backward-looking daily cross-sectional features."""
    ret1 = close_df.pct_change()
    vol20 = ret1.rolling(20, min_periods=15).std()
    neg_vol20 = -vol20

    # Taker buy ratio (volume-weighted)
    tbr_14 = tbq_df.rolling(14, min_periods=14).sum() / qv_df.rolling(14, min_periods=14).sum().where(qv_df.rolling(14).sum() > EPS)
    tbr_3 = tbq_df.rolling(3, min_periods=3).sum() / qv_df.rolling(3, min_periods=3).sum().where(qv_df.rolling(3).sum() > EPS)

    # BTC-residualized 14D momentum
    btc = ret1["BTCUSDT"]
    btc_var = btc.rolling(14, min_periods=14).var()
    resid1 = pd.DataFrame(index=close_df.index, columns=close_df.columns, dtype=float)
    betas = pd.DataFrame(index=close_df.index, columns=close_df.columns, dtype=float)
    for s in close_df.columns:
        cov = ret1[s].rolling(14, min_periods=14).cov(btc)
        b = (cov / btc_var.where(btc_var > EPS)).clip(-3.0, 3.0)
        betas[s] = b
        resid1[s] = ret1[s] - b * btc
    resid_mom_14 = resid1.rolling(14, min_periods=14).sum() / resid1.rolling(14, min_periods=14).std().where(resid1.rolling(14).std() > EPS)

    # Fieberg Multi-Horizon Trend (3D, 7D, 14D, 30D vol-scaled returns equal rank average)
    horizons = []
    for h in (3, 7, 14, 30):
        rh = close_df / close_df.shift(h) - 1.0
        sh = rh / (vol20 * math.sqrt(h)).where(vol20 > EPS)
        horizons.append(cs_pct(sh))
    fieberg = sum(horizons) / len(horizons)

    # Negated 7D funding rate
    neg_fund_7 = -fund_df.rolling(7, min_periods=5).sum()

    # Composite signal fusions
    sig_fieberg_fusion = cs_pct(tbr_14) + cs_pct(fieberg)
    sig_fund_fusion = cs_pct(tbr_14) + cs_pct(neg_fund_7)
    sig_triple_fusion = cs_pct(tbr_14) + cs_pct(resid_mom_14) + cs_pct(neg_fund_7)

    return {
        "taker_14": tbr_14,
        "taker_3": tbr_3,
        "resid_mom_14": resid_mom_14,
        "neg_vol_20": neg_vol20,
        "neg_fund_7": neg_fund_7,
        "fieberg": fieberg,
        "fieberg_fusion": sig_fieberg_fusion,
        "fund_fusion": sig_fund_fusion,
        "triple_fusion": sig_triple_fusion,
        "betas": betas,
        "vol20": vol20,
    }


def build_ridge_wf_signal(
    feats: dict[str, pd.DataFrame],
    ret_df: pd.DataFrame,
    qv_df: pd.DataFrame,
    hist_cnt: np.ndarray,
) -> pd.DataFrame:
    """Strictly causal rolling 180-day Ridge regression (refit every 30 days) on 5 CS rank features."""
    feat_names = ("taker_14", "taker_3", "resid_mom_14", "neg_vol_20", "neg_fund_7")
    ranked = [cs_pct(feats[k]).fillna(0.5) - 0.5 for k in feat_names]
    dates = ret_df.index
    syms = list(ret_df.columns)
    n_days, n_syms = len(dates), len(syms)
    n_feat = len(feat_names)

    X = np.stack([df.to_numpy(dtype=float) for df in ranked], axis=-1)  # (T, N, F)
    # Target: forward 1-day open-to-open return at day t (realized by close of t / open of t+1),
    # so when fitting at day idx we ONLY use pairs (t, y=ret[t+1]) where t+1 <= idx-1 (i.e. t <= idx-2)!
    y = ret_df.to_numpy(dtype=float)
    qv30 = qv_df.rolling(30, min_periods=30).mean().shift(1).to_numpy(dtype=float)

    lam = 50.0  # strong L2 shrinkage for noisy crypto returns
    out = np.full((n_days, n_syms), np.nan, dtype=float)
    coef = np.zeros(n_feat, dtype=float)

    train_win = 180
    for idx in range(60, n_days):
        if idx >= train_win + 60 and (idx - 60) % 30 == 0:
            # Build training matrix strictly from t in [idx - train_win - 2, idx - 2]
            t_start = max(60, idx - train_win - 2)
            t_end = idx - 2  # y[t_end + 1] = y[idx - 1], strictly realized before day idx open!
            xs, ys = [], []
            for t in range(t_start, t_end + 1):
                ret_next = y[t + 1]
                valid = np.isfinite(ret_next) & (hist_cnt[t + 1] >= 60) & np.isfinite(qv30[t + 1])
                pool = np.flatnonzero(valid)
                if len(pool) > 40:
                    pool = pool[np.argsort(-qv30[t + 1, pool])[:40]]
                if len(pool) < 16:
                    continue
                # Cross-sectionally demean target to predict pure relative return
                yt = ret_next[pool] - np.mean(ret_next[pool])
                xs.append(X[t, pool, :])
                ys.append(yt)
            if len(xs) >= 30:
                Xm = np.vstack(xs)
                ym = np.concatenate(ys)
                A = Xm.T @ Xm + lam * np.eye(n_feat)
                b = Xm.T @ ym
                coef = np.linalg.solve(A, b)
        if np.any(coef != 0.0):
            # Signal for bar idx is strictly evaluated at closed bar idx - 1
            out[idx - 1] = X[idx - 1] @ coef
    return pd.DataFrame(out, index=dates, columns=syms, dtype=float)


def simulate_top40(
    sig_df: pd.DataFrame,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    fund_df: pd.DataFrame,
    qv_df: pd.DataFrame,
    vol20_df: pd.DataFrame,
    betas_df: pd.DataFrame | None = None,
    *,
    top_k: int = 8,
    deadband: float = 0.045,
    ivol_weight: bool = False,
    btc_hedge: bool = False,
    gross: float = 1.0,
    port_vol_target: float | None = None,
    max_gross: float = 2.5,
    cost_bps: float = 2.0,
    start_capital: float = 1000.0,
    extra_lag_days: int = 0,
    start_idx: int = 60,
) -> tuple[dict, pd.Series]:
    dates = ret_df.index
    syms = list(ret_df.columns)
    n_days, n_syms = len(dates), len(syms)
    btc_i = syms.index("BTCUSDT")

    sig_arr = sig_df.to_numpy(dtype=float)
    op_arr = open_df.to_numpy(dtype=float)
    ret_arr = ret_df.to_numpy(dtype=float)
    fund_arr = fund_df.reindex(index=dates, columns=syms).fillna(0.0).to_numpy(dtype=float)
    qv30_arr = qv_df.rolling(30, min_periods=30).mean().shift(1).to_numpy(dtype=float)
    hist_arr = ret_df.notna().cumsum().shift(1).to_numpy(dtype=float)
    vol_arr = vol20_df.shift(1).to_numpy(dtype=float)
    beta_arr = betas_df.shift(1).to_numpy(dtype=float) if betas_df is not None else None

    equity = start_capital
    pos_usd = np.zeros(n_syms, dtype=float)
    eq_curve = np.full(n_days, start_capital, dtype=float)
    daily_rets = np.zeros(n_days, dtype=float)
    price_pnls = np.zeros(n_days, dtype=float)
    fund_pnls = np.zeros(n_days, dtype=float)
    cost_pnls = np.zeros(n_days, dtype=float)
    turnovers = np.zeros(n_days, dtype=float)
    gross_hist = np.zeros(n_days, dtype=float)
    blocked_min = 0
    trades = 0
    unscaled_buf = np.zeros(n_days, dtype=float)

    for idx in range(start_idx, n_days):
        prev_eq = equity
        if equity <= 0:
            eq_curve[idx] = 0.0
            continue
        sig_i = idx - 1 - extra_lag_days
        if sig_i < 0:
            eq_curve[idx] = equity
            continue

        s_row = sig_arr[sig_i]
        ret_row = ret_arr[idx]
        op_row = op_arr[idx]
        valid = np.isfinite(s_row) & np.isfinite(ret_row) & np.isfinite(op_row) & (op_row > 0)
        pool = np.flatnonzero(valid & (hist_arr[idx] >= 60) & np.isfinite(qv30_arr[idx]))
        if len(pool) > 40:
            pool = pool[np.argsort(-qv30_arr[idx, pool])[:40]]

        tgt_w = np.zeros(n_syms, dtype=float)
        if len(pool) >= 2 * top_k:
            ord_p = pool[np.argsort(s_row[pool])]
            shorts = ord_p[:top_k]
            longs = ord_p[-top_k:]
            if ivol_weight:
                vl = vol_arr[idx, longs]
                vs = vol_arr[idx, shorts]
                if np.isfinite(vl).all() and (vl > EPS).all() and np.isfinite(vs).all() and (vs > EPS).all():
                    wl = 1.0 / vl
                    ws = 1.0 / vs
                    tgt_w[longs] = wl / wl.sum() * (gross / 2.0)
                    tgt_w[shorts] = -ws / ws.sum() * (gross / 2.0)
                else:
                    tgt_w[longs] = (gross / 2.0) / top_k
                    tgt_w[shorts] = -(gross / 2.0) / top_k
            else:
                tgt_w[longs] = (gross / 2.0) / top_k
                tgt_w[shorts] = -(gross / 2.0) / top_k

            if btc_hedge and beta_arr is not None:
                b_row = np.where(np.isfinite(beta_arr[idx]), beta_arr[idx], 0.0)
                net_beta = float(np.dot(tgt_w, b_row))
                tgt_w[btc_i] += float(np.clip(-net_beta, -0.35, 0.35))
                g_now = float(np.abs(tgt_w).sum())
                if g_now > gross:
                    tgt_w *= gross / g_now

        r_clean = np.where(np.isfinite(ret_row), ret_row, 0.0)
        unscaled_buf[idx] = float(np.dot(tgt_w, r_clean)) - float(np.dot(tgt_w, fund_arr[idx]))

        if port_vol_target is not None and idx >= start_idx + 20:
            win = unscaled_buf[idx - 20:idx]  # strictly lagged 20D realized strategy vol
            rv = float(np.std(win, ddof=1) * math.sqrt(365.0))
            if rv > 1e-6:
                scale = port_vol_target / rv
                g_raw = float(np.abs(tgt_w).sum())
                if g_raw > EPS:
                    scale = min(scale, max_gross / g_raw)
                    tgt_w = tgt_w * scale

        cur_w = pos_usd / equity
        tgt_usd = tgt_w * equity
        new_pos = pos_usd.copy()
        for j in range(n_syms):
            delta_usd = tgt_usd[j] - pos_usd[j]
            if abs(delta_usd) < 1e-9:
                continue
            pure_exit = (tgt_w[j] == 0.0) and (pos_usd[j] != 0.0)
            if not pure_exit and abs(tgt_w[j] - cur_w[j]) < deadband:
                continue
            if not pure_exit and abs(delta_usd) < MIN_ORDER_USD:
                blocked_min += 1
                continue
            new_pos[j] = tgt_usd[j]
            trades += 1

        to_usd = float(np.abs(new_pos - pos_usd).sum())
        c_usd = to_usd * (cost_bps / 10_000.0)
        p_usd = float(np.dot(new_pos, r_clean))
        f_usd = float(-np.dot(new_pos, fund_arr[idx]))
        equity = max(0.0, equity + p_usd + f_usd - c_usd)
        pos_usd = new_pos * (1.0 + r_clean)
        eq_curve[idx] = equity
        daily_rets[idx] = equity / prev_eq - 1.0 if prev_eq > 0 else 0.0
        price_pnls[idx] = p_usd / prev_eq if prev_eq > 0 else 0.0
        fund_pnls[idx] = f_usd / prev_eq if prev_eq > 0 else 0.0
        cost_pnls[idx] = c_usd / prev_eq if prev_eq > 0 else 0.0
        turnovers[idx] = to_usd / prev_eq if prev_eq > 0 else 0.0
        gross_hist[idx] = float(np.abs(new_pos).sum()) / prev_eq if prev_eq > 0 else 0.0

    eq_s = pd.Series(eq_curve[start_idx:], index=dates[start_idx:])
    ret_s = pd.Series(daily_rets[start_idx:], index=dates[start_idx:])
    m = q75.metrics_from_equity(eq_s, ret_s)
    m["price_ann_pct"] = float(price_pnls[start_idx:].mean() * 365 * 100)
    m["fund_ann_pct"] = float(fund_pnls[start_idx:].mean() * 365 * 100)
    m["cost_ann_pct"] = float(cost_pnls[start_idx:].mean() * 365 * 100)
    m["ann_turnover"] = float(turnovers[start_idx:].mean() * 365)
    m["avg_gross"] = float(gross_hist[start_idx:].mean())
    m["peak_gross"] = float(gross_hist[start_idx:].max())
    m["trades"] = int(trades)
    m["blocked_min_order"] = int(blocked_min)
    return m, ret_s


def placebo_daily(sig_df, open_df, close_df, ret_df, fund_df, qv_df, vol20_df, betas_df, real_sh, **kwargs) -> dict:
    rng = np.random.default_rng(78079)
    n = len(sig_df)
    block = 7
    n_blocks = n // block
    shufs = []
    for _ in range(20):
        order = rng.permutation(n_blocks)
        idx_m = np.concatenate([np.arange(b * block, (b + 1) * block) for b in order])
        if len(idx_m) < n:
            idx_m = np.concatenate([idx_m, np.arange(len(idx_m), n)])
        s_shuf = sig_df.iloc[idx_m].copy()
        s_shuf.index = sig_df.index
        ms, _ = simulate_top40(s_shuf, open_df, close_df, ret_df, fund_df, qv_df, vol20_df, betas_df, **kwargs)
        shufs.append(ms["sharpe"])
    exceed = sum(1 for x in shufs if x >= real_sh)
    return {
        "real_sharpe": float(real_sh),
        "shuf_mean": float(np.mean(shufs)),
        "shuf_max": float(np.max(shufs)),
        "exceedances": int(exceed),
        "p_value": float((1 + exceed) / 21.0),
    }


def main():
    t0 = time.time()
    syms = q75.build_candidates()
    all_dates = pd.date_range(START_UTC, END_UTC, freq="D", tz="UTC")
    assert all_dates.max() <= HARD_MAX_UTC
    dfs = {s: pd.read_parquet(q75.CACHE_DIR / f"{s}_1d.parquet").set_index("date") for s in syms if (q75.CACHE_DIR / f"{s}_1d.parquet").exists()}
    syms = list(dfs.keys())
    open_df = pd.DataFrame({s: df["open"] for s, df in dfs.items()}).reindex(all_dates)
    close_df = pd.DataFrame({s: df["close"] for s, df in dfs.items()}).reindex(all_dates)
    qv_df = pd.DataFrame({s: df["quote_vol"] for s, df in dfs.items()}).reindex(all_dates)
    tbq_df = pd.DataFrame({s: df["taker_buy_quote"] for s, df in dfs.items()}).reindex(all_dates)
    ret_df = open_df.shift(-1) / open_df - 1.0
    ret_df.iloc[-1] = close_df.iloc[-1] / open_df.iloc[-1] - 1.0
    assert ret_df.index.max() <= HARD_MAX_UTC
    fund_df = q75.load_funding_daily(syms).reindex(index=all_dates, columns=syms).fillna(0.0)

    feats = compute_features(close_df, qv_df, tbq_df, fund_df)
    hist_cnt = ret_df.notna().cumsum().shift(1).to_numpy(dtype=float)
    ridge_sig = build_ridge_wf_signal(feats, ret_df, qv_df, hist_cnt)
    print(f"Computed Top-40 features + causal Ridge WF in {time.time() - t0:.1f}s.")

    # Reference daily returns for correlation
    qc073 = json.loads((ROOT / "reports/qc073a_lighter_high_turnover_refinement.json").read_text(encoding="utf-8"))
    d73 = pd.to_datetime(qc073["daily_returns_panel"]["dates"], utc=True)
    p73 = qc073["daily_returns_panel"]["netted_or_single"]["1000"]["2.00"]
    s2d_ref = pd.Series(p73["S2D_BASE"], index=d73)
    fct_ref = pd.Series(p73["FCT_8H_HYST_VT18"], index=d73)
    open_h, high_h, low_h, close_h, _, _ = q76a.load_daily_ohlc_with_hl(syms)
    W_oi = q77.build_oi_lsr_weights(close_h, list(open_h.columns))
    ret_h = open_h.shift(-1) / open_h - 1.0
    ret_h.iloc[-1] = close_h.iloc[-1] / open_h.iloc[-1] - 1.0
    fund_h = q75.load_funding_daily(list(open_h.columns)).reindex(index=open_h.index, columns=open_h.columns).fillna(0.0)
    _, oilsr_ref = q76a.simulate_weight_matrix(
        W_oi, open_h.to_numpy(), high_h.to_numpy(), low_h.to_numpy(),
        ret_h.to_numpy(), fund_h.to_numpy(), open_h.index, deadband=0.045, cost_bps=2.0, start_capital=1000.0
    )

    variants = [
        ("TAKER_N40_BASE", feats["taker_14"], dict(ivol_weight=False, btc_hedge=False)),
        ("TAKER_N40_IVOL_8L8S", feats["taker_14"], dict(ivol_weight=True, btc_hedge=False)),
        ("TAKER_N40_FIEBERG", feats["fieberg_fusion"], dict(ivol_weight=True, btc_hedge=True)),
        ("TAKER_N40_FUND_FUSION", feats["fund_fusion"], dict(ivol_weight=True, btc_hedge=False)),
        ("TAKER_N40_TRIPLE_FUS", feats["triple_fusion"], dict(ivol_weight=True, btc_hedge=False)),
        ("TAKER_N40_TRIPLE_VT20", feats["triple_fusion"], dict(ivol_weight=True, btc_hedge=False, port_vol_target=0.20, max_gross=2.5)),
        ("TAKER_N40_TRIPLE_VT30", feats["triple_fusion"], dict(ivol_weight=True, btc_hedge=False, port_vol_target=0.30, max_gross=2.5)),
        ("TOP40_RIDGE_WF", ridge_sig, dict(ivol_weight=True, btc_hedge=False, start_idx=240)),
    ]

    print("\n=== QC-078b TOP-40 SIGNAL-LEVEL ALPHA FUSION ($1,000, 2.0/3.0/4.0 bps, STRICTLY IS 2022-05..2025-05) ===")
    hdr = f"{'Variant':<23} | {'CAGR':>6} | {'Sh2':>5} | {'Sh3':>5} | {'Sh4':>5} | {'DD':>6} | {'Cal':>5} | {'Pr%':>6} | {'Fu%':>5} | {'AvgG':>5} | {'Y1/Y2/Y3':<21} | {'rS2D':>5} | {'rFCT':>5} | {'rOI1d':>5}"
    print(hdr)
    print("-" * len(hdr))

    results = {}
    daily_returns_out = {}
    diag = {}
    small300 = {}

    for name, sig_df, kw in variants:
        results[name] = {}
        r20 = None
        for c in COSTS_BPS:
            ck = f"{c:.2f}"
            m, rser = simulate_top40(sig_df, open_df, close_df, ret_df, fund_df, qv_df, feats["vol20"], feats["betas"], cost_bps=c, start_capital=1000.0, **kw)
            results[name][ck] = m
            if c == 2.00:
                r20 = rser
        m2, m3, m4 = results[name]["2.00"], results[name]["3.00"], results[name]["4.00"]
        cdf = pd.DataFrame({"X": r20, "S2D": s2d_ref, "FCT": fct_ref, "OI1d": oilsr_ref}).dropna()
        corrs = cdf.corr().loc["X"]
        results[name]["correlations"] = {k: float(corrs[k]) for k in ("S2D", "FCT", "OI1d")}
        daily_returns_out[name] = {d.strftime("%Y-%m-%d"): float(v) for d, v in r20.items()}
        ys = f"{m2['y1']*100:+5.1f}/{m2['y2']*100:+5.1f}/{m2['y3']*100:+5.1f}"
        print(
            f"{name:<23} | {m2['cagr']*100:+5.1f}% | {m2['sharpe']:+5.2f} | {m3['sharpe']:+5.2f} | {m4['sharpe']:+5.2f} | "
            f"{m2['max_drawdown']*100:5.1f}% | {m2['calmar']:5.2f} | {m2['price_ann_pct']:+5.1f}% | {m2['fund_ann_pct']:+4.1f}% | "
            f"{m2['avg_gross']:4.2f}x | {ys:<21} | {corrs['S2D']:+5.2f} | {corrs['FCT']:+5.2f} | {corrs['OI1d']:+5.2f}"
        )

    print("\n=== DIAGNOSTICS ON SHARPE >= 1.50 VARIANTS (+24H/+48H LAG DECAY & 20x PLACEBO) ===")
    for name, sig_df, kw in variants:
        real_sh = results[name]["2.00"]["sharpe"]
        if real_sh < 1.50:
            continue
        ml1, _ = simulate_top40(sig_df, open_df, close_df, ret_df, fund_df, qv_df, feats["vol20"], feats["betas"], cost_bps=2.0, extra_lag_days=1, **kw)
        ml2, _ = simulate_top40(sig_df, open_df, close_df, ret_df, fund_df, qv_df, feats["vol20"], feats["betas"], cost_bps=2.0, extra_lag_days=2, **kw)
        plac = placebo_daily(sig_df, open_df, close_df, ret_df, fund_df, qv_df, feats["vol20"], feats["betas"], real_sh, cost_bps=2.0, **kw)
        diag[name] = {
            "real_sh_2.0": real_sh,
            "lag_24h_sh": ml1["sharpe"],
            "lag_48h_sh": ml2["sharpe"],
            "placebo": plac,
        }
        print(
            f"{name:<23} | real={real_sh:+.2f} | +24h={ml1['sharpe']:+.2f} | +48h={ml2['sharpe']:+.2f} | "
            f"shuf_mean={plac['shuf_mean']:+.2f} max={plac['shuf_max']:+.2f} p={plac['p_value']:.4f}"
        )

    print("\n=== $300 SMALL-CAPITAL CHECK (TOP 3 AT 2.00 / 3.00 bps) ===")
    top3 = sorted(variants, key=lambda x: results[x[0]]["2.00"]["sharpe"], reverse=True)[:3]
    for name, sig_df, kw in top3:
        small300[name] = {}
        for c in (2.00, 3.00):
            m300, _ = simulate_top40(sig_df, open_df, close_df, ret_df, fund_df, qv_df, feats["vol20"], feats["betas"], cost_bps=c, start_capital=300.0, **kw)
            small300[name][f"{c:.2f}"] = m300
        m2, m3 = small300[name]["2.00"], small300[name]["3.00"]
        print(f"{name:<23} ($300) | 2bps: CAGR={m2['cagr']*100:+5.1f}% Sh={m2['sharpe']:+.2f} DD={m2['max_drawdown']*100:.1f}% blk={m2['blocked_min_order']} | 3bps: Sh={m3['sharpe']:+.2f}")

    payload = {
        "study": "QC-078b",
        "window_utc": [str(START_UTC), str(END_UTC)],
        "symbols": len(syms),
        "results": results,
        "diagnostics": diag,
        "small_cap_300": small300,
        "daily_returns_2.0bps": daily_returns_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
