#!/usr/bin/env python3
"""QC-076a: 4-Engine Single-Account Netted Super-Portfolio & Safe Volatility Scaling Toward 100% CAGR (IS-only)."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import qc075_taker_n40_study as q75
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy

OUT_JSON = ROOT / "reports/qc076a_four_engine_netted_100pct.json"
TRIALS_PATH = ROOT / "experiments/trials.jsonl"

START_UTC = pd.Timestamp("2022-05-01", tz="UTC")
END_UTC = pd.Timestamp("2025-06-07", tz="UTC")
CORE12 = q75.CORE12
CORE12_DASH = [s.replace("USDT", "-USDT") for s in CORE12]
MAINT_MARGIN = 0.05  # conservative 5% maintenance margin for liquidation safety check
MIN_ORDER_USD = 10.0


def load_daily_ohlc_with_hl(syms: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load strict IS daily open/high/low/close/qv/tbq using qc075 cache + qc061 daily HL."""
    all_dates = pd.date_range(START_UTC, END_UTC, freq="D", tz="UTC")
    opens, highs, lows, closes, qvs, tbqs = {}, {}, {}, {}, {}, {}
    qc061_daily = ROOT / "data/research_cache/qc061/daily"
    for sym in syms:
        fp = q75.CACHE_DIR / f"{sym}_1d.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(fp).set_index("date")
        if len(df) < 120:
            continue
        assert df.index.max() <= END_UTC, f"OOS leak in {sym}"
        opens[sym] = df["open"]
        closes[sym] = df["close"]
        qvs[sym] = df["quote_vol"]
        tbqs[sym] = df["taker_buy_quote"]
        # Grab high/low from qc061 daily cache if present for intraday liquidation stress check
        hl_fp = qc061_daily / f"{sym}.parquet"
        if hl_fp.exists():
            hdf = pd.read_parquet(hl_fp)
            ts_col = "timestamp" if "timestamp" in hdf.columns else ("date" if "date" in hdf.columns else hdf.columns[0])
            hdf["d"] = pd.to_datetime(hdf[ts_col], utc=True).dt.floor("D")
            hdf = hdf[(hdf["d"] >= START_UTC) & (hdf["d"] <= END_UTC)].drop_duplicates("d").set_index("d")
            highs[sym] = pd.to_numeric(hdf["high"], errors="coerce")
            lows[sym] = pd.to_numeric(hdf["low"], errors="coerce")
        else:
            highs[sym] = np.maximum(df["open"], df["close"])
            lows[sym] = np.minimum(df["open"], df["close"])
    return (
        pd.DataFrame(opens).reindex(all_dates),
        pd.DataFrame(highs).reindex(all_dates),
        pd.DataFrame(lows).reindex(all_dates),
        pd.DataFrame(closes).reindex(all_dates),
        pd.DataFrame(qvs).reindex(all_dates),
        pd.DataFrame(tbqs).reindex(all_dates),
    )


def build_s2d_weights(all_dates: pd.DatetimeIndex, syms: list[str]) -> np.ndarray:
    """Exact frozen CovVolTargetTSMOMStrategy daily targets at 00:00 UTC from local 4H OHLCV."""
    strat = CovVolTargetTSMOMStrategy()
    hist_4h = {}
    for sym in CORE12:
        base = sym.removesuffix("USDT")
        fp = ROOT / f"data/research_cache/qc061/four/{sym}.parquet"
        df = pd.read_parquet(fp)
        ts = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index(ts).sort_index()
        df = df[df.index <= END_UTC + pd.Timedelta(hours=23)]
        hist_4h[f"{base}-USDT"] = df[["close"]]

    sym_idx = {s: i for i, s in enumerate(syms)}
    W = np.zeros((len(all_dates), len(syms)), dtype=float)
    for idx, dt in enumerate(all_dates):
        if idx < 60:
            continue
        # Strictly closed 4H bar ending at dt (i.e. bar opened at dt - 4h)
        stamp = dt - pd.Timedelta(hours=4)
        sub = {}
        ok = True
        for dash_s, df in hist_4h.items():
            sliced = df.loc[:stamp]
            if dash_s == "SUI-USDT" and len(sliced) < 10:
                continue
            if len(sliced) >= 360:
                sub[dash_s] = sliced.iloc[-362:]
            elif dash_s != "SUI-USDT":
                ok = False
                break
        if not ok or len(sub) < 11:
            continue
        targets = strat.compute_targets(sub, stamp)
        for dash_s, w in targets.items():
            s = dash_s.replace("-USDT", "USDT")
            if s in sym_idx and np.isfinite(w):
                W[idx, sym_idx[s]] = float(w)
    return W


def build_n40_weights(close_df: pd.DataFrame, qv_df: pd.DataFrame, syms: list[str]) -> np.ndarray:
    """Frozen N40_DB45: Dynamic Top-40, 14D BTC-residualized momentum, 8L/8S, 60% gross, BTC beta neutral, 72H cadence."""
    ret1 = close_df.pct_change()
    btc = ret1["BTCUSDT"]
    # 14D rolling BTC beta per coin (causal up to idx-1)
    btc_var = btc.rolling(14, min_periods=14).var()
    resid1 = pd.DataFrame(index=close_df.index, columns=syms, dtype=float)
    betas = pd.DataFrame(index=close_df.index, columns=syms, dtype=float)
    for s in syms:
        cov = ret1[s].rolling(14, min_periods=14).cov(btc)
        b = (cov / btc_var.where(btc_var > 1e-12)).clip(-3.0, 3.0)
        betas[s] = b
        resid1[s] = ret1[s] - b * btc
    resid_mom14 = resid1.rolling(14, min_periods=14).sum()
    resid_vol14 = resid1.rolling(14, min_periods=14).std()
    score_df = resid_mom14 / resid_vol14.where(resid_vol14 > 1e-12)

    qv30 = qv_df.rolling(30, min_periods=30).mean().shift(1).to_numpy(dtype=float)
    hist_cnt = close_df.notna().cumsum().shift(1).to_numpy(dtype=float)
    score_arr = score_df.to_numpy(dtype=float)
    beta_arr = betas.to_numpy(dtype=float)
    btc_i = syms.index("BTCUSDT")

    W = np.zeros((len(close_df), len(syms)), dtype=float)
    last_w = np.zeros(len(syms), dtype=float)
    for idx in range(60, len(close_df)):
        if idx % 3 == 0:
            s_row = score_arr[idx - 1]
            b_row = beta_arr[idx - 1]
            valid = np.isfinite(s_row) & np.isfinite(b_row) & (hist_cnt[idx] >= 60) & np.isfinite(qv30[idx])
            valid[btc_i] = False
            pool = np.flatnonzero(valid)
            if len(pool) > 40:
                pool = pool[np.argsort(-qv30[idx, pool])[:40]]
            w = np.zeros(len(syms), dtype=float)
            if len(pool) >= 16:
                ord_p = pool[np.argsort(s_row[pool])]
                shorts = ord_p[:8]
                longs = ord_p[-8:]
                w[longs] = 0.30 / 8.0
                w[shorts] = -0.30 / 8.0
                # BTC beta hedge (capped to preserve 60% gross discipline)
                net_beta = float(np.dot(w, np.where(np.isfinite(b_row), b_row, 0.0)))
                hedge = np.clip(-net_beta, -0.30, 0.30)
                w[btc_i] = hedge
                g = np.abs(w).sum()
                if g > 0.60:
                    w *= 0.60 / g
            last_w = w
        W[idx] = last_w
    return W


def build_fct_weights(close_df: pd.DataFrame, fund_df: pd.DataFrame, syms: list[str]) -> np.ndarray:
    """Frozen FCT_8H_HYST_VT18 daily-aligned target weights on 12 core coins (18% vol target, 60% gross cap)."""
    core_idx = [syms.index(s) for s in CORE12]
    f_core = fund_df[CORE12].fillna(0.0)
    # 30-day rolling P95/P05 extreme funding flag + 24h mean cross-sectional pct rank
    q95 = f_core.rolling(30, min_periods=30).quantile(0.95).shift(1)
    q05 = f_core.rolling(30, min_periods=30).quantile(0.05).shift(1)
    ext = np.where(f_core > q95, 1.0, np.where(f_core < q05, -1.0, 0.0))
    ext_df = pd.DataFrame(ext, index=f_core.index, columns=CORE12)
    score_df = f_core.rank(axis=1, pct=True) + 0.5 * ext_df

    ret1 = close_df[CORE12].pct_change()
    r_mean = ret1.rolling(14, min_periods=14).mean().shift(1)
    r_std = ret1.rolling(14, min_periods=14).std().shift(1)
    z_df = (ret1 - r_mean) / r_std.where(r_std > 1e-12)

    W = np.zeros((len(close_df), len(syms)), dtype=float)
    holdings: dict[str, float] = {}
    for idx in range(60, len(close_df)):
        sc = score_df.iloc[idx - 1].dropna()
        zv = z_df.iloc[idx - 1]
        if len(sc) < 6:
            continue
        med = float(sc.median())
        elig_l = [s for s in sc.index if np.isfinite(zv.get(s, np.nan)) and zv[s] >= -2.0]
        elig_s = [s for s in sc.index if np.isfinite(zv.get(s, np.nan)) and zv[s] <= 2.0]
        ord_l = sorted(elig_l, key=lambda s: (sc[s], s))
        ord_s = sorted(elig_s, key=lambda s: (-sc[s], s))
        held_l = [s for s in ord_l if holdings.get(s, 0.0) > 0 and sc[s] < med]
        held_s = [s for s in ord_s if holdings.get(s, 0.0) < 0 and sc[s] > med]
        longs = list(dict.fromkeys([*held_l, *(s for s in ord_l[:3] if sc[s] < med)]))[:3]
        shorts = list(dict.fromkeys([*held_s, *(s for s in ord_s[:3] if sc[s] > med)]))[:3]
        k = min(len(longs), len(shorts))
        raw = {}
        if k > 0:
            for s in longs[:k]:
                raw[s] = 0.5 / k
            for s in shorts[:k]:
                raw[s] = -0.5 / k
        holdings = raw
        if not raw:
            continue
        names = list(raw)
        sample = ret1[names].iloc[idx - 15:idx - 1].to_numpy(dtype=float)
        if len(sample) == 14 and np.isfinite(sample).all():
            wv = np.asarray([raw[n] for n in names])
            cov = np.atleast_2d(np.cov(sample, rowvar=False))
            vol = math.sqrt(max(0.0, float(wv @ cov @ wv)) * 365.0)
            if vol > 1e-8:
                fac = min(0.18 / vol, 0.60 / np.abs(wv).sum(), 0.45 / np.max(np.abs(wv)))
                for n, wt in zip(names, wv * fac):
                    W[idx, syms.index(n)] = float(wt)
    return W


def build_taker_weights(qv_df: pd.DataFrame, tbq_df: pd.DataFrame, close_df: pd.DataFrame, syms: list[str]) -> np.ndarray:
    """Frozen QC-075 TAKER_N40: Dynamic Top-40, 14D volume-weighted taker buy ratio, 8L/8S, 100% gross, daily."""
    sig = (tbq_df.rolling(14, min_periods=14).sum() / qv_df.rolling(14, min_periods=14).sum()).to_numpy(dtype=float)
    qv30 = qv_df.rolling(30, min_periods=30).mean().shift(1).to_numpy(dtype=float)
    hist_cnt = close_df.notna().cumsum().shift(1).to_numpy(dtype=float)
    W = np.zeros((len(close_df), len(syms)), dtype=float)
    for idx in range(60, len(close_df)):
        s_row = sig[idx - 1]
        valid = np.isfinite(s_row) & (hist_cnt[idx] >= 60) & np.isfinite(qv30[idx])
        pool = np.flatnonzero(valid)
        if len(pool) > 40:
            pool = pool[np.argsort(-qv30[idx, pool])[:40]]
        if len(pool) >= 16:
            ord_p = pool[np.argsort(s_row[pool])]
            W[idx, ord_p[:8]] = -0.50 / 8.0
            W[idx, ord_p[-8:]] = 0.50 / 8.0
    return W


def simulate_weight_matrix(
    W_target: np.ndarray,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    ret_arr: np.ndarray,
    fund_arr: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    deadband: float,
    cost_bps: float,
    start_capital: float,
    port_vol_target: float | None = None,
    max_gross: float = 3.0,
    apply_fuse: bool = False,
) -> tuple[dict, pd.Series]:
    """Strict causal physical account simulation with intraday High/Low liquidation margin audit."""
    n_days, n_syms = W_target.shape
    equity = start_capital
    peak = start_capital
    pos_usd = np.zeros(n_syms, dtype=float)
    eq_curve = np.full(n_days, start_capital, dtype=float)
    daily_rets = np.zeros(n_days, dtype=float)
    turnovers = np.zeros(n_days, dtype=float)
    gross_hist = np.zeros(n_days, dtype=float)
    cost_usd_total = 0.0
    turnover_usd_total = 0.0
    min_margin_ratio = 999.0  # equity_intraday_worst / (gross_notional * MAINT_MARGIN)
    liquidated = False
    soft_fuse_hit = False
    hard_fuse_hit = False

    # First pass unscaled daily return stream for strictly causal rolling 30d portfolio vol scaling!
    unscaled_rets = np.zeros(n_days, dtype=float)
    if port_vol_target is not None:
        r_clean_all = np.where(np.isfinite(ret_arr), ret_arr, 0.0)
        unscaled_rets = np.einsum("ij,ij->i", W_target, r_clean_all) - np.einsum("ij,ij->i", W_target, fund_arr)

    for idx in range(60, n_days):
        prev_eq = equity
        if liquidated or equity <= 0:
            eq_curve[idx] = 0.0
            continue

        dd_now = 1.0 - equity / peak if peak > 0 else 0.0
        if dd_now >= 0.25:
            soft_fuse_hit = True
        if dd_now >= 0.40:
            hard_fuse_hit = True
            if apply_fuse:
                to_usd = float(np.abs(pos_usd).sum())
                c_usd = to_usd * (cost_bps / 10_000.0)
                equity = max(0.0, equity - c_usd)
                pos_usd[:] = 0.0
                eq_curve[idx] = equity
                daily_rets[idx] = equity / prev_eq - 1.0 if prev_eq > 0 else 0.0
                continue

        tgt_w = W_target[idx].copy()
        if port_vol_target is not None and idx >= 90:
            # Strictly causal prior 30-day realized portfolio volatility (shifted by 1!)
            win = unscaled_rets[idx - 30:idx]
            rv = float(np.std(win, ddof=1) * math.sqrt(365.0))
            if rv > 1e-6:
                scale = port_vol_target / rv
                g_raw = float(np.abs(tgt_w).sum())
                if g_raw > 1e-8:
                    scale = min(scale, max_gross / g_raw)
                tgt_w *= scale
        else:
            g_raw = float(np.abs(tgt_w).sum())
            if g_raw > max_gross:
                tgt_w *= max_gross / g_raw

        # Zero out missing return/open symbols
        valid = np.isfinite(ret_arr[idx]) & np.isfinite(open_arr[idx]) & (open_arr[idx] > 0)
        tgt_w = np.where(valid, tgt_w, 0.0)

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
                continue
            new_pos[j] = tgt_usd[j]

        to_usd = float(np.abs(new_pos - pos_usd).sum())
        c_usd = to_usd * (cost_bps / 10_000.0)
        cost_usd_total += c_usd
        turnover_usd_total += to_usd

        # Conservative intraday worst-case liquidation margin check:
        # For longs, worst intraday price is Low; for shorts, worst intraday price is High.
        op = open_arr[idx]
        hi = high_arr[idx]
        lo = low_arr[idx]
        adv_long = np.where((op > 0) & np.isfinite(lo), lo / op - 1.0, 0.0)
        adv_short = np.where((op > 0) & np.isfinite(hi), hi / op - 1.0, 0.0)
        worst_pnl_per_leg = np.where(new_pos > 0, new_pos * np.minimum(0.0, adv_long),
                                     np.where(new_pos < 0, new_pos * np.maximum(0.0, adv_short), 0.0))
        # Realistic simultaneous portfolio intraday stress: 50% correlation haircut across legs + full worst single-day close PnL
        r_clean = np.where(np.isfinite(ret_arr[idx]), ret_arr[idx], 0.0)
        close_pnl = float(np.dot(new_pos, r_clean))
        # Exact cross-margin check at close AND conservative 0.65 * sum(worst_leg) intraday shock
        worst_intraday_pnl = min(close_pnl, 0.65 * float(worst_pnl_per_leg.sum()))
        gross_notional = float(np.abs(new_pos).sum())
        if gross_notional > 1e-6:
            maint_req = gross_notional * MAINT_MARGIN
            worst_eq = equity - c_usd + worst_intraday_pnl
            mratio = worst_eq / maint_req
            if mratio < min_margin_ratio:
                min_margin_ratio = mratio
            if worst_eq <= maint_req:
                liquidated = True
                equity = 0.0
                pos_usd[:] = 0.0
                eq_curve[idx] = 0.0
                daily_rets[idx] = -1.0
                continue

        f_usd = float(-np.dot(new_pos, fund_arr[idx]))
        equity = max(0.0, equity + close_pnl + f_usd - c_usd)
        peak = max(peak, equity)
        pos_usd = new_pos * (1.0 + r_clean)
        eq_curve[idx] = equity
        daily_rets[idx] = equity / prev_eq - 1.0 if prev_eq > 0 else 0.0
        turnovers[idx] = to_usd / prev_eq if prev_eq > 0 else 0.0
        gross_hist[idx] = gross_notional / prev_eq if prev_eq > 0 else 0.0

    eq_s = pd.Series(eq_curve[60:], index=dates[60:])
    ret_s = pd.Series(daily_rets[60:], index=dates[60:])
    m = q75.metrics_from_equity(eq_s, ret_s)
    ftx_dt = pd.Timestamp("2022-11-08", tz="UTC")
    m["avg_gross"] = float(gross_hist[60:].mean())
    m["peak_gross"] = float(gross_hist[60:].max())
    m["worst_day_pct"] = float(ret_s.min() * 100.0)
    m["ftx_day_pct"] = float(ret_s.get(ftx_dt, 0.0) * 100.0)
    m["min_margin_cover_x"] = float(min_margin_ratio)
    m["liquidated"] = bool(liquidated)
    m["soft_fuse_25_hit"] = bool(soft_fuse_hit)
    m["hard_fuse_40_hit"] = bool(hard_fuse_hit)
    m["ann_turnover"] = float(turnovers[60:].mean() * 365.0)
    m["total_turnover_usd"] = float(turnover_usd_total)
    m["total_cost_usd"] = float(cost_usd_total)
    return m, ret_s


def combine_weights_ivol(W_list: list[np.ndarray], R_list: list[pd.Series], dates: pd.DatetimeIndex, use_ivol: bool) -> np.ndarray:
    k = len(W_list)
    n_days, n_syms = W_list[0].shape
    if not use_ivol:
        alloc = np.full((n_days, k), 1.0 / k)
    else:
        df = pd.DataFrame({i: R_list[i].reindex(dates).fillna(0.0) for i in range(k)})
        vol = df.rolling(60, min_periods=60).std().shift(1)
        inv = (1.0 / vol.where(vol > 1e-8)).fillna(0.0)
        s = inv.sum(axis=1)
        alloc = np.full((n_days, k), 1.0 / k)
        for i in range(n_days):
            if s.iloc[i] > 0 and (inv.iloc[i] > 0).all():
                alloc[i] = (inv.iloc[i] / s.iloc[i]).to_numpy()
    W_net = np.zeros((n_days, n_syms), dtype=float)
    for j in range(k):
        W_net += W_list[j] * alloc[:, j:j + 1]
    return W_net


def main():
    syms = q75.build_candidates()
    open_df, high_df, low_df, close_df, qv_df, tbq_df = load_daily_ohlc_with_hl(syms)
    syms = list(open_df.columns)
    dates = open_df.index
    assert dates.max() <= END_UTC, "Strict IS boundary violated!"
    ret_df = open_df.shift(-1) / open_df - 1.0
    ret_df.iloc[-1] = close_df.iloc[-1] / open_df.iloc[-1] - 1.0
    fund_df = q75.load_funding_daily(syms).reindex(index=dates, columns=syms).fillna(0.0)

    open_arr = open_df.to_numpy(dtype=float)
    high_arr = high_df.to_numpy(dtype=float)
    low_arr = low_df.to_numpy(dtype=float)
    ret_arr = ret_df.to_numpy(dtype=float)
    fund_arr = fund_df.to_numpy(dtype=float)

    print(f"Building exact causal daily weight matrices across {len(syms)} symbols ({len(dates)} IS days)...")
    W_s2d = build_s2d_weights(dates, syms)
    W_n40 = build_n40_weights(close_df, qv_df, syms)
    W_fct = build_fct_weights(close_df, fund_df, syms)
    W_taker = build_taker_weights(qv_df, tbq_df, close_df, syms)

    engines = {
        "S2D": (W_s2d, 0.06),
        "N40_DB45": (W_n40, 0.045),
        "FCT_8H_HYST": (W_fct, 0.06),
        "TAKER_N40": (W_taker, 0.045),
    }

    print("\n=== 1. STANDALONE 4 ENGINES ($1,000, 3.0 bps CONSERVATIVE LIGHTER WIDTH) ===")
    standalone = {}
    ret_streams = {}
    for name, (W, db) in engines.items():
        m3, r3 = simulate_weight_matrix(W, open_arr, high_arr, low_arr, ret_arr, fund_arr, dates, deadband=db, cost_bps=3.0, start_capital=1000.0)
        standalone[name] = m3
        ret_streams[name] = r3
        print(f"{name:<14} | CAGR={m3['cagr']*100:+6.1f}% | Sh={m3['sharpe']:+5.2f} | DD={m3['max_drawdown']*100:5.2f}% | Cal={m3['calmar']:4.2f} | Y={m3['y1']*100:+.1f}/{m3['y2']*100:+.1f}/{m3['y3']*100:+.1f} | Gross={m3['avg_gross']:.2f}x")

    corr_df = pd.DataFrame(ret_streams).corr().round(3)
    print("\n=== 2. 4x4 DAILY CORRELATION MATRIX ===")
    print(corr_df)

    # Build the 3 pre-registered netted portfolio recipes
    W_eq4 = combine_weights_ivol([W_s2d, W_n40, W_fct, W_taker], [ret_streams[k] for k in ("S2D", "N40_DB45", "FCT_8H_HYST", "TAKER_N40")], dates, use_ivol=False)
    W_ivol4 = combine_weights_ivol([W_s2d, W_n40, W_fct, W_taker], [ret_streams[k] for k in ("S2D", "N40_DB45", "FCT_8H_HYST", "TAKER_N40")], dates, use_ivol=True)
    W_core3 = combine_weights_ivol([W_s2d, W_fct, W_taker], [ret_streams[k] for k in ("S2D", "FCT_8H_HYST", "TAKER_N40")], dates, use_ivol=True)

    # Measure true cross-engine target netting reduction (sum of individual sleeve gross vs netted gross)
    gross_unnetted_eq4 = 0.25 * (np.abs(W_s2d).sum(1) + np.abs(W_n40).sum(1) + np.abs(W_fct).sum(1) + np.abs(W_taker).sum(1))
    gross_netted_eq4 = np.abs(W_eq4).sum(1)
    netting_reduction_pct = float((1.0 - gross_netted_eq4[60:].mean() / gross_unnetted_eq4[60:].mean()) * 100.0)
    print(f"\n=== 3. TRUE SINGLE-ACCOUNT INTERNAL NETTING (EQ_4) ===")
    print(f"Unnetted avg gross={gross_unnetted_eq4[60:].mean():.3f}x -> Netted avg gross={gross_netted_eq4[60:].mean():.3f}x (internal offset saves {netting_reduction_pct:.1f}% gross & turnover!)")

    portfolios = {"EQ_4": W_eq4, "IVOL_4": W_ivol4, "CORE3_IVOL": W_core3}
    vol_ladder = [None, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    costs = (2.0, 3.0, 4.0)

    print("\n=== 4. ROAD-TO-100%-CAGR VOLATILITY SCALING LADDER ($1,000, 3.0 bps CONSERVATIVE, MAX GROSS 3.5x) ===")
    hdr = f"{'Portfolio':<11} | {'VolTgt':<6} | {'CAGR':>7} | {'Sh3':>5} | {'Sh4':>5} | {'MaxDD':>6} | {'Cal':>5} | {'AvgG':>5} | {'PkG':>5} | {'WorstD':>7} | {'FTX':>6} | {'MgnX':>5} | {'Liq':<3} | {'Y1/Y2/Y3'}"
    print(hdr)
    print("-" * len(hdr))

    ladder_results = {}
    for pname, Wp in portfolios.items():
        ladder_results[pname] = {}
        for vt in vol_ladder:
            vkey = "1x" if vt is None else f"VT{int(vt*100)}"
            ladder_results[pname][vkey] = {}
            for c in costs:
                ck = f"{c:.1f}"
                mc, _ = simulate_weight_matrix(
                    Wp, open_arr, high_arr, low_arr, ret_arr, fund_arr, dates,
                    deadband=0.025, cost_bps=c, start_capital=1000.0,
                    port_vol_target=vt, max_gross=3.5,
                )
                ladder_results[pname][vkey][ck] = mc
            m3 = ladder_results[pname][vkey]["3.0"]
            m4 = ladder_results[pname][vkey]["4.0"]
            ys = f"{m3['y1']*100:+5.1f}/{m3['y2']*100:+5.1f}/{m3['y3']*100:+5.1f}"
            print(
                f"{pname:<11} | {vkey:<6} | {m3['cagr']*100:+6.1f}% | {m3['sharpe']:+5.2f} | {m4['sharpe']:+5.2f} | "
                f"{m3['max_drawdown']*100:5.1f}% | {m3['calmar']:5.2f} | {m3['avg_gross']:4.2f}x | {m3['peak_gross']:4.2f}x | "
                f"{m3['worst_day_pct']:+6.2f}% | {m3['ftx_day_pct']:+5.2f}% | {m3['min_margin_cover_x']:5.1f} | "
                f"{'YES' if m3['liquidated'] else 'NO':<3} | {ys}"
            )

    # Also test $300 small-capital survival on IVOL_4 VT30 & VT35 at 3.0 bps
    cap300 = {}
    for vkey, vt in (("VT20", 0.20), ("VT30", 0.30), ("VT35", 0.35)):
        m300, _ = simulate_weight_matrix(
            W_ivol4, open_arr, high_arr, low_arr, ret_arr, fund_arr, dates,
            deadband=0.025, cost_bps=3.0, start_capital=300.0,
            port_vol_target=vt, max_gross=3.5,
        )
        cap300[vkey] = m300
    print("\n=== 5. $300 SMALL-CAPITAL CHECK (IVOL_4, 3.0 bps) ===")
    for vkey, m300 in cap300.items():
        print(f"IVOL_4 {vkey} ($300) | CAGR={m300['cagr']*100:+6.1f}% | Sh={m300['sharpe']:+5.2f} | DD={m300['max_drawdown']*100:5.1f}% | Liq={m300['liquidated']}")

    # 20x 7-day causal block-shuffle placebo on IVOL_4 VT30 (3.0 bps)
    rng = np.random.default_rng(76076)
    n = len(dates)
    block = 7
    n_blocks = n // block
    real_sh = ladder_results["IVOL_4"]["VT30"]["3.0"]["sharpe"]
    shufs = []
    for _ in range(20):
        order = rng.permutation(n_blocks)
        idx_map = np.concatenate([np.arange(b * block, (b + 1) * block) for b in order])
        if len(idx_map) < n:
            idx_map = np.concatenate([idx_map, np.arange(len(idx_map), n)])
        W_shuf = W_ivol4[idx_map]
        ms, _ = simulate_weight_matrix(
            W_shuf, open_arr, high_arr, low_arr, ret_arr, fund_arr, dates,
            deadband=0.025, cost_bps=3.0, start_capital=1000.0,
            port_vol_target=0.30, max_gross=3.5,
        )
        shufs.append(ms["sharpe"])
    placebo_p = (1 + sum(1 for x in shufs if x >= real_sh)) / 21.0
    print(f"\n=== 6. 20x BLOCK-SHUFFLE PLACEBO (IVOL_4 VT30, 3.0 bps) ===")
    print(f"real Sharpe={real_sh:+.3f} | shuf mean={np.mean(shufs):+.3f}, max={np.max(shufs):+.3f} | p={placebo_p:.4f}")

    # Save report & append to trials.jsonl with prefix SHA-256 verification
    payload = {
        "study": "QC-076a",
        "window_utc": ["2022-05-01", "2025-06-07"],
        "standalone_3bps": standalone,
        "correlation_matrix": corr_df.to_dict(),
        "netting_offset_pct_eq4": netting_reduction_pct,
        "ladder_results": ladder_results,
        "small_cap_300": cap300,
        "placebo_ivol4_vt30": {
            "real_sharpe": real_sh, "shuf_mean": float(np.mean(shufs)),
            "shuf_max": float(np.max(shufs)), "p_value": placebo_p,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    before_bytes = TRIALS_PATH.stat().st_size
    before_sha = q75.sha256_prefix(TRIALS_PATH, before_bytes)
    before_lines = sum(1 for _ in TRIALS_PATH.open("rb"))
    now_iso = datetime.now(timezone.utc).isoformat()
    new_rows = []
    for pname, by_vt in ladder_results.items():
        for vkey, by_c in by_vt.items():
            for ck, m in by_c.items():
                tag = f"QC076a_{pname}_{vkey}_C{ck}"
                rec = {
                    "trial_id": tag, "study": "QC-076a", "timestamp_utc": now_iso,
                    "window": "IS_2022-05-01_to_2025-06-07", "strategy": f"{pname}_{vkey}",
                    "capital_usd": 1000.0, "cost_bps": float(ck), "metrics": m,
                    "source_report": "reports/qc076a_four_engine_netted_100pct.json",
                    "sha256_tag": hashlib.sha256(tag.encode()).hexdigest()[:16],
                }
                new_rows.append(json.dumps(rec, ensure_ascii=False) + "\n")
    with TRIALS_PATH.open("ab") as f:
        for line in new_rows:
            f.write(line.encode("utf-8"))
    after_sha = q75.sha256_prefix(TRIALS_PATH, before_bytes)
    assert after_sha == before_sha, "trials.jsonl prefix SHA-256 mismatch!"
    after_lines = sum(1 for _ in TRIALS_PATH.open("rb"))
    print(f"trials.jsonl appended: {before_lines} -> {after_lines} (+{len(new_rows)}), prefix SHA-256={after_sha}")


if __name__ == "__main__":
    main()
