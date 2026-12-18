#!/usr/bin/env python3
"""QC-078a: High-frequency 4H/8H/12H microstructure alpha & coin-level fusion on 12 core coins.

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

OUT_JSON = ROOT / "reports/qc078a_hf_core12_fusion.json"

START_UTC = pd.Timestamp("2022-05-01 00:00:00", tz="UTC")
END_UTC = pd.Timestamp("2025-05-31 20:00:00", tz="UTC")
HARD_MAX_UTC = pd.Timestamp("2025-06-07 23:59:59", tz="UTC")

CORE12 = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT",
    "ADAUSDT", "AVAXUSDT", "LINKUSDT", "SUIUSDT", "LTCUSDT", "TRXUSDT",
]

MIN_ORDER_USD = 10.0
MAINT_MARGIN = 0.05
BARS_PER_YEAR = 365 * 6  # 2190 4H bars/year
COSTS_BPS = (1.50, 2.50, 4.00)
EPS = 1e-12


def load_4h_panel(grid: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Load strictly IS 4H perp, spot, funding, and resampled 5m OI/LSR onto uniform 4H grid."""
    t0 = time.time()
    fields = (
        "open", "high", "low", "close", "volume", "quote_vol", "taker_buy_vol",
        "spot_volume", "spot_taker_buy_vol",
        "oi_quote", "lsr_mean", "lsr_last",
        "funding_rate",
    )
    data: dict[str, dict[str, pd.Series]] = {k: {} for k in fields}

    for sym in CORE12:
        # 1. Perp 4H
        pdir = ROOT / "data/derivatives/perp" / sym
        pfiles = sorted(f for f in pdir.glob("*.parquet") if f.stem >= "2022-04" and f.stem <= "2025-05")
        pdf = pd.concat([pd.read_parquet(f) for f in pfiles], ignore_index=True)
        pdf["ts"] = pd.to_datetime(pdf["timestamp"], utc=True)
        pdf = pdf.drop_duplicates("ts").sort_values("ts").set_index("ts")
        assert pdf.index.max() <= HARD_MAX_UTC, f"OOS leak in perp {sym}: {pdf.index.max()}"
        for col_out, col_in in (
            ("open", "open"), ("high", "high"), ("low", "low"), ("close", "close"),
            ("volume", "volume"), ("quote_vol", "quote_volume"), ("taker_buy_vol", "taker_buy_volume"),
        ):
            data[col_out][sym] = pd.to_numeric(pdf[col_in], errors="coerce").reindex(grid)

        # 2. Spot 4H
        sdir = ROOT / "data/derivatives/spot" / sym
        sfiles = sorted(f for f in sdir.glob("*.parquet") if f.stem >= "2022-04" and f.stem <= "2025-05")
        sdf = pd.concat([pd.read_parquet(f) for f in sfiles], ignore_index=True)
        sdf["ts"] = pd.to_datetime(sdf["timestamp"], utc=True)
        sdf = sdf.drop_duplicates("ts").sort_values("ts").set_index("ts")
        assert sdf.index.max() <= HARD_MAX_UTC, f"OOS leak in spot {sym}"
        data["spot_volume"][sym] = pd.to_numeric(sdf["volume"], errors="coerce").reindex(grid)
        data["spot_taker_buy_vol"][sym] = pd.to_numeric(sdf["taker_buy_volume"], errors="coerce").reindex(grid)

        # 3. OI / LSR 5-min -> resample strictly onto closed 4H bar [ts, ts+4h)
        odir = ROOT / "data/derivatives/oi" / sym
        ofiles = sorted(f for f in odir.glob("*.parquet") if f.stem >= "2022-04" and f.stem <= "2025-05")
        parts = []
        for f in ofiles:
            odf = pd.read_parquet(f, columns=["timestamp", "open_interest_quote", "long_short_ratio"])
            odf["ts"] = pd.to_datetime(odf["timestamp"], utc=True)
            odf["bar"] = odf["ts"].dt.floor("4h")
            g = odf.groupby("bar", sort=True).agg(
                oi_quote=("open_interest_quote", "last"),
                lsr_mean=("long_short_ratio", "mean"),
                lsr_last=("long_short_ratio", "last"),
            )
            parts.append(g)
        ores = pd.concat(parts).groupby(level=0).last().sort_index()
        assert ores.index.max() <= HARD_MAX_UTC, f"OOS leak in OI {sym}"
        data["oi_quote"][sym] = pd.to_numeric(ores["oi_quote"], errors="coerce").reindex(grid)
        data["lsr_mean"][sym] = pd.to_numeric(ores["lsr_mean"], errors="coerce").reindex(grid)
        data["lsr_last"][sym] = pd.to_numeric(ores["lsr_last"], errors="coerce").reindex(grid)

        # 4. Funding 8H (aligned to bar open timestamp 00/08/16 UTC)
        fdir = ROOT / "data/derivatives/funding" / sym
        ffiles = sorted(f for f in fdir.glob("*.parquet") if f.stem >= "2022-04" and f.stem <= "2025-05")
        fdf = pd.concat([pd.read_parquet(f) for f in ffiles], ignore_index=True)
        fdf["ts"] = pd.to_datetime(fdf["timestamp"], utc=True).dt.floor("4h")
        fdf = fdf.drop_duplicates("ts").sort_values("ts").set_index("ts")
        assert fdf.index.max() <= HARD_MAX_UTC, f"OOS leak in funding {sym}"
        data["funding_rate"][sym] = pd.to_numeric(fdf["funding_rate"], errors="coerce").reindex(grid).fillna(0.0)

    panel = {k: pd.DataFrame(v, index=grid, columns=CORE12, dtype=float) for k, v in data.items()}
    print(f"Loaded 4H panel ({len(grid)} bars x {len(CORE12)} coins) in {time.time() - t0:.1f}s.")
    return panel


def cs_pct_rank(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, pct=True)


def build_signals(panel: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Compute strictly backward-looking feature DataFrames indexed by closed bar t (executed at open of t+1)."""
    close = panel["close"]
    vol = panel["volume"]
    qv = panel["quote_vol"]
    tbv = panel["taker_buy_vol"]
    sv = panel["spot_volume"]
    stbv = panel["spot_taker_buy_vol"]
    oi = panel["oi_quote"]
    lsr = panel["lsr_mean"]
    fund = panel["funding_rate"]

    # 7D = 42 bars, 3D = 18 bars, 1D = 6 bars, 14D = 84 bars
    ret_7d = close / close.shift(42) - 1.0
    ret_3d = close / close.shift(18) - 1.0
    oi_chg_7d = oi / oi.shift(42) - 1.0
    oi_chg_3d = oi / oi.shift(18) - 1.0

    # OI * sign(ret)
    oi_trend_7d = np.sign(ret_7d) * oi_chg_7d
    oi_trend_3d = np.sign(ret_3d) * oi_chg_3d

    # OI velocity: (OI_t - OI_{t-42}) / sum(quote_vol_{t-41..t}) * sign(ret_7d)
    sum_qv_7d = qv.rolling(42, min_periods=42).sum()
    oi_vel_7d = (oi - oi.shift(42)) / sum_qv_7d.where(sum_qv_7d > EPS) * np.sign(ret_7d)

    # Negated LSR and negated delta-LSR (contrarian retail crowding)
    neg_lsr_7d = -lsr.rolling(42, min_periods=36).mean()
    neg_lsr_3d = -lsr.rolling(18, min_periods=15).mean()
    neg_dlsr_3d = -(lsr - lsr.shift(18))

    # CVD = (2 * taker_buy - vol) / vol, and TBR = taker_buy / vol
    perp_tbr_7d = tbv.rolling(42, min_periods=36).sum() / vol.rolling(42, min_periods=36).sum().where(vol.rolling(42).sum() > EPS)
    perp_cvd_3d = (2.0 * tbv - vol).rolling(18, min_periods=15).sum() / vol.rolling(18, min_periods=15).sum().where(vol.rolling(18).sum() > EPS)
    perp_cvd_7d = (2.0 * tbv - vol).rolling(42, min_periods=36).sum() / vol.rolling(42, min_periods=36).sum().where(vol.rolling(42).sum() > EPS)
    spot_tbr_7d = stbv.rolling(42, min_periods=36).sum() / sv.rolling(42, min_periods=36).sum().where(sv.rolling(42).sum() > EPS)
    spot_lead_7d = spot_tbr_7d - perp_tbr_7d

    # Negated 24H funding rate (last 6 bars sum; funding is non-zero at 00/08/16 UTC)
    neg_fund_24h = -fund.rolling(6, min_periods=6).sum()

    # Composite rank-sum signals
    sig_oi_lsr_7d = cs_pct_rank(neg_lsr_7d) + cs_pct_rank(oi_trend_7d)
    sig_oi_lsr_3d = cs_pct_rank(neg_lsr_3d) + cs_pct_rank(oi_trend_3d) + 0.5 * cs_pct_rank(neg_dlsr_3d)
    sig_oi_vel_lsr = cs_pct_rank(oi_vel_7d) + cs_pct_rank(neg_lsr_7d) + 0.5 * cs_pct_rank(neg_dlsr_3d)
    sig_cvd_tbr = cs_pct_rank(perp_cvd_3d) + cs_pct_rank(perp_cvd_7d) + cs_pct_rank(spot_lead_7d)
    sig_fusion = cs_pct_rank(sig_oi_lsr_7d) + cs_pct_rank(perp_tbr_7d) + cs_pct_rank(neg_fund_24h)

    return {
        "oi_lsr_7d": sig_oi_lsr_7d,
        "oi_lsr_3d": sig_oi_lsr_3d,
        "oi_vel_lsr": sig_oi_vel_lsr,
        "cvd_tbr": sig_cvd_tbr,
        "fusion": sig_fusion,
        "perp_tbr_7d": perp_tbr_7d,
        "neg_fund_24h": neg_fund_24h,
    }


def metrics_from_4h(eq: np.ndarray, rets: np.ndarray, grid: pd.DatetimeIndex, start_idx: int) -> dict:
    eq_s = pd.Series(eq[start_idx:], index=grid[start_idx:])
    r_s = pd.Series(rets[start_idx:], index=grid[start_idx:])
    daily_r = (1.0 + r_s).groupby(r_s.index.floor("D")).prod() - 1.0
    daily_eq = (1.0 + daily_r).cumprod() * eq[start_idx]
    years = len(daily_r) / 365.0
    cagr = float((eq_s.iloc[-1] / eq_s.iloc[0]) ** (1.0 / years) - 1.0) if eq_s.iloc[-1] > 0 else -1.0
    std = float(daily_r.std(ddof=1))
    sharpe = float(daily_r.mean() / std * math.sqrt(365.0)) if std > EPS else 0.0
    down = daily_r[daily_r < 0]
    dstd = float(down.std(ddof=1)) if len(down) > 1 else 0.0
    sortino = float(daily_r.mean() / dstd * math.sqrt(365.0)) if dstd > EPS else 0.0
    maxdd = float(abs((eq_s / eq_s.cummax() - 1.0).min()))
    calmar = float(cagr / maxdd) if maxdd > 1e-9 else 0.0

    y1 = float((1.0 + daily_r.loc[:pd.Timestamp("2023-05-01", tz="UTC")]).prod() - 1.0)
    y2 = float((1.0 + daily_r.loc[pd.Timestamp("2023-05-02", tz="UTC"):pd.Timestamp("2024-05-01", tz="UTC")]).prod() - 1.0)
    y3 = float((1.0 + daily_r.loc[pd.Timestamp("2024-05-02", tz="UTC"):]).prod() - 1.0)
    return {
        "cagr": cagr, "sharpe": sharpe, "sortino": sortino,
        "max_drawdown": maxdd, "calmar": calmar,
        "y1": y1, "y2": y2, "y3": y3,
        "end_equity": float(eq_s.iloc[-1]),
        "daily_returns": daily_r,
    }


def simulate_4h(
    sig_df: pd.DataFrame,
    panel: dict[str, pd.DataFrame],
    *,
    cadence_bars: int,
    top_k: int = 3,
    deadband: float = 0.045,
    ivol_weight: bool = False,
    leg_cap: float = 0.35,
    gross: float = 1.0,
    port_vol_target: float | None = None,
    max_gross: float = 2.5,
    cost_bps: float = 1.5,
    start_capital: float = 1000.0,
    extra_lag_bars: int = 0,
    start_idx: int = 120,
) -> tuple[dict, pd.Series]:
    """Strict causal 4H open-to-open simulation. Signal from closed bar (idx - 1 - extra_lag_bars)."""
    grid = panel["open"].index
    n_bars, n_syms = len(grid), len(CORE12)

    op = panel["open"].to_numpy(dtype=float)
    hi = panel["high"].to_numpy(dtype=float)
    lo = panel["low"].to_numpy(dtype=float)
    cl = panel["close"].to_numpy(dtype=float)
    fund = panel["funding_rate"].to_numpy(dtype=float)

    # Open-to-open return for holding bar idx (enter at open[idx], exit/mark at open[idx+1])
    ret = np.full((n_bars, n_syms), np.nan, dtype=float)
    ret[:-1] = op[1:] / op[:-1] - 1.0
    ret[-1] = cl[-1] / op[-1] - 1.0

    # 14D (84 bar) realized volatility per coin, strictly shifted by 1 closed bar
    r_close = pd.DataFrame(cl, index=grid, columns=CORE12).pct_change()
    vol14 = r_close.rolling(84, min_periods=42).std().shift(1).to_numpy(dtype=float)

    sig_arr = sig_df.to_numpy(dtype=float)

    equity = start_capital
    pos_usd = np.zeros(n_syms, dtype=float)
    eq_curve = np.full(n_bars, start_capital, dtype=float)
    bar_rets = np.zeros(n_bars, dtype=float)
    price_pnls = np.zeros(n_bars, dtype=float)
    fund_pnls = np.zeros(n_bars, dtype=float)
    cost_pnls = np.zeros(n_bars, dtype=float)
    turnovers = np.zeros(n_bars, dtype=float)
    gross_hist = np.zeros(n_bars, dtype=float)
    min_margin_ratio = 999.0
    liquidated = False
    trades = 0
    blocked_min = 0

    # Track unscaled strategy 4H return buffer for strictly causal portfolio vol targeting
    unscaled_buf = np.zeros(n_bars, dtype=float)
    unscaled_w = np.zeros(n_syms, dtype=float)

    for idx in range(start_idx, n_bars):
        prev_eq = equity
        if liquidated or equity <= 0:
            eq_curve[idx] = 0.0
            continue

        sig_i = idx - 1 - extra_lag_bars
        if sig_i < 0:
            eq_curve[idx] = equity
            continue

        ret_row = ret[idx]
        op_row = op[idx]
        valid = np.isfinite(ret_row) & np.isfinite(op_row) & (op_row > 0)

        if idx % cadence_bars == 0:
            s_row = sig_arr[sig_i]
            elig = np.flatnonzero(valid & np.isfinite(s_row))
            tgt_w = np.zeros(n_syms, dtype=float)
            if len(elig) >= 2 * top_k:
                ord_e = elig[np.argsort(s_row[elig])]
                shorts = ord_e[:top_k]
                longs = ord_e[-top_k:]
                if ivol_weight:
                    v_l = np.where(np.isfinite(vol14[idx, longs]) & (vol14[idx, longs] > EPS), vol14[idx, longs], np.nan)
                    v_s = np.where(np.isfinite(vol14[idx, shorts]) & (vol14[idx, shorts] > EPS), vol14[idx, shorts], np.nan)
                    if np.isfinite(v_l).all() and np.isfinite(v_s).all():
                        wl = (1.0 / v_l)
                        ws = (1.0 / v_s)
                        wl = np.minimum(wl / wl.sum() * (gross / 2.0), leg_cap)
                        ws = np.minimum(ws / ws.sum() * (gross / 2.0), leg_cap)
                        # Re-normalize to preserve dollar neutrality
                        side_g = min(wl.sum(), ws.sum())
                        tgt_w[longs] = wl / wl.sum() * side_g
                        tgt_w[shorts] = -ws / ws.sum() * side_g
                    else:
                        tgt_w[longs] = (gross / 2.0) / top_k
                        tgt_w[shorts] = -(gross / 2.0) / top_k
                else:
                    tgt_w[longs] = (gross / 2.0) / top_k
                    tgt_w[shorts] = -(gross / 2.0) / top_k

            unscaled_w = tgt_w.copy()

            if port_vol_target is not None and idx >= start_idx + 120:
                win = unscaled_buf[idx - 120:idx]  # prior 20 days (120 4H bars), strictly causal
                rv = float(np.std(win, ddof=1) * math.sqrt(BARS_PER_YEAR))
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
        else:
            new_pos = np.where(valid, pos_usd, 0.0)
            unscaled_w = np.where(valid, unscaled_w, 0.0)

        r_clean = np.where(np.isfinite(ret_row), ret_row, 0.0)
        unscaled_buf[idx] = float(np.dot(unscaled_w, r_clean)) - float(np.dot(unscaled_w, fund[idx]))

        to_usd = float(np.abs(new_pos - pos_usd).sum())
        c_usd = to_usd * (cost_bps / 10_000.0)

        # Conservative 4H intraday High/Low liquidation margin audit (5% maintenance margin)
        hi_row = hi[idx]
        lo_row = lo[idx]
        adv_l = np.where((op_row > 0) & np.isfinite(lo_row), np.minimum(0.0, lo_row / op_row - 1.0), 0.0)
        adv_s = np.where((op_row > 0) & np.isfinite(hi_row), np.maximum(0.0, hi_row / op_row - 1.0), 0.0)
        worst_legs = np.where(new_pos > 0, new_pos * adv_l, np.where(new_pos < 0, new_pos * adv_s, 0.0))
        close_pnl = float(np.dot(new_pos, r_clean))
        worst_pnl = min(close_pnl, 0.65 * float(worst_legs.sum()))
        gross_notional = float(np.abs(new_pos).sum())
        if gross_notional > 1e-6:
            maint_req = gross_notional * MAINT_MARGIN
            worst_eq = equity - c_usd + worst_pnl
            mratio = worst_eq / maint_req
            if mratio < min_margin_ratio:
                min_margin_ratio = mratio
            if worst_eq <= maint_req:
                liquidated = True
                equity = 0.0
                pos_usd[:] = 0.0
                eq_curve[idx] = 0.0
                bar_rets[idx] = -1.0
                continue

        # Funding is applied at exact settlement bar open timestamp (00/08/16 UTC)
        f_usd = float(-np.dot(new_pos, fund[idx]))

        equity = max(0.0, equity + close_pnl + f_usd - c_usd)
        pos_usd = new_pos * (1.0 + r_clean)
        eq_curve[idx] = equity
        bar_rets[idx] = equity / prev_eq - 1.0 if prev_eq > 0 else 0.0
        price_pnls[idx] = close_pnl / prev_eq if prev_eq > 0 else 0.0
        fund_pnls[idx] = f_usd / prev_eq if prev_eq > 0 else 0.0
        cost_pnls[idx] = c_usd / prev_eq if prev_eq > 0 else 0.0
        turnovers[idx] = to_usd / prev_eq if prev_eq > 0 else 0.0
        gross_hist[idx] = gross_notional / prev_eq if prev_eq > 0 else 0.0

    m = metrics_from_4h(eq_curve, bar_rets, grid, start_idx)
    daily_r = m.pop("daily_returns")
    m["price_ann_pct"] = float(price_pnls[start_idx:].mean() * BARS_PER_YEAR * 100.0)
    m["fund_ann_pct"] = float(fund_pnls[start_idx:].mean() * BARS_PER_YEAR * 100.0)
    m["cost_ann_pct"] = float(cost_pnls[start_idx:].mean() * BARS_PER_YEAR * 100.0)
    m["ann_turnover"] = float(turnovers[start_idx:].mean() * BARS_PER_YEAR)
    m["avg_gross"] = float(gross_hist[start_idx:].mean())
    m["peak_gross"] = float(gross_hist[start_idx:].max())
    m["min_margin_cover_x"] = float(min_margin_ratio)
    m["liquidated"] = bool(liquidated)
    m["trades"] = int(trades)
    m["blocked_min_order"] = int(blocked_min)
    return m, daily_r


def block_shuffle_placebo_4h(sig_df: pd.DataFrame, panel: dict[str, pd.DataFrame], real_sh: float, **kwargs) -> dict:
    rng = np.random.default_rng(78078)
    n = len(sig_df)
    block = 42  # 7 days of 4H bars
    n_blocks = n // block
    shufs = []
    for _ in range(20):
        order = rng.permutation(n_blocks)
        idx_map = np.concatenate([np.arange(b * block, (b + 1) * block) for b in order])
        if len(idx_map) < n:
            idx_map = np.concatenate([idx_map, np.arange(len(idx_map), n)])
        s_shuf = sig_df.iloc[idx_map].copy()
        s_shuf.index = sig_df.index
        ms, _ = simulate_4h(s_shuf, panel, **kwargs)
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
    grid = pd.date_range(START_UTC, END_UTC, freq="4h", tz="UTC")
    assert grid.max() <= HARD_MAX_UTC
    panel = load_4h_panel(grid)
    sigs = build_signals(panel)

    # Load reference daily returns for correlations
    qc073 = json.loads((ROOT / "reports/qc073a_lighter_high_turnover_refinement.json").read_text(encoding="utf-8"))
    d73 = pd.to_datetime(qc073["daily_returns_panel"]["dates"], utc=True)
    p73 = qc073["daily_returns_panel"]["netted_or_single"]["1000"]["2.00"]
    s2d_ref = pd.Series(p73["S2D_BASE"], index=d73)
    fct_ref = pd.Series(p73["FCT_8H_HYST_VT18"], index=d73)

    qc075 = json.loads((ROOT / "reports/qc075_taker_n40_study.json").read_text(encoding="utf-8"))
    # Recompute taker_n40 and oi_lsr_12c daily returns for exact correlation if needed
    sys.path.insert(0, str(ROOT / "scripts"))
    import qc075_taker_n40_study as q75
    import qc076a_four_engine_netted_100pct as q76a
    import qc077_five_engine_super_portfolio as q77
    syms = q75.build_candidates()
    open_d, high_d, low_d, close_d, qv_d, tbq_d = q76a.load_daily_ohlc_with_hl(syms)
    syms = list(open_d.columns)
    ret_d = open_d.shift(-1) / open_d - 1.0
    ret_d.iloc[-1] = close_d.iloc[-1] / open_d.iloc[-1] - 1.0
    fund_d = q75.load_funding_daily(syms).reindex(index=open_d.index, columns=syms).fillna(0.0)
    W_tkr = q76a.build_taker_weights(qv_d, tbq_d, close_d, syms)
    _, taker_ref = q76a.simulate_weight_matrix(
        W_tkr, open_d.to_numpy(), high_d.to_numpy(), low_d.to_numpy(),
        ret_d.to_numpy(), fund_d.to_numpy(), open_d.index, deadband=0.045, cost_bps=2.0, start_capital=1000.0
    )
    W_oi = q77.build_oi_lsr_weights(close_d, syms)
    _, oilsr_ref = q76a.simulate_weight_matrix(
        W_oi, open_d.to_numpy(), high_d.to_numpy(), low_d.to_numpy(),
        ret_d.to_numpy(), fund_d.to_numpy(), open_d.index, deadband=0.045, cost_bps=2.0, start_capital=1000.0
    )

    variants = [
        ("OI_LSR_4H_7D", sigs["oi_lsr_7d"], dict(cadence_bars=1, top_k=3, deadband=0.045, ivol_weight=False)),
        ("OI_LSR_8H_7D", sigs["oi_lsr_7d"], dict(cadence_bars=2, top_k=3, deadband=0.045, ivol_weight=False)),
        ("OI_LSR_12H_7D", sigs["oi_lsr_7d"], dict(cadence_bars=3, top_k=3, deadband=0.045, ivol_weight=False)),
        ("OI_LSR_8H_3D", sigs["oi_lsr_3d"], dict(cadence_bars=2, top_k=3, deadband=0.045, ivol_weight=False)),
        ("OI_VEL_LSR_8H", sigs["oi_vel_lsr"], dict(cadence_bars=2, top_k=3, deadband=0.045, ivol_weight=False)),
        ("CVD_TBR_8H", sigs["cvd_tbr"], dict(cadence_bars=2, top_k=3, deadband=0.045, ivol_weight=False)),
        ("CORE12_FUSION_8H", sigs["fusion"], dict(cadence_bars=2, top_k=3, deadband=0.045, ivol_weight=True)),
        ("CORE12_FUSION_12H_VT25", sigs["fusion"], dict(cadence_bars=3, top_k=3, deadband=0.045, ivol_weight=True, port_vol_target=0.25, max_gross=2.5)),
    ]

    print("\n=== QC-078a HF CORE-12 ALPHA FUSION ($1,000, 1.5/2.5/4.0 bps, STRICTLY IS 2022-05..2025-05) ===")
    hdr = f"{'Variant':<23} | {'CAGR':>6} | {'Sh1.5':>5} | {'Sh2.5':>5} | {'Sh4.0':>5} | {'DD':>6} | {'Cal':>5} | {'Pr%':>6} | {'Fu%':>5} | {'TO':>5} | {'Y1/Y2/Y3':<21} | {'rS2D':>5} | {'rFCT':>5} | {'rTKR':>5} | {'rOI1d':>5}"
    print(hdr)
    print("-" * len(hdr))

    results = {}
    daily_returns_out = {}
    diag = {}
    small300 = {}

    for name, sig_df, kw in variants:
        results[name] = {}
        r15 = None
        for c in COSTS_BPS:
            ck = f"{c:.2f}"
            m, rser = simulate_4h(sig_df, panel, cost_bps=c, start_capital=1000.0, **kw)
            results[name][ck] = m
            if c == 1.50:
                r15 = rser
        m15, m25, m40 = results[name]["1.50"], results[name]["2.50"], results[name]["4.00"]
        cdf = pd.DataFrame({"X": r15, "S2D": s2d_ref, "FCT": fct_ref, "TKR": taker_ref, "OI1d": oilsr_ref}).dropna()
        corrs = cdf.corr().loc["X"]
        results[name]["correlations"] = {k: float(corrs[k]) for k in ("S2D", "FCT", "TKR", "OI1d")}
        daily_returns_out[name] = {d.strftime("%Y-%m-%d"): float(v) for d, v in r15.items()}
        ys = f"{m15['y1']*100:+5.1f}/{m15['y2']*100:+5.1f}/{m15['y3']*100:+5.1f}"
        print(
            f"{name:<23} | {m15['cagr']*100:+5.1f}% | {m15['sharpe']:+5.2f} | {m25['sharpe']:+5.2f} | {m40['sharpe']:+5.2f} | "
            f"{m15['max_drawdown']*100:5.1f}% | {m15['calmar']:5.2f} | {m15['price_ann_pct']:+5.1f}% | {m15['fund_ann_pct']:+4.1f}% | "
            f"{m15['ann_turnover']:5.0f} | {ys:<21} | {corrs['S2D']:+5.2f} | {corrs['FCT']:+5.2f} | {corrs['TKR']:+5.2f} | {corrs['OI1d']:+5.2f}"
        )

    # Diagnostics on all variants with Sharpe >= 1.50 at 1.50 bps
    print("\n=== DIAGNOSTICS ON SHARPE >= 1.50 VARIANTS (+4H/+12H/+24H LAG DECAY & 20x PLACEBO) ===")
    top3 = sorted(variants, key=lambda x: results[x[0]]["1.50"]["sharpe"], reverse=True)[:3]
    for name, sig_df, kw in variants:
        real_sh = results[name]["1.50"]["sharpe"]
        if real_sh < 1.50:
            continue
        m_l1, _ = simulate_4h(sig_df, panel, cost_bps=1.50, start_capital=1000.0, extra_lag_bars=1, **kw)
        m_l3, _ = simulate_4h(sig_df, panel, cost_bps=1.50, start_capital=1000.0, extra_lag_bars=3, **kw)
        m_l6, _ = simulate_4h(sig_df, panel, cost_bps=1.50, start_capital=1000.0, extra_lag_bars=6, **kw)
        plac = block_shuffle_placebo_4h(sig_df, panel, real_sh, cost_bps=1.50, start_capital=1000.0, **kw)
        diag[name] = {
            "real_sh_1.5": real_sh,
            "lag_4h_sh": m_l1["sharpe"],
            "lag_12h_sh": m_l3["sharpe"],
            "lag_24h_sh": m_l6["sharpe"],
            "placebo": plac,
        }
        print(
            f"{name:<23} | real={real_sh:+.2f} | +4H={m_l1['sharpe']:+.2f} | +12H={m_l3['sharpe']:+.2f} | "
            f"+24H={m_l6['sharpe']:+.2f} | shuf_mean={plac['shuf_mean']:+.2f} max={plac['shuf_max']:+.2f} p={plac['p_value']:.4f}"
        )

    print("\n=== $300 SMALL-CAPITAL CHECK (TOP 3 AT 1.50 / 2.50 bps) ===")
    for name, sig_df, kw in top3:
        small300[name] = {}
        for c in (1.50, 2.50):
            m300, _ = simulate_4h(sig_df, panel, cost_bps=c, start_capital=300.0, **kw)
            small300[name][f"{c:.2f}"] = m300
        m1 = small300[name]["1.50"]
        m2 = small300[name]["2.50"]
        print(f"{name:<23} ($300) | 1.5bps: CAGR={m1['cagr']*100:+5.1f}% Sh={m1['sharpe']:+.2f} DD={m1['max_drawdown']*100:.1f}% blk={m1['blocked_min_order']} liq={m1['liquidated']} | 2.5bps: Sh={m2['sharpe']:+.2f}")

    payload = {
        "study": "QC-078a",
        "window_utc": [str(START_UTC), str(END_UTC)],
        "bars_4h": len(grid),
        "results": results,
        "diagnostics": diag,
        "small_cap_300": small300,
        "daily_returns_1.5bps": daily_returns_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
