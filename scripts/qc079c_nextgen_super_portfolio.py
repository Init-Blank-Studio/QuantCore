#!/usr/bin/env python3
"""QC-079c: Next-Gen Multi-Engine Super-Portfolio + Causal Drawdown Governor + Directional Overlay.

Strictly IS-only: 2022-05-01 .. 2025-05-31 UTC (with optional apples-to-apples 2023-01-15..2025-05-31 Whale slice).
Appends ALL QC-079a/b/c trials append-only to experiments/trials.jsonl with prefix SHA-256 check.
"""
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
import qc076a_four_engine_netted_100pct as q76a
import qc078a_hf_core12_fusion as q78a
import qc078c_ultimate_100plus_portfolio as q78c
import qc079a_hf_taker_top40 as q79a
import qc079b_whale_positioning_and_top40_oi as q79b

OUT_JSON = ROOT / "reports/qc079c_nextgen_super_portfolio.json"
TRIALS_PATH = ROOT / "experiments/trials.jsonl"

START_UTC = pd.Timestamp("2022-05-01 00:00:00", tz="UTC")
END_UTC = pd.Timestamp("2025-05-31 20:00:00", tz="UTC")
WHALE_START_UTC = pd.Timestamp("2023-01-15 00:00:00", tz="UTC")
HARD_MAX_UTC = pd.Timestamp("2025-06-07 23:59:59", tz="UTC")

BARS_PER_YEAR = 365 * 6
MAINT_MARGIN = 0.05
MIN_ORDER_USD = 10.0
EPS = 1e-12


def dd_governor_mult(dd_now: float) -> float:
    """Strictly causal smooth drawdown governor: <=8% -> 1.0, 8..18% -> linear 1.0..0.45, >=18% -> 0.45."""
    if dd_now <= 0.08:
        return 1.0
    if dd_now >= 0.18:
        return 0.45
    return 1.0 - (dd_now - 0.08) / 0.10 * 0.55


def simulate_4h_portfolio_ddgov(
    W_target: np.ndarray,
    uni: dict[str, np.ndarray],
    grid: pd.DatetimeIndex,
    *,
    deadband: float = 0.03,
    cost_bps: float = 2.5,
    start_capital: float = 1000.0,
    port_vol_target: float | None = None,
    use_dd_gov: bool = False,
    max_gross: float = 3.5,
    start_idx: int = 360,
) -> tuple[dict, pd.Series]:
    """Strict causal 4H physical single-account sim with optional smooth DD governor + 5% MM liq check."""
    n_bars, n_syms = W_target.shape
    op, hi, lo, cl, fund = uni["open"], uni["high"], uni["low"], uni["close"], uni["funding"]

    ret = np.full((n_bars, n_syms), np.nan, dtype=float)
    ret[:-1] = op[1:] / op[:-1] - 1.0
    ret[-1] = cl[-1] / op[-1] - 1.0
    r_clean_all = np.where(np.isfinite(ret), ret, 0.0)

    unscaled_rets = np.einsum("ij,ij->i", W_target, r_clean_all) - np.einsum("ij,ij->i", W_target, fund)

    equity = start_capital
    pos_usd = np.zeros(n_syms, dtype=float)
    eq_curve = np.full(n_bars, start_capital, dtype=float)
    bar_rets = np.zeros(n_bars, dtype=float)
    turnovers = np.zeros(n_bars, dtype=float)
    gross_hist = np.zeros(n_bars, dtype=float)
    min_margin_ratio = 999.0
    liquidated = False
    peak = start_capital

    for idx in range(start_idx, n_bars):
        prev_eq = equity
        if liquidated or equity <= 0:
            eq_curve[idx] = 0.0
            continue

        dd_now = 1.0 - equity / peak if peak > 0 else 0.0
        tgt_w = W_target[idx].copy()

        if port_vol_target is not None and idx >= start_idx + 120:
            win = unscaled_rets[idx - 120:idx]
            rv = float(np.std(win, ddof=1) * math.sqrt(BARS_PER_YEAR))
            if rv > 1e-6:
                g_raw = float(np.abs(tgt_w).sum())
                if g_raw > EPS:
                    scale = min(port_vol_target / rv, max_gross / g_raw)
                    tgt_w *= scale
        else:
            g_raw = float(np.abs(tgt_w).sum())
            if g_raw > max_gross:
                tgt_w *= max_gross / g_raw

        if use_dd_gov:
            tgt_w *= dd_governor_mult(dd_now)

        valid = np.isfinite(ret[idx]) & np.isfinite(op[idx]) & (op[idx] > 0)
        tgt_w = np.where(valid, tgt_w, 0.0)

        cur_w = pos_usd / equity
        tgt_usd = tgt_w * equity
        new_pos = pos_usd.copy()
        for j in range(n_syms):
            delta = tgt_usd[j] - pos_usd[j]
            if abs(delta) < 1e-9:
                continue
            pure_exit = (tgt_w[j] == 0.0) and (pos_usd[j] != 0.0)
            if not pure_exit and abs(tgt_w[j] - cur_w[j]) < deadband:
                continue
            if not pure_exit and abs(delta) < MIN_ORDER_USD:
                continue
            new_pos[j] = tgt_usd[j]

        to_usd = float(np.abs(new_pos - pos_usd).sum())
        c_usd = to_usd * (cost_bps / 10_000.0)

        op_r, hi_r, lo_r = op[idx], hi[idx], lo[idx]
        adv_l = np.where((op_r > 0) & np.isfinite(lo_r), np.minimum(0.0, lo_r / op_r - 1.0), 0.0)
        adv_s = np.where((op_r > 0) & np.isfinite(hi_r), np.maximum(0.0, hi_r / op_r - 1.0), 0.0)
        worst_legs = np.where(new_pos > 0, new_pos * adv_l, np.where(new_pos < 0, new_pos * adv_s, 0.0))
        close_pnl = float(np.dot(new_pos, r_clean_all[idx]))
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

        f_usd = float(-np.dot(new_pos, fund[idx]))
        equity = max(0.0, equity + close_pnl + f_usd - c_usd)
        peak = max(peak, equity)
        pos_usd = new_pos * (1.0 + r_clean_all[idx])
        eq_curve[idx] = equity
        bar_rets[idx] = equity / prev_eq - 1.0 if prev_eq > 0 else 0.0
        turnovers[idx] = to_usd / prev_eq if prev_eq > 0 else 0.0
        gross_hist[idx] = gross_notional / prev_eq if prev_eq > 0 else 0.0

    m = q78a.metrics_from_4h(eq_curve, bar_rets, grid, start_idx)
    daily_r = m.pop("daily_returns")
    ftx_dt = pd.Timestamp("2022-11-08", tz="UTC")
    m["avg_gross"] = float(gross_hist[start_idx:].mean())
    m["peak_gross"] = float(gross_hist[start_idx:].max())
    m["worst_day_pct"] = float(daily_r.min() * 100.0)
    m["ftx_day_pct"] = float(daily_r.get(ftx_dt, 0.0) * 100.0)
    m["min_margin_cover_x"] = float(min_margin_ratio)
    m["liquidated"] = bool(liquidated)
    m["ann_turnover"] = float(turnovers[start_idx:].mean() * BARS_PER_YEAR)
    return m, daily_r


def build_btc_eth_trend_overlay(close_df: pd.DataFrame, syms: list[str], target_gross: float = 0.20, cap_gross: float = 0.30) -> np.ndarray:
    """Strictly causal BTC+ETH directional TSMOM overlay: sign(close/EMA20d - 1) * vol_scaled."""
    n_bars, n_syms = close_df.shape
    W = np.zeros((n_bars, n_syms), dtype=float)
    target_syms = [s for s in ("BTCUSDT", "ETHUSDT") if s in syms]
    if not target_syms:
        return W
    per_sym_base = target_gross / len(target_syms)
    for s in target_syms:
        j = syms.index(s)
        c = close_df[s]
        ema20 = c.ewm(span=120, min_periods=60, adjust=False).mean()
        r = c.pct_change()
        vol20 = r.rolling(120, min_periods=60).std() * math.sqrt(BARS_PER_YEAR)
        sig = np.sign((c / ema20 - 1.0)).shift(1).to_numpy(dtype=float)
        v_arr = vol20.shift(1).to_numpy(dtype=float)
        for idx in range(360, n_bars):
            if np.isfinite(sig[idx]) and np.isfinite(v_arr[idx]) and v_arr[idx] > 1e-4:
                scale = np.clip(0.50 / v_arr[idx], 0.3, 1.5)
                W[idx, j] = sig[idx] * per_sym_base * scale
    # Cap total overlay gross at cap_gross
    gs = np.abs(W).sum(axis=1)
    over = gs > cap_gross
    W[over] *= (cap_gross / gs[over])[:, None]
    return W


def passes_4_gates(res_dict: dict, verif_dict: dict | None) -> tuple[bool, list[str]]:
    reasons = []
    if verif_dict is None:
        return False, ["no_verification_run"]
    p = verif_dict.get("placebo_20x", {}).get("p_value", 1.0)
    lag12 = verif_dict.get("lags_2.5bps", {}).get("+12h", {}).get("sharpe", -99.0)
    sh4 = res_dict.get("4.0", {}).get("sharpe", -99.0)
    if p > 0.05:
        reasons.append(f"placebo_p={p:.4f}>0.05")
    if lag12 < 1.20:
        reasons.append(f"lag12h={lag12:.2f}<1.20")
    if sh4 < 1.50:
        reasons.append(f"sh4bps={sh4:.2f}<1.50")
    return len(reasons) == 0, reasons


def placebo_20x_port(
    W: np.ndarray, uni: dict[str, np.ndarray], grid: pd.DatetimeIndex,
    real_sh: float, vt: float | None, ddgov: bool, start_idx: int, seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(grid)
    tail_n = n - start_idx
    block = 42
    n_blocks = tail_n // block
    shufs = []
    for _ in range(20):
        order = rng.permutation(n_blocks)
        idx_tail = np.concatenate([np.arange(start_idx + b * block, start_idx + (b + 1) * block) for b in order])
        if len(idx_tail) < tail_n:
            idx_tail = np.concatenate([idx_tail, np.arange(start_idx + len(idx_tail), n)])
        idx_m = np.concatenate([np.arange(0, start_idx), idx_tail])
        ms, _ = simulate_4h_portfolio_ddgov(
            W[idx_m], uni, grid, deadband=0.03, cost_bps=2.5, start_capital=1000.0,
            port_vol_target=vt, use_dd_gov=ddgov, max_gross=3.5, start_idx=start_idx,
        )
        shufs.append(float(ms["sharpe"]))
    pval = (1 + sum(1 for x in shufs if x >= real_sh)) / 21.0
    return {"real_sh": real_sh, "shuf_mean": float(np.mean(shufs)), "shuf_max": float(np.max(shufs)), "p_value": float(pval)}


def main():
    q79a_json = json.loads((ROOT / "reports/qc079a_hf_taker_top40.json").read_text(encoding="utf-8"))
    q79b_json = json.loads((ROOT / "reports/qc079b_whale_positioning_and_top40_oi.json").read_text(encoding="utf-8"))

    print("=== PROMOTION GATE AUDIT (QC-079a & QC-079b) ===")
    passed_79a = []
    for nm, v in q79a_json.get("verification", {}).items():
        ok, reasons = passes_4_gates(q79a_json["results"][nm], v)
        r_oi = v.get("corr_vs_oi_lsr_8h_7d", 0.0)
        print(f"  [79a] {nm:<26} | {'PASS' if ok else 'FAIL'} | r_OI={r_oi:+.3f} | {reasons or 'ALL GATES OK'}")
        if ok:
            passed_79a.append(nm)

    passed_79b_a = []
    passed_79b_b = []
    for nm, v in q79b_json.get("verification", {}).items():
        part = v["part"]
        src = q79b_json["part_a_results"] if part == "A" else q79b_json["part_b_results"]
        ok, reasons = passes_4_gates(src[nm], v)
        r_oi = v.get("corr_vs_oi_lsr_8h_7d", 0.0)
        r_tkr = v.get("corr_vs_taker_n40_base", 0.0)
        print(f"  [79b-{part}] {nm:<24} | {'PASS' if ok else 'FAIL'} | r_OI={r_oi:+.3f} r_TKR={r_tkr:+.3f} | {reasons or 'ALL GATES OK'}")
        if ok:
            if part == "A":
                passed_79b_a.append(nm)
            else:
                passed_79b_b.append(nm)

    # Load unified 4H environment
    grid = pd.date_range(START_UTC, END_UTC, freq="4h", tz="UTC")
    whale_start_idx = int(grid.get_loc(WHALE_START_UTC))
    syms = q75.build_candidates()
    top40_syms = q79b_json["top40_metrics_universe"]

    raw_t4h = {s: pd.read_parquet(ROOT / f"data/research_cache/qc079_taker_4h/{s}_4h.parquet") for s in syms if (ROOT / f"data/research_cache/qc079_taker_4h/{s}_4h.parquet").exists()}
    taker_panels = q79a.build_4h_taker_panels(grid, syms, raw_t4h)
    uni = q78c.load_unified_4h_universe(grid, syms)
    uni = q79a.fill_universe_ohlc(uni, taker_panels)

    raw_metrics = {s: pd.read_parquet(ROOT / f"data/research_cache/qc079_metrics_4h/{s}_metrics_4h.parquet") for s in top40_syms if (ROOT / f"data/research_cache/qc079_metrics_4h/{s}_metrics_4h.parquet").exists()}
    m_panels = q79b.build_metrics_panels(grid, syms, raw_metrics)

    # Reference QC-078 engines
    open_d, _, _, close_d, qv_d, tbq_d = q76a.load_daily_ohlc_with_hl(syms)
    daily_dates = open_d.index
    W_tkr_base = q78c.expand_daily_weights_to_4h(q76a.build_taker_weights(qv_d, tbq_d, close_d, syms), daily_dates, grid)
    W_s2d = q78c.expand_daily_weights_to_4h(q76a.build_s2d_weights(daily_dates, syms), daily_dates, grid)
    panel_c12 = q78a.load_4h_panel(grid)
    sigs_c12 = q78a.build_signals(panel_c12)
    W_oi_c12 = q78c.build_4h_target_matrix_from_signal(sigs_c12["oi_lsr_7d"], syms, cadence_bars=2, top_k=3, gross=1.0)

    # Build QC-079 candidate engine weights
    close_df = pd.DataFrame(uni["close"], index=grid, columns=syms, dtype=float)
    qv_df = taker_panels["quote_volume"]
    tbq_df = taker_panels["taker_buy_quote_volume"]
    top40_qv_mask = q79a.compute_topn_mask(qv_df, close_df, n_top=40)
    has_m = np.array([s in raw_metrics for s in syms], dtype=bool)
    top40_m_mask = top40_qv_mask & has_m[None, :]
    core12_mask = np.zeros((len(grid), len(syms)), dtype=bool)
    for s in q75.CORE12:
        if s in syms:
            core12_mask[:, syms.index(s)] = True

    oi_val = m_panels["oi_val"]
    retail = m_panels["retail_lsr"]
    whale = m_panels["whale_pos_lsr"]
    ret_7d = close_df / close_df.shift(42) - 1.0
    ret_3d = close_df / close_df.shift(18) - 1.0
    oi_trend_7d = (np.sign(ret_7d) * (oi_val / oi_val.shift(42) - 1.0)).to_numpy(dtype=float)
    oi_trend_3d = (np.sign(ret_3d) * (oi_val / oi_val.shift(18) - 1.0)).to_numpy(dtype=float)
    retail_7d = retail.rolling(42, min_periods=36).mean().to_numpy(dtype=float)
    retail_3d = retail.rolling(18, min_periods=15).mean().to_numpy(dtype=float)
    dlsr_3d = (retail - retail.shift(18)).to_numpy(dtype=float)
    whale_7d = whale.rolling(42, min_periods=36).mean().to_numpy(dtype=float)
    tbr_84 = q79a.rolling_tbr(tbq_df, qv_df, 84).to_numpy(dtype=float)
    tbr_42 = q79a.rolling_tbr(tbq_df, qv_df, 42).to_numpy(dtype=float)

    sig_oi7_t40 = q79a.cs_rank_within_mask(-retail_7d, top40_m_mask) + q79a.cs_rank_within_mask(oi_trend_7d, top40_m_mask)
    sig_oi3_t40 = q79a.cs_rank_within_mask(-retail_3d, top40_m_mask) + q79a.cs_rank_within_mask(oi_trend_3d, top40_m_mask) + 0.5 * q79a.cs_rank_within_mask(-dlsr_3d, top40_m_mask)
    sig_oi_tbr_t40 = sig_oi7_t40 + q79a.cs_rank_within_mask(tbr_84, top40_m_mask)
    sig_oi7_c12_v = q79a.cs_rank_within_mask(-retail_7d, core12_mask) + q79a.cs_rank_within_mask(oi_trend_7d, core12_mask)
    sig_woi_t40 = q79a.cs_rank_within_mask(whale_7d, top40_m_mask) + q79a.cs_rank_within_mask(-retail_7d, top40_m_mask) + q79a.cs_rank_within_mask(oi_trend_7d, top40_m_mask)
    sig_woi_tbr_t40 = sig_woi_t40 + q79a.cs_rank_within_mask(tbr_84, top40_m_mask)
    sig_woi_c12 = q79a.cs_rank_within_mask(whale_7d, core12_mask) + q79a.cs_rank_within_mask(-retail_7d, core12_mask) + q79a.cs_rank_within_mask(oi_trend_7d, core12_mask)
    wp_safe = np.where(np.isfinite(whale_7d) & (whale_7d > 1e-6), whale_7d, np.nan)
    rt_safe = np.where(np.isfinite(retail_7d) & (retail_7d > 1e-6), retail_7d, np.nan)
    sig_wspr_c12 = q79a.cs_rank_within_mask(np.log(wp_safe) - np.log(rt_safe), core12_mask)
    sig_wspr_t40 = q79a.cs_rank_within_mask(np.log(wp_safe) - np.log(rt_safe), top40_m_mask)

    engine_weights_full: dict[str, np.ndarray] = {
        "OI_LSR_8H_7D": W_oi_c12,
        "TAKER_N40_BASE": W_tkr_base,
        "S2D": W_s2d,
        "TAKER_N40_8H_14D": q79a.build_top40_weight_matrix(tbr_84, top40_qv_mask, cadence_bars=2, top_k=8, gross=1.0),
        "TAKER_N40_8H_7D": q79a.build_top40_weight_matrix(tbr_42, top40_qv_mask, cadence_bars=2, top_k=8, gross=1.0),
        "OI_LSR_TOP40_8H_7D_K8": q79b.build_masked_weights(sig_oi7_t40, top40_m_mask, cadence_bars=2, top_k=8, gross=1.0),
        "OI_LSR_TOP40_8H_7D_K6": q79b.build_masked_weights(sig_oi7_t40, top40_m_mask, cadence_bars=2, top_k=6, gross=1.0),
        "OI_LSR_TOP40_8H_3D_K8": q79b.build_masked_weights(sig_oi3_t40, top40_m_mask, cadence_bars=2, top_k=8, gross=1.0),
        "OI_LSR_TOP40_12H_7D_K8": q79b.build_masked_weights(sig_oi7_t40, top40_m_mask, cadence_bars=3, top_k=8, gross=1.0),
        "OI_TAKER_TOP40_8H_FUSION": q79b.build_masked_weights(sig_oi_tbr_t40, top40_m_mask, cadence_bars=2, top_k=8, gross=1.0),
        "OI_LSR_CORE12_CTRL": q79b.build_masked_weights(sig_oi7_c12_v, core12_mask, cadence_bars=2, top_k=3, gross=1.0),
    }

    # Standalone daily returns for IVOL allocation
    dr_full = {}
    for k, W in engine_weights_full.items():
        _, dr = simulate_4h_portfolio_ddgov(W, uni, grid, deadband=0.045, cost_bps=2.5, start_capital=1000.0)
        dr_full[k] = dr

    # Pick best passed TAKER engine (always eligible to compare vs TAKER_N40_BASE)
    best_tkr_name = "TAKER_N40_BASE"
    best_tkr_sh = float(q79a_json["controls_2.5bps"]["TAKER_N40_BASE"]["sharpe"])
    for nm in passed_79a:
        if nm in engine_weights_full:
            sh = float(q79a_json["results"][nm]["2.5"]["sharpe"])
            if sh > best_tkr_sh:
                best_tkr_name = nm
                best_tkr_sh = sh

    # Pick best passed Top-40 OI engine (Part A)
    top40_oi_candidates = [nm for nm in passed_79b_a if nm != "OI_LSR_CORE12_CTRL" and nm in engine_weights_full]
    top40_oi_candidates.sort(key=lambda nm: float(q79b_json["part_a_results"][nm]["2.5"]["sharpe"]), reverse=True)
    best_oi_t40 = top40_oi_candidates[0] if top40_oi_candidates else None

    # Best OI overall for BEST_DUO
    best_oi_duo = "OI_LSR_8H_7D"
    oi_c12_sh = float(q79a_json["controls_2.5bps"]["OI_LSR_8H_7D"]["sharpe"])
    if best_oi_t40:
        sh_t40 = float(q79b_json["part_a_results"][best_oi_t40]["2.5"]["sharpe"])
        if sh_t40 > oi_c12_sh:
            best_oi_duo = best_oi_t40

    print(f"\nSelected FULL-3Y winners -> best_oi_duo={best_oi_duo}, best_oi_t40={best_oi_t40}, best_tkr={best_tkr_name}")

    # Build recipes on Full 3Y IS
    recipes_full: dict[str, np.ndarray] = {
        "QC078_DUO_CTRL": 0.5 * W_oi_c12 + 0.5 * W_tkr_base,
    }
    if best_oi_duo != "OI_LSR_8H_7D" or best_tkr_name != "TAKER_N40_BASE":
        recipes_full["QC079_BEST_DUO"] = 0.5 * engine_weights_full[best_oi_duo] + 0.5 * engine_weights_full[best_tkr_name]
    elif "TAKER_N40_8H_14D" in passed_79a:
        recipes_full["QC079_BEST_DUO"] = 0.5 * W_oi_c12 + 0.5 * engine_weights_full["TAKER_N40_8H_14D"]

    # Trio using Core-12 OI + Top-40 OI (or Fusion) + Best Taker
    third_leg = best_oi_t40
    if third_leg:
        recipes_full["QC079_TRIO_EQ"] = (
            engine_weights_full["OI_LSR_8H_7D"] + engine_weights_full[third_leg] + engine_weights_full[best_tkr_name]
        ) / 3.0
        recipes_full["QC079_TRIO_IVOL"] = q78c.combine_4h_ivol(
            [engine_weights_full["OI_LSR_8H_7D"], engine_weights_full[third_leg], engine_weights_full[best_tkr_name]],
            [dr_full["OI_LSR_8H_7D"], dr_full[third_leg], dr_full[best_tkr_name]],
            grid, use_ivol=True,
        )
        base_top_W = recipes_full["QC079_TRIO_EQ"]
        base_top_list = ["OI_LSR_8H_7D", third_leg, best_tkr_name]
    else:
        base_top_W = recipes_full.get("QC079_BEST_DUO", recipes_full["QC078_DUO_CTRL"])
        base_top_list = [best_oi_duo, best_tkr_name]

    # With S2-D (causal 60D IVOL)
    recipes_full["QC079_WITH_S2D_IVOL"] = q78c.combine_4h_ivol(
        [engine_weights_full[k] for k in base_top_list] + [W_s2d],
        [dr_full[k] for k in base_top_list] + [dr_full["S2D"]],
        grid, use_ivol=True,
    )

    # With lightweight 20% notional causal BTC+ETH directional TSMOM overlay
    W_trend = build_btc_eth_trend_overlay(close_df, syms, target_gross=0.20, cap_gross=0.30)
    recipes_full["QC079_WITH_BTCETH_TREND"] = base_top_W + W_trend

    # Scaling ladder (including causal DD governor)
    configs = [
        ("VT25",       0.25, False),
        ("VT30",       0.30, False),
        ("VT35",       0.35, False),
        ("VT40",       0.40, False),
        ("VT45",       0.45, False),
        ("VT35_DDGOV", 0.35, True),
        ("VT40_DDGOV", 0.40, True),
        ("VT45_DDGOV", 0.45, True),
    ]
    costs = (2.0, 2.5, 3.0, 4.0)

    print("\n=== FULL 3Y IS SUPER-PORTFOLIO LADDER ($1,000, 2.5 bps, MAX GROSS 3.5x) ===")
    hdr = f"{'Portfolio':<23} | {'Cfg':<10} | {'CAGR':>7} | {'Sh2.5':>5} | {'Sh3.0':>5} | {'Sh4.0':>5} | {'MaxDD':>6} | {'Cal':>5} | {'AvgG':>5} | {'WorstD':>7} | {'FTX':>6} | {'MgnX':>5} | {'Liq':<3} | {'Y1/Y2/Y3'}"
    print(hdr)
    print("-" * len(hdr))

    ladder_full = {}
    for pname, Wp in recipes_full.items():
        ladder_full[pname] = {}
        for ckey, vt, ddg in configs:
            ladder_full[pname][ckey] = {}
            for c in costs:
                ck = f"{c:.1f}"
                mc, _ = simulate_4h_portfolio_ddgov(
                    Wp, uni, grid, deadband=0.03, cost_bps=c, start_capital=1000.0,
                    port_vol_target=vt, use_dd_gov=ddg, max_gross=3.5, start_idx=360,
                )
                ladder_full[pname][ckey][ck] = mc
            m25, m30, m40 = ladder_full[pname][ckey]["2.5"], ladder_full[pname][ckey]["3.0"], ladder_full[pname][ckey]["4.0"]
            ys = f"{m25['y1']*100:+5.1f}/{m25['y2']*100:+5.1f}/{m25['y3']*100:+5.1f}"
            print(
                f"{pname:<23} | {ckey:<10} | {m25['cagr']*100:+6.1f}% | {m25['sharpe']:+5.2f} | {m30['sharpe']:+5.2f} | {m40['sharpe']:+5.2f} | "
                f"{m25['max_drawdown']*100:5.1f}% | {m25['calmar']:5.2f} | {m25['avg_gross']:4.2f}x | "
                f"{m25['worst_day_pct']:+6.2f}% | {m25['ftx_day_pct']:+5.2f}% | {m25['min_margin_cover_x']:5.1f} | "
                f"{'YES' if m25['liquidated'] else 'NO':<3} | {ys}"
            )

    # Stress-test Top 3 candidates (DD <= 22%, 0 liq, highest Calmar; always include QC078_DUO_CTRL VT30 for comparison)
    flat_cands = []
    for pname, by_cfg in ladder_full.items():
        for ckey, by_c in by_cfg.items():
            m25 = by_c["2.5"]
            if not m25["liquidated"] and m25["max_drawdown"] <= 0.22:
                flat_cands.append((m25["calmar"], m25["sharpe"], pname, ckey))
    flat_cands.sort(reverse=True)
    top3 = []
    seen_p = set()
    for _, _, pname, ckey in flat_cands:
        if pname in seen_p:
            continue
        top3.append((pname, ckey))
        seen_p.add(pname)
        if len(top3) == 3:
            break
    if ("QC078_DUO_CTRL", "VT30") not in top3:
        top3.append(("QC078_DUO_CTRL", "VT30"))

    cfg_map = {k: (vt, ddg) for k, vt, ddg in configs}
    print("\n=== FULL 3Y STRESS SUITE: $1K vs $300 + 5-FOLD WF + 20x PLACEBO (2.5 bps) ===")
    stress_full = {}
    for si, (pname, ckey) in enumerate(top3):
        vt, ddg = cfg_map[ckey]
        Wp = recipes_full[pname]
        m1k, dr1k = simulate_4h_portfolio_ddgov(Wp, uni, grid, deadband=0.03, cost_bps=2.5, start_capital=1000.0, port_vol_target=vt, use_dd_gov=ddg, max_gross=3.5, start_idx=360)
        m300, _ = simulate_4h_portfolio_ddgov(Wp, uni, grid, deadband=0.03, cost_bps=2.5, start_capital=300.0, port_vol_target=vt, use_dd_gov=ddg, max_gross=3.5, start_idx=360)
        wf = q78c.walk_forward_5fold(dr1k)
        pos_folds = sum(1 for f in wf if f["return_pct"] > 0)
        plac = placebo_20x_port(Wp, uni, grid, float(m1k["sharpe"]), vt, ddg, start_idx=360, seed=79050 + si)
        stress_full[f"{pname}_{ckey}"] = {
            "m1k_2.5": m1k, "m300_2.5": m300, "wf_5fold": wf, "pos_folds": pos_folds, "placebo_20x": plac,
        }
        print(
            f"{pname}_{ckey:<10} | $1k CAGR={m1k['cagr']*100:+6.1f}% Sh={m1k['sharpe']:+.2f} DD={m1k['max_drawdown']*100:4.1f}% Cal={m1k['calmar']:.2f} | "
            f"$300 CAGR={m300['cagr']*100:+6.1f}% DD={m300['max_drawdown']*100:4.1f}% liq={m300['liquidated']} | "
            f"WF={pos_folds}/{len(wf)} | plac p={plac['p_value']:.4f} (mean={plac['shuf_mean']:+.2f})"
        )

    # Optional apples-to-apples 2023-01-15..2025-05-31 Whale Super-Portfolio table
    whale_section = {}
    ctrl_23_sh = float(q79b_json["part_b_results"]["CTRL_OI_LSR_12C_23"]["2.5"]["sharpe"])
    whale_winners = [
        nm for nm in passed_79b_b
        if nm not in ("CTRL_OI_LSR_12C_23", "CTRL_OI_LSR_TOP40_23")
        and float(q79b_json["part_b_results"][nm]["2.5"]["sharpe"]) > ctrl_23_sh
    ]
    if whale_winners:
        whale_winners.sort(key=lambda nm: float(q79b_json["part_b_results"][nm]["2.5"]["sharpe"]), reverse=True)
        w_best = whale_winners[0]
        print(f"\n=== APPLES-TO-APPLES WHALE WINDOW (2023-01-15..2025-05-31): {w_best} BEAT CTRL_OI_LSR_12C_23! ===")
        whale_w_map = {
            "WHALE_OI_12C_8H": q79b.build_masked_weights(sig_woi_c12, core12_mask, cadence_bars=2, top_k=3, gross=1.0, start_idx=whale_start_idx),
            "WHALE_SPREAD_12C_8H": q79b.build_masked_weights(sig_wspr_c12, core12_mask, cadence_bars=2, top_k=3, gross=1.0, start_idx=whale_start_idx),
            "WHALE_SPREAD_TOP40_8H": q79b.build_masked_weights(sig_wspr_t40, top40_m_mask, cadence_bars=2, top_k=8, gross=1.0, start_idx=whale_start_idx),
            "WHALE_OI_TOP40_8H": q79b.build_masked_weights(sig_woi_t40, top40_m_mask, cadence_bars=2, top_k=8, gross=1.0, start_idx=whale_start_idx),
            "WHALE_OI_TAKER_TOP40_8H": q79b.build_masked_weights(sig_woi_tbr_t40, top40_m_mask, cadence_bars=2, top_k=8, gross=1.0, start_idx=whale_start_idx),
        }
        w_recipes = {
            "CTRL_QC078_DUO_23": 0.5 * W_oi_c12 + 0.5 * W_tkr_base,
            "WHALE_DUO_23": 0.5 * whale_w_map[w_best] + 0.5 * engine_weights_full[best_tkr_name],
        }
        if best_oi_t40:
            w_recipes["WHALE_TRIO_23"] = (W_oi_c12 + whale_w_map[w_best] + engine_weights_full[best_tkr_name]) / 3.0
        for pname, Wp in w_recipes.items():
            whale_section[pname] = {}
            for ckey, vt, ddg in (("VT30", 0.30, False), ("VT35", 0.35, False), ("VT35_DDGOV", 0.35, True)):
                m25, _ = simulate_4h_portfolio_ddgov(Wp, uni, grid, deadband=0.03, cost_bps=2.5, start_capital=1000.0, port_vol_target=vt, use_dd_gov=ddg, max_gross=3.5, start_idx=whale_start_idx)
                m40, _ = simulate_4h_portfolio_ddgov(Wp, uni, grid, deadband=0.03, cost_bps=4.0, start_capital=1000.0, port_vol_target=vt, use_dd_gov=ddg, max_gross=3.5, start_idx=whale_start_idx)
                whale_section[pname][ckey] = {"2.5": m25, "4.0": m40}
                print(
                    f"  {pname:<20} | {ckey:<10} | CAGR={m25['cagr']*100:+6.1f}% | Sh2.5={m25['sharpe']:+5.2f} Sh4.0={m40['sharpe']:+5.2f} | "
                    f"DD={m25['max_drawdown']*100:4.1f}% | Cal={m25['calmar']:4.2f} | liq={m25['liquidated']}"
                )
    else:
        print("\n[Whale 2023-2025] No Whale-vs-Retail variant passed all 4 gates AND beat CTRL_OI_LSR_12C_23.")

    payload = {
        "study": "QC-079c",
        "window_utc": [str(START_UTC), str(END_UTC)],
        "passed_gates_79a": passed_79a,
        "passed_gates_79b_part_a": passed_79b_a,
        "passed_gates_79b_part_b": passed_79b_b,
        "selected": {"best_oi_duo": best_oi_duo, "best_oi_t40": best_oi_t40, "best_tkr": best_tkr_name, "whale_winners": whale_winners},
        "ladder_full": ladder_full,
        "stress_full": stress_full,
        "whale_window_section": whale_section,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Append ALL QC-079a/b/c trials append-only to experiments/trials.jsonl with prefix SHA-256 verification
    before_bytes = TRIALS_PATH.stat().st_size
    before_sha = q75.sha256_prefix(TRIALS_PATH, before_bytes)
    before_lines = sum(1 for _ in TRIALS_PATH.open("rb"))
    now_iso = datetime.now(timezone.utc).isoformat()
    new_rows = []

    for vname, by_c in q79a_json["results"].items():
        for ck, m in by_c.items():
            tag = f"QC079a_{vname}_C{ck}"
            new_rows.append(json.dumps({
                "trial_id": tag, "study": "QC-079a", "timestamp_utc": now_iso,
                "window": "IS_2022-05-01_to_2025-05-31", "strategy": vname,
                "capital_usd": 1000.0, "cost_bps": float(ck), "metrics": m,
                "source_report": "reports/qc079a_hf_taker_top40.json",
                "sha256_tag": hashlib.sha256(tag.encode()).hexdigest()[:16],
            }, ensure_ascii=False) + "\n")

    for vname, by_c in q79b_json["part_a_results"].items():
        for ck, m in by_c.items():
            tag = f"QC079bA_{vname}_C{ck}"
            new_rows.append(json.dumps({
                "trial_id": tag, "study": "QC-079b-A", "timestamp_utc": now_iso,
                "window": "IS_2022-05-01_to_2025-05-31", "strategy": vname,
                "capital_usd": 1000.0, "cost_bps": float(ck), "metrics": m,
                "source_report": "reports/qc079b_whale_positioning_and_top40_oi.json",
                "sha256_tag": hashlib.sha256(tag.encode()).hexdigest()[:16],
            }, ensure_ascii=False) + "\n")

    for vname, by_c in q79b_json["part_b_results"].items():
        for ck, m in by_c.items():
            tag = f"QC079bB_{vname}_C{ck}"
            new_rows.append(json.dumps({
                "trial_id": tag, "study": "QC-079b-B", "timestamp_utc": now_iso,
                "window": "IS_2023-01-15_to_2025-05-31", "strategy": vname,
                "capital_usd": 1000.0, "cost_bps": float(ck), "metrics": m,
                "source_report": "reports/qc079b_whale_positioning_and_top40_oi.json",
                "sha256_tag": hashlib.sha256(tag.encode()).hexdigest()[:16],
            }, ensure_ascii=False) + "\n")

    for pname, by_cfg in ladder_full.items():
        for ckey, by_c in by_cfg.items():
            for ck, m in by_c.items():
                tag = f"QC079c_{pname}_{ckey}_C{ck}"
                new_rows.append(json.dumps({
                    "trial_id": tag, "study": "QC-079c", "timestamp_utc": now_iso,
                    "window": "IS_2022-05-01_to_2025-05-31", "strategy": f"{pname}_{ckey}",
                    "capital_usd": 1000.0, "cost_bps": float(ck), "metrics": m,
                    "source_report": "reports/qc079c_nextgen_super_portfolio.json",
                    "sha256_tag": hashlib.sha256(tag.encode()).hexdigest()[:16],
                }, ensure_ascii=False) + "\n")

    with TRIALS_PATH.open("ab") as f:
        for line in new_rows:
            f.write(line.encode("utf-8"))
    after_sha = q75.sha256_prefix(TRIALS_PATH, before_bytes)
    assert after_sha == before_sha, "trials.jsonl prefix SHA-256 mismatch!"
    after_lines = sum(1 for _ in TRIALS_PATH.open("rb"))
    print(f"\ntrials.jsonl appended: {before_lines} -> {after_lines} (+{len(new_rows)}), prefix SHA-256={after_sha}")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
