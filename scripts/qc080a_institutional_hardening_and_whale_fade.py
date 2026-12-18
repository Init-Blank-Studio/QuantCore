#!/usr/bin/env python3
"""QC-080a: Institutional Hardening of A200 + Tiered Altcoin Slippage Stress + Contrarian Whale Crowding Study.

Uses ONLY existing local strictly-IS caches (2022-05-01 .. 2025-05-31 UTC; Whale slice 2023-01-15 .. 2025-05-31 UTC).
ZERO network downloads. Appends ALL QC-080a trials append-only to experiments/trials.jsonl with prefix SHA-256 check.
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
import qc079c_nextgen_super_portfolio as q79c

OUT_JSON = ROOT / "reports/qc080a_institutional_hardening_and_whale_fade.json"
TRIALS_PATH = ROOT / "experiments/trials.jsonl"

START_UTC = pd.Timestamp("2022-05-01 00:00:00", tz="UTC")
END_UTC = pd.Timestamp("2025-05-31 20:00:00", tz="UTC")
WHALE_START_UTC = pd.Timestamp("2023-01-15 00:00:00", tz="UTC")

BARS_PER_YEAR = 365 * 6
MAINT_MARGIN = 0.05
MIN_ORDER_USD = 10.0
EPS = 1e-12


def simulate_4h_tiered(
    W_target: np.ndarray,
    uni: dict[str, np.ndarray],
    grid: pd.DatetimeIndex,
    cost_bps_vec: np.ndarray,
    *,
    deadband: float = 0.03,
    start_capital: float = 1000.0,
    static_gross: float | None = None,
    port_vol_target: float | None = None,
    use_dd_gov: bool = False,
    max_gross: float = 3.5,
    start_idx: int = 360,
) -> tuple[dict, pd.Series]:
    """Strict causal 4H physical single-account sim with per-symbol tiered costs & optional static gross / VT / DD gov."""
    n_bars, n_syms = W_target.shape
    op, hi, lo, cl, fund = uni["open"], uni["high"], uni["low"], uni["close"], uni["funding"]

    ret = np.full((n_bars, n_syms), np.nan, dtype=float)
    ret[:-1] = op[1:] / op[:-1] - 1.0
    ret[-1] = cl[-1] / op[-1] - 1.0
    r_clean_all = np.where(np.isfinite(ret), ret, 0.0)

    unscaled_rets = np.einsum("ij,ij->i", W_target, r_clean_all) - np.einsum("ij,ij->i", W_target, fund)
    cost_frac_vec = cost_bps_vec / 10_000.0

    equity = start_capital
    pos_usd = np.zeros(n_syms, dtype=float)
    eq_curve = np.full(n_bars, start_capital, dtype=float)
    bar_rets = np.zeros(n_bars, dtype=float)
    turnovers = np.zeros(n_bars, dtype=float)
    gross_hist = np.zeros(n_bars, dtype=float)
    total_cost_usd = 0.0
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
        g_raw = float(np.abs(tgt_w).sum())

        if static_gross is not None:
            if g_raw > EPS:
                tgt_w *= min(static_gross, max_gross) / g_raw
        elif port_vol_target is not None and idx >= start_idx + 120:
            win = unscaled_rets[idx - 120:idx]
            rv = float(np.std(win, ddof=1) * math.sqrt(BARS_PER_YEAR))
            if rv > 1e-6 and g_raw > EPS:
                scale = min(port_vol_target / rv, max_gross / g_raw)
                tgt_w *= scale
        elif g_raw > max_gross:
            tgt_w *= max_gross / g_raw

        if use_dd_gov:
            tgt_w *= q79c.dd_governor_mult(dd_now)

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

        delta_abs = np.abs(new_pos - pos_usd)
        to_usd = float(delta_abs.sum())
        c_usd = float(np.dot(delta_abs, cost_frac_vec))
        total_cost_usd += c_usd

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
    m["total_cost_usd"] = float(total_cost_usd)
    return m, daily_r


def placebo_20x_tiered(
    W: np.ndarray, uni: dict[str, np.ndarray], grid: pd.DatetimeIndex,
    cost_vec: np.ndarray, real_sh: float, *,
    deadband: float = 0.045, static_gross: float | None = None,
    port_vol_target: float | None = None, use_dd_gov: bool = False,
    start_idx: int = 360, seed: int = 80001,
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
        ms, _ = simulate_4h_tiered(
            W[idx_m], uni, grid, cost_vec, deadband=deadband,
            static_gross=static_gross, port_vol_target=port_vol_target,
            use_dd_gov=use_dd_gov, start_idx=start_idx,
        )
        shufs.append(float(ms["sharpe"]))
    pval = (1 + sum(1 for x in shufs if x >= real_sh)) / 21.0
    return {"real_sh": real_sh, "shuf_mean": float(np.mean(shufs)), "shuf_max": float(np.max(shufs)), "p_value": float(pval)}


def main():
    q79b_json = json.loads((ROOT / "reports/qc079b_whale_positioning_and_top40_oi.json").read_text(encoding="utf-8"))
    grid = pd.date_range(START_UTC, END_UTC, freq="4h", tz="UTC")
    whale_start_idx = int(grid.get_loc(WHALE_START_UTC))
    syms = q75.build_candidates()
    top40_syms = q79b_json["top40_metrics_universe"]
    core_set = set(q75.CORE12)

    # Tiered cost vectors (per-symbol bps)
    cost_regimes = {
        "T_FLAT25": np.full(len(syms), 2.5, dtype=float),
        "T_TIER6":  np.array([1.5 if s in core_set else 6.0 for s in syms], dtype=float),
        "T_TIER10": np.array([1.5 if s in core_set else 10.0 for s in syms], dtype=float),
        "T_TIER15": np.array([1.5 if s in core_set else 15.0 for s in syms], dtype=float),
    }

    # Load existing local strictly-IS caches (ZERO downloads!)
    raw_t4h = {s: pd.read_parquet(ROOT / f"data/research_cache/qc079_taker_4h/{s}_4h.parquet") for s in syms if (ROOT / f"data/research_cache/qc079_taker_4h/{s}_4h.parquet").exists()}
    tp = q79a.build_4h_taker_panels(grid, syms, raw_t4h)
    uni = q79a.fill_universe_ohlc(q78c.load_unified_4h_universe(grid, syms), tp)
    raw_m = {s: pd.read_parquet(ROOT / f"data/research_cache/qc079_metrics_4h/{s}_metrics_4h.parquet") for s in top40_syms}
    mp = q79b.build_metrics_panels(grid, syms, raw_m)

    # Base Core-12 OI_LSR_8H_7D & TAKER_N40_BASE
    open_d, _, _, close_d, qv_d, tbq_d = q76a.load_daily_ohlc_with_hl(syms)
    W_tkr = q78c.expand_daily_weights_to_4h(q76a.build_taker_weights(qv_d, tbq_d, close_d, syms), open_d.index, grid)
    sigs_c12 = q78a.build_signals(q78a.load_4h_panel(grid))
    W_oi12 = q78c.build_4h_target_matrix_from_signal(sigs_c12["oi_lsr_7d"], syms, cadence_bars=2, top_k=3, gross=1.0)

    close_df = pd.DataFrame(uni["close"], index=grid, columns=syms, dtype=float)
    top40_mask = q79a.compute_topn_mask(tp["quote_volume"], close_df, n_top=40) & np.array([s in raw_m for s in syms])[None, :]

    oi_val = mp["oi_val"]
    retail = mp["retail_lsr"]
    whale = mp["whale_pos_lsr"]
    ret_3d = close_df / close_df.shift(18) - 1.0
    oi_trend_3d = (np.sign(ret_3d) * (oi_val / oi_val.shift(18) - 1.0)).to_numpy(float)
    retail_3d = retail.rolling(18, min_periods=15).mean().to_numpy(float)
    dlsr_3d = (retail - retail.shift(18)).to_numpy(float)
    whale_7d = whale.rolling(42, min_periods=36).mean().to_numpy(float)
    whale_3d = whale.rolling(18, min_periods=15).mean().to_numpy(float)

    r_neg_r3d = q79a.cs_rank_within_mask(-retail_3d, top40_mask)
    r_oi3d = q79a.cs_rank_within_mask(oi_trend_3d, top40_mask)
    r_neg_dlsr3d = q79a.cs_rank_within_mask(-dlsr_3d, top40_mask)

    sig_raw = r_neg_r3d + r_oi3d + 0.5 * r_neg_dlsr3d
    sig_lowto = r_neg_r3d + 0.5 * r_oi3d + 0.25 * r_neg_dlsr3d
    sig_retail = r_neg_r3d

    # === 1. LOW-TURNOVER OI_LSR_TOP40 UPGRADE ===
    print("=== 1. LOW-TURNOVER OI_LSR_TOP40 UNDER TIERED ALTCOIN SLIPPAGE (1.0x gross, 8L/8S, 8H) ===")
    hdr1 = f"{'Variant':<24} | {'TO/y':>5} | {'F2.5 CAGR/Sh':>14} | {'T6 CAGR/Sh':>14} | {'T10 CAGR/Sh':>14} | {'T15 CAGR/Sh':>14} | {'Lag+4/+12/+24(T6)':>17} | {'PlacP(T6)':>9}"
    print(hdr1)
    print("-" * len(hdr1))

    oi_specs = [
        ("OI_TOP40_3D_RAW",      sig_raw,    0.045),
        ("OI_TOP40_LOWTO_HYBRID", sig_lowto, 0.045),
        ("OI_TOP40_LOWTO_DB5",   sig_lowto,  0.055),
        ("OI_TOP40_RETAIL_ONLY", sig_retail, 0.045),
    ]
    oi_results = {}
    oi_weights = {}
    oi_dr_t6 = {}
    for idx_s, (nm, sig, db) in enumerate(oi_specs):
        W = q79b.build_masked_weights(sig, top40_mask, cadence_bars=2, top_k=8, gross=1.0)
        oi_weights[nm] = (W, db)
        oi_results[nm] = {}
        for rk, cv in cost_regimes.items():
            m, dr = simulate_4h_tiered(W, uni, grid, cv, deadband=db)
            oi_results[nm][rk] = m
            if rk == "T_TIER6":
                oi_dr_t6[nm] = dr
        # Lag decay under T_TIER6
        lags = {}
        for lb, lbl in ((1, "+4h"), (3, "+12h"), (6, "+24h")):
            Wl = q79b.build_masked_weights(sig, top40_mask, cadence_bars=2, top_k=8, gross=1.0, extra_lag_bars=lb)
            ml, _ = simulate_4h_tiered(Wl, uni, grid, cost_regimes["T_TIER6"], deadband=db)
            lags[lbl] = float(ml["sharpe"])
        plac = placebo_20x_tiered(
            W, uni, grid, cost_regimes["T_TIER6"], float(oi_results[nm]["T_TIER6"]["sharpe"]),
            deadband=db, seed=80001 + idx_s,
        )
        oi_results[nm]["lags_T6"] = lags
        oi_results[nm]["placebo_T6"] = plac
        def _fmt(rk):
            m = oi_results[nm][rk]
            return f"{m['cagr']*100:+5.1f}%/{m['sharpe']:+4.2f}"
        lag_s = f"{lags['+4h']:+4.2f}/{lags['+12h']:+4.2f}/{lags['+24h']:+4.2f}"
        print(
            f"{nm:<24} | {oi_results[nm]['T_TIER6']['ann_turnover']:5.1f} | {_fmt('T_FLAT25'):>14} | "
            f"{_fmt('T_TIER6'):>14} | {_fmt('T_TIER10'):>14} | {_fmt('T_TIER15'):>14} | {lag_s:>17} | {plac['p_value']:>9.4f}"
        )

    # === 2. A200 RISK ENGINE: STATIC 2.33x vs DYNAMIC VT35 vs VT35+DDGOV vs VT40+DDGOV ===
    print("\n=== 2. A200 RISK ENGINE HEAD-TO-HEAD: STATIC 2.33x vs DYNAMIC VT35/DDGOV (3Y IS) ===")
    trio_recipes = {
        "TRIO_RAW":    (W_oi12 + oi_weights["OI_TOP40_3D_RAW"][0] + W_tkr) / 3.0,
        "TRIO_LOWTO":  (W_oi12 + oi_weights["OI_TOP40_LOWTO_HYBRID"][0] + W_tkr) / 3.0,
        "TRIO_RETAIL": (W_oi12 + oi_weights["OI_TOP40_RETAIL_ONLY"][0] + W_tkr) / 3.0,
    }
    risk_cfgs = [
        ("STATIC_2.33x", 2.33, None, False),
        ("VT35",         None, 0.35, False),
        ("VT35_DDGOV",   None, 0.35, True),
        ("VT40_DDGOV",   None, 0.40, True),
    ]
    hdr2 = f"{'Combo':<12} | {'RiskCfg':<12} | {'TO/y':>5} | {'F2.5 C/Sh/DD':>18} | {'T6 C/Sh/DD':>18} | {'T10 C/Sh/DD':>18} | {'T15 C/Sh/DD':>18} | {'MgnX(T6)':>8}"
    print(hdr2)
    print("-" * len(hdr2))
    risk_results = {}
    for tname, Wp in trio_recipes.items():
        risk_results[tname] = {}
        for rname, sg, vt, ddg in risk_cfgs:
            risk_results[tname][rname] = {}
            for rk, cv in cost_regimes.items():
                m, _ = simulate_4h_tiered(
                    Wp, uni, grid, cv, deadband=0.03, static_gross=sg, port_vol_target=vt, use_dd_gov=ddg
                )
                risk_results[tname][rname][rk] = m
            def _f2(rk):
                m = risk_results[tname][rname][rk]
                return f"{m['cagr']*100:+5.0f}/{m['sharpe']:+4.2f}/{m['max_drawdown']*100:4.1f}%"
            m6 = risk_results[tname][rname]["T_TIER6"]
            print(
                f"{tname:<12} | {rname:<12} | {m6['ann_turnover']:5.1f} | {_f2('T_FLAT25'):>18} | "
                f"{_f2('T_TIER6'):>18} | {_f2('T_TIER10'):>18} | {_f2('T_TIER15'):>18} | {m6['min_margin_cover_x']:8.2f}"
            )

    # Full stress check ($300 survival + 5-fold WF + 20x placebo) on best T_TIER6 combos
    print("\n=== 3. INSTITUTIONAL STRESS ($300, 5-FOLD WF, 20x PLACEBO) UNDER T_TIER6 (1.5/6.0 bps) ===")
    stress_t6 = {}
    for si, (tname, rname, sg, vt, ddg) in enumerate([
        ("TRIO_RAW",   "STATIC_2.33x", 2.33, None, False),
        ("TRIO_RAW",   "VT35_DDGOV",   None, 0.35, True),
        ("TRIO_LOWTO", "VT35_DDGOV",   None, 0.35, True),
        ("TRIO_RETAIL", "VT35_DDGOV",  None, 0.35, True),
    ]):
        Wp = trio_recipes[tname]
        m1k, dr1k = simulate_4h_tiered(Wp, uni, grid, cost_regimes["T_TIER6"], deadband=0.03, start_capital=1000.0, static_gross=sg, port_vol_target=vt, use_dd_gov=ddg)
        m300, _ = simulate_4h_tiered(Wp, uni, grid, cost_regimes["T_TIER6"], deadband=0.03, start_capital=300.0, static_gross=sg, port_vol_target=vt, use_dd_gov=ddg)
        wf = q78c.walk_forward_5fold(dr1k)
        pos_wf = sum(1 for f in wf if f["return_pct"] > 0)
        plac = placebo_20x_tiered(Wp, uni, grid, cost_regimes["T_TIER6"], float(m1k["sharpe"]), deadband=0.03, static_gross=sg, port_vol_target=vt, use_dd_gov=ddg, seed=80040 + si)
        stress_t6[f"{tname}_{rname}"] = {"m1k": m1k, "m300": m300, "wf": wf, "pos_wf": pos_wf, "placebo": plac}
        print(
            f"{tname}_{rname:<12} | $1k CAGR={m1k['cagr']*100:+6.1f}% Sh={m1k['sharpe']:+.2f} DD={m1k['max_drawdown']*100:4.1f}% Cal={m1k['calmar']:5.2f} | "
            f"$300 CAGR={m300['cagr']*100:+6.1f}% DD={m300['max_drawdown']*100:4.1f}% liq={m300['liquidated']} | "
            f"WF={pos_wf}/{len(wf)} | plac p={plac['p_value']:.4f}"
        )

    # === 4. PRE-REGISTERED QC-080 CONTRARIAN WHALE CROWDING STUDY (2023-01-15..2025-05-31) ===
    print("\n=== 4. PRE-REGISTERED QC-080 CONTRARIAN WHALE CROWDING (2023-01-15..2025-05-31, 1.0x gross) ===")
    sig_wf7 = q79a.cs_rank_within_mask(-whale_7d, top40_mask)
    sig_wf3 = q79a.cs_rank_within_mask(-whale_3d, top40_mask)
    sig_dual = q79a.cs_rank_within_mask(-whale_7d, top40_mask) + q79a.cs_rank_within_mask(-retail_3d, top40_mask)

    _, dr_oi12_23 = simulate_4h_tiered(W_oi12, uni, grid, cost_regimes["T_FLAT25"], deadband=0.045, start_idx=whale_start_idx)
    _, dr_tkr_23 = simulate_4h_tiered(W_tkr, uni, grid, cost_regimes["T_FLAT25"], deadband=0.045, start_idx=whale_start_idx)
    _, dr_oi40_23 = simulate_4h_tiered(oi_weights["OI_TOP40_3D_RAW"][0], uni, grid, cost_regimes["T_FLAT25"], deadband=0.045, start_idx=whale_start_idx)

    whale_specs = [
        ("WHALE_FADE_TOP40_8H_7D",  sig_wf7, 2),
        ("WHALE_FADE_TOP40_24H_7D", sig_wf7, 6),
        ("WHALE_FADE_TOP40_8H_3D",  sig_wf3, 2),
        ("DUAL_CROWD_TOP40_8H",     sig_dual, 2),
    ]
    whale_results = {}
    whale_weights = {}
    hdr4 = f"{'Variant':<24} | {'TO/y':>5} | {'F2.5 C/Sh/DD':>18} | {'T6 C/Sh/DD':>18} | {'T10 C/Sh/DD':>18} | {'Lag+4/+12/+24':>16} | {'PlacP':>6} | {'r12/r40/rTKR'}"
    print(hdr4)
    print("-" * len(hdr4))
    for wi, (nm, sig, cad) in enumerate(whale_specs):
        W = q79b.build_masked_weights(sig, top40_mask, cadence_bars=cad, top_k=8, gross=1.0, start_idx=whale_start_idx)
        whale_weights[nm] = W
        whale_results[nm] = {}
        dr_w = None
        for rk in ("T_FLAT25", "T_TIER6", "T_TIER10"):
            m, dr = simulate_4h_tiered(W, uni, grid, cost_regimes[rk], deadband=0.045, start_idx=whale_start_idx)
            whale_results[nm][rk] = m
            if rk == "T_FLAT25":
                dr_w = dr
        lags = {}
        for lb, lbl in ((1, "+4h"), (3, "+12h"), (6, "+24h")):
            Wl = q79b.build_masked_weights(sig, top40_mask, cadence_bars=cad, top_k=8, gross=1.0, extra_lag_bars=lb, start_idx=whale_start_idx)
            ml, _ = simulate_4h_tiered(Wl, uni, grid, cost_regimes["T_TIER6"], deadband=0.045, start_idx=whale_start_idx)
            lags[lbl] = float(ml["sharpe"])
        plac = placebo_20x_tiered(
            W, uni, grid, cost_regimes["T_TIER6"], float(whale_results[nm]["T_TIER6"]["sharpe"]),
            deadband=0.045, start_idx=whale_start_idx, seed=80080 + wi,
        )
        corrs = {
            "r_oi12": float(dr_w.corr(dr_oi12_23.reindex(dr_w.index))),
            "r_oi40": float(dr_w.corr(dr_oi40_23.reindex(dr_w.index))),
            "r_tkr":  float(dr_w.corr(dr_tkr_23.reindex(dr_w.index))),
        }
        whale_results[nm]["lags_T6"] = lags
        whale_results[nm]["placebo_T6"] = plac
        whale_results[nm]["corrs"] = corrs
        def _fw(rk):
            m = whale_results[nm][rk]
            return f"{m['cagr']*100:+5.1f}/{m['sharpe']:+4.2f}/{m['max_drawdown']*100:4.1f}%"
        lag_s = f"{lags['+4h']:+4.2f}/{lags['+12h']:+4.2f}/{lags['+24h']:+4.2f}"
        cs = f"{corrs['r_oi12']:+.2f}/{corrs['r_oi40']:+.2f}/{corrs['r_tkr']:+.2f}"
        print(
            f"{nm:<24} | {whale_results[nm]['T_TIER6']['ann_turnover']:5.1f} | {_fw('T_FLAT25'):>18} | "
            f"{_fw('T_TIER6'):>18} | {_fw('T_TIER10'):>18} | {lag_s:>16} | {plac['p_value']:>6.4f} | {cs}"
        )

    # QUAD_EQ vs TRIO_EQ on 2023-01-15..2025-05-31 (VT35 + DDGOV)
    best_whale_nm = max(whale_specs, key=lambda x: whale_results[x[0]]["T_TIER6"]["sharpe"])[0]
    best_oi_nm = max(oi_specs, key=lambda x: oi_results[x[0]]["T_TIER6"]["sharpe"])[0]
    print(f"\n=== 5. QUAD_EQ ({best_whale_nm}) vs TRIO_EQ ({best_oi_nm}) ON 2023-2025 (VT35+DDGOV) ===")
    quad_cmp = {}
    for pname, Wp in [
        ("TRIO_RAW_23",   (W_oi12 + oi_weights["OI_TOP40_3D_RAW"][0] + W_tkr) / 3.0),
        ("TRIO_BEST_23",  (W_oi12 + oi_weights[best_oi_nm][0] + W_tkr) / 3.0),
        ("QUAD_EQ_23",    (W_oi12 + oi_weights[best_oi_nm][0] + W_tkr + whale_weights[best_whale_nm]) / 4.0),
    ]:
        quad_cmp[pname] = {}
        row_parts = []
        for rk in ("T_FLAT25", "T_TIER6", "T_TIER10"):
            m, _ = simulate_4h_tiered(Wp, uni, grid, cost_regimes[rk], deadband=0.03, port_vol_target=0.35, use_dd_gov=True, start_idx=whale_start_idx)
            quad_cmp[pname][rk] = m
            row_parts.append(f"{rk}: {m['cagr']*100:+5.1f}% Sh={m['sharpe']:+.2f} DD={m['max_drawdown']*100:4.1f}% Cal={m['calmar']:4.1f}")
        print(f"  {pname:<14} | " + " | ".join(row_parts))

    payload = {
        "study": "QC-080a",
        "window_full_utc": [str(START_UTC), str(END_UTC)],
        "window_whale_utc": [str(WHALE_START_UTC), str(END_UTC)],
        "best_oi_t6": best_oi_nm,
        "best_whale_t6": best_whale_nm,
        "oi_lowto_comparison": oi_results,
        "risk_engine_comparison": risk_results,
        "stress_t6": stress_t6,
        "whale_fade_results": whale_results,
        "quad_vs_trio_23": quad_cmp,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Append ALL QC-080a trials append-only to experiments/trials.jsonl with prefix SHA-256 verification
    before_bytes = TRIALS_PATH.stat().st_size
    before_sha = q75.sha256_prefix(TRIALS_PATH, before_bytes)
    before_lines = sum(1 for _ in TRIALS_PATH.open("rb"))
    now_iso = datetime.now(timezone.utc).isoformat()
    new_rows = []

    for nm, by_r in oi_results.items():
        for rk in cost_regimes:
            tag = f"QC080a_OI_{nm}_{rk}"
            new_rows.append(json.dumps({
                "trial_id": tag, "study": "QC-080a-OI", "timestamp_utc": now_iso,
                "window": "IS_2022-05-01_to_2025-05-31", "strategy": nm,
                "cost_regime": rk, "metrics": by_r[rk],
                "source_report": "reports/qc080a_institutional_hardening_and_whale_fade.json",
                "sha256_tag": hashlib.sha256(tag.encode()).hexdigest()[:16],
            }, ensure_ascii=False) + "\n")

    for tname, by_rc in risk_results.items():
        for rname, by_rk in by_rc.items():
            for rk, m in by_rk.items():
                tag = f"QC080a_RISK_{tname}_{rname}_{rk}"
                new_rows.append(json.dumps({
                    "trial_id": tag, "study": "QC-080a-RISK", "timestamp_utc": now_iso,
                    "window": "IS_2022-05-01_to_2025-05-31", "strategy": f"{tname}_{rname}",
                    "cost_regime": rk, "metrics": m,
                    "source_report": "reports/qc080a_institutional_hardening_and_whale_fade.json",
                    "sha256_tag": hashlib.sha256(tag.encode()).hexdigest()[:16],
                }, ensure_ascii=False) + "\n")

    for nm, by_r in whale_results.items():
        for rk in ("T_FLAT25", "T_TIER6", "T_TIER10"):
            tag = f"QC080a_WHALE_{nm}_{rk}"
            new_rows.append(json.dumps({
                "trial_id": tag, "study": "QC-080a-WHALE", "timestamp_utc": now_iso,
                "window": "IS_2023-01-15_to_2025-05-31", "strategy": nm,
                "cost_regime": rk, "metrics": by_r[rk],
                "source_report": "reports/qc080a_institutional_hardening_and_whale_fade.json",
                "sha256_tag": hashlib.sha256(tag.encode()).hexdigest()[:16],
            }, ensure_ascii=False) + "\n")

    for pname, by_rk in quad_cmp.items():
        for rk, m in by_rk.items():
            tag = f"QC080a_QUAD_{pname}_{rk}"
            new_rows.append(json.dumps({
                "trial_id": tag, "study": "QC-080a-QUAD", "timestamp_utc": now_iso,
                "window": "IS_2023-01-15_to_2025-05-31", "strategy": pname,
                "cost_regime": rk, "metrics": m,
                "source_report": "reports/qc080a_institutional_hardening_and_whale_fade.json",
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
