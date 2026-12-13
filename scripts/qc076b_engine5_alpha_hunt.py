#!/usr/bin/env python3
"""QC-076b: Engine #5 Alpha Hunt — RSJ Signed Jump (Top-40 4H), Spot-Perp Basis/Lead, and OI/LSR Flow (IS-only)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import qc075_taker_n40_study as q75

OUT_JSON = ROOT / "reports/qc076b_engine5_alpha_hunt.json"
START_UTC = pd.Timestamp("2022-05-01", tz="UTC")
END_UTC = pd.Timestamp("2025-06-07", tz="UTC")
CORE12 = q75.CORE12


def load_4h_rsj_daily(syms: list[str], all_dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute daily-aligned 7D & 14D Realized Signed Jump RSJ = (RV+ - RV-)/(RV+ + RV-) from local 4H bars."""
    four_dir = ROOT / "data/research_cache/qc061/four"
    rsj7, rsj14 = {}, {}
    for sym in syms:
        fp = four_dir / f"{sym}.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(fp)
        ts = pd.to_datetime(df["timestamp"], utc=True)
        df = pd.DataFrame({"ts": ts, "close": pd.to_numeric(df["close"], errors="coerce")}).dropna().drop_duplicates("ts").sort_values("ts")
        df = df[(df["ts"] >= START_UTC - pd.Timedelta(days=20)) & (df["ts"] <= END_UTC + pd.Timedelta(hours=23))]
        if len(df) < 100:
            continue
        r = np.log(df["close"] / df["close"].shift(1))
        rp2 = np.where(r > 0, r * r, 0.0)
        rm2 = np.where(r < 0, r * r, 0.0)
        day = df["ts"].dt.floor("D").to_numpy()
        daily = pd.DataFrame({"rp2": rp2, "rm2": rm2}).groupby(day).sum()
        daily.index = pd.to_datetime(daily.index, utc=True)
        daily = daily[(daily.index >= START_UTC) & (daily.index <= END_UTC)]
        p7, m7 = daily["rp2"].rolling(7, min_periods=7).sum(), daily["rm2"].rolling(7, min_periods=7).sum()
        p14, m14 = daily["rp2"].rolling(14, min_periods=14).sum(), daily["rm2"].rolling(14, min_periods=14).sum()
        rsj7[sym] = (p7 - m7) / (p7 + m7).where((p7 + m7) > 1e-12)
        rsj14[sym] = (p14 - m14) / (p14 + m14).where((p14 + m14) > 1e-12)
    return pd.DataFrame(rsj7).reindex(all_dates), pd.DataFrame(rsj14).reindex(all_dates)


def load_spot_perp_daily(all_dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load daily spot vs perp basis and spot-minus-perp taker buy ratio from local derivatives cache (12 core coins)."""
    basis_map, lead_map = {}, {}
    for sym in CORE12:
        sdir = ROOT / "data/derivatives/spot" / sym
        pdir = ROOT / "data/derivatives/perp" / sym
        if not (sdir.exists() and pdir.exists()):
            continue
        sdf = pd.concat([pd.read_parquet(f) for f in sorted(sdir.glob("*.parquet"))], ignore_index=True)
        pdf = pd.concat([pd.read_parquet(f) for f in sorted(pdir.glob("*.parquet"))], ignore_index=True)
        for d in (sdf, pdf):
            d["ts"] = pd.to_datetime(d["timestamp"], utc=True)
            d["day"] = d["ts"].dt.floor("D")
        sdf = sdf[(sdf["day"] >= START_UTC) & (sdf["day"] <= END_UTC)].drop_duplicates("ts").sort_values("ts")
        pdf = pdf[(pdf["day"] >= START_UTC) & (pdf["day"] <= END_UTC)].drop_duplicates("ts").sort_values("ts")
        sc = sdf.groupby("day")["close"].last()
        pc = pdf.groupby("day")["close"].last()
        sv = sdf.groupby("day")["volume"].sum()
        stb = sdf.groupby("day")["taker_buy_volume"].sum()
        pv = pdf.groupby("day")["volume"].sum()
        ptb = pdf.groupby("day")["taker_buy_volume"].sum()
        basis = np.log(pc / sc.where(sc > 0))
        s_ratio = stb.rolling(7, min_periods=7).sum() / sv.rolling(7, min_periods=7).sum().where(sv.rolling(7).sum() > 0)
        p_ratio = ptb.rolling(7, min_periods=7).sum() / pv.rolling(7, min_periods=7).sum().where(pv.rolling(7).sum() > 0)
        basis_map[sym] = basis
        lead_map[sym] = s_ratio - p_ratio
    return pd.DataFrame(basis_map).reindex(all_dates), pd.DataFrame(lead_map).reindex(all_dates)


def load_oi_lsr_daily(all_dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load daily OI & Binance long_short_ratio from local data/derivatives/oi/ (12 core coins)."""
    oi_map, lsr_map = {}, {}
    for sym in CORE12:
        odir = ROOT / "data/derivatives/oi" / sym
        if not odir.exists():
            continue
        odf = pd.concat([pd.read_parquet(f) for f in sorted(odir.glob("*.parquet"))], ignore_index=True)
        odf["ts"] = pd.to_datetime(odf["timestamp"], utc=True)
        odf["day"] = odf["ts"].dt.floor("D")
        odf = odf[(odf["day"] >= START_UTC) & (odf["day"] <= END_UTC)].drop_duplicates("ts").sort_values("ts")
        oi_map[sym] = odf.groupby("day")["open_interest_quote"].last()
        lsr_map[sym] = odf.groupby("day")["long_short_ratio"].mean()
    return pd.DataFrame(oi_map).reindex(all_dates), pd.DataFrame(lsr_map).reindex(all_dates)


def eval_signal(
    sig_df: pd.DataFrame,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    fund_df: pd.DataFrame,
    qv_df: pd.DataFrame,
    *,
    universe_syms: list[str],
    top_k: int,
    cadence_days: int = 1,
    deadband: float = 0.045,
    cost_bps: float = 2.0,
) -> tuple[dict, pd.Series]:
    sub_sig = sig_df.reindex(columns=universe_syms)
    sub_op = open_df.reindex(columns=universe_syms)
    sub_cl = close_df.reindex(columns=universe_syms)
    sub_ret = ret_df.reindex(columns=universe_syms)
    sub_f = fund_df.reindex(columns=universe_syms)
    sub_qv = qv_df.reindex(columns=universe_syms)
    return q75.simulate_physical(
        sub_sig, sub_op, sub_cl, sub_ret, sub_f, sub_qv,
        cadence_days=cadence_days, top_k=top_k, deadband=deadband,
        vol_target=None, cost_bps=cost_bps, start_capital=1000.0, gross=1.0,
    )


def main():
    syms = q75.build_candidates()
    all_dates = pd.date_range(START_UTC, END_UTC, freq="D", tz="UTC")
    dfs = {s: pd.read_parquet(q75.CACHE_DIR / f"{s}_1d.parquet").set_index("date") for s in syms if (q75.CACHE_DIR / f"{s}_1d.parquet").exists()}
    syms = list(dfs.keys())
    open_df = pd.DataFrame({s: df["open"] for s, df in dfs.items()}).reindex(all_dates)
    close_df = pd.DataFrame({s: df["close"] for s, df in dfs.items()}).reindex(all_dates)
    qv_df = pd.DataFrame({s: df["quote_vol"] for s, df in dfs.items()}).reindex(all_dates)
    ret_df = open_df.shift(-1) / open_df - 1.0
    ret_df.iloc[-1] = close_df.iloc[-1] / open_df.iloc[-1] - 1.0
    assert ret_df.index.max() <= END_UTC, "OOS leak!"
    fund_df = q75.load_funding_daily(syms).reindex(all_dates)

    rsj7, rsj14 = load_4h_rsj_daily(syms, all_dates)
    basis_df, spot_lead_df = load_spot_perp_daily(all_dates)
    oi_df, lsr_df = load_oi_lsr_daily(all_dates)

    ret7 = close_df[CORE12] / close_df[CORE12].shift(7) - 1.0
    oi_chg7 = oi_df / oi_df.shift(7) - 1.0
    oi_trend7 = np.sign(ret7) * oi_chg7
    lsr7_neg = -lsr_df.rolling(7, min_periods=7).mean()
    basis_neg = -basis_df.rolling(3, min_periods=3).mean()
    spot_basis_combo = basis_neg.rank(axis=1, pct=True) + spot_lead_df.rank(axis=1, pct=True)
    oi_lsr_combo = lsr7_neg.rank(axis=1, pct=True) + oi_trend7.rank(axis=1, pct=True)

    # Load existing 4 engines' daily returns for correlation check
    qc073 = json.load(open(ROOT / "reports/qc073a_lighter_high_turnover_refinement.json", encoding="utf-8"))
    days_73 = pd.to_datetime(qc073["daily_returns_panel"]["dates"], utc=True)
    s2d_r = pd.Series(qc073["daily_returns_panel"]["netted_or_single"]["1000"]["2.00"]["S2D_BASE"], index=days_73)
    fct_r = pd.Series(qc073["daily_returns_panel"]["netted_or_single"]["1000"]["2.00"]["FCT_8H_HYST_VT18"], index=days_73)
    tbq_df = pd.DataFrame({s: df["taker_buy_quote"] for s, df in dfs.items()}).reindex(all_dates)
    sig_t14 = tbq_df.rolling(14, min_periods=14).sum() / qv_df.rolling(14, min_periods=14).sum()
    _, taker_r = eval_signal(sig_t14, open_df, close_df, ret_df, fund_df, qv_df, universe_syms=syms, top_k=8)
    mom14 = close_df / close_df.shift(14) - 1.0
    _, n40_r = eval_signal(mom14, open_df, close_df, ret_df, fund_df, qv_df, universe_syms=syms, top_k=8, cadence_days=3)

    candidates = [
        ("RSJ_7D_REV_N40", -rsj7, syms, 8, 1),
        ("RSJ_14D_REV_N40", -rsj14, syms, 8, 1),
        ("RSJ_14D_MOM_N40", rsj14, syms, 8, 1),
        ("BASIS_MEANREV_12C", basis_neg, CORE12, 3, 1),
        ("SPOT_TAKER_LEAD_12C", spot_lead_df, CORE12, 3, 1),
        ("SPOT_BASIS_COMBO_12C", spot_basis_combo, CORE12, 3, 1),
        ("LSR_CONTRARIAN_7D_12C", lsr7_neg, CORE12, 3, 1),
        ("OI_TREND_7D_12C", oi_trend7, CORE12, 3, 1),
        ("OI_LSR_COMBO_12C", oi_lsr_combo, CORE12, 3, 1),
    ]

    print("=== QC-076b ENGINE #5 ALPHA HUNT ($1,000, 1x GROSS, STRICTLY IS <= 2025-06-07) ===")
    hdr = f"{'Candidate':<22} | {'CAGR':>6} | {'Sh2':>5} | {'Sh4':>5} | {'Sh6.5':>5} | {'DD':>6} | {'Pr%':>6} | {'Fu%':>5} | {'Y1/Y2/Y3':<21} | {'rS2D':>5} | {'rN40':>5} | {'rFCT':>5} | {'rTKR':>5}"
    print(hdr)
    print("-" * len(hdr))

    out_res = {}
    strong = []
    for name, sig, usyms, tk, cad in candidates:
        m2, r2 = eval_signal(sig, open_df, close_df, ret_df, fund_df, qv_df, universe_syms=usyms, top_k=tk, cadence_days=cad, cost_bps=2.0)
        m4, _ = eval_signal(sig, open_df, close_df, ret_df, fund_df, qv_df, universe_syms=usyms, top_k=tk, cadence_days=cad, cost_bps=4.0)
        m6, _ = eval_signal(sig, open_df, close_df, ret_df, fund_df, qv_df, universe_syms=usyms, top_k=tk, cadence_days=cad, cost_bps=6.5)
        cdf = pd.DataFrame({"X": r2, "S2D": s2d_r, "N40": n40_r, "FCT": fct_r, "TKR": taker_r}).dropna()
        corrs = cdf.corr().loc["X"]
        ys = f"{m2['y1']*100:+5.1f}/{m2['y2']*100:+5.1f}/{m2['y3']*100:+5.1f}"
        print(
            f"{name:<22} | {m2['cagr']*100:+5.1f}% | {m2['sharpe']:+5.2f} | {m4['sharpe']:+5.2f} | {m6['sharpe']:+5.2f} | "
            f"{m2['max_drawdown']*100:5.1f}% | {m2['price_ann_pct']:+5.1f}% | {m2['fund_ann_pct']:+4.1f}% | {ys:<21} | "
            f"{corrs['S2D']:+5.2f} | {corrs['N40']:+5.2f} | {corrs['FCT']:+5.2f} | {corrs['TKR']:+5.2f}"
        )
        out_res[name] = {
            "2.00": m2, "4.00": m4, "6.50": m6,
            "correlations": {k: float(corrs[k]) for k in ("S2D", "N40", "FCT", "TKR")},
        }
        if m2["sharpe"] >= 1.0:
            strong.append((name, sig, usyms, tk, cad, m2["sharpe"]))

    # Run +24H/+48H lag test + 20x placebo on any candidate with Sharpe >= 1.0
    print("\n=== DIAGNOSTICS ON SHARPE >= 1.0 CANDIDATES (LAG DECAY + 20x PLACEBO) ===")
    diag = {}
    rng = np.random.default_rng(76077)
    n = len(all_dates)
    block = 7
    n_blocks = n // block
    for name, sig, usyms, tk, cad, real_sh in strong:
        m_l2, _ = eval_signal(sig.shift(1), open_df, close_df, ret_df, fund_df, qv_df, universe_syms=usyms, top_k=tk, cadence_days=cad, cost_bps=2.0)
        m_l3, _ = eval_signal(sig.shift(2), open_df, close_df, ret_df, fund_df, qv_df, universe_syms=usyms, top_k=tk, cadence_days=cad, cost_bps=2.0)
        shufs = []
        for _ in range(20):
            order = rng.permutation(n_blocks)
            idx_m = np.concatenate([np.arange(b * block, (b + 1) * block) for b in order])
            if len(idx_m) < n:
                idx_m = np.concatenate([idx_m, np.arange(len(idx_m), n)])
            s_shuf = sig.iloc[idx_m].copy()
            s_shuf.index = sig.index
            ms, _ = eval_signal(s_shuf, open_df, close_df, ret_df, fund_df, qv_df, universe_syms=usyms, top_k=tk, cadence_days=cad, cost_bps=2.0)
            shufs.append(ms["sharpe"])
        pval = (1 + sum(1 for x in shufs if x >= real_sh)) / 21.0
        diag[name] = {
            "real_sh": real_sh, "lag24h_sh": m_l2["sharpe"], "lag48h_sh": m_l3["sharpe"],
            "placebo_mean": float(np.mean(shufs)), "placebo_max": float(np.max(shufs)), "p_value": pval,
        }
        print(f"{name:<22} | Sh={real_sh:+.2f} | +24h={m_l2['sharpe']:+.2f} | +48h={m_l3['sharpe']:+.2f} | shuf_mean={np.mean(shufs):+.2f} | p={pval:.4f}")

    OUT_JSON.write_text(json.dumps({"study": "QC-076b", "results": out_res, "diagnostics": diag}, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
