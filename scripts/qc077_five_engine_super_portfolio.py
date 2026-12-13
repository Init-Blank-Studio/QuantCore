#!/usr/bin/env python3
"""QC-077: 5-Engine Single-Account Netted Super-Portfolio (S2-D + N40_RESID + FCT_HYST + TAKER_N40 + OI_LSR_12C)."""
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
import qc076b_engine5_alpha_hunt as q76b

OUT_JSON = ROOT / "reports/qc077_five_engine_super_portfolio.json"
TRIALS_PATH = ROOT / "experiments/trials.jsonl"
START_UTC = q76a.START_UTC
END_UTC = q76a.END_UTC
CORE12 = q75.CORE12


def build_n40_fixed_weights(close_df: pd.DataFrame, qv_df: pd.DataFrame, syms: list[str]) -> np.ndarray:
    """Fixed N40_DB45: 14D BTC-residualized momentum, Top-40, 8L/8S, 100% gross (6.25%/leg > 4.5% deadband), 72H cadence."""
    ret1 = close_df.pct_change()
    btc = ret1["BTCUSDT"]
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
                w[longs] = 0.50 / 8.0
                w[shorts] = -0.50 / 8.0
                net_beta = float(np.dot(w, np.where(np.isfinite(b_row), b_row, 0.0)))
                hedge = np.clip(-net_beta, -0.35, 0.35)
                w[btc_i] = hedge
                g = np.abs(w).sum()
                if g > 1.0:
                    w *= 1.0 / g
            last_w = w
        W[idx] = last_w
    return W


def build_oi_lsr_weights(close_df: pd.DataFrame, syms: list[str]) -> np.ndarray:
    """Engine #5: OI_LSR_COMBO_12C (7D negated retail L/S ratio + 7D sign(ret)*OI_chg, 3L/3S, 100% gross, 12 core coins)."""
    dates = close_df.index
    oi_df, lsr_df = q76b.load_oi_lsr_daily(dates)
    ret7 = close_df[CORE12] / close_df[CORE12].shift(7) - 1.0
    oi_chg7 = oi_df / oi_df.shift(7) - 1.0
    oi_trend7 = np.sign(ret7) * oi_chg7
    lsr7_neg = -lsr_df.rolling(7, min_periods=7).mean()
    score_df = lsr7_neg.rank(axis=1, pct=True) + oi_trend7.rank(axis=1, pct=True)

    W = np.zeros((len(dates), len(syms)), dtype=float)
    core_idx = [syms.index(s) for s in CORE12]
    s_arr = score_df.to_numpy(dtype=float)
    for idx in range(60, len(dates)):
        row = s_arr[idx - 1]
        valid = np.flatnonzero(np.isfinite(row))
        if len(valid) >= 6:
            ord_v = valid[np.argsort(row[valid])]
            shorts = [core_idx[j] for j in ord_v[:3]]
            longs = [core_idx[j] for j in ord_v[-3:]]
            W[idx, longs] = 0.50 / 3.0
            W[idx, shorts] = -0.50 / 3.0
    return W


def main():
    syms = q75.build_candidates()
    open_df, high_df, low_df, close_df, qv_df, tbq_df = q76a.load_daily_ohlc_with_hl(syms)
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

    W_s2d = q76a.build_s2d_weights(dates, syms)
    W_n40 = build_n40_fixed_weights(close_df, qv_df, syms)
    W_fct = q76a.build_fct_weights(close_df, fund_df, syms)
    W_taker = q76a.build_taker_weights(qv_df, tbq_df, close_df, syms)
    W_oilsr = build_oi_lsr_weights(close_df, syms)

    engines = {
        "S2D": (W_s2d, 0.06),
        "N40_RESID": (W_n40, 0.045),
        "FCT_HYST": (W_fct, 0.06),
        "TAKER_N40": (W_taker, 0.045),
        "OI_LSR_12C": (W_oilsr, 0.045),
    }

    print("=== 1. ALL 5 ENGINES STANDALONE ($1,000, 3.0 bps CONSERVATIVE LIGHTER) ===")
    standalone, ret_streams = {}, {}
    for name, (W, db) in engines.items():
        m3, r3 = q76a.simulate_weight_matrix(W, open_arr, high_arr, low_arr, ret_arr, fund_arr, dates, deadband=db, cost_bps=3.0, start_capital=1000.0)
        standalone[name] = m3
        ret_streams[name] = r3
        print(f"{name:<12} | CAGR={m3['cagr']*100:+6.1f}% | Sh={m3['sharpe']:+5.2f} | DD={m3['max_drawdown']*100:5.2f}% | Cal={m3['calmar']:4.2f} | Y={m3['y1']*100:+.1f}/{m3['y2']*100:+.1f}/{m3['y3']*100:+.1f} | Gross={m3['avg_gross']:.2f}x")

    corr_df = pd.DataFrame(ret_streams).corr().round(3)
    print("\n=== 2. 5x5 DAILY CORRELATION MATRIX ===")
    print(corr_df)

    # 3 Clean Netted Recipes:
    # - SUPER_5_IVOL: All 5 engines rolling 60d IVOL
    # - SUPER_5_EQ:   All 5 engines equal 20% each
    # - SUPER_4_TOP:  Top 4 highest-Sharpe uncorrelated (S2D + N40_RESID + TAKER_N40 + OI_LSR_12C) rolling 60d IVOL
    keys5 = ("S2D", "N40_RESID", "FCT_HYST", "TAKER_N40", "OI_LSR_12C")
    W_5_ivol = q76a.combine_weights_ivol([engines[k][0] for k in keys5], [ret_streams[k] for k in keys5], dates, use_ivol=True)
    W_5_eq = q76a.combine_weights_ivol([engines[k][0] for k in keys5], [ret_streams[k] for k in keys5], dates, use_ivol=False)
    keys4 = ("S2D", "N40_RESID", "TAKER_N40", "OI_LSR_12C")
    W_4_top = q76a.combine_weights_ivol([engines[k][0] for k in keys4], [ret_streams[k] for k in keys4], dates, use_ivol=True)

    unnetted_5 = 0.20 * sum(np.abs(engines[k][0]).sum(1) for k in keys5)
    netted_5 = np.abs(W_5_eq).sum(1)
    net_save_pct = float((1.0 - netted_5[60:].mean() / unnetted_5[60:].mean()) * 100.0)
    print(f"\n=== 3. SINGLE-ACCOUNT NETTING BONUS (SUPER_5_EQ): saves {net_save_pct:.1f}% gross/turnover internally! ===")

    portfolios = {"SUPER_5_IVOL": W_5_ivol, "SUPER_5_EQ": W_5_eq, "SUPER_4_TOP": W_4_top}
    vol_ladder = [None, 0.15, 0.20, 0.25, 0.30, 0.35]

    print("\n=== 4. 5-ENGINE SUPER-PORTFOLIO SCALING LADDER ($1,000, 3.0 bps CONSERVATIVE, MAX GROSS 3.5x) ===")
    hdr = f"{'Portfolio':<13} | {'VolTgt':<6} | {'CAGR':>7} | {'Sh3':>5} | {'Sh4':>5} | {'MaxDD':>6} | {'Cal':>5} | {'AvgG':>5} | {'PkG':>5} | {'WorstD':>7} | {'FTX':>6} | {'MgnX':>5} | {'Liq':<3} | {'Y1/Y2/Y3'}"
    print(hdr)
    print("-" * len(hdr))

    ladder = {}
    for pname, Wp in portfolios.items():
        ladder[pname] = {}
        for vt in vol_ladder:
            vkey = "1x" if vt is None else f"VT{int(vt*100)}"
            ladder[pname][vkey] = {}
            for c in (2.0, 3.0, 4.0):
                ck = f"{c:.1f}"
                mc, _ = q76a.simulate_weight_matrix(
                    Wp, open_arr, high_arr, low_arr, ret_arr, fund_arr, dates,
                    deadband=0.025, cost_bps=c, start_capital=1000.0,
                    port_vol_target=vt, max_gross=3.5,
                )
                ladder[pname][vkey][ck] = mc
            m3 = ladder[pname][vkey]["3.0"]
            m4 = ladder[pname][vkey]["4.0"]
            ys = f"{m3['y1']*100:+5.1f}/{m3['y2']*100:+5.1f}/{m3['y3']*100:+5.1f}"
            print(
                f"{pname:<13} | {vkey:<6} | {m3['cagr']*100:+6.1f}% | {m3['sharpe']:+5.2f} | {m4['sharpe']:+5.2f} | "
                f"{m3['max_drawdown']*100:5.1f}% | {m3['calmar']:5.2f} | {m3['avg_gross']:4.2f}x | {m3['peak_gross']:4.2f}x | "
                f"{m3['worst_day_pct']:+6.2f}% | {m3['ftx_day_pct']:+5.2f}% | {m3['min_margin_cover_x']:5.1f} | "
                f"{'YES' if m3['liquidated'] else 'NO':<3} | {ys}"
            )

    # Check $300 small-capital survival on SUPER_5_IVOL VT25 & VT30
    cap300 = {}
    for vkey, vt in (("VT20", 0.20), ("VT25", 0.25), ("VT30", 0.30)):
        m300, _ = q76a.simulate_weight_matrix(
            W_5_ivol, open_arr, high_arr, low_arr, ret_arr, fund_arr, dates,
            deadband=0.025, cost_bps=3.0, start_capital=300.0,
            port_vol_target=vt, max_gross=3.5,
        )
        cap300[vkey] = m300
    print("\n=== 5. $300 SMALL-CAPITAL CHECK (SUPER_5_IVOL, 3.0 bps) ===")
    for vkey, m300 in cap300.items():
        print(f"SUPER_5_IVOL {vkey} ($300) | CAGR={m300['cagr']*100:+6.1f}% | Sh={m300['sharpe']:+5.2f} | DD={m300['max_drawdown']*100:5.1f}% | Liq={m300['liquidated']}")

    # 20x 7-day causal block-shuffle placebo on SUPER_5_IVOL VT25 (3.0 bps)
    rng = np.random.default_rng(77077)
    n = len(dates)
    block = 7
    n_blocks = n // block
    real_sh = ladder["SUPER_5_IVOL"]["VT25"]["3.0"]["sharpe"]
    shufs = []
    for _ in range(20):
        order = rng.permutation(n_blocks)
        idx_map = np.concatenate([np.arange(b * block, (b + 1) * block) for b in order])
        if len(idx_map) < n:
            idx_map = np.concatenate([idx_map, np.arange(len(idx_map), n)])
        ms, _ = q76a.simulate_weight_matrix(
            W_5_ivol[idx_map], open_arr, high_arr, low_arr, ret_arr, fund_arr, dates,
            deadband=0.025, cost_bps=3.0, start_capital=1000.0,
            port_vol_target=0.25, max_gross=3.5,
        )
        shufs.append(ms["sharpe"])
    pval = (1 + sum(1 for x in shufs if x >= real_sh)) / 21.0
    print(f"\n=== 6. 20x BLOCK-SHUFFLE PLACEBO (SUPER_5_IVOL VT25, 3.0 bps) ===")
    print(f"real Sharpe={real_sh:+.3f} | shuf mean={np.mean(shufs):+.3f}, max={np.max(shufs):+.3f} | p={pval:.4f}")

    payload = {
        "study": "QC-077",
        "window_utc": ["2022-05-01", "2025-06-07"],
        "standalone_3bps": standalone,
        "correlation_matrix": corr_df.to_dict(),
        "netting_offset_pct_5eq": net_save_pct,
        "ladder": ladder,
        "small_cap_300": cap300,
        "placebo_super5_vt25": {
            "real_sharpe": real_sh, "shuf_mean": float(np.mean(shufs)),
            "shuf_max": float(np.max(shufs)), "p_value": pval,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Append QC-076b (9 rows) + QC-077 (54 rows) to experiments/trials.jsonl with prefix SHA-256 check
    before_bytes = TRIALS_PATH.stat().st_size
    before_sha = q75.sha256_prefix(TRIALS_PATH, before_bytes)
    before_lines = sum(1 for _ in TRIALS_PATH.open("rb"))
    now_iso = datetime.now(timezone.utc).isoformat()
    new_rows = []
    q76b_data = json.loads((ROOT / "reports/qc076b_engine5_alpha_hunt.json").read_text(encoding="utf-8"))
    for cname, cdict in q76b_data["results"].items():
        for ck in ("2.00", "4.00", "6.50"):
            tag = f"QC076b_{cname}_C{ck}"
            rec = {
                "trial_id": tag, "study": "QC-076b", "timestamp_utc": now_iso,
                "window": "IS_2022-05-01_to_2025-06-07", "strategy": cname,
                "capital_usd": 1000.0, "cost_bps": float(ck), "metrics": cdict[ck],
                "source_report": "reports/qc076b_engine5_alpha_hunt.json",
                "sha256_tag": hashlib.sha256(tag.encode()).hexdigest()[:16],
            }
            new_rows.append(json.dumps(rec, ensure_ascii=False) + "\n")
    for pname, by_vt in ladder.items():
        for vkey, by_c in by_vt.items():
            for ck, m in by_c.items():
                tag = f"QC077_{pname}_{vkey}_C{ck}"
                rec = {
                    "trial_id": tag, "study": "QC-077", "timestamp_utc": now_iso,
                    "window": "IS_2022-05-01_to_2025-06-07", "strategy": f"{pname}_{vkey}",
                    "capital_usd": 1000.0, "cost_bps": float(ck), "metrics": m,
                    "source_report": "reports/qc077_five_engine_super_portfolio.json",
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
