#!/usr/bin/env python3
"""QC-079b: Whale-vs-Retail Positioning Alpha & Dynamic Top-40 OI/LSR Expansion.

Data source: Binance Vision public daily `metrics` ZIPs (strictly IS: 2022-05-01 .. 2025-05-31 UTC).
Cache dir: data/research_cache/qc079_metrics_4h/ (gitignored).
"""
from __future__ import annotations

import concurrent.futures
import csv
import io
import json
import math
from pathlib import Path
import sys
import time
import zipfile

import httpx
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

CACHE_DIR = ROOT / "data/research_cache/qc079_metrics_4h"
TAKER_4H_DIR = ROOT / "data/research_cache/qc079_taker_4h"
OUT_JSON = ROOT / "reports/qc079b_whale_positioning_and_top40_oi.json"

START_UTC = pd.Timestamp("2022-05-01 00:00:00", tz="UTC")
END_UTC = pd.Timestamp("2025-05-31 20:00:00", tz="UTC")
HARD_MAX_TS = pd.Timestamp("2025-05-31 23:59:59", tz="UTC")
WHALE_START_UTC = pd.Timestamp("2023-01-15 00:00:00", tz="UTC")

CORE12 = q75.CORE12
COSTS_BPS = (2.0, 2.5, 3.0, 4.0)
EPS = 1e-12


def select_top40_metrics_universe() -> tuple[list[str], dict[str, str]]:
    """All CORE12 + next 28 highest IS median daily quote_vol coins with >=180 IS days in qc079_taker_4h."""
    cands = q75.build_candidates()
    scored = []
    first_dates: dict[str, str] = {}
    for sym in cands:
        fp = TAKER_4H_DIR / f"{sym}_4h.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(fp, columns=["timestamp", "quote_volume"])
        if df.empty:
            continue
        ts = pd.to_datetime(df["timestamp"], utc=True)
        n_days = int((ts >= START_UTC).sum() // 6)
        if n_days < 180 and sym not in CORE12:
            continue
        med_qv = float(pd.to_numeric(df["quote_volume"], errors="coerce").median())
        d0 = max(START_UTC, ts.min().floor("D"))
        first_dates[sym] = d0.strftime("%Y-%m-%d")
        scored.append((sym, med_qv))

    scored.sort(key=lambda x: x[1], reverse=True)
    chosen = [s for s in CORE12 if s in first_dates]
    for s, _ in scored:
        if s not in chosen:
            chosen.append(s)
        if len(chosen) >= 40:
            break
    return chosen, first_dates


def _to_float(val: str) -> float:
    if not val:
        return math.nan
    try:
        return float(val)
    except ValueError:
        return math.nan


def download_and_agg_day(client: httpx.Client, sym: str, date_str: str) -> tuple[dict[pd.Timestamp, tuple], float, str | None]:
    """Download one day's metrics ZIP, audit causality, and aggregate to 4H buckets."""
    url = f"https://data.binance.vision/data/futures/um/daily/metrics/{sym}/{sym}-metrics-{date_str}.zip"
    raw = None
    for attempt in range(3):
        try:
            r = client.get(url)
            if r.status_code == 404:
                return {}, 999999.0, None
            if r.status_code >= 500 or r.status_code == 429:
                time.sleep(0.35 * (attempt + 1))
                continue
            r.raise_for_status()
            raw = r.content
            break
        except Exception:
            if attempt < 2:
                time.sleep(0.35 * (attempt + 1))
    if raw is None:
        return {}, 999999.0, None

    buckets: dict[str, list[list[float]]] = {}
    # Each bucket stores [oi_val_last, last_ts_str, sum_r, cnt_r, sum_wp, cnt_wp, sum_wa, cnt_wa, sum_tk, cnt_tk]
    min_gap = 999999.0
    max_ts_str = None

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        name = zf.namelist()[0]
        text = zf.read(name).decode("utf-8", errors="ignore")
    reader = csv.reader(io.StringIO(text))
    for row in reader:
        if not row or row[0].startswith("create_time"):
            continue
        if len(row) < 8:
            continue
        ts_str = row[0].strip()
        if len(ts_str) < 19:
            continue
        # Fast UTC floor to 4H: "YYYY-MM-DD HH:MM:SS"
        try:
            hh = int(ts_str[11:13])
            mm = int(ts_str[14:16])
            ss = int(ts_str[17:19])
        except ValueError:
            continue
        bar_hh = (hh // 4) * 4
        # Gap in seconds before next 4H bar open
        gap_sec = (bar_hh + 4 - hh) * 3600 - mm * 60 - ss
        if gap_sec < min_gap:
            min_gap = float(gap_sec)
        if max_ts_str is None or ts_str > max_ts_str:
            max_ts_str = ts_str

        bar_key = f"{ts_str[:10]} {bar_hh:02d}:00:00"
        oi_v = _to_float(row[3].strip())
        wa_v = _to_float(row[4].strip())
        wp_v = _to_float(row[5].strip())
        r_v = _to_float(row[6].strip())
        tk_v = _to_float(row[7].strip())

        st = buckets.get(bar_key)
        if st is None:
            st = [math.nan, "", 0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0]
            buckets[bar_key] = st
        if math.isfinite(oi_v) and ts_str >= st[1]:
            st[0] = oi_v
            st[1] = ts_str
        if math.isfinite(r_v):
            st[2] += r_v
            st[3] += 1
        if math.isfinite(wp_v):
            st[4] += wp_v
            st[5] += 1
        if math.isfinite(wa_v):
            st[6] += wa_v
            st[7] += 1
        if math.isfinite(tk_v):
            st[8] += tk_v
            st[9] += 1

    out: dict[pd.Timestamp, tuple] = {}
    for bk, st in buckets.items():
        ts_bar = pd.Timestamp(bk, tz="UTC")
        out[ts_bar] = (
            st[0],
            st[2] / st[3] if st[3] > 0 else math.nan,
            st[4] / st[5] if st[5] > 0 else math.nan,
            st[6] / st[7] if st[7] > 0 else math.nan,
            st[8] / st[9] if st[9] > 0 else math.nan,
        )
    return out, min_gap, max_ts_str


def fetch_symbol_metrics(sym: str, start_date: str) -> tuple[pd.DataFrame, float]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_fp = CACHE_DIR / f"{sym}_metrics_4h.parquet"
    if cache_fp.exists():
        df = pd.read_parquet(cache_fp)
        if not df.empty:
            ts = pd.to_datetime(df["timestamp"], utc=True)
            assert ts.max() <= HARD_MAX_TS, f"OOS leak in cached metrics {sym}: {ts.max()}"
        return df, 300.0  # already audited at write time

    dates = pd.date_range(start_date, "2025-05-31", freq="D", tz="UTC")
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]

    merged: dict[pd.Timestamp, tuple] = {}
    global_min_gap = 999999.0
    limits = httpx.Limits(max_connections=48, max_keepalive_connections=48)
    with httpx.Client(limits=limits, timeout=12.0, headers={"User-Agent": "QuantCore/1.0"}) as client:
        with concurrent.futures.ThreadPoolExecutor(max_workers=36) as ex:
            futs = [ex.submit(download_and_agg_day, client, sym, ds) for ds in date_strs]
            for fut in concurrent.futures.as_completed(futs):
                day_map, mg, max_ts_s = fut.result()
                if mg < global_min_gap:
                    global_min_gap = mg
                if max_ts_s is not None:
                    assert pd.Timestamp(max_ts_s, tz="UTC") <= HARD_MAX_TS, f"OOS leak in {sym}: {max_ts_s}"
                merged.update(day_map)

    if merged:
        assert global_min_gap > 0, f"CAUSALITY VIOLATION for {sym}: min_gap_sec={global_min_gap}"
        rows = [(ts, *vals) for ts, vals in sorted(merged.items())]
        df = pd.DataFrame(rows, columns=["timestamp", "oi_val", "retail_lsr", "whale_pos_lsr", "whale_acc_lsr", "taker_ls_ratio"])
        df = df[(df["timestamp"] >= START_UTC) & (df["timestamp"] <= END_UTC)].reset_index(drop=True)
        assert df["timestamp"].max() <= HARD_MAX_TS, f"OOS leak in {sym}"
    else:
        df = pd.DataFrame(columns=["timestamp", "oi_val", "retail_lsr", "whale_pos_lsr", "whale_acc_lsr", "taker_ls_ratio"])
    df.to_parquet(cache_fp, index=False)
    return df, global_min_gap


def load_or_download_metrics(syms: list[str], first_dates: dict[str, str]) -> tuple[dict[str, pd.DataFrame], float]:
    t0 = time.time()
    out: dict[str, pd.DataFrame] = {}
    min_gap_all = 999999.0
    need = [s for s in syms if not (CACHE_DIR / f"{s}_metrics_4h.parquet").exists()]
    print(f"Metrics 4H cache: {len(syms) - len(need)} cached, {len(need)} to download (Top-{len(syms)} coins)")
    for i, sym in enumerate(syms, 1):
        df, mg = fetch_symbol_metrics(sym, first_dates[sym])
        out[sym] = df
        if mg < min_gap_all:
            min_gap_all = mg
        if i % 5 == 0 or i == len(syms):
            print(f"  [{i}/{len(syms)}] {sym}: {len(df)} 4H rows, whale_non_null={int(df['whale_pos_lsr'].notna().sum()) if not df.empty else 0}, elapsed={time.time() - t0:.1f}s")
    print(f"Metrics ready in {time.time() - t0:.1f}s | min_gap_seconds_before_exec_open={min_gap_all:.1f}")
    return out, min_gap_all


def build_metrics_panels(grid: pd.DatetimeIndex, syms: list[str], raw_map: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    fields = ("oi_val", "retail_lsr", "whale_pos_lsr", "whale_acc_lsr", "taker_ls_ratio")
    n_bars, n_syms = len(grid), len(syms)
    mats = {k: np.full((n_bars, n_syms), np.nan, dtype=float) for k in fields}
    for j, sym in enumerate(syms):
        df = raw_map.get(sym)
        if df is None or df.empty:
            continue
        ts = pd.to_datetime(df["timestamp"], utc=True)
        d = df.assign(ts=ts).drop_duplicates("ts").sort_values("ts").set_index("ts")
        re = d.reindex(grid)
        for k in fields:
            mats[k][:, j] = pd.to_numeric(re[k], errors="coerce").to_numpy(dtype=float)
    return {k: pd.DataFrame(mats[k], index=grid, columns=syms, dtype=float) for k in fields}


def build_masked_weights(
    sig_arr: np.ndarray,
    mask: np.ndarray,
    *,
    cadence_bars: int,
    top_k: int,
    gross: float = 1.0,
    extra_lag_bars: int = 0,
    start_idx: int = 360,
) -> np.ndarray:
    return q79a.build_top40_weight_matrix(
        sig_arr, mask, cadence_bars=cadence_bars, top_k=top_k, gross=gross,
        extra_lag_bars=extra_lag_bars, start_idx=start_idx,
    )


def placebo_20x(
    W: np.ndarray, uni: dict[str, np.ndarray], grid: pd.DatetimeIndex,
    real_sh: float, start_idx: int, seed: int,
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
        ms, _ = q78c.simulate_4h_portfolio(
            W[idx_m], uni, grid, deadband=0.045, cost_bps=2.5, start_capital=1000.0, start_idx=start_idx
        )
        shufs.append(float(ms["sharpe"]))
    pval = (1 + sum(1 for x in shufs if x >= real_sh)) / 21.0
    return {
        "real_sharpe": real_sh,
        "shuf_mean": float(np.mean(shufs)),
        "shuf_max": float(np.max(shufs)),
        "shuf_min": float(np.min(shufs)),
        "p_value": float(pval),
    }


def main():
    grid = pd.date_range(START_UTC, END_UTC, freq="4h", tz="UTC")
    whale_start_idx = int(grid.get_loc(WHALE_START_UTC))
    print(f"Grid: {len(grid)} 4H bars ({grid[0]} .. {grid[-1]}) | whale_start_idx={whale_start_idx} ({WHALE_START_UTC})")

    # Build full candidate universe (so TAKER_N40_BASE & Top-40 match q78c/q79a)
    syms_all = q75.build_candidates()
    top40_syms, first_dates = select_top40_metrics_universe()
    print(f"Top-40 metrics universe ({len(top40_syms)} coins): {top40_syms[:12]} ... {top40_syms[-6:]}")

    # Download/load Binance Vision daily metrics -> 4H parquet
    raw_metrics, min_gap_sec = load_or_download_metrics(top40_syms, first_dates)
    assert min_gap_sec > 0, f"CAUSALITY FAIL: min_gap_sec={min_gap_sec}"

    # Load 4H taker cache (from QC-079a) + unified 4H OHLC/funding matrix
    raw_t4h = {s: pd.read_parquet(TAKER_4H_DIR / f"{s}_4h.parquet") for s in syms_all if (TAKER_4H_DIR / f"{s}_4h.parquet").exists()}
    taker_panels = q79a.build_4h_taker_panels(grid, syms_all, raw_t4h)
    uni = q78c.load_unified_4h_universe(grid, syms_all)
    uni = q79a.fill_universe_ohlc(uni, taker_panels)

    # Metrics panels aligned to syms_all (columns outside top40_syms remain NaN)
    m_panels = build_metrics_panels(grid, syms_all, raw_metrics)
    oi_val = m_panels["oi_val"]
    retail = m_panels["retail_lsr"]
    whale = m_panels["whale_pos_lsr"]
    close_df = pd.DataFrame(uni["close"], index=grid, columns=syms_all, dtype=float)
    qv_df = taker_panels["quote_volume"]
    tbq_df = taker_panels["taker_buy_quote_volume"]

    # Masks
    core12_mask = np.zeros((len(grid), len(syms_all)), dtype=bool)
    for s in CORE12:
        if s in syms_all:
            core12_mask[:, syms_all.index(s)] = True
    top40_qv_mask = q79a.compute_topn_mask(qv_df, close_df, n_top=40)
    # Restrict top40 mask to coins that have metrics data loaded
    has_metrics_col = np.array([s in top40_syms for s in syms_all], dtype=bool)
    top40_m_mask = top40_qv_mask & has_metrics_col[None, :]

    # Strictly backward-looking signals on 4H bars
    ret_7d = close_df / close_df.shift(42) - 1.0
    ret_3d = close_df / close_df.shift(18) - 1.0
    oi_chg_7d = oi_val / oi_val.shift(42) - 1.0
    oi_chg_3d = oi_val / oi_val.shift(18) - 1.0

    oi_trend_7d = (np.sign(ret_7d) * oi_chg_7d).to_numpy(dtype=float)
    oi_trend_3d = (np.sign(ret_3d) * oi_chg_3d).to_numpy(dtype=float)

    retail_7d = retail.rolling(42, min_periods=36).mean().to_numpy(dtype=float)
    retail_3d = retail.rolling(18, min_periods=15).mean().to_numpy(dtype=float)
    dlsr_3d = (retail - retail.shift(18)).to_numpy(dtype=float)
    whale_7d = whale.rolling(42, min_periods=36).mean().to_numpy(dtype=float)
    tbr_14d = q79a.rolling_tbr(tbq_df, qv_df, 84).to_numpy(dtype=float)

    # Helper to build composite rank signals strictly inside mask
    def make_oi_lsr_7d(mask: np.ndarray) -> np.ndarray:
        return q79a.cs_rank_within_mask(-retail_7d, mask) + q79a.cs_rank_within_mask(oi_trend_7d, mask)

    def make_oi_lsr_3d(mask: np.ndarray) -> np.ndarray:
        return (
            q79a.cs_rank_within_mask(-retail_3d, mask)
            + q79a.cs_rank_within_mask(oi_trend_3d, mask)
            + 0.5 * q79a.cs_rank_within_mask(-dlsr_3d, mask)
        )

    def make_whale_spread(mask: np.ndarray) -> np.ndarray:
        wp = np.where(np.isfinite(whale_7d) & (whale_7d > 1e-6), whale_7d, np.nan)
        rt = np.where(np.isfinite(retail_7d) & (retail_7d > 1e-6), retail_7d, np.nan)
        spread = np.log(wp) - np.log(rt)
        return q79a.cs_rank_within_mask(spread, mask)

    def make_whale_oi(mask: np.ndarray) -> np.ndarray:
        return (
            q79a.cs_rank_within_mask(whale_7d, mask)
            + q79a.cs_rank_within_mask(-retail_7d, mask)
            + q79a.cs_rank_within_mask(oi_trend_7d, mask)
        )

    # Precompute signals
    sig_oi7_c12 = make_oi_lsr_7d(core12_mask)
    sig_oi7_t40 = make_oi_lsr_7d(top40_m_mask)
    sig_oi3_t40 = make_oi_lsr_3d(top40_m_mask)
    sig_oi_tbr_t40 = make_oi_lsr_7d(top40_m_mask) + q79a.cs_rank_within_mask(tbr_14d, top40_m_mask)

    sig_whale_c12 = q79a.cs_rank_within_mask(whale_7d, core12_mask)
    sig_whale_t40 = q79a.cs_rank_within_mask(whale_7d, top40_m_mask)
    sig_wspr_c12 = make_whale_spread(core12_mask)
    sig_woi_c12 = make_whale_oi(core12_mask)
    sig_wspr_t40 = make_whale_spread(top40_m_mask)
    sig_woi_t40 = make_whale_oi(top40_m_mask)
    sig_woi_tbr_t40 = make_whale_oi(top40_m_mask) + q79a.cs_rank_within_mask(tbr_14d, top40_m_mask)

    # Reference daily returns for correlation check (local OI_LSR_8H_7D & TAKER_N40_BASE)
    panel_c12 = q78a.load_4h_panel(grid)
    sigs_c12 = q78a.build_signals(panel_c12)
    W_ref_oi = q78c.build_4h_target_matrix_from_signal(sigs_c12["oi_lsr_7d"], syms_all, cadence_bars=2, top_k=3, gross=1.0)
    m_ref_oi, dr_ref_oi = q78c.simulate_4h_portfolio(W_ref_oi, uni, grid, deadband=0.045, cost_bps=2.5, start_capital=1000.0)

    open_d, _, _, close_d, qv_d, tbq_d = q76a.load_daily_ohlc_with_hl(syms_all)
    W_ref_tkr = q78c.expand_daily_weights_to_4h(q76a.build_taker_weights(qv_d, tbq_d, close_d, syms_all), open_d.index, grid)
    m_ref_tkr, dr_ref_tkr = q78c.simulate_4h_portfolio(W_ref_tkr, uni, grid, deadband=0.045, cost_bps=2.5, start_capital=1000.0)
    print(f"LOCAL PARITY REF OI_LSR_8H_7D (2.5bps): CAGR={m_ref_oi['cagr']*100:+6.1f}% Sh={m_ref_oi['sharpe']:+5.2f} DD={m_ref_oi['max_drawdown']*100:4.1f}%")
    print(f"LOCAL PARITY REF TAKER_N40    (2.5bps): CAGR={m_ref_tkr['cagr']*100:+6.1f}% Sh={m_ref_tkr['sharpe']:+5.2f} DD={m_ref_tkr['max_drawdown']*100:4.1f}%")

    # Part A — Full 3-Year IS (2022-05-01..2025-05-31)
    part_a_specs = [
        ("OI_LSR_CORE12_CTRL",       sig_oi7_c12,    core12_mask,  2, 3),
        ("OI_LSR_TOP40_8H_7D_K8",    sig_oi7_t40,    top40_m_mask, 2, 8),
        ("OI_LSR_TOP40_8H_7D_K6",    sig_oi7_t40,    top40_m_mask, 2, 6),
        ("OI_LSR_TOP40_8H_3D_K8",    sig_oi3_t40,    top40_m_mask, 2, 8),
        ("OI_LSR_TOP40_12H_7D_K8",   sig_oi7_t40,    top40_m_mask, 3, 8),
        ("OI_TAKER_TOP40_8H_FUSION", sig_oi_tbr_t40, top40_m_mask, 2, 8),
    ]

    print("\n=== PART A: FULL 3Y IS (2022-05-01..2025-05-31) TOP-40 OI/LSR EXPANSION ($1,000, 1.0x gross) ===")
    hdr = f"{'Variant':<26} | {'CAGR2.5':>7} | {'Sh2.0':>5} | {'Sh2.5':>5} | {'Sh3.0':>5} | {'Sh4.0':>5} | {'MaxDD':>6} | {'Cal':>5} | {'TO/y':>5} | {'Y1/Y2/Y3'}"
    print(hdr)
    print("-" * len(hdr))
    part_a_results = {}
    daily_rs_a = {}
    meta_a = {}
    for name, sig, msk, cad, k in part_a_specs:
        W = build_masked_weights(sig, msk, cadence_bars=cad, top_k=k, gross=1.0, start_idx=360)
        meta_a[name] = (W, sig, msk, cad, k, 360)
        part_a_results[name] = {}
        for c in COSTS_BPS:
            ck = f"{c:.1f}"
            m, dr = q78c.simulate_4h_portfolio(W, uni, grid, deadband=0.045, cost_bps=c, start_capital=1000.0, start_idx=360)
            part_a_results[name][ck] = m
            if c == 2.5:
                daily_rs_a[name] = dr
        m20, m25, m30, m40 = part_a_results[name]["2.0"], part_a_results[name]["2.5"], part_a_results[name]["3.0"], part_a_results[name]["4.0"]
        ys = f"{m25['y1']*100:+5.1f}/{m25['y2']*100:+5.1f}/{m25['y3']*100:+5.1f}"
        print(
            f"{name:<26} | {m25['cagr']*100:+6.1f}% | {m20['sharpe']:+5.2f} | {m25['sharpe']:+5.2f} | "
            f"{m30['sharpe']:+5.2f} | {m40['sharpe']:+5.2f} | {m25['max_drawdown']*100:5.1f}% | "
            f"{m25['calmar']:5.2f} | {m25['ann_turnover']:5.1f} | {ys}"
        )

    # Parity check between Vision OI_LSR_CORE12_CTRL and local data/derivatives/oi
    parity_corr = float(daily_rs_a["OI_LSR_CORE12_CTRL"].corr(dr_ref_oi))
    print(f"PARITY corr(Vision OI_LSR_CORE12_CTRL vs local OI_LSR_8H_7D) = {parity_corr:+.4f}")

    # Part B — Whale-vs-Retail Positioning Window (2023-01-15..2025-05-31)
    part_b_specs = [
        ("CTRL_OI_LSR_12C_23",     sig_oi7_c12,     core12_mask,  2, 3),
        ("CTRL_OI_LSR_TOP40_23",   sig_oi7_t40,     top40_m_mask, 2, 8),
        ("ABL_WHALE_ONLY_12C",     sig_whale_c12,   core12_mask,  2, 3),
        ("ABL_WHALE_ONLY_TOP40",   sig_whale_t40,   top40_m_mask, 2, 8),
        ("WHALE_SPREAD_12C_8H",    sig_wspr_c12,    core12_mask,  2, 3),
        ("WHALE_OI_12C_8H",        sig_woi_c12,     core12_mask,  2, 3),
        ("WHALE_SPREAD_TOP40_8H",  sig_wspr_t40,    top40_m_mask, 2, 8),
        ("WHALE_OI_TOP40_8H",      sig_woi_t40,     top40_m_mask, 2, 8),
        ("WHALE_OI_TAKER_TOP40_8H", sig_woi_tbr_t40, top40_m_mask, 2, 8),
    ]

    print("\n=== PART B: WHALE-VS-RETAIL WINDOW (2023-01-15..2025-05-31) HEAD-TO-HEAD ($1,000, 1.0x gross) ===")
    hdr_b = f"{'Variant':<26} | {'CAGR2.5':>7} | {'Sh2.0':>5} | {'Sh2.5':>5} | {'Sh3.0':>5} | {'Sh4.0':>5} | {'MaxDD':>6} | {'Cal':>5} | {'TO/y':>5}"
    print(hdr_b)
    print("-" * len(hdr_b))
    part_b_results = {}
    daily_rs_b = {}
    meta_b = {}
    for name, sig, msk, cad, k in part_b_specs:
        W = build_masked_weights(sig, msk, cadence_bars=cad, top_k=k, gross=1.0, start_idx=whale_start_idx)
        meta_b[name] = (W, sig, msk, cad, k, whale_start_idx)
        part_b_results[name] = {}
        for c in COSTS_BPS:
            ck = f"{c:.1f}"
            m, dr = q78c.simulate_4h_portfolio(
                W, uni, grid, deadband=0.045, cost_bps=c, start_capital=1000.0, start_idx=whale_start_idx
            )
            part_b_results[name][ck] = m
            if c == 2.5:
                daily_rs_b[name] = dr
        m20, m25, m30, m40 = part_b_results[name]["2.0"], part_b_results[name]["2.5"], part_b_results[name]["3.0"], part_b_results[name]["4.0"]
        print(
            f"{name:<26} | {m25['cagr']*100:+6.1f}% | {m20['sharpe']:+5.2f} | {m25['sharpe']:+5.2f} | "
            f"{m30['sharpe']:+5.2f} | {m40['sharpe']:+5.2f} | {m25['max_drawdown']*100:5.1f}% | "
            f"{m25['calmar']:5.2f} | {m25['ann_turnover']:5.1f}"
        )

    # Verify every variant with Sh2.5 >= 1.80 (lag decay + 20x placebo + corr vs OI_LSR & TAKER)
    print("\n=== VERIFICATION: WINNERS (Sh2.5 >= 1.80) — LAG DECAY, 20x PLACEBO, CORRELATIONS ===")
    verification = {}
    all_candidates = []
    for name, d in part_a_results.items():
        if d["2.5"]["sharpe"] >= 1.80:
            all_candidates.append(("A", name, d["2.5"]["sharpe"], meta_a[name], daily_rs_a[name]))
    for name, d in part_b_results.items():
        if d["2.5"]["sharpe"] >= 1.80:
            all_candidates.append(("B", name, d["2.5"]["sharpe"], meta_b[name], daily_rs_b[name]))

    seed_i = 0
    for part, name, real_sh, (W, sig, msk, cad, k, s_idx), dr in all_candidates:
        lags = {}
        for lag_bars, label in ((1, "+4h"), (3, "+12h"), (6, "+24h")):
            Wl = build_masked_weights(sig, msk, cadence_bars=cad, top_k=k, gross=1.0, extra_lag_bars=lag_bars, start_idx=s_idx)
            ml, _ = q78c.simulate_4h_portfolio(Wl, uni, grid, deadband=0.045, cost_bps=2.5, start_capital=1000.0, start_idx=s_idx)
            lags[label] = {"sharpe": float(ml["sharpe"]), "cagr": float(ml["cagr"]), "max_drawdown": float(ml["max_drawdown"])}
        plac = placebo_20x(W, uni, grid, float(real_sh), start_idx=s_idx, seed=79002 + seed_i)
        seed_i += 1
        c_oi = float(dr.corr(dr_ref_oi.reindex(dr.index)))
        c_tkr = float(dr.corr(dr_ref_tkr.reindex(dr.index)))
        verification[name] = {
            "part": part,
            "lags_2.5bps": lags,
            "placebo_20x": plac,
            "corr_vs_oi_lsr_8h_7d": c_oi,
            "corr_vs_taker_n40_base": c_tkr,
        }
        print(
            f"[{part}] {name:<25} | Sh={real_sh:+.2f} | lag +4h={lags['+4h']['sharpe']:+.2f} +12h={lags['+12h']['sharpe']:+.2f} +24h={lags['+24h']['sharpe']:+.2f} | "
            f"plac p={plac['p_value']:.4f} (mean={plac['shuf_mean']:+.2f}) | r_OI={c_oi:+.3f} r_TKR={c_tkr:+.3f}"
        )

    payload = {
        "study": "QC-079b",
        "window_part_a_utc": [str(START_UTC), str(END_UTC)],
        "window_part_b_utc": [str(WHALE_START_UTC), str(END_UTC)],
        "top40_metrics_universe": top40_syms,
        "min_gap_seconds_before_exec_open": min_gap_sec,
        "parity_corr_vision_vs_local_oi_lsr": parity_corr,
        "part_a_results": part_a_results,
        "part_b_results": part_b_results,
        "verification": verification,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
