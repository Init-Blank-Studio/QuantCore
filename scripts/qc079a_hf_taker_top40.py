#!/usr/bin/env python3
"""QC-079a: High-frequency 4H/8H/12H Dynamic Top-40 Taker Flow & Multi-Horizon Acceleration.

Strictly IS-only: 2022-05-01 .. 2025-05-31 UTC (downloads strictly months 2022-04 .. 2025-05).
Cache dir: data/research_cache/qc079_taker_4h/ (gitignored).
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

CACHE_DIR = ROOT / "data/research_cache/qc079_taker_4h"
OUT_JSON = ROOT / "reports/qc079a_hf_taker_top40.json"

START_UTC = pd.Timestamp("2022-05-01 00:00:00", tz="UTC")
END_UTC = pd.Timestamp("2025-05-31 20:00:00", tz="UTC")
HARD_MAX_TS = pd.Timestamp("2025-05-31 23:59:59", tz="UTC")
HARD_MAX_UTC = pd.Timestamp("2025-06-07 23:59:59", tz="UTC")

# Hard-coded strictly IS months: 2022-04 .. 2025-05 (38 months)
ALL_MONTHS = [
    f"{y:04d}-{m:02d}"
    for y in range(2022, 2026)
    for m in range(1, 13)
    if "2022-04" <= f"{y:04d}-{m:02d}" <= "2025-05"
]

COSTS_BPS = (2.0, 2.5, 3.0, 4.0)
EPS = 1e-12


def first_active_month(sym: str) -> str:
    fp = ROOT / "data/research_cache/qc075_taker_1d" / f"{sym}_1d.parquet"
    if not fp.exists():
        return "2022-04"
    try:
        df = pd.read_parquet(fp, columns=["date"])
        if df.empty:
            return "2022-04"
        d0 = pd.to_datetime(df["date"], utc=True).min() - pd.DateOffset(months=1)
        ym = f"{d0.year:04d}-{d0.month:02d}"
        return max("2022-04", min("2025-05", ym))
    except Exception:
        return "2022-04"


def parse_kline_zip(raw: bytes) -> list[tuple]:
    rows = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        name = zf.namelist()[0]
        text = zf.read(name).decode("utf-8", errors="ignore")
    reader = csv.reader(io.StringIO(text))
    for r in reader:
        if not r:
            continue
        tok0 = r[0].strip()
        if not tok0.isdigit():
            # Header row
            continue
        try:
            open_ms = int(tok0)
            rows.append((
                open_ms,
                float(r[1]),   # open
                float(r[2]),   # high
                float(r[3]),   # low
                float(r[4]),   # close
                float(r[5]),   # volume
                float(r[7]),   # quote_volume
                float(r[9]),   # taker_buy_volume
                float(r[10]),  # taker_buy_quote_volume
            ))
        except (ValueError, IndexError):
            continue
    return rows


def download_month(client: httpx.Client, sym: str, ym: str) -> list[tuple]:
    url = f"https://data.binance.vision/data/futures/um/monthly/klines/{sym}/4h/{sym}-4h-{ym}.zip"
    for attempt in range(3):
        try:
            r = client.get(url)
            if r.status_code == 404:
                return []
            if r.status_code >= 500 or r.status_code == 429:
                time.sleep(0.4 * (attempt + 1))
                continue
            r.raise_for_status()
            return parse_kline_zip(r.content)
        except Exception:
            if attempt < 2:
                time.sleep(0.4 * (attempt + 1))
    return []


def fetch_symbol_4h(client: httpx.Client, sym: str) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_fp = CACHE_DIR / f"{sym}_4h.parquet"
    if cache_fp.exists():
        df = pd.read_parquet(cache_fp)
        if not df.empty:
            ts = pd.to_datetime(df["timestamp"], utc=True)
            assert ts.max() <= HARD_MAX_TS, f"OOS leak in cached {sym}: {ts.max()}"
        return df

    m0 = first_active_month(sym)
    months = [m for m in ALL_MONTHS if m >= m0]
    all_rows: list[tuple] = []
    for ym in months:
        all_rows.extend(download_month(client, sym, ym))

    if not all_rows:
        df = pd.DataFrame(columns=[
            "timestamp", "open", "high", "low", "close", "volume",
            "quote_volume", "taker_buy_volume", "taker_buy_quote_volume",
        ])
        df.to_parquet(cache_fp, index=False)
        return df

    df = pd.DataFrame(all_rows, columns=[
        "open_ms", "open", "high", "low", "close", "volume",
        "quote_volume", "taker_buy_volume", "taker_buy_quote_volume",
    ])
    df["timestamp"] = pd.to_datetime(df["open_ms"], unit="ms", utc=True)
    df = df.drop(columns=["open_ms"]).drop_duplicates("timestamp").sort_values("timestamp")
    df = df[(df["timestamp"] >= pd.Timestamp("2022-04-01", tz="UTC")) & (df["timestamp"] <= HARD_MAX_TS)].reset_index(drop=True)
    if not df.empty:
        assert df["timestamp"].max() <= HARD_MAX_TS, f"OOS leak in downloaded {sym}: {df['timestamp'].max()}"
    df.to_parquet(cache_fp, index=False)
    return df


def download_all_4h_taker(syms: list[str]) -> dict[str, pd.DataFrame]:
    t0 = time.time()
    need = [s for s in syms if not (CACHE_DIR / f"{s}_4h.parquet").exists()]
    print(f"4H taker cache: {len(syms) - len(need)} cached, {len(need)} to download (months {ALL_MONTHS[0]}..{ALL_MONTHS[-1]})")
    results: dict[str, pd.DataFrame] = {}

    if need:
        limits = httpx.Limits(max_connections=32, max_keepalive_connections=32)
        with httpx.Client(limits=limits, timeout=12.0, headers={"User-Agent": "QuantCore/1.0"}) as client:
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                fut_map = {ex.submit(fetch_symbol_4h, client, s): s for s in need}
                done = 0
                for fut in concurrent.futures.as_completed(fut_map):
                    s = fut_map[fut]
                    results[s] = fut.result()
                    done += 1
                    if done % 15 == 0 or done == len(need):
                        print(f"  downloaded {done}/{len(need)} coins ({time.time() - t0:.1f}s)")

    for s in syms:
        if s not in results:
            fp = CACHE_DIR / f"{s}_4h.parquet"
            df = pd.read_parquet(fp)
            if not df.empty:
                ts = pd.to_datetime(df["timestamp"], utc=True)
                assert ts.max() <= HARD_MAX_TS, f"OOS leak in {s}: {ts.max()}"
            results[s] = df
    print(f"Loaded 4H taker cache for {len(syms)} coins in {time.time() - t0:.1f}s.")
    return results


def build_4h_taker_panels(
    grid: pd.DatetimeIndex, syms: list[str], raw_map: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    n_bars, n_syms = len(grid), len(syms)
    cols = ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume")
    mats = {c: np.full((n_bars, n_syms), np.nan, dtype=float) for c in cols}
    for j, sym in enumerate(syms):
        df = raw_map.get(sym)
        if df is None or df.empty:
            continue
        ts = pd.to_datetime(df["timestamp"], utc=True)
        d = df.assign(ts=ts).drop_duplicates("ts").sort_values("ts").set_index("ts")
        d = d[(d.index >= START_UTC) & (d.index <= END_UTC)]
        if d.empty:
            continue
        re = d.reindex(grid)
        for c in cols:
            mats[c][:, j] = pd.to_numeric(re[c], errors="coerce").to_numpy(dtype=float)
    return {c: pd.DataFrame(mats[c], index=grid, columns=syms, dtype=float) for c in cols}


def fill_universe_ohlc(uni: dict[str, np.ndarray], taker_panels: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    out = {k: v.copy() for k, v in uni.items()}
    for k in ("open", "high", "low", "close"):
        alt = taker_panels[k].to_numpy(dtype=float)
        mask = ~np.isfinite(out[k]) & np.isfinite(alt)
        out[k][mask] = alt[mask]
    return out


def compute_topn_mask(qv_df: pd.DataFrame, close_df: pd.DataFrame, n_top: int = 40) -> np.ndarray:
    qv_14d = qv_df.rolling(84, min_periods=42).sum().to_numpy(dtype=float)
    cl_arr = close_df.to_numpy(dtype=float)
    qv_arr = qv_df.to_numpy(dtype=float)
    n_bars, n_syms = qv_14d.shape
    mask = np.zeros((n_bars, n_syms), dtype=bool)
    for t in range(n_bars):
        row = qv_14d[t]
        ok = np.isfinite(row) & (row > 0) & np.isfinite(cl_arr[t]) & (cl_arr[t] > 0) & np.isfinite(qv_arr[t])
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        if len(idx) <= n_top:
            mask[t, idx] = True
        else:
            top_idx = idx[np.argpartition(row[idx], -n_top)[-n_top:]]
            mask[t, top_idx] = True
    return mask


def rolling_tbr(tbq_df: pd.DataFrame, qv_df: pd.DataFrame, window: int) -> pd.DataFrame:
    min_p = int(0.8 * window)
    num = tbq_df.rolling(window, min_periods=min_p).sum()
    den = qv_df.rolling(window, min_periods=min_p).sum()
    return num / den.where(den > EPS)


def build_top40_weight_matrix(
    sig_arr: np.ndarray,
    top_mask: np.ndarray,
    *,
    cadence_bars: int,
    top_k: int = 8,
    gross: float = 1.0,
    extra_lag_bars: int = 0,
    start_idx: int = 360,
) -> np.ndarray:
    n_bars, n_syms = sig_arr.shape
    W = np.zeros((n_bars, n_syms), dtype=float)
    last_w = np.zeros(n_syms, dtype=float)
    for idx in range(start_idx, n_bars):
        if idx % cadence_bars == 0:
            sig_i = idx - 1 - extra_lag_bars
            w = np.zeros(n_syms, dtype=float)
            if sig_i >= 0:
                row = sig_arr[sig_i]
                elig = np.flatnonzero(top_mask[sig_i] & np.isfinite(row))
                if len(elig) >= 2 * top_k:
                    ord_e = elig[np.argsort(row[elig])]
                    shorts = ord_e[:top_k]
                    longs = ord_e[-top_k:]
                    w[longs] = (gross / 2.0) / top_k
                    w[shorts] = -(gross / 2.0) / top_k
            last_w = w
        W[idx] = last_w
    return W


def cs_rank_within_mask(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=float)
    for t in range(arr.shape[0]):
        elig = np.flatnonzero(mask[t] & np.isfinite(arr[t]))
        if len(elig) < 2:
            continue
        order = np.argsort(arr[t, elig])
        ranks = np.empty(len(elig), dtype=float)
        ranks[order] = (np.arange(len(elig), dtype=float) + 0.5) / len(elig)
        out[t, elig] = ranks
    return out


def placebo_20x(W: np.ndarray, uni: dict[str, np.ndarray], grid: pd.DatetimeIndex, real_sh: float, seed: int = 79001) -> dict:
    rng = np.random.default_rng(seed)
    n = len(grid)
    block = 42
    n_blocks = n // block
    shufs = []
    for _ in range(20):
        order = rng.permutation(n_blocks)
        idx_m = np.concatenate([np.arange(b * block, (b + 1) * block) for b in order])
        if len(idx_m) < n:
            idx_m = np.concatenate([idx_m, np.arange(len(idx_m), n)])
        ms, _ = q78c.simulate_4h_portfolio(W[idx_m], uni, grid, deadband=0.045, cost_bps=2.5, start_capital=1000.0)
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
    assert grid.max() <= HARD_MAX_UTC

    syms = q75.build_candidates()
    print(f"Candidate universe: {len(syms)} liquid USDT perps")

    raw_map = download_all_4h_taker(syms)
    taker_panels = build_4h_taker_panels(grid, syms, raw_map)

    # Active coverage summary
    cov_days = {s: int(taker_panels["close"][s].notna().sum() // 6) for s in syms}
    active_180 = sum(1 for v in cov_days.values() if v >= 180)
    print(f"Coins with >=180 IS days of 4H taker data: {active_180}/{len(syms)}")

    # Unified 4H OHLC + funding matrix
    uni = q78c.load_unified_4h_universe(grid, syms)
    uni = fill_universe_ohlc(uni, taker_panels)

    # Compute benchmarks: OI_LSR_8H_7D (Core-12) and TAKER_N40_BASE (daily)
    open_d, _, _, close_d, qv_d, tbq_d = q76a.load_daily_ohlc_with_hl(syms)
    daily_dates = open_d.index
    W_taker_base_d = q76a.build_taker_weights(qv_d, tbq_d, close_d, syms)
    W_taker_base_4h = q78c.expand_daily_weights_to_4h(W_taker_base_d, daily_dates, grid)
    m_base_ctrl, dr_taker_base = q78c.simulate_4h_portfolio(
        W_taker_base_4h, uni, grid, deadband=0.045, cost_bps=2.5, start_capital=1000.0
    )

    panel_c12 = q78a.load_4h_panel(grid)
    sigs_c12 = q78a.build_signals(panel_c12)
    W_oi_c12 = q78c.build_4h_target_matrix_from_signal(sigs_c12["oi_lsr_7d"], syms, cadence_bars=2, top_k=3, gross=1.0)
    m_oi_ctrl, dr_oi_c12 = q78c.simulate_4h_portfolio(
        W_oi_c12, uni, grid, deadband=0.045, cost_bps=2.5, start_capital=1000.0
    )
    print(f"CONTROL TAKER_N40_BASE  (2.5bps): CAGR={m_base_ctrl['cagr']*100:+6.1f}% Sh={m_base_ctrl['sharpe']:+5.2f} DD={m_base_ctrl['max_drawdown']*100:4.1f}%")
    print(f"CONTROL OI_LSR_8H_7D    (2.5bps): CAGR={m_oi_ctrl['cagr']*100:+6.1f}% Sh={m_oi_ctrl['sharpe']:+5.2f} DD={m_oi_ctrl['max_drawdown']*100:4.1f}%")

    # Causal Dynamic Top-40 mask and TBR signals
    qv_df = taker_panels["quote_volume"]
    tbq_df = taker_panels["taker_buy_quote_volume"]
    cl_df = taker_panels["close"]
    top_mask = compute_topn_mask(qv_df, cl_df, n_top=40)

    tbr_18 = rolling_tbr(tbq_df, qv_df, 18).to_numpy(dtype=float)   # 3D
    tbr_42 = rolling_tbr(tbq_df, qv_df, 42).to_numpy(dtype=float)   # 7D
    tbr_84 = rolling_tbr(tbq_df, qv_df, 84).to_numpy(dtype=float)   # 14D

    sig_multi = (
        cs_rank_within_mask(tbr_18, top_mask)
        + cs_rank_within_mask(tbr_42, top_mask)
        + cs_rank_within_mask(tbr_84, top_mask)
    )
    sig_accel = tbr_18 - tbr_84

    variants = [
        ("TAKER_N40_24H_14D", tbr_84, 6),
        ("TAKER_N40_12H_14D", tbr_84, 3),
        ("TAKER_N40_8H_14D",  tbr_84, 2),
        ("TAKER_N40_8H_7D",   tbr_42, 2),
        ("TAKER_N40_8H_3D",   tbr_18, 2),
        ("TAKER_N40_8H_MULTI", sig_multi, 2),
        ("TAKER_N40_8H_ACCEL", sig_accel, 2),
    ]

    print("\n=== QC-079a: DYNAMIC TOP-40 HF TAKER VARIANTS ($1,000, 8L/8S, 1.0x gross, DB=0.045) ===")
    hdr = f"{'Variant':<21} | {'CAGR2.5':>7} | {'Sh2.0':>5} | {'Sh2.5':>5} | {'Sh3.0':>5} | {'Sh4.0':>5} | {'MaxDD':>6} | {'Cal':>5} | {'TO/y':>5} | {'Y1/Y2/Y3'}"
    print(hdr)
    print("-" * len(hdr))

    results: dict[str, dict] = {}
    daily_rs: dict[str, pd.Series] = {}
    w_map: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}

    for name, sig_arr, cad in variants:
        W = build_top40_weight_matrix(sig_arr, top_mask, cadence_bars=cad, top_k=8, gross=1.0)
        w_map[name] = (W, sig_arr, cad)
        results[name] = {}
        for c in COSTS_BPS:
            ck = f"{c:.1f}"
            m, dr = q78c.simulate_4h_portfolio(W, uni, grid, deadband=0.045, cost_bps=c, start_capital=1000.0)
            results[name][ck] = m
            if c == 2.5:
                daily_rs[name] = dr
        m20, m25, m30, m40 = results[name]["2.0"], results[name]["2.5"], results[name]["3.0"], results[name]["4.0"]
        ys = f"{m25['y1']*100:+5.1f}/{m25['y2']*100:+5.1f}/{m25['y3']*100:+5.1f}"
        print(
            f"{name:<21} | {m25['cagr']*100:+6.1f}% | {m20['sharpe']:+5.2f} | {m25['sharpe']:+5.2f} | "
            f"{m30['sharpe']:+5.2f} | {m40['sharpe']:+5.2f} | {m25['max_drawdown']*100:5.1f}% | "
            f"{m25['calmar']:5.2f} | {m25['ann_turnover']:5.1f} | {ys}"
        )

    # Select top 2 by 2.5 bps Sharpe + always include control TAKER_N40_24H_14D
    ranked = sorted(results.keys(), key=lambda k: results[k]["2.5"]["sharpe"], reverse=True)
    to_verify = list(dict.fromkeys([ranked[0], ranked[1], "TAKER_N40_24H_14D"]))

    print("\n=== LAG DECAY (+4H/+12H/+24H), 20x PLACEBO & CORRELATIONS (2.5 bps) ===")
    verification: dict[str, dict] = {}
    for name in to_verify:
        W, sig_arr, cad = w_map[name]
        real_sh = float(results[name]["2.5"]["sharpe"])
        lags = {}
        for lag_bars, label in ((1, "+4h"), (3, "+12h"), (6, "+24h")):
            Wl = build_top40_weight_matrix(sig_arr, top_mask, cadence_bars=cad, top_k=8, gross=1.0, extra_lag_bars=lag_bars)
            ml, _ = q78c.simulate_4h_portfolio(Wl, uni, grid, deadband=0.045, cost_bps=2.5, start_capital=1000.0)
            lags[label] = {"sharpe": float(ml["sharpe"]), "cagr": float(ml["cagr"]), "max_drawdown": float(ml["max_drawdown"])}
        plac = placebo_20x(W, uni, grid, real_sh, seed=79001 + to_verify.index(name))
        c_oi = float(daily_rs[name].corr(dr_oi_c12))
        c_base = float(daily_rs[name].corr(dr_taker_base))
        verification[name] = {
            "lags_2.5bps": lags,
            "placebo_20x": plac,
            "corr_vs_oi_lsr_8h_7d": c_oi,
            "corr_vs_taker_n40_base": c_base,
        }
        print(
            f"{name:<21} | Sh={real_sh:+.2f} | lag +4h={lags['+4h']['sharpe']:+.2f} +12h={lags['+12h']['sharpe']:+.2f} +24h={lags['+24h']['sharpe']:+.2f} | "
            f"plac p={plac['p_value']:.4f} (mean={plac['shuf_mean']:+.2f}) | r_OI={c_oi:+.3f} r_BASE={c_base:+.3f}"
        )

    payload = {
        "study": "QC-079a",
        "window_utc": [str(START_UTC), str(END_UTC)],
        "universe_total": len(syms),
        "active_180d_coins": active_180,
        "coverage_days": cov_days,
        "controls_2.5bps": {
            "TAKER_N40_BASE": m_base_ctrl,
            "OI_LSR_8H_7D": m_oi_ctrl,
        },
        "results": results,
        "ranked_by_sh25": ranked,
        "verification": verification,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
