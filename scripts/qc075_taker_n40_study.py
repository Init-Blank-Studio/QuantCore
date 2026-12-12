#!/usr/bin/env python3
"""QC-075: Strict IS-only (2022-05-01..2025-06-07) physical verification of Dynamic Top-40 Taker Flow."""
from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import shutil
import time

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data/research_cache/qc075_taker_1d"
SCRATCH_CACHE = Path(r"C:\Users\Administrator\.gemini\antigravity\brain\ec618005-bb9e-4089-b9bb-14265cab52ff\scratch\taker_cache")
OUT_JSON = ROOT / "reports/qc075_taker_n40_study.json"
TRIALS_PATH = ROOT / "experiments/trials.jsonl"

START_UTC = pd.Timestamp("2022-05-01", tz="UTC")
END_UTC = pd.Timestamp("2025-06-07", tz="UTC")
START_MS = int(START_UTC.timestamp() * 1000)
END_MS = int((END_UTC + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)).timestamp() * 1000)

CORE12 = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT",
    "ADAUSDT", "AVAXUSDT", "LINKUSDT", "SUIUSDT", "LTCUSDT", "TRXUSDT",
]
EXCLUDE_NON_CRYPTO = {
    "USDCUSDT", "USDPUSDT", "TUSDUSDT", "BUSDUSDT", "FDUSDUSDT", "BTCDOMUSDT", "DEFIUSDT",
    "ARCUSDT", "RIVERUSDT",
}
MIN_ORDER_USD = 10.0
COSTS = (2.00, 4.00, 6.50)
CAPITALS = (1000.0, 300.0)


def sha256_prefix(path: Path, n_bytes: int) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        remaining = n_bytes
        while remaining > 0:
            chunk = f.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()


def fetch_daily_taker(symbol: str) -> pd.DataFrame | None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{symbol}_1d.parquet"
    if not cache_file.exists() and (SCRATCH_CACHE / f"{symbol}_1d.parquet").exists():
        shutil.copy2(SCRATCH_CACHE / f"{symbol}_1d.parquet", cache_file)
    if cache_file.exists():
        df = pd.read_parquet(cache_file)
        if not df.empty:
            assert df["date"].max() <= END_UTC, f"OOS leak in cache for {symbol}"
        return df
    url = "https://fapi.binance.com/fapi/v1/klines"
    params = {"symbol": symbol, "interval": "1d", "startTime": START_MS, "endTime": END_MS, "limit": 1500}
    for attempt in range(3):
        try:
            r = httpx.get(url, params=params, timeout=15.0)
            if r.status_code == 400:
                return None
            r.raise_for_status()
            rows = r.json()
            if not isinstance(rows, list) or not rows:
                return None
            recs = []
            for row in rows:
                ts = pd.Timestamp(int(row[0]), unit="ms", tz="UTC")
                if ts < START_UTC or ts > END_UTC:
                    continue
                qv = float(row[7])
                tbq = float(row[10])
                recs.append({
                    "date": ts,
                    "open": float(row[1]),
                    "close": float(row[4]),
                    "volume": float(row[5]),
                    "quote_vol": qv,
                    "taker_buy_quote": tbq,
                    "taker_ratio": (tbq / qv) if qv > 0 else np.nan,
                })
            df = pd.DataFrame(recs)
            if not df.empty:
                assert df["date"].max() <= END_UTC, f"OOS leak for {symbol}"
                df.to_parquet(cache_file, index=False)
            return df
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def build_candidates() -> list[str]:
    daily_dir = ROOT / "data/research_cache/qc061/daily"
    vols = {}
    for fp in sorted(daily_dir.glob("*.parquet")):
        sym = fp.stem
        if sym in EXCLUDE_NON_CRYPTO or not sym.endswith("USDT"):
            continue
        df = pd.read_parquet(fp)
        ts_col = "timestamp" if "timestamp" in df.columns else ("date" if "date" in df.columns else df.columns[0])
        ts = pd.to_datetime(df[ts_col], utc=True)
        df = df[(ts >= START_UTC) & (ts <= END_UTC)]
        if len(df) < 120:
            continue
        qv_col = "quote_volume" if "quote_volume" in df.columns else None
        if qv_col and qv_col in df.columns:
            med = float(pd.to_numeric(df[qv_col], errors="coerce").median())
        else:
            med = float((pd.to_numeric(df["close"], errors="coerce") * pd.to_numeric(df["volume"], errors="coerce")).median())
        if np.isfinite(med) and med > 0:
            vols[sym] = med
    ranked = sorted(vols, key=lambda s: vols[s], reverse=True)
    return list(dict.fromkeys(CORE12 + ranked[:70]))


def load_funding_daily(symbols: list[str]) -> pd.DataFrame:
    out = {}
    for sym in symbols:
        parts = []
        p1 = ROOT / "data/derivatives/funding" / sym
        if p1.exists():
            for f in sorted(p1.glob("*.parquet")):
                parts.append(pd.read_parquet(f))
        else:
            for d in (ROOT / "data/research_cache/qc061/funding", ROOT / "data/research_cache/qc061/funding_tail"):
                fp = d / f"{sym}.parquet"
                if fp.exists():
                    parts.append(pd.read_parquet(fp))
        if not parts:
            continue
        df = pd.concat(parts, ignore_index=True)
        ts_col = "timestamp" if "timestamp" in df.columns else [c for c in df.columns if "time" in c.lower()][0]
        rate_col = "funding_rate" if "funding_rate" in df.columns else [c for c in df.columns if "rate" in c.lower() or "fund" in c.lower()][0]
        ts = pd.to_datetime(df[ts_col], utc=True)
        df = pd.DataFrame({"ts": ts, "rate": pd.to_numeric(df[rate_col], errors="coerce")}).dropna().drop_duplicates("ts")
        df = df[(df["ts"] >= START_UTC) & (df["ts"] <= END_UTC + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))]
        if not df.empty:
            out[sym] = df.groupby(df["ts"].dt.floor("D"))["rate"].sum()
    return pd.DataFrame(out).sort_index()


def metrics_from_equity(eq: pd.Series, rets: pd.Series) -> dict:
    years = len(rets) / 365.0
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0) if eq.iloc[-1] > 0 else -1.0
    std = float(rets.std(ddof=1))
    sharpe = float(rets.mean() / std * math.sqrt(365.0)) if std > 1e-12 else 0.0
    down = rets[rets < 0]
    dstd = float(down.std(ddof=1)) if len(down) > 1 else 0.0
    sortino = float(rets.mean() / dstd * math.sqrt(365.0)) if dstd > 1e-12 else 0.0
    maxdd = float(abs((eq / eq.cummax() - 1.0).min()))
    calmar = float(cagr / maxdd) if maxdd > 1e-9 else 0.0
    y1 = float((1.0 + rets.loc[:pd.Timestamp("2023-05-01", tz="UTC")]).prod() - 1.0)
    y2 = float((1.0 + rets.loc[pd.Timestamp("2023-05-02", tz="UTC"):pd.Timestamp("2024-05-01", tz="UTC")]).prod() - 1.0)
    y3 = float((1.0 + rets.loc[pd.Timestamp("2024-05-02", tz="UTC"):]).prod() - 1.0)
    return {
        "cagr": cagr, "sharpe": sharpe, "sortino": sortino,
        "max_drawdown": maxdd, "calmar": calmar,
        "y1": y1, "y2": y2, "y3": y3, "end_equity": float(eq.iloc[-1]),
    }


def simulate_physical(
    sig_df: pd.DataFrame,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    fund_df: pd.DataFrame,
    qv_df: pd.DataFrame,
    *,
    cadence_days: int,
    top_k: int | None,
    deadband: float,
    vol_target: float | None,
    cost_bps: float,
    start_capital: float,
    gross: float = 1.0,
) -> dict:
    """Physical-capital simulation with $10 min order gating, 40% hard fuse, real funding & costs."""
    dates = ret_df.index
    syms = list(ret_df.columns)
    n_days, n_syms = len(dates), len(syms)
    sig_arr = sig_df.to_numpy(dtype=float)
    open_arr = open_df.to_numpy(dtype=float)
    ret_arr = ret_df.to_numpy(dtype=float)
    fund_arr = fund_df.reindex(index=dates, columns=syms).fillna(0.0).to_numpy(dtype=float)
    qv30_arr = qv_df.rolling(30, min_periods=30).mean().shift(1).to_numpy(dtype=float)
    hist_arr = ret_df.notna().cumsum().shift(1).to_numpy(dtype=float)

    equity = start_capital
    peak = start_capital
    halted = False
    pos_usd = np.zeros(n_syms, dtype=float)  # signed notional at day open
    eq_curve = np.full(n_days, start_capital, dtype=float)
    daily_rets = np.zeros(n_days, dtype=float)
    price_pnls = np.zeros(n_days, dtype=float)
    fund_pnls = np.zeros(n_days, dtype=float)
    cost_pnls = np.zeros(n_days, dtype=float)
    turnovers = np.zeros(n_days, dtype=float)
    blocked_min = 0
    trades = 0

    for idx in range(60, n_days):
        prev_eq = equity
        if halted or equity <= 0:
            eq_curve[idx] = equity
            continue
        dd_now = 1.0 - equity / peak if peak > 0 else 0.0
        if dd_now >= 0.40:
            # Hard fuse: flatten all positions
            to_usd = float(np.abs(pos_usd).sum())
            c_usd = to_usd * (cost_bps / 10_000.0)
            equity = max(0.0, equity - c_usd)
            pos_usd[:] = 0.0
            halted = True
            eq_curve[idx] = equity
            daily_rets[idx] = equity / prev_eq - 1.0 if prev_eq > 0 else 0.0
            continue

        sig_row = sig_arr[idx - 1]
        ret_row = ret_arr[idx]
        op_row = open_arr[idx]
        valid = np.isfinite(sig_row) & np.isfinite(ret_row) & np.isfinite(op_row) & (op_row > 0)
        qv_row = qv30_arr[idx]
        h_row = hist_arr[idx]
        pool = np.flatnonzero(valid & (h_row >= 60) & np.isfinite(qv_row))
        if len(pool) > 40:
            elig_idx = pool[np.argsort(-qv_row[pool])[:40]]
        else:
            elig_idx = pool

        if idx % cadence_days == 0:
            tgt_w = np.zeros(n_syms, dtype=float)
            if len(elig_idx) >= 6:
                vals = sig_row[elig_idx]
                if top_k is not None:
                    k = min(top_k, len(elig_idx) // 2)
                    if k >= 1:
                        ord_idx = np.argsort(vals)
                        tgt_w[elig_idx[ord_idx[:k]]] = -(gross / 2.0) / k
                        tgt_w[elig_idx[ord_idx[-k:]]] = (gross / 2.0) / k
                else:
                    ord_idx = np.argsort(vals)
                    ranks = np.empty_like(vals)
                    ranks[ord_idx] = np.arange(1, len(vals) + 1, dtype=float)
                    centered = ranks - ranks.mean()
                    denom = np.abs(centered).sum()
                    if denom > 0:
                        tgt_w[elig_idx] = centered / denom * gross

                if vol_target is not None and idx >= 90:
                    active = np.flatnonzero(tgt_w != 0.0)
                    if len(active) >= 2:
                        hist_r = ret_arr[idx - 30:idx, active]
                        if np.isfinite(hist_r).all():
                            w_act = tgt_w[active]
                            p_ret_hist = hist_r @ w_act
                            ann_v = float(np.std(p_ret_hist, ddof=1) * math.sqrt(365.0))
                            if ann_v > 1e-8:
                                scale = min(vol_target / ann_v, gross / np.abs(tgt_w).sum())
                                tgt_w *= scale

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
                if pure_exit and abs(delta_usd) < 1e-6:
                    continue
                new_pos[j] = tgt_usd[j]
                trades += 1
        else:
            new_pos = np.where(np.isfinite(ret_row), pos_usd, 0.0)

        to_usd = float(np.abs(new_pos - pos_usd).sum())
        c_usd = to_usd * (cost_bps / 10_000.0)
        r_clean = np.where(np.isfinite(ret_row), ret_row, 0.0)
        p_usd = float(np.dot(new_pos, r_clean))
        f_usd = float(-np.dot(new_pos, fund_arr[idx]))

        equity = max(0.0, equity + p_usd + f_usd - c_usd)
        peak = max(peak, equity)
        # Drift positions with day's price return
        pos_usd = new_pos * (1.0 + r_clean)
        eq_curve[idx] = equity
        daily_rets[idx] = equity / prev_eq - 1.0 if prev_eq > 0 else 0.0
        price_pnls[idx] = p_usd / prev_eq if prev_eq > 0 else 0.0
        fund_pnls[idx] = f_usd / prev_eq if prev_eq > 0 else 0.0
        cost_pnls[idx] = c_usd / prev_eq if prev_eq > 0 else 0.0
        turnovers[idx] = to_usd / prev_eq if prev_eq > 0 else 0.0

    eq_s = pd.Series(eq_curve[60:], index=dates[60:])
    ret_s = pd.Series(daily_rets[60:], index=dates[60:])
    m = metrics_from_equity(eq_s, ret_s)
    m["price_ann_pct"] = float(price_pnls[60:].mean() * 365 * 100)
    m["fund_ann_pct"] = float(fund_pnls[60:].mean() * 365 * 100)
    m["cost_ann_pct"] = float(cost_pnls[60:].mean() * 365 * 100)
    m["ann_turnover"] = float(turnovers[60:].mean() * 365)
    m["trades"] = int(trades)
    m["blocked_min_order"] = int(blocked_min)
    m["halted"] = bool(halted)
    return m, ret_s


def cscv_pbo(panel: pd.DataFrame, n_blocks: int = 16) -> float:
    arr = panel.to_numpy(dtype=float)
    n, k = arr.shape
    bsize = n // n_blocks
    blocks = [arr[i * bsize:(i + 1) * bsize] for i in range(n_blocks)]
    half = n_blocks // 2
    all_idx = set(range(n_blocks))
    below = 0
    total = 0
    for is_idx in combinations(range(n_blocks), half):
        oos_idx = sorted(all_idx - set(is_idx))
        is_m = np.vstack([blocks[i] for i in is_idx])
        oos_m = np.vstack([blocks[i] for i in oos_idx])
        is_sh = np.divide(is_m.mean(0), is_m.std(0, ddof=1), out=np.full(k, -1e9), where=is_m.std(0, ddof=1) > 1e-12)
        oos_sh = np.divide(oos_m.mean(0), oos_m.std(0, ddof=1), out=np.full(k, -1e9), where=oos_m.std(0, ddof=1) > 1e-12)
        winner = int(np.argmax(is_sh))
        rank_pct = (np.sum(oos_sh <= oos_sh[winner]) - 0.5) / k
        if rank_pct <= 0.5:
            below += 1
        total += 1
    return float(below / total)


def main():
    syms = build_candidates()
    dfs = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(fetch_daily_taker, s): s for s in syms}
        for fut in concurrent.futures.as_completed(futs):
            s = futs[fut]
            df = fut.result()
            if df is not None and len(df) >= 120:
                dfs[s] = df.set_index("date")

    all_dates = pd.date_range(START_UTC, END_UTC, freq="D", tz="UTC")
    open_df = pd.DataFrame({s: df["open"] for s, df in dfs.items()}).reindex(all_dates)
    close_df = pd.DataFrame({s: df["close"] for s, df in dfs.items()}).reindex(all_dates)
    qv_df = pd.DataFrame({s: df["quote_vol"] for s, df in dfs.items()}).reindex(all_dates)
    tbq_df = pd.DataFrame({s: df["taker_buy_quote"] for s, df in dfs.items()}).reindex(all_dates)
    ret_df = open_df.shift(-1) / open_df - 1.0
    ret_df.iloc[-1] = close_df.iloc[-1] / open_df.iloc[-1] - 1.0
    assert ret_df.index.max() <= END_UTC, "Strict IS boundary violated"
    fund_df = load_funding_daily(list(dfs.keys())).reindex(all_dates)
    sig_t14 = tbq_df.rolling(14, min_periods=14).sum() / qv_df.rolling(14, min_periods=14).sum()

    variants = {
        "TAKER_N40_8L8S_1D_DB45": dict(cadence_days=1, top_k=8, deadband=0.045, vol_target=None),
        "TAKER_N40_8L8S_3D_DB45": dict(cadence_days=3, top_k=8, deadband=0.045, vol_target=None),
        "TAKER_N40_RANK_1D_DB2": dict(cadence_days=1, top_k=None, deadband=0.02, vol_target=None),
        "TAKER_N40_8L8S_1D_VT15": dict(cadence_days=1, top_k=8, deadband=0.045, vol_target=0.15),
    }

    results = {}
    ret_panels = {}
    for cap in CAPITALS:
        cap_key = str(int(cap))
        results[cap_key] = {}
        ret_panels[cap_key] = {}
        for cost in COSTS:
            ck = f"{cost:.2f}"
            results[cap_key][ck] = {}
            cols = {}
            for name, cfg in variants.items():
                m, rser = simulate_physical(
                    sig_t14, open_df, close_df, ret_df, fund_df, qv_df,
                    cost_bps=cost, start_capital=cap, **cfg,
                )
                results[cap_key][ck][name] = m
                cols[name] = rser
            ret_panels[cap_key][ck] = pd.DataFrame(cols)

    # CSCV PBO (4-variant physical family)
    pbo_map = {
        cap_key: {ck: cscv_pbo(ret_panels[cap_key][ck]) for ck in ret_panels[cap_key]}
        for cap_key in ret_panels
    }

    # 20x 7-day block-shuffle placebo on TAKER_N40_8L8S_1D_DB45 ($1,000, 2.00 bps)
    rng = np.random.default_rng(75075)
    n = len(sig_t14)
    block = 7
    n_blocks = n // block
    real_sh = results["1000"]["2.00"]["TAKER_N40_8L8S_1D_DB45"]["sharpe"]
    shufs = []
    for _ in range(20):
        order = rng.permutation(n_blocks)
        idx = np.concatenate([np.arange(b * block, (b + 1) * block) for b in order])
        if len(idx) < n:
            idx = np.concatenate([idx, np.arange(len(idx), n)])
        s_shuf = sig_t14.iloc[idx].copy()
        s_shuf.index = sig_t14.index
        ms, _ = simulate_physical(
            s_shuf, open_df, close_df, ret_df, fund_df, qv_df,
            cost_bps=2.0, start_capital=1000.0, **variants["TAKER_N40_8L8S_1D_DB45"],
        )
        shufs.append(ms["sharpe"])
    placebo_p = (1 + sum(1 for x in shufs if x >= real_sh)) / 21.0

    # Correlations vs S2-D & FCT_8H_HYST_VT18
    qc073 = json.load(open(ROOT / "reports/qc073a_lighter_high_turnover_refinement.json", encoding="utf-8"))
    days_idx = pd.to_datetime(qc073["daily_returns_panel"]["dates"], utc=True)
    panel = qc073["daily_returns_panel"]["netted_or_single"]["1000"]["2.00"]
    s2d = pd.Series(panel["S2D_BASE"], index=days_idx)
    fct = pd.Series(panel["FCT_8H_HYST_VT18"], index=days_idx)
    t_ser = ret_panels["1000"]["2.00"]["TAKER_N40_8L8S_1D_DB45"]
    cdf = pd.DataFrame({"TAKER": t_ser, "S2D": s2d, "FCT": fct}).dropna()
    corr_dict = cdf.corr().round(4).loc["TAKER"].to_dict()
    trio = (cdf["TAKER"] + cdf["S2D"] + cdf["FCT"]) / 3.0
    trio_m = metrics_from_equity((1.0 + trio).cumprod() * 1000.0, trio)

    payload = {
        "study": "QC-075",
        "window_utc": ["2022-05-01", "2025-06-07"],
        "symbols_loaded": len(dfs),
        "funding_loaded": int(fund_df.notna().any().sum()),
        "results": results,
        "cscv_pbo_4var": pbo_map,
        "placebo_primary": {
            "variant": "TAKER_N40_8L8S_1D_DB45",
            "real_sharpe": real_sh,
            "shuf_mean": float(np.mean(shufs)),
            "shuf_max": float(np.max(shufs)),
            "p_value": placebo_p,
        },
        "correlations_vs_existing": corr_dict,
        "trio_equal_weight_exploratory": trio_m,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Append-only to experiments/trials.jsonl with byte-for-byte prefix SHA-256 check
    before_bytes = TRIALS_PATH.stat().st_size
    before_sha = sha256_prefix(TRIALS_PATH, before_bytes)
    before_lines = sum(1 for _ in TRIALS_PATH.open("rb"))
    now_iso = datetime.now(timezone.utc).isoformat()
    new_rows = []
    for cap_key, by_cost in results.items():
        for ck, by_var in by_cost.items():
            for vname, m in by_var.items():
                tag = f"QC075_{vname}_CAP{cap_key}_C{ck}"
                rec = {
                    "trial_id": tag,
                    "study": "QC-075",
                    "timestamp_utc": now_iso,
                    "window": "IS_2022-05-01_to_2025-06-07",
                    "strategy": vname,
                    "capital_usd": float(cap_key),
                    "cost_bps": float(ck),
                    "metrics": m,
                    "source_report": "reports/qc075_taker_n40_study.json",
                    "sha256_tag": hashlib.sha256(tag.encode()).hexdigest()[:16],
                }
                new_rows.append(json.dumps(rec, ensure_ascii=False) + "\n")
    with TRIALS_PATH.open("ab") as f:
        for line in new_rows:
            f.write(line.encode("utf-8"))
    after_sha = sha256_prefix(TRIALS_PATH, before_bytes)
    assert after_sha == before_sha, "Prefix SHA-256 mismatch on trials.jsonl!"
    after_lines = sum(1 for _ in TRIALS_PATH.open("rb"))

    print(f"=== QC-075 PHYSICAL VERIFICATION COMPLETE ({len(dfs)} symbols, IS strictly <= 2025-06-07) ===")
    for cap_key in ("1000", "300"):
        print(f"\n--- Capital ${cap_key} (2.00 bps Lighter | 4.00 bps Stress | 6.50 bps BingX) ---")
        for vname in variants:
            m2 = results[cap_key]["2.00"][vname]
            m4 = results[cap_key]["4.00"][vname]
            m6 = results[cap_key]["6.50"][vname]
            print(
                f"{vname:<24} | CAGR={m2['cagr']*100:+5.1f}% | Sh2={m2['sharpe']:+5.2f} | Sh4={m4['sharpe']:+5.2f} | Sh6.5={m6['sharpe']:+5.2f} | "
                f"DD={m2['max_drawdown']*100:5.2f}% | Cal={m2['calmar']:4.2f} | Y={m2['y1']*100:+.1f}/{m2['y2']*100:+.1f}/{m2['y3']*100:+.1f} | "
                f"blkMin={m2['blocked_min_order']} | halt={m2['halted']}"
            )
    prim = results["1000"]["2.00"]["TAKER_N40_8L8S_1D_DB45"]
    print(f"\nPRIMARY EXACT IS MAXDD : {prim['max_drawdown']!r}")
    print(f"PRIMARY EXACT 1.5x KILL: {prim['max_drawdown'] * 1.5!r}")
    print(f"CSCV PBO ($1000, 2/4/6.5 bps): {pbo_map['1000']}")
    print(f"PLACEBO (20x 7d shuffle): real={real_sh:+.3f}, shuf_mean={np.mean(shufs):+.3f}, shuf_max={np.max(shufs):+.3f}, p={placebo_p:.4f}")
    print(f"CORR vs existing: {corr_dict}")
    print(f"EQ-TRIO (TAKER+S2D+FCT): CAGR={trio_m['cagr']*100:+.1f}%, Sh={trio_m['sharpe']:+.2f}, DD={trio_m['max_drawdown']*100:.2f}%, Cal={trio_m['calmar']:.2f}")
    print(f"trials.jsonl appended: {before_lines} -> {after_lines} (+{len(new_rows)}), prefix SHA-256 verified={after_sha}")


if __name__ == "__main__":
    main()
