"""Risk-adjusted performance metrics, Deflated Sharpe Ratio, and trial registry."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from quantcore.engine.runner import EngineResult


EULER_GAMMA = 0.5772156649015329


def deflated_sharpe_ratio(
    period_returns: np.ndarray,
    trial_annual_sharpes: list[float],
    n_trials: int,
    periods_per_year: float = 365.0,
) -> float | None:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio probability in [0, 1]."""
    r = np.asarray(period_returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 10 or n_trials < 2 or len(trial_annual_sharpes) < 2:
        return None
    sd = float(np.std(r, ddof=0))
    if sd <= 1e-12:
        return None
    mu = float(np.mean(r))
    sr = mu / sd
    z = (r - mu) / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))

    per_period_trials = np.asarray(trial_annual_sharpes, dtype=float) / math.sqrt(periods_per_year)
    disp = float(np.std(per_period_trials, ddof=0))
    if disp <= 1e-12:
        disp = max(abs(sr) * 0.25, 0.01)

    sr0 = disp * (
        (1.0 - EULER_GAMMA) * norm.ppf(1.0 - 1.0 / n_trials)
        + EULER_GAMMA * norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    )
    var_term = 1.0 - skew * sr + ((kurt - 1.0) * sr * sr) / 4.0
    if var_term <= 0:
        return None
    stat = ((sr - sr0) * math.sqrt(n - 1)) / math.sqrt(var_term)
    return float(norm.cdf(stat))


def compute_metrics(result: EngineResult) -> dict[str, Any]:
    """Compute comprehensive performance, drawdown, cost, and shortfall metrics."""
    snaps = result.snapshots
    if snaps.empty or len(snaps) < 2:
        return {"error": "Insufficient snapshots"}

    df = snaps.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp").sort_index()

    # Daily equity curve for standardized annualization across timeframes
    daily_eq = df["equity_usd"].resample("1D").last().dropna()
    daily_rets = daily_eq.pct_change().dropna().to_numpy(dtype=float)

    start_eq = float(df["equity_usd"].iloc[0])
    end_eq = float(df["equity_usd"].iloc[-1])
    total_ret = (end_eq / start_eq) - 1.0
    elapsed_days = max(1.0, (df.index[-1] - df.index[0]).total_seconds() / 86400.0)
    years = elapsed_days / 365.0
    cagr = ((end_eq / start_eq) ** (1.0 / years) - 1.0) if end_eq > 0 and years > 0 else -1.0

    # Max drawdown on full bar resolution (stricter than daily)
    peak = df["equity_usd"].cummax()
    dd_series = (peak - df["equity_usd"]) / peak
    max_dd = float(dd_series.max())

    if len(daily_rets) >= 2 and np.std(daily_rets, ddof=1) > 1e-12:
        ann_vol = float(np.std(daily_rets, ddof=1) * math.sqrt(365.0))
        sharpe = float((np.mean(daily_rets) / np.std(daily_rets, ddof=1)) * math.sqrt(365.0))
        downside = daily_rets[daily_rets < 0]
        down_sd = float(np.std(downside, ddof=1)) if len(downside) >= 2 else float(np.std(daily_rets, ddof=1))
        sortino = float((np.mean(daily_rets) / max(down_sd, 1e-12)) * math.sqrt(365.0))
    else:
        ann_vol = 0.0
        sharpe = 0.0
        sortino = 0.0

    calmar = (cagr / max_dd) if max_dd > 1e-6 else 0.0
    avg_eq = float(df["equity_usd"].mean())
    ann_turnover = (result.ledger.total_turnover_usd / max(avg_eq, 1.0)) / max(years, 1e-6)
    avg_gross = float(df["gross_exposure"].mean())
    halt_frac = float(df["halted"].mean())

    fills = result.ledger.fills
    avg_is_bps = float(np.mean([f.implementation_shortfall_bps for f in fills])) if fills else 0.0

    return {
        "run_id": result.run_id,
        "start_utc": df.index[0].isoformat(),
        "end_utc": df.index[-1].isoformat(),
        "days": round(elapsed_days, 1),
        "initial_equity_usd": round(start_eq, 2),
        "final_equity_usd": round(end_eq, 2),
        "total_return_pct": round(total_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "avg_gross_exposure": round(avg_gross, 3),
        "ann_turnover_x": round(ann_turnover, 2),
        "fills_count": len(fills),
        "total_fees_usd": round(result.ledger.total_fees_usd, 2),
        "total_funding_usd": round(result.ledger.total_funding_usd, 2),
        "avg_impl_shortfall_bps": round(avg_is_bps, 2),
        "halt_pct_bars": round(halt_frac * 100.0, 2),
        "_daily_returns": daily_rets.tolist(),
    }


def configuration_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def oos_trial_summary(
    start_utc: str, end_utc: str, registry_path: Path = Path("experiments/trials.jsonl"),
) -> tuple[dict[str, int], list[float]]:
    counts, sharpes, _ = oos_trial_details(start_utc, end_utc, registry_path)
    return counts, sharpes


def oos_trial_details(
    start_utc: str, end_utc: str, registry_path: Path,
) -> tuple[dict[str, int], list[float], list[str]]:
    """Count distinct configurations in this OOS window, retaining the latest score for each."""
    window = (pd.to_datetime(start_utc, utc=True).date(), pd.to_datetime(end_utc, utc=True).date())
    raw = 0
    distinct = {}
    if registry_path.is_file():
        with registry_path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                entry = json.loads(line)
                metadata, metrics = entry["metadata"], entry["metrics"]
                if metadata.get("split") != "oos":
                    continue
                start = metadata.get("start_utc") or metrics.get("start_utc")
                end = metadata.get("end_utc") or metrics.get("end_utc")
                if start is None or end is None:
                    continue
                trial_window = (pd.to_datetime(start, utc=True).date(), pd.to_datetime(end, utc=True).date())
                if trial_window != window:
                    continue
                raw += 1
                config_hash = entry.get("config_hash")
                identity = ("hash", config_hash) if config_hash else (
                    "legacy", metadata.get("tier_id"), *trial_window,
                    metadata.get("cost_mult"), metrics.get("fills_count"),
                )
                distinct[identity] = metrics.get("sharpe")
    sharpes = [float(score) for score in distinct.values() if score is not None and math.isfinite(score)]
    counts = {"trials_raw": raw, "trials_dedup": len(distinct), "dsr_n_trials": len(sharpes)}
    config_hashes = sorted(identity[1] for identity in distinct if identity[0] == "hash")
    return counts, sharpes, config_hashes


def append_trial_registry(
    metrics: dict[str, Any],
    metadata: dict[str, Any],
    registry_path: Path = Path("experiments/trials.jsonl"),
) -> int:
    """Append-only experiment registry (never deletes or rewrites past trials)."""
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    clean_metrics = {k: v for k, v in metrics.items() if not k.startswith("_")}
    entry = {
        "config_hash": configuration_hash(metadata),
        "logged_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": clean_metrics,
        "metadata": metadata,
    }
    with registry_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    with registry_path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)
