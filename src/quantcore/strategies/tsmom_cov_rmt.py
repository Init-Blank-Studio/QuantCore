"""Frozen QC-039 P3: multi-speed trend with MP covariance denoising."""

from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import pandas as pd

from quantcore.strategies._strategy2_weights import causal_frame, recent_bars
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy

RMT_TIER = "tsmom_cov_rmt"
_EPS = 1e-10
_BARS_PER_YEAR = 6 * 365


def rmt_code_fingerprint() -> str:
    """Hash the normalized source manifest used by the frozen strategy."""
    root = Path(__file__).resolve().parents[1]
    paths = (
        "strategies/_strategy2_weights.py",
        "strategies/base.py",
        "strategies/trend_vol_target.py",
        "strategies/tsmom_cov_rmt.py",
        "strategies/tsmom_multispeed.py",
    )
    manifest = []
    for path in paths:
        source = (root / path).read_bytes().replace(b"\r\n", b"\n")
        manifest.append(f"{path} {sha256(source).hexdigest()}")
    return sha256("\n".join(manifest).encode("ascii")).hexdigest()


def _denoise_correlation(correlation: np.ndarray, observations: int) -> np.ndarray:
    eigenvalues, vectors = np.linalg.eigh(correlation)
    upper = (1 + np.sqrt(len(correlation) / observations)) ** 2
    noise = eigenvalues <= upper
    if noise.any():
        eigenvalues[noise] = eigenvalues[noise].mean()
    estimate = (vectors * np.maximum(eigenvalues, _EPS)) @ vectors.T
    sigma = np.sqrt(np.diag(estimate))
    normalized = estimate / np.outer(sigma, sigma)
    return (normalized + normalized.T) * 0.5


class TsmomCovRmtStrategy(BaseStrategy):
    """Apply P3 portfolio scaling to the unchanged multi-speed trend signal."""

    name = RMT_TIER
    covariance_bars = 90
    target_portfolio_ann_vol = 0.25
    max_scale = 1.50
    max_weight = 0.30
    max_gross = 1.20
    backtest_history_bars = MultiSpeedTSMOMStrategy.backtest_history_bars

    def __init__(self) -> None:
        self.base = MultiSpeedTSMOMStrategy()

    def compute_targets(self, history, bar_ts: pd.Timestamp) -> dict[str, float]:
        causal = {symbol: causal_frame(frame, bar_ts) for symbol, frame in history.items()}
        # An extreme input must not turn a divide-by-zero or overflow into an order.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            raw = self.base.compute_targets(causal, bar_ts)
            flat = dict.fromkeys(raw, 0.0)
            if not all(math.isfinite(weight) for weight in raw.values()):
                return flat

            rows = {}
            for symbol in sorted(causal):
                bars = recent_bars(causal[symbol], bar_ts, self.covariance_bars + 1, "close")
                if bars is None:
                    continue
                close, = bars
                if not np.isfinite(close).all() or (close <= 0.0).any():
                    continue
                series = close[1:] / close[:-1] - 1
                if np.isfinite(series).all():
                    sigma = series.std()
                    if math.isfinite(sigma) and sigma > _EPS:
                        rows[symbol] = series

            # QC-039 fails flat if a live trend weight has no valid covariance row.
            if not rows or any(abs(weight) > _EPS and symbol not in rows for symbol, weight in raw.items()):
                return flat

            covariance = np.atleast_2d(np.cov(list(rows.values()), ddof=1))
            sigma = np.sqrt(np.diag(covariance))
            if not np.isfinite(covariance).all() or not (sigma > 0).all():
                return flat
            sigmas = np.outer(sigma, sigma)
            correlation = covariance / sigmas
            if not np.isfinite(correlation).all():
                return flat
            try:
                estimate = _denoise_correlation(correlation, self.covariance_bars) * sigmas
            except np.linalg.LinAlgError:
                return flat
            if not np.isfinite(estimate).all():
                return flat

            weights = np.array([raw.get(symbol, 0.0) for symbol in rows], dtype=float)
            gross = np.abs(weights).sum()
            if gross > _EPS:
                variance = float(weights @ estimate @ weights)
                if not math.isfinite(variance):
                    return flat
                projected = np.sqrt(max(0.0, variance) * _BARS_PER_YEAR)
                if not math.isfinite(projected):
                    return flat
                scale = min(self.max_scale, self.max_weight / np.abs(weights).max(), self.max_gross / gross)
                if projected > _EPS:
                    scale = min(scale, self.target_portfolio_ann_vol / projected)
                weights *= scale

        if not all(math.isfinite(weight) for weight in weights):
            return flat
        # Apply the hard limits after scaling to absorb floating-point rounding.
        bounded = np.clip(weights, -self.max_weight, self.max_weight).tolist()
        magnitudes = list(map(abs, bounded))
        gross = max(sum(magnitudes), math.fsum(magnitudes))
        if gross > self.max_gross:
            correction = math.nextafter(self.max_gross / gross, 0.0)
            bounded = [weight * correction for weight in bounded]
        return flat | dict(zip(rows, bounded, strict=True))
