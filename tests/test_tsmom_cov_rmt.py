"""Offline parity and numerical safety tests for the frozen QC-039 P3 core."""

from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantcore.research.wave4_portfolio_opt import CausalCovariance, RMTCore
from quantcore.strategies import tsmom_cov_rmt as rmt
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy


@pytest.fixture
def panel():
    rng = np.random.default_rng(44039)
    stamps = pd.date_range("2022-01-01", periods=440, freq="4h", tz="UTC")
    market = rng.normal(0, .027, len(stamps))
    groups = rng.normal(0, .007, (3, len(stamps)))
    frames = {}
    for i in range(12):
        direction = 1 if i < 9 else -1
        returns = direction * (.004 + market) + groups[i % 3] + rng.normal(0, .008, len(stamps))
        frames[f"COIN{i:02d}"] = pd.DataFrame(
            {"timestamp": stamps, "close": (100 + i) * np.exp(np.cumsum(returns))},
        )
    return stamps, frames


def at(frames, stamp):
    return {symbol: frame.loc[frame["timestamp"].le(stamp)] for symbol, frame in frames.items()}


def reference(frames, stamp):
    return RMTCore(MultiSpeedTSMOMStrategy(), CausalCovariance()).compute_targets(at(frames, stamp), stamp)


def assert_bounded(weights):
    assert all(isinstance(value, float) and math.isfinite(value) for value in weights.values())
    assert max(map(abs, weights.values()), default=0.0) <= .30
    assert math.fsum(map(abs, weights.values())) <= 1.20


@pytest.mark.parametrize("bar", [361, 405, 439])
def test_per_symbol_parity_with_qc039(panel, bar):
    stamps, frames = panel
    stamp = stamps[bar]
    actual = rmt.TsmomCovRmtStrategy().compute_targets(frames, stamp)
    expected = reference(frames, stamp)
    assert set(actual) == set(expected) == set(frames)
    assert sum(value != 0 for value in expected.values()) >= 3
    assert max(abs(actual[symbol] - expected[symbol]) for symbol in expected) < 1e-12
    assert_bounded(actual)


def test_future_truncation_invariant(panel):
    stamps, frames = panel
    stamp = stamps[400]
    modified = {symbol: frame.copy() for symbol, frame in reversed(frames.items())}
    for i, frame in enumerate(modified.values(), start=1):
        future = frame["timestamp"].gt(stamp)
        frame.loc[future, "close"] = np.linspace(-1e100 * i, 1e100 * i, int(future.sum()))
    strategy = rmt.TsmomCovRmtStrategy()
    assert strategy.compute_targets(at(frames, stamp), stamp) == strategy.compute_targets(modified, stamp)


@pytest.mark.parametrize("pattern", ["constant", "nan", "short", "collinear", "single", "overflow"])
def test_degenerate_panels_return_only_finite_bounded_real_weights(panel, pattern):
    stamps, data = panel
    frames = {symbol: frame.copy() for symbol, frame in data.items()}
    if pattern == "constant":
        for frame in frames.values():
            frame["close"] = 100.0
    elif pattern == "nan":
        frames["COIN00"].loc[400:438, "close"] = np.nan
    elif pattern == "short":
        frames["COIN00"] = frames["COIN00"].tail(20)
    elif pattern == "collinear":
        frames = {s: frames["COIN00"].copy() for s in ("COIN00", "COIN01")}
    elif pattern == "single":
        frames = {"COIN00": frames["COIN00"]}
    elif pattern == "overflow":
        frames["COIN00"].loc[425, "close"] = 1e-308
        frames["COIN00"].loc[426, "close"] = 1e308
    weights = rmt.TsmomCovRmtStrategy().compute_targets(frames, stamps[-1])
    assert set(weights) == set(frames)
    assert_bounded(weights)
    if pattern == "constant":
        assert not any(weights.values())
    elif pattern in ("nan", "short", "overflow"):
        assert weights["COIN00"] == 0.0
    else:
        assert any(weights.values())
        assert weights == pytest.approx(reference(frames, stamps[-1]), abs=1e-12, rel=0)


def test_missing_covariance_for_nonzero_signal_fails_flat(panel):
    stamps, frames = panel
    broken = dict(frames)
    broken["COIN00"] = frames["COIN00"].drop(index=430)
    stamp = stamps[-1]
    assert MultiSpeedTSMOMStrategy().compute_targets(broken, stamp)["COIN00"] != 0
    assert rmt.TsmomCovRmtStrategy().compute_targets(broken, stamp) == dict.fromkeys(broken, 0.0)


def test_eigensolver_failure_fails_flat(panel, monkeypatch):
    stamps, frames = panel

    def fail(_):
        raise np.linalg.LinAlgError("Eigenvalues did not converge")

    monkeypatch.setattr(rmt.np.linalg, "eigh", fail)
    assert rmt.TsmomCovRmtStrategy().compute_targets(frames, stamps[-1]) == dict.fromkeys(frames, 0.0)


def test_rmt_differs_from_s2d_without_changing_trend_sign(panel):
    stamps, frames = panel
    stamp = stamps[-1]
    actual = rmt.TsmomCovRmtStrategy().compute_targets(frames, stamp)
    standard = CovVolTargetTSMOMStrategy().compute_targets(frames, stamp)
    assert any(abs(actual[s] - standard[s]) > 1e-4 for s in frames)
    assert all(np.sign(actual[s]) == np.sign(standard[s]) for s in frames)


def test_fingerprint_matches_normalized_strategy_manifest():
    root = Path(rmt.__file__).resolve().parents[1]
    paths = sorted(("strategies/base.py", "strategies/_strategy2_weights.py", "strategies/tsmom_cov_rmt.py",
                    "strategies/trend_vol_target.py", "strategies/tsmom_multispeed.py"))
    hashes = [sha256((root / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths]
    expected = sha256("\n".join(f"{p} {digest}" for p, digest in zip(paths, hashes, strict=True)).encode("ascii"))
    assert rmt.rmt_code_fingerprint() == rmt.rmt_code_fingerprint() == expected.hexdigest()
    assert rmt.TsmomCovRmtStrategy.name == "tsmom_cov_rmt"
    assert rmt.TsmomCovRmtStrategy.backtest_history_bars == CovVolTargetTSMOMStrategy.backtest_history_bars
