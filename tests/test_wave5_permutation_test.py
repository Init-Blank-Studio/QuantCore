"""Offline tests for synchronized bar/path invariants and finite-sample p values."""
import numpy as np
import pandas as pd
import pytest

from quantcore.research import wave5_permutation_test as q
from quantcore.strategies.tsmom_cov_rmt import TsmomCovRmtStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy


def tape(n=225, n_assets=12, delayed=True):
    rng = np.random.default_rng(42)
    correlated = rng.normal(0, .009, (n, 1)) + rng.normal(0, .003, (n, n_assets))
    for row in range(1, n):
        correlated[row] += .89 * correlated[row - 1]
    gap = rng.normal(0, .001, (n, n_assets))
    drift = correlated + gap
    log_open = np.log(100 + 50 * np.arange(n_assets))[None, :] + np.cumsum(drift, axis=0) - correlated
    data = np.exp(np.stack([log_open, log_open + np.maximum(correlated, 0) + .002,
                            log_open + np.minimum(correlated, 0) - .002, log_open + correlated], axis=2))
    if delayed:
        data[:79, -1, :] = np.nan
    return data


def order_for(real, seed):
    codec = q.encode_bars(real)
    phases = np.arange(len(real)) % 2 == 0
    order = q.draw_order(len(real), q.make_strata(codec[0], codec[1], phases), np.random.default_rng(seed))
    return codec, phases, order


def test_all_1000_paths_keep_exact_first_last_and_joint_correlation():
    real = tape()
    codec, phases, _ = order_for(real, 55)
    strata = q.make_strata(codec[0], codec[1], phases)
    matrix = q.contemporaneous(real)
    rng = np.random.default_rng(103)
    for _ in range(1000):
        p = q.draw_order(len(real), strata, rng)
        synthetic = q.permute_bars(real, codec, p)
        edge, corr = q.invariant_errors(real, synthetic, codec, matrix)
        assert edge < 1e-9 and corr < 1e-12
        assert np.array_equal(phases[p], phases)
        assert p[0] == 0 and p[79] == 79


def test_geometry_and_gaps_move_with_identical_cross_asset_rows():
    real = tape()
    codec, _, order = order_for(real, 184)
    new = q.permute_bars(real, codec, order)
    _, _, _, gap, rel = q.encode_bars(new)
    np.testing.assert_allclose(rel, codec[4][order], atol=2e-13, rtol=0, equal_nan=True)
    np.testing.assert_allclose(gap, codec[3][order], atol=2e-13, rtol=0, equal_nan=True)
    assert np.array_equal(np.isnan(new), np.isnan(real))


def test_permutation_breaks_temporal_autocorrelation_and_is_reproducible():
    real = tape(840)
    codec, _, order = order_for(real, q.SEED)
    _, _, repeated = order_for(real, q.SEED)
    _, _, other = order_for(real, q.SEED + 1)
    assert np.array_equal(order, repeated)
    assert not np.array_equal(order, other)
    a = q.permute_bars(real, codec, order)
    b = q.permute_bars(real, codec, repeated)
    assert np.array_equal(a, b, equal_nan=True)
    assert q.intrabar_lag(real) > .75
    assert abs(q.intrabar_lag(a)) < .12


def test_conservative_p_value_ties_and_thresholds():
    draws = np.arange(1000)
    assert q.p_value(1000, draws) == 1 / 1001
    assert q.p_value(999, draws) == 2 / 1001
    assert q.p_value(0, draws) == 1
    assert q.grade(9 / 1001) == "STRONG PASS"
    assert q.grade(.01) == "BORDERLINE"
    assert q.grade(.05) == "FAIL"
    with pytest.raises(ValueError):
        q.p_value(0., [np.inf])


def test_frozen_targets_match_independent_classes_and_have_no_future_rows():
    real = tape(490)
    close = real[:, :, 3]
    times = np.array([372, 450, 480])
    stamps = pd.date_range(q.START, periods=len(close), freq=q.BAR)
    trend = q.fast_trend(close, times)
    s2d, rmt = q.fast_covariance(close, times, trend)
    for k, t in enumerate(times):
        history = {}
        for j in range(close.shape[1]):
            valid = np.isfinite(close[:t + 1, j])
            history[f"S{j:02d}"] = pd.DataFrame({"timestamp": stamps[:t + 1][valid],
                                                "close": close[:t + 1, j][valid]})
        for fast, impl in zip((trend, s2d, rmt),
                              (MultiSpeedTSMOMStrategy(), CovVolTargetTSMOMStrategy(), TsmomCovRmtStrategy()),
                              strict=True):
            np.testing.assert_allclose(fast[k], list(impl.compute_targets(history, stamps[t]).values()), atol=1e-12,
                                       rtol=0)
    altered = close.copy()
    altered[451:] *= 80
    np.testing.assert_array_equal(q.fast_trend(close, times[:2]), q.fast_trend(altered, times[:2]))


def test_guard_rejects_future_even_if_reader_returns_it(tmp_path, monkeypatch):
    end = q.LAST + q.BAR
    with pytest.raises(ValueError, match="outside the authorized"):
        q.guarded_partition(tmp_path, "perp", "BTC/USDT:USDT", q.LAST, end)
    monkeypatch.setattr(q, "guarded_partition", lambda *args: pd.DataFrame({
        "timestamp": [q.CUTOFF + pd.Timedelta(seconds=1)], "open": [100.],
    }))
    with pytest.raises(ValueError):
        q.load_bounded(tmp_path, ["BTC/USDT:USDT"])
