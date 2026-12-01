"""QC-036 offline statistical, risk direction and cutoff regressions."""

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from quantcore.research import wave4_pbo_risk_math as study
from quantcore.research.wave4_kelly_frontier import OOS_START, guarded_partition
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy


class FixedDirections(BaseStrategy):
    def compute_targets(self, history, bar_ts):
        return {"A": 0.4, "B": -0.3}


def test_exact_cscv_matches_direct_sharpe_ranks_and_degradation():
    rng = np.random.default_rng(42)
    values = rng.normal(size=(107, 5))
    values[:, 1] += .2
    partition = np.array_split(values, 4)
    bad, train_values, test_values = [], [], []
    for train in combinations(range(4), 2):
        test = [n for n in range(4) if n not in train]
        inside, outside = (np.concatenate([partition[i] for i in ids]) for ids in (train, test))

        def annual_sharpe(data):
            return np.sqrt(365) * data.mean(axis=0) / data.std(axis=0)

        ins, outs = annual_sharpe(inside), annual_sharpe(outside)
        best = ins.argmax()
        rank = rankdata(outs)[best] / (values.shape[1] + 1)
        bad.append(rank <= .5)
        train_values.append(ins[best])
        test_values.append(outs[best])
    scored = study.exact_cscv(values, blocks=4)
    assert scored["pbo"] == np.mean(bad)
    assert scored["splits"] == comb(4, 2)
    assert scored["oos_on_is_sharpe_slope"] == pytest.approx(np.polyfit(train_values, test_values, 1)[0])


def test_default_enumerates_12870_and_accounts_for_ties():
    x = np.tile([-.005, .006, -.007, .01], 16)
    matrix = np.column_stack((x, x, x))
    actual = study.exact_cscv(matrix)
    assert actual["splits"] == 12_870
    assert actual["median_logit_per_split"] == 0
    assert actual["pbo"] == 1
    assert actual["oos_on_is_sharpe_slope"] is None
    with pytest.raises(ValueError, match="finite aligned matrix"):
        study.exact_cscv(np.array([[np.nan, 0.0]] * 80))


def test_ewma_recent_crash_updates_faster_and_keeps_covariance_psd():
    returns = np.zeros((2, 90))
    returns[:, -2:] = [[-.12, -.18], [-.10, -.21]]
    v = np.ones(2)
    estimate = [study.risk_covariance(returns, method, v)
                for method in (study.BASE, "M1_EWMA54", "M1_EWMA36")]
    assert estimate[0][0, 1] < estimate[1][0, 1] < estimate[2][0, 1]
    assert all(np.linalg.eigvalsh(matrix).min() >= -1e-14 for matrix in estimate)


def test_downside_is_direction_aware_and_ignores_favorable_bars():
    signs = np.array([1., -1.])
    returns = np.array([[.2, -.1, .2, -.15], [-.4, .3, -.1, .2]])
    expected_risk = np.array([[0, -.1, 0, -.15], [0, .3, 0, .2]])
    result = study.risk_covariance(returns, "M2_DOWN", signs)
    assert result == pytest.approx(expected_risk @ expected_risk.T / 4)
    favorable_only = np.array([[.2, .8], [-.2, -.1]])
    assert not study.risk_covariance(favorable_only, "M2_DOWN", signs).any()


def test_frozen_covariance_matches_production_and_throttle_preserves_signs():
    dates = pd.date_range(study.START, periods=120, freq=study.BAR)
    rng = np.random.default_rng(420)
    frames = {s: pd.DataFrame({"close": np.exp(rng.normal(0, .04, len(dates)).cumsum())},
                              index=dates) for s in ("A", "B")}
    frozen = CovVolTargetTSMOMStrategy()
    frozen.base = FixedDirections()
    reproduced = study.CovarianceExperiment(FixedDirections(), study.BASE)
    date = dates[100]
    expected = frozen.compute_targets(frames, date)
    assert reproduced.compute_targets(frames, date) == pytest.approx(expected, abs=1e-15)
    throttle = study.ThrottledTargets(reproduced, {date: True})
    result = throttle.compute_targets(frames, date)
    assert result == pytest.approx({k: w * .75 for k, w in expected.items()})
    assert result["A"] > 0 and result["B"] < 0


def test_correlation_trigger_is_strictly_prior_and_requires_history():
    rng = np.random.default_rng(15)
    dates = pd.date_range(study.START, periods=300, freq=study.BAR)
    normal = rng.normal(0, .015, size=(len(dates), 3))
    normal[200:] = normal[200:, :1]
    panel = pd.DataFrame(np.exp(normal.cumsum(axis=0)), index=dates)
    flags = study.correlation_throttle(panel, 30, 60)
    cut = dates[248]
    assert not flags.iloc[:90].any()
    assert flags.loc[dates[205]:cut].any()
    pd.testing.assert_series_equal(flags.loc[:cut], study.correlation_throttle(panel.loc[:cut], 30, 60))


def test_gate_requires_paired_loo_and_frozen_market_cutoff(tmp_path, monkeypatch):
    positive = {"sharpe_delta": .06, "max_drawdown_delta": -.01}
    worse_dd = {"sharpe_delta": .2, "max_drawdown_delta": .02}
    pairs = {str(n): positive for n in range(12)}
    assert study.gate(positive, pairs)
    pairs["0"] = worse_dd
    assert study.gate(positive, pairs)
    pairs["1"] = worse_dd
    assert not study.gate(positive, pairs)
    assert not study.gate(worse_dd, {str(n): positive for n in range(12)})

    def should_not_read(*args, **kwargs):
        pytest.fail("post-cutoff read")

    monkeypatch.setattr(study.pd, "read_parquet", should_not_read)
    with pytest.raises(ValueError, match="authorized sample"):
        guarded_partition(tmp_path, "perp", "BTC/USDT:USDT", study.START, OOS_START)
