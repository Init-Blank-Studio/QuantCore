"""Tests for Log-Odds math, Polymarket polarity rules, OHLCV integrity validator, and DSR."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantcore.analytics.metrics import deflated_sharpe_ratio
from quantcore.data.polymarket_feed import prob_to_logit
from quantcore.data.store import validate_ohlcv
from quantcore.research.polymarket_study import infer_polarity


def test_logit_weights_tail_shocks_more_than_midpoint_shocks() -> None:
    mid_jump = prob_to_logit([0.55])[0] - prob_to_logit([0.50])[0]
    tail_jump = prob_to_logit([0.95])[0] - prob_to_logit([0.90])[0]
    assert prob_to_logit([0.50])[0] == pytest.approx(0.0, abs=1e-12)
    assert tail_jump > mid_jump * 3.0


def test_infer_polarity_rules() -> None:
    assert infer_polarity("Will Bitcoin reach $150,000 by December?") == 1
    assert infer_polarity("Will Bitcoin dip to $45,000 by December?") == -1
    assert infer_polarity("Will there be no change in Fed interest rates?") == -1
    assert infer_polarity("Who will win the Super Bowl?") == 0


def test_deflated_sharpe_penalizes_multiple_testing() -> None:
    rng = np.random.default_rng(7)
    rets = rng.normal(0.0015, 0.015, size=400)
    trials = [0.2, 0.5, 0.8, 1.1, 1.4, 1.7]
    dsr_small_n = deflated_sharpe_ratio(rets, trials, n_trials=5)
    dsr_large_n = deflated_sharpe_ratio(rets, trials, n_trials=500)
    assert dsr_small_n is not None and dsr_large_n is not None
    assert dsr_small_n > dsr_large_n


def test_validate_ohlcv_rejects_corrupted_bars() -> None:
    ts = pd.date_range("2026-01-01", periods=3, freq="4h", tz="UTC")
    bad_df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 99.0, 103.0],  # high < open on row 1!
            "low": [99.0, 98.0, 101.0],
            "close": [100.5, 100.0, 102.5],
            "volume": [10.0, 20.0, 30.0],
        }
    )
    with pytest.raises(ValueError, match="OHLC invariant"):
        validate_ohlcv(bad_df, "4h")
