"""QC-045 offline spectrum, close-time alignment and execution guard tests."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantcore.core.types import OrderSide, RiskConfig
from quantcore.research import wave5_multiscale_spectrum as study


def test_lo_mackinlay_matches_direct_overlapping_formula():
    returns = np.random.default_rng(42).normal(.001, .01, 200)
    log = np.r_[0, returns.cumsum()]
    k = 12
    got = study.variance_ratios(log, [1, k])
    centered = returns - returns.mean()
    squared = centered**2
    numerator = sum(window.sum()**2 for window in np.lib.stride_tricks.sliding_window_view(centered, k))
    vr = (numerator / (k * (len(returns) - k + 1) * (1 - k / len(returns)))) / returns.var(ddof=1)
    delta = np.array([squared[j:] @ squared[:-j] for j in range(1, k)]) / squared.sum()**2
    z = (vr - 1) / np.sqrt(np.sum((2 * (1 - np.arange(1, k) / k))**2 * delta))
    assert got[k]["vr"] == pytest.approx(vr)
    assert got[k]["z"] == pytest.approx(z)
    assert got[1] == {"vr": 1.0, "z": None, "overlaps": 200}


def test_missing_hour_is_neither_filled_nor_crossed_by_variance_windows():
    first = np.random.default_rng(2).normal(0, .04, 100).cumsum()
    second = np.random.default_rng(8).normal(0, .04, 100).cumsum()
    close = np.r_[first, np.nan, second + 3]
    ratio = study.variance_ratios(close, [4, 60])
    assert ratio[4]["overlaps"] == 2 * (99 - 4 + 1)
    assert ratio[60] == {"vr": None, "z": None, "overlaps": 0}
    assert study.sign_correlations(close, 4)["1"]["pairs"] < len(close) // 4 - 1


def test_signal_cutoff_alignment_and_future_mutation():
    idx = pd.date_range(study.START + study.HOUR, periods=400, freq=study.HOUR)
    rng = np.random.default_rng(7)
    values = np.exp(rng.normal(0, .01, len(idx)).cumsum())
    bars = pd.DataFrame({"timestamp": idx - study.HOUR, "close": values})
    decision = pd.date_range(study.START, periods=100, freq=study.BAR)
    closes = pd.DataFrame({"A": values}, index=idx)
    assert study.hourly_closes({"A": bars}).loc[idx[0], "A"] == values[0]
    assert pd.isna(study.hourly_closes({"A": bars}).loc[idx[-1] + study.HOUR, "A"])
    baseline, _, _ = study.signal_tables(closes, decision)
    cut = decision[50]
    modified = closes.copy()
    modified.loc[modified.index > cut + study.BAR] *= 100
    changed, _, _ = study.signal_tables(modified, decision)
    assert not pd.isna(baseline["6h"].at[cut, "A"])
    pd.testing.assert_frame_equal(baseline["6h"].loc[:cut], changed["6h"].loc[:cut])
    oos = pd.DataFrame({"timestamp": [pd.Timestamp("2025-06-08T00:00Z")], "close": [100.0]})
    with pytest.raises(ValueError, match="authorized grid"):
        study.hourly_closes({"A": oos})


def test_band_reschedule_and_agreement_can_never_flip_positions():
    idx = pd.date_range(study.START, periods=10, freq=study.BAR)
    table = pd.DataFrame({"A": [1., -1, -1, .9, .92, .91, -.8, -.9, -.9, -.9]}, index=idx)
    scheduled = study.reschedule(table, 3, .15)["A"]
    assert scheduled.tolist() == [1, 1, 1, 1, 1, 1, -.8, -.8, -.8, -.8]
    votes = study.agree(np.asarray([[1, 1, 0], [1, -1, 0], [1, -1, 0]]))
    assert votes == pytest.approx([1., 1/3, 0.])
    frozen = np.array([.25, -.30, .10])
    assert np.sign(frozen * (.5 + .5 * votes)).tolist() == [1, -1, 1]


def test_held_reductions_can_bypass_cost_hurdle_and_use_prior_vol(tmp_path):
    stamp = study.START + study.BAR
    volatility = pd.DataFrame({"A": [.01, .5], "B": [.01, .5]},
                              index=pd.DatetimeIndex([stamp - study.BAR, stamp]))
    risk = study.MatchedRisk(RiskConfig(min_order_notional_usd=0, rebalance_deadband_weight=0),
                             tmp_path, volatility, {"A": .002, "B": .002})
    order = risk._build_orders(run_id="qc045", timestamp=stamp.to_pydatetime(),
                               approved={"A": .12, "B": 0.}, current_weights={"B": .10},
                               equity=1000., prices={"A": 100., "B": 100.},
                               min_notional_by_symbol=None, force_flatten=False, reason="test")
    assert [(o.symbol, o.side) for o in order] == [("B", OrderSide.SELL)]


def test_price_gross_marks_ignore_fees_and_handle_reversal():
    fills = [SimpleNamespace(symbol="A", qty=2., side=OrderSide.BUY, decision_price=100.),
             SimpleNamespace(symbol="A", qty=3., side=OrderSide.SELL, decision_price=110.),
             SimpleNamespace(symbol="A", qty=1., side=OrderSide.BUY, decision_price=100.)]
    metric = study.close_price_edge(SimpleNamespace(fills=fills))
    assert metric["closed_trade_events"] == 2
    assert metric["gross_price_pnl_usd"] == 30
    assert metric["gross_edge_bps"] == pytest.approx(30 / 310 * 10_000)
