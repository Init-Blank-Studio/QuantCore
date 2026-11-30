"""QC-030 offline tests for causal stress variations and the matched-universe tournament."""

import numpy as np
import pandas as pd
import pytest

from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.research import wave3_oi_fullhist as original
from quantcore.research import wave3_oi_stress as qc

BTC = "BTC/USDT:USDT"
ETH = "ETH/USDT:USDT"


def test_delay_matches_previous_timestamp_and_never_backfills_a_gap():
    full = pd.date_range(qc.FULL_START, periods=6, freq="4h")
    times = full.delete(2)
    frame = pd.DataFrame({"open_interest": [100.0, 110.0, 130.0, 140.0, 150.0],
                          "oi_change": [0.1, 0.2, 0.3, 0.4, 0.5],
                          "funding_24h": [-0.0001, 0.0002, 0.0003, -0.0005, 0.0],
                          "basis_z": [1.2, 1.3, -1.5, -2, 2.0]}, index=times)
    delayed = qc.lag_oi(frame)
    assert pd.isna(delayed.loc[full[0], "open_interest"])
    assert delayed.loc[full[1], "open_interest"] == 100
    assert delayed.loc[full[1], "oi_change"] == 0.1
    assert pd.isna(delayed.loc[full[3], "open_interest"])
    assert delayed.loc[full[4], "open_interest"] == 130
    pd.testing.assert_frame_equal(delayed[["funding_24h", "basis_z"]], frame[["funding_24h", "basis_z"]])
    pd.testing.assert_frame_equal(delayed.iloc[:4], qc.lag_oi(frame.iloc[:4]))


def test_original_brake_thresholds_remain_identical_and_other_points_are_causal():
    index = pd.date_range(qc.FULL_START, periods=48, freq="4h")
    oi = np.r_[100 + np.sin(np.arange(42)), [115, 118, 125, np.nan, 129, 215]]
    funding = np.r_[np.zeros(42), [0.005, -0.004, -0.004, 0.004, 0.0, -0.1]]
    frame = pd.DataFrame({"open_interest": oi, "funding_24h": funding}, index=index)
    pd.testing.assert_frame_equal(qc.brake_flags(frame, 2.0, 0.15), original.crowding_flags(frame))
    assert qc.brake_flags(frame, 2.0, 0.15).loc[index[42], "long"]
    assert qc.brake_flags(frame, 2.0, 0.15).loc[index[43], "short"]
    for params in qc.BRAKE_GRID:
        pd.testing.assert_frame_equal(qc.brake_flags(frame, *params).iloc[:45],
                                      qc.brake_flags(frame.iloc[:45], *params))
        assert not qc.brake_flags(frame, *params).loc[index[45]].any()


def test_prepare_hard_rejects_oos_and_last_bar_close():
    outside = pd.Timestamp("2025-06-08T00:00:00Z")
    with pytest.raises(ValueError, match="out-of-window"):
        qc.prepare({"oi": {BTC: pd.DataFrame({"timestamp": [outside]})}}, (BTC,), qc.LAST_BAR)
    inside_open_but_late_close = qc.LAST_BAR + qc.BAR
    inputs = {kind: {BTC: pd.DataFrame({"timestamp": [inside_open_but_late_close]})}
              for kind in ("spot", "perp", "funding", "oi")}
    with pytest.raises(ValueError, match="close boundary"):
        qc.prepare(inputs, (BTC,), qc.LAST_BAR)
    with pytest.raises(ValueError, match="frozen full-history window"):
        qc.guard_replay_window(qc.FULL_START, outside)


def test_score_separates_joint_12_of_12_and_11_of_12_sharpe_threshold():
    ref = {"sharpe": 1.0, "max_drawdown_pct": 10.0, "return_pct": 5.0}

    def delta(sharpe, dd):
        return qc.aligned_delta(ref, {**ref, "sharpe": sharpe, "max_drawdown_pct": dd})

    regimes = {"bear": delta(1.1, 10), "chop": delta(1.0, 9), "bull": delta(0.81, 12.9)}
    loo = {i: delta(1.1, 10) for i in range(12)}
    loo[0] = delta(1.0, 9)
    grid = {i: {"comparison": delta(1.1 if i else 0.9, 10)} for i in range(4)}
    result = qc.summarize_model(regimes, loo, grid, delta(1.05, 11), tuple(regimes), 12)
    assert result["verdict"] == "PASS"
    assert result["loo_joint_passes"] == result["loo_sharpe_improvements"] == 11
    assert result["loo_maxdd_nonworse"] == 12
    assert result["plateau_pass_rate"] == 0.75
    loo[0] = delta(1.0, 10.1)
    assert not qc.summarize_model(regimes, loo, grid, delta(1.05, 11), tuple(regimes), 12)["gates"]["loo"]
    regimes["bull"] = delta(1.1, 13.01)
    assert not qc.summarize_model(regimes, loo, grid, delta(1.05, 11), tuple(regimes), 12)["gates"]["regimes"]


def test_synthetic_real_runner_matches_exclusions_and_preserves_trial_records(tmp_path):
    index = pd.date_range("2021-10-01", periods=595, freq="4h", tz="UTC")
    b = np.arange(len(index))
    symbols = (BTC, ETH)
    sources = {k: {} for k in ("spot", "perp", "funding", "oi")}
    for offset, symbol in enumerate(symbols):
        close = 100 * np.exp(0.0011 * b + (offset + 1) * 0.003 * np.sin(b / 4))
        candle = pd.DataFrame({"timestamp": index, "open": close, "close": close,
                               "high": close * 1.01, "low": close * 0.99,
                               "volume": 100., "quote_volume": 100 * close, "taker_buy_volume": 50.})
        sources["perp"][symbol] = candle
        sources["spot"][symbol] = candle.assign(close=close * (1 + 0.01 * np.sin(b / 12)))
        sources["funding"][symbol] = pd.DataFrame({"timestamp": index[::2], "funding_rate": 0.0002})
        sources["oi"][symbol] = pd.DataFrame({"timestamp": index, "open_interest": 100 + np.sin(b),
                                             "open_interest_quote": 10000 + b, "long_short_ratio": 1.0})
    spec = {"id": "fixture030", "symbols": symbols, "risk": RiskConfig(allow_short=True), "costs": VenueCostConfig()}
    report = qc.study(sources, spec, pd.Timestamp("2022-01-01T00:00Z"), index[-1], tmp_path)
    assert report["verdict"] == "FAIL"  # The fixture covers only one regime.
    assert len(report["trial_records"]) == 44
    for tier, result in report["models"].items():
        assert len(result["plateau"]["blend"]) == 4
        assert len(result["plateau"]["brake"]) == 9
        for symbol in symbols:
            matching = [t for t in report["trial_records"]
                        if t["cost_tier"] == tier and t["excluded_symbol"] == symbol]
            assert len(matching) == 3 and all(symbol not in t["symbols"] for t in matching)
            assert result["leave_one_out"][qc.BLEND][symbol]["baseline"] == (
                result["leave_one_out"][qc.BRAKE][symbol]["baseline"]
            )
    assert "LOO 双过" in qc.render(report)
