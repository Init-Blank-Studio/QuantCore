"""Offline limits, attribution and causal input checks for the integer lot study."""
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from quantcore.research import wave5_lot_aware_opt as q
from quantcore.research.live_readiness_1a import quantize_order
from quantcore.research.small_capital_1a import symbol_min_usd
from quantcore.research.wave3_oi_physical import dynamic_rules


def test_single_coordinate_matches_exhaustive_integer_objective():
    previous = np.array([3])
    target, cov, quantum, minimum, fees = [.241], [[.3]], [.01], [7], [.0012]
    lots, status = q.optimize_lots(target, cov, previous, quantum, minimum, fees)
    candidates = [k for k in range(31) if k == previous[0] or abs(k - previous[0]) >= minimum[0]]
    def loss(k):
        return q.objective(np.array([k * quantum[0]]), target, np.array(cov), previous * quantum, np.array(fees))
    assert lots[0] == min(candidates, key=loss)
    assert status["moves"] >= 1


def test_multiple_assets_respect_step_minimum_caps_and_reduce_objective():
    target = np.array([.30, .30, -.30, -.30, .13])
    previous = np.array([5, 0, -6, 0, 0])
    quantum = np.array([.009, .012, .011, .010, .013])
    minimum = np.array([4, 3, 5, 3, 4])
    fees = np.full(5, .0012)
    a = np.array([[.4, .1, .2, -.1, .2], [.1, .4, .3, -.2, 0]])
    cov = a.T @ a + np.eye(5) * .10
    lots, _ = q.optimize_lots(target, cov, previous, quantum, minimum, fees)
    assert np.issubdtype(lots.dtype, np.integer)
    assert q.feasible(lots, quantum)
    delta = np.abs(lots - previous)
    assert ((delta == 0) | (delta >= minimum)).all()
    assert q.objective(lots * quantum, target, cov, previous * quantum, fees) < q.objective(
        previous * quantum, target, cov, previous * quantum, fees)


def test_dust_transfers_only_to_eligible_same_direction():
    target = np.array([.01, .10, -.20])
    start = np.zeros(3, dtype=int)
    quantum = np.array([.01] * 3)
    minimum = np.array([4] * 3)
    cov = np.eye(3) * .3
    adapted, shifted = q.redistribute(target, start * quantum, quantum, minimum, cov)
    assert adapted.tolist() == pytest.approx([0, .11, -.20])
    assert shifted == pytest.approx(.01)
    lots, explanation = q.optimize_lots(target, cov, start, quantum, minimum, np.zeros(3), concentrate=True)
    assert lots.tolist() == [0, 11, -20]
    assert explanation["transferred"] == pytest.approx(.01)


def test_decimal_lot_units_cross_dynamic_eth_minimum():
    rules = {"step_size": .001, "min_amt": .005, "min_cost_usd": 2.}
    opening = 3393.75
    count = q.minimum_lots(rules, opening)
    dynamic = dynamic_rules(rules, opening)
    threshold = symbol_min_usd(dynamic)
    assert count == 6 and threshold > 18
    assert quantize_order(q.lot_quantity(count, rules), opening, dynamic, threshold)[1] is None
    assert quantize_order(q.lot_quantity(count - 1, rules), opening, dynamic, threshold)[1] is not None


def test_bad_covariance_fails_without_nan_or_inf():
    previous = np.array([0, 4], dtype=int)
    chosen, info = q.optimize_lots([.1, -.2], [[.2, np.inf], [np.inf, .3]], previous,
                                  [.01, .01], [3, 3], [.003, .003])
    assert np.array_equal(chosen, previous)
    assert info["infeasible_start"]


def test_infeasible_opening_drift_reduces_if_order_is_legal():
    outcome, _ = q.optimize_lots([.15], [[.1]], [5], [.1], [1], [.002])
    assert q.feasible(outcome, np.array([.1]))
    stayed, info = q.optimize_lots([.15], [[.1]], [3], [.15], [4], [.002])
    assert stayed.tolist() == [3]
    assert info["infeasible_start"]


def test_same_volatility_cash_control_never_leverages():
    dates = pd.date_range(q.START, periods=6, freq="D")
    original = pd.Series([.01, .02, -.04, .01, .03, -.01], index=dates)
    target = original * .63
    matched, info = q.cash_match(original, target)
    assert info["feasible"] and info["required_risky_fraction"] == pytest.approx(.63)
    pd.testing.assert_series_equal(matched, target)
    unavailable, info = q.cash_match(original, original * 1.01)
    assert unavailable is None and not info["feasible"]


def test_waterfall_reconciles_fractional_returns():
    def case(x):
        return {"segments": {"全期": {"return": x}}, "fees_usd": 4.0, "slippage_usd": 2.0}
    out = q.decompose(case(.30), case(.40), dict(zip(q.DIAGNOSTICS, map(case, (.47, .41, .385)), strict=True)), 300)
    assert out["minimum_order_path_effect"] == pytest.approx(-.06)
    assert out["rounding_path_effect"] == pytest.approx(-.025)
    assert out["actual_fees_and_slippage_effect"] == pytest.approx(-.02)
    assert sum(value for key, value in out.items() if key != "final_physical_net") == pytest.approx(.30)


def test_offline_loader_rejects_future_before_read_and_after_predicate(tmp_path, monkeypatch):
    end = q.LAST + timedelta(hours=4)
    with pytest.raises(ValueError, match="outside the authorized"):
        q.guarded_partition(tmp_path, "perp", "BTC/USDT:USDT", q.LAST, end)
    monkeypatch.setattr(q, "guarded_partition", lambda *args: pd.DataFrame({
        "timestamp": [q.CUTOFF + timedelta(seconds=1)], "open": [100.],
    }))
    with pytest.raises(ValueError):
        q.bounded_inputs(tmp_path, ["BTC/USDT:USDT"])
