"""QC-039 tests for the optimizer, causal risk estimators and strict cutoff."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderSide, RiskConfig
from quantcore.research import wave4_portfolio_opt as study
from quantcore.research.wave4_kelly_frontier import OOS_START, guarded_partition
from quantcore.strategies.base import BaseStrategy


def test_convex_solution_respects_exact_l1_trade_cost_and_constraints():
    result = study.solve_cost_qp([.10], [[.20]], [.05], .02, risk_aversion=2)
    assert result == pytest.approx([.20], abs=2e-6)
    no_trade = study.solve_cost_qp([.021], [[.20]], [.05], .02, risk_aversion=2)
    assert no_trade == pytest.approx([.05], abs=2e-6)
    a = [.3, -.3, .3, -.3, .3, -.3]
    portfolio = study.solve_cost_qp(a, .01 * np.eye(6), np.zeros(6), .001)
    assert np.abs(portfolio).sum() == pytest.approx(1.20, abs=1e-8)
    assert np.max(np.abs(portfolio)) <= .30 + 1e-8
    assert np.sign(portfolio).tolist() == [1, -1, 1, -1, 1, -1]


def test_roll_from_current_holdings_and_immediately_preceding_covariance(monkeypatch, tmp_path):
    at = study.START + 101 * study.BAR
    ledger = PortfolioLedger(1000)
    ledger.apply_fill(client_order_id="test-order", venue_order_id="test-venue",
                      timestamp=(at - study.BAR).to_pydatetime(), symbol="A", side=OrderSide.BUY,
                      qty=2, decision_price=100, fill_price=100, fee_usd=0, reason="test")
    signal = SimpleNamespace(last=(at - study.BAR, ("A",), np.array([[.02]])), penalties={"A": .000614})
    calls = []

    def spy(score, annual, previous, penalty):
        calls.append((score, annual, previous, penalty))
        return np.asarray(previous)

    monkeypatch.setattr(study, "solve_cost_qp", spy)
    risk = RiskConfig(initial_capital_usd=1000, rebalance_every_n_bars=6, rebalance_deadband_weight=0)
    r = study.L1RiskManager(risk, tmp_path, signal)
    r.evaluate(run_id="offline", timestamp=at.to_pydatetime(), raw_targets={"A": .28},
               ledger=ledger, prices={"A": 110})
    score, annual, prev, penalty = calls[0]
    assert score == [.28]
    assert annual == pytest.approx(np.array([[.02 * study.BARS_PER_YEAR]]))
    assert prev == pytest.approx([220 / 1020])
    assert penalty == [.000614]
    signal.last = (at, ("A",), np.array([[.02]]))
    with pytest.raises(ValueError, match="immediately preceding"):
        study.L1RiskManager(risk, tmp_path, signal).evaluate(
            run_id="offline", timestamp=at.to_pydatetime(), raw_targets={"A": .28},
            ledger=ledger, prices={"A": 110},
        )


def test_hrp_allocates_budget_applies_frozen_directions_and_is_causal():
    assert study.cluster_hrp(np.diag([.01, .04])) == pytest.approx([.80, .20])
    weights = study.cluster_hrp(np.eye(4))
    assert weights == pytest.approx(np.full(4, .25)) and weights.sum() == pytest.approx(1)

    class FixedTargets(BaseStrategy):
        def compute_targets(self, history, bar_ts):
            return {"A": .20, "B": -.10, "C": 0.0}

    dates = pd.date_range(study.START, periods=120, freq=study.BAR)
    rng = np.random.default_rng(42)
    history = {s: pd.DataFrame({"close": np.exp(rng.normal(0, .015, len(dates)).cumsum())},
                              index=dates) for s in ("A", "B", "C")}
    cut = dates[100]
    truncated = {s: f.loc[:cut] for s, f in history.items()}
    w = study.HRPTargets(FixedTargets(), study.CausalCovariance()).compute_targets(history, cut)
    strict = study.HRPTargets(FixedTargets(), study.CausalCovariance()).compute_targets(truncated, cut)
    assert w == pytest.approx(strict, abs=1e-15)
    assert w["A"] > 0 > w["B"] and w["C"] == 0
    assert max(map(abs, w.values())) <= study.MAX_WEIGHT + 1e-12
    assert sum(map(abs, w.values())) <= study.MAX_GROSS + 1e-12


def test_rmt_preserves_psd_and_removes_small_noise_bands():
    noise = np.array([[1., .1, -.02], [.1, 1., .05], [-.02, .05, 1.]])
    cleaned = study.denoise_correlation(noise, 90)
    assert cleaned == pytest.approx(np.eye(3), abs=1e-12)
    factor = .72 * np.ones((5, 5)) + .28 * np.eye(5)
    after = study.denoise_correlation(factor, 90)
    assert np.linalg.eigvalsh(after).min() > 0
    assert np.diag(after) == pytest.approx(np.ones(5))
    assert after == pytest.approx(factor, abs=1e-12)


def test_paired_10_of_12_and_complete_physical_wicks_are_required():
    full = {"sharpe_delta": .05, "drawdown_delta": 0}
    bad = {"sharpe_delta": .10, "drawdown_delta": .01}
    pairs = {str(n): full for n in range(12)}
    pairs.update({"1": bad, "2": bad})
    good_wick = {"simulated_liquidation_count": 0, "missing_position_bars": 0, "audited_position_bars": 5}
    assert all(study.pass_gates(full, pairs, full, [good_wick, good_wick]).values())
    pairs["3"] = bad
    rejected = study.pass_gates(full, pairs, bad, [good_wick, {**good_wick, "simulated_liquidation_count": 1}])
    assert not rejected["loo_joint_ge_10_of_12"]
    assert not rejected["physical_2x_joint_improvement"]
    assert not rejected["physical_zero_liquidation_and_complete"]


def test_frozen_market_cutoff_guard_before_touching_data(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A post-cutoff read reached parquet")
    monkeypatch.setattr(study.pd, "read_parquet", forbidden)
    for end in (study.LAST + study.BAR, OOS_START):
        with pytest.raises(ValueError, match="authorized sample"):
            guarded_partition(tmp_path, "perp", "BTC/USDT:USDT", study.START, end)
