"""Synthetic coverage of QC-015 strategy mechanics and offline audit boundaries."""

from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock

import ccxt
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from quantcore.data.store import ParquetStore
from quantcore.ops import cli
from quantcore.ops.state_db import StateDB
from quantcore.research import strategy2_bakeoff as study
from quantcore.research.validate_1a import assert_accounting
from quantcore.strategies.funding_carry_xsec import SettledFunding
from quantcore.strategies.funding_extreme_contrarian import FundingExtremeContrarianStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy
from quantcore.strategies.vol_squeeze_breakout import VolSqueezeBreakoutStrategy
from quantcore.strategies.xsec_reversal_lowturn import CrossSectionReversalLowTurnStrategy


ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = tuple(f"{base}/USDT:USDT" for base in ("BTC", "ETH", "BNB", "XRP", "ADA", "LTC"))
BAR = pd.Timedelta(hours=4)


def candles(index, close):
    return pd.DataFrame({
        "timestamp": index, "open": close, "high": close * 1.0005, "low": close * 0.9995,
        "close": close, "volume": 100.0,
    })


def market(index):
    t = np.arange(len(index))
    rng = np.random.default_rng(431)
    return {
        symbol: candles(index, 100 * np.exp(np.cumsum(
            0.004 * np.sin(t / 10 + k) + 0.003 * rng.standard_normal(len(index)) + (k - 2) * 0.0002
        )))
        for k, symbol in enumerate(SYMBOLS)
    }


def funding(index):
    return {
        symbol: pd.DataFrame({
            "timestamp": index,
            "funding_rate": 0.0008 * np.sin(np.arange(len(index)) / 11 + k),
        })
        for k, symbol in enumerate(SYMBOLS)
    }


@pytest.mark.parametrize("name", [*study.ORTHOGONAL, study.COVARIANCE])
def test_targets_are_prefix_invariant_and_bounded(name):
    index = pd.date_range("2025-02-01", periods=400, freq=BAR, tz="UTC")
    rates = funding(index[index == index.floor("8h")])
    history = market(index)
    pivot = index[370]
    amended = {symbol: frame.copy() for symbol, frame in history.items()}
    for frame in amended.values():
        frame.loc[frame["timestamp"] > pivot, ["open", "high", "low", "close"]] *= 100
    changed_rates = {symbol: frame.copy() for symbol, frame in rates.items()}
    for frame in changed_rates.values():
        frame.loc[frame["timestamp"] >= pivot, "funding_rate"] = -0.99
    first, second = study._models(rates)[name](), study._models(changed_rates)[name]()
    for stamp in index[360:371]:
        actual = first.compute_targets(history, stamp)
        expected = second.compute_targets(amended, stamp)
        assert actual.keys() == expected.keys()
        np.testing.assert_array_equal(list(actual.values()), list(expected.values()), strict=True)
        assert max(map(abs, actual.values())) <= first.max_weight + 1e-12
        assert sum(map(abs, actual.values())) <= first.max_gross + 1e-12


def test_breakout_enters_under_compression_and_exits_at_midpoint():
    index = pd.date_range("2025-03-01", periods=183, freq=BAR, tz="UTC")
    close = np.r_[100 + 9 * (-1.0) ** np.arange(144), 100 + 0.01 * np.sin(np.arange(37)), 100.5, 99.8]
    symbol = SYMBOLS[0]
    history = {symbol: candles(index, close)}
    model = VolSqueezeBreakoutStrategy()
    assert model.compute_targets(history, index[-3])[symbol] == 0
    assert model.compute_targets(history, index[-2])[symbol] == 0.25
    assert model.compute_targets(history, index[-1])[symbol] == 0


def test_reversal_fades_rank_extremes_and_balances_legs():
    index = pd.date_range("2025-03-01", periods=50, freq=BAR, tz="UTC")
    t = np.arange(len(index))
    drifts = [-0.015, 0.015, 0, 0, 0, 0]
    history = {s: candles(index, 100 * np.exp(drift * t + 0.002 * np.sin(t)))
               for s, drift in zip(SYMBOLS, drifts, strict=True)}
    model = CrossSectionReversalLowTurnStrategy()
    weights = model.compute_targets(history, index[-1])
    assert weights == {symbol: {SYMBOLS[0]: 0.25, SYMBOLS[1]: -0.25}.get(symbol, 0.0) for symbol in SYMBOLS}
    assert model.rebalance_every_n_bars == 18 and model.deadband == 0.06


def test_funding_uses_three_strictly_prior_observations_and_exits_normal_zone():
    index = pd.date_range("2025-03-01", periods=55, freq=BAR, tz="UTC")
    decision = index[48]
    short, long, missing = SYMBOLS[:3]
    old = pd.date_range(decision - pd.Timedelta(hours=24), periods=3, freq="8h")
    timestamps = old.append(pd.date_range(decision, periods=3, freq="8h"))
    rates = {
        short: pd.DataFrame({"timestamp": timestamps, "funding_rate": [0.001] * 3 + [0.0] * 3}),
        long: pd.DataFrame({"timestamp": timestamps, "funding_rate": [-0.001] * 3 + [0.0] * 3}),
        missing: pd.DataFrame({"timestamp": timestamps[1:].insert(0, old[0] + BAR), "funding_rate": 0.001}),
    }
    base = 100 + 0.05 * np.sin(np.arange(len(index)))
    falling, rising = base.copy(), base.copy()
    falling[48], rising[48] = 99.8, 100.2
    history = {short: candles(index, falling), long: candles(index, rising), missing: candles(index, falling)}
    model = FundingExtremeContrarianStrategy(SettledFunding(rates))
    weights = model.compute_targets(history, decision)
    assert weights == {short: -0.25, long: 0.25, missing: 0.0}
    exited = model.compute_targets(history, index[-1])
    assert exited[short] == exited[long] == 0
    assert model.rebalance_every_n_bars == 12


def test_covariance_uses_frozen_signal_and_uniform_shrunk_volatility_scalar(monkeypatch):
    index = pd.date_range("2025-03-01", periods=365, freq=BAR, tz="UTC")
    ts = index[-1]
    history = market(index)
    model = CovVolTargetTSMOMStrategy()
    symbols = sorted(history)[:2]
    raw = {symbols[0]: 0.20, symbols[1]: -0.10}
    base_compute = Mock(return_value=raw)
    monkeypatch.setattr(model.base, "compute_targets", base_compute)
    samples = np.array([
        history[s]["close"].pct_change().iloc[-90:].to_numpy() for s in symbols
    ])
    sample = np.cov(samples, ddof=1)
    adjusted = sample * 0.70 + np.diag(np.diag(sample)) * 0.30
    signal = np.array(list(raw.values()))
    vol = np.sqrt(signal @ adjusted @ signal * 6 * 365)
    scale = min(1.5, 0.25 / vol, 0.30 / abs(signal).max(), 1.2 / abs(signal).sum())
    base_compute.assert_not_called()
    result = model.compute_targets(history, ts)
    base_compute.assert_called_once()
    np.testing.assert_allclose(list(result.values()), signal * scale, rtol=1e-12)


def test_bingx_cache_pushes_down_cutoff_and_rejects_unfiltered_rows(tmp_path, monkeypatch):
    path = tmp_path / "cached.parquet"
    future = study.BINGX_CUTOFF + pd.Timedelta(seconds=1)
    frame = candles(pd.DatetimeIndex([study.ERA_A.start, future]), np.array([100.0, 999.0]))
    frame.to_parquet(path, index=False)
    assert study._bounded_cache(path, study.ERA_A)["timestamp"].tolist() == [study.ERA_A.start]

    reader = Mock(return_value=Mock(to_pandas=Mock(return_value=frame)))
    monkeypatch.setattr(study.pq, "read_table", reader)
    with pytest.raises(ValueError, match="observation exceeds the hard cutoff"):
        study._bounded_cache(path, study.ERA_A)
    assert ("timestamp", "<=", study.BINGX_CUTOFF.to_pydatetime()) in reader.call_args.kwargs["filters"]
    reader.reset_mock()
    with pytest.raises(ValueError, match="request exceeds the hard cutoff"):
        study._bounded_cache(path, study.Era("bingx", study.ERA_A.warmup, study.ERA_A.start, future))
    reader.assert_not_called()


def test_risk_parity_is_causal_and_funds_the_single_active_leg():
    index = pd.date_range("2025-01-01", periods=80, freq="1D", tz="UTC")
    base = np.where(np.arange(len(index)) % 2, 0.02, -0.01)
    returns = pd.DataFrame({"1A": base, "candidate": 0.0}, index=index)
    combined, weights = study.causal_risk_parity(returns)
    assert (weights.iloc[2:]["1A"] == 1).all()
    assert (weights.iloc[2:]["candidate"] == 0).all()
    np.testing.assert_array_equal(combined.iloc[2:], base[2:])
    changed = returns.copy()
    changed.iloc[-5:] += 0.25
    _, new_weights = study.causal_risk_parity(changed)
    pd.testing.assert_frame_equal(weights.iloc[:-4], new_weights.iloc[:-4])
    _, candidate_only = study.causal_risk_parity(returns.rename(columns={"1A": "candidate", "candidate": "1A"}))
    assert (candidate_only.iloc[2:]["candidate"] == 1).all()
    _, flat = study.causal_risk_parity(returns * 0)
    assert (flat.iloc[2:] == 0).all().all()


def test_scorecard_inclusive_and_strict_boundaries():
    def combo():
        return {"combined": {"sharpe": 0.95, "max_drawdown_pct": 8},
                "baseline": {"sharpe": 1.0, "max_drawdown_pct": 9}}

    eras = {
        era: {name: {cost: {"Full": {"sharpe": 0.1, "ann_turnover_x": 90}}
                     for cost in ("taker_1x", "taker_2x")} for name in study.ORTHOGONAL}
        for era in study.BASE_WINDOWS
    }
    diagnostics = {name: {"correlation": {"A": 0.35, "B": -0.9}, "leave_one_out": {"sharpe": 0.01}}
                   for name in study.ORTHOGONAL}
    portfolios = {name: {"A": combo(), "B": combo()} for name in study.ORTHOGONAL}
    row = study.ORTHOGONAL[0]
    assert study.score_candidates(eras, diagnostics, portfolios)[row] == dict.fromkeys(
        ("P1", "P2", "P3", "P4", "passed"), True,
    )
    failures = deepcopy((eras, diagnostics, portfolios))
    bad_eras, bad_diagnostics, bad_portfolios = failures
    bad_eras["B"][row]["taker_2x"]["Full"]["sharpe"] = 0
    bad_diagnostics[row]["correlation"]["B"] = None
    bad_portfolios[row]["A"]["combined"]["sharpe"] = 0.94999
    bad_diagnostics[row]["leave_one_out"]["sharpe"] = 0
    assert study.score_candidates(*failures)[row] == dict.fromkeys(("P1", "P2", "P3", "P4", "passed"), False)


def test_audit_refuses_broken_pnl_identities():
    metrics = {"price_pnl_usd": 7, "funding_usd": -2, "execution_cost_usd": 1,
               "net_pnl_usd": 4, "long_price_pnl_usd": 10, "short_price_pnl_usd": -3}
    assert_accounting(metrics)
    with pytest.raises(AssertionError, match="execution cost"):
        assert_accounting({**metrics, "net_pnl_usd": 5})
    with pytest.raises(AssertionError, match="long and short"):
        assert_accounting({**metrics, "short_price_pnl_usd": -2})


def test_synthetic_two_era_reports_and_append_only_trials(tmp_path, monkeypatch):
    era_a = study.Era("bingx", pd.Timestamp("2025-03-01T00:00Z"), pd.Timestamp("2025-05-01T00:00Z"),
                      study.BINGX_CUTOFF)
    era_b = study.Era("binance", pd.Timestamp("2022-10-01T00:00Z"), pd.Timestamp("2022-12-15T00:00Z"),
                      pd.Timestamp("2023-01-22T23:59:59Z"))
    split = pd.Timestamp("2023-01-01T00:00Z")
    monkeypatch.setattr(study, "ERA_A", era_a)
    monkeypatch.setattr(study, "ERA_B", era_b)
    monkeypatch.setattr(study, "HIST_WINDOWS", {study.BEAR: (era_b.start, split - pd.Timedelta(seconds=1)),
                                               study.CHOP: (split, era_b.end)})
    spec, history_symbols = study._registered_config(ROOT / "configs/universe.yaml",
                                                     ROOT / "configs/research_freeze.yaml")
    assert len(spec["symbols"]) == 12 and len(history_symbols) == 11
    monkeypatch.setattr(study, "_registered_config", lambda *args: ({**spec, "symbols": SYMBOLS}, SYMBOLS))
    forbidden = Mock(side_effect=AssertionError("The research must not open a network client or DB"))
    monkeypatch.setattr(ccxt, "bingx", forbidden)
    monkeypatch.setattr(ccxt, "binance", forbidden)
    monkeypatch.setattr(ccxt, "binanceusdm", forbidden)
    monkeypatch.setattr(StateDB, "__init__", forbidden)

    data = tmp_path / "data"
    for era in (era_a, era_b):
        source = ParquetStore(data if era.venue == "bingx" else data / "binance_hist")
        index = pd.date_range(era.warmup, era.end + BAR, freq=BAR)
        for symbol, frame in market(index).items():
            source.save_ohlcv(era.venue, symbol, "4h", frame)
        rate_index = pd.date_range(era.warmup, era.end, freq="8h")
        funding_source = "binance_proxy" if era.venue == "bingx" else "binance"
        for symbol, rates in funding(rate_index).items():
            source.save_funding(funding_source, symbol, rates.drop(index=rates.index[-9]))

    registry = tmp_path / "experiments/trials.jsonl"
    registry.parent.mkdir()
    registry.write_text('{"existing": true}\n', encoding="utf-8")
    report = study.run_strategy2_bakeoff(tmp_path)
    assert json.loads((tmp_path / "reports/strategy2_bakeoff.json").read_text(encoding="utf-8")) == report
    md = (tmp_path / "reports/strategy2_bakeoff.md").read_text(encoding="utf-8")
    assert all(section in md for section in (study.BEAR, study.CHOP, "P1–P4", "Observed", "covariance upgrade"))
    assert set(report["results"]) == {"A", "B"}
    for key in ("A", "B"):
        result = report["results"][key]
        assert set(result) == set(study.LABELS)
        for costs in result.values():
            assert set(costs) == {"taker_1x", "taker_2x", "maker_reference"}
    assert report["results"]["B"][study.CANDIDATE]["taker_1x"]["Full"]["observed_held_settlements"] > 0
    assert report["results"]["B"][study.CANDIDATE]["taker_1x"]["Full"]["fallback_held_settlements"] > 0
    assert all(set(rows) == {"A", "B", study.CHOP} for rows in report["portfolios"].values())
    for windows in report["portfolios"].values():
        for row in windows.values():
            assert sum(row[key] for key in ("single_leg_days", "both_active_days", "both_inactive_days",
                                            "bootstrap_days")) == row["combined"]["days"]
    registered = [json.loads(line) for line in registry.read_text(encoding="utf-8").splitlines()]
    assert registered[0] == {"existing": True}
    assert len(registered) == 34
    assert {trial["metadata"]["split"] for trial in registered[1:]} == {"is_strategy2_qc015"}
    assert sum(trial["metadata"].get("variant") == "leave_one_out" for trial in registered[1:]) == 3
    forbidden.assert_not_called()


def test_cli_dispatches_offline_study(monkeypatch, tmp_path):
    run = Mock(return_value={"scorecard": {"test": True}})
    monkeypatch.setattr(cli, "run_strategy2_bakeoff", run)
    result = CliRunner().invoke(cli.app, ["strategy2-bakeoff", "--workspace-root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    run.assert_called_once_with(tmp_path)
    assert "strategy2_bakeoff.md" in result.output and "strategy2_bakeoff.json" in result.output
