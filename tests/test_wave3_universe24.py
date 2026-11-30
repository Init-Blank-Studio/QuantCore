"""QC-026 synthetic causal, execution and bounded-data contracts."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from quantcore.data.store import ParquetStore
from quantcore.research import wave3_universe24 as wave
from quantcore.strategies.base import BaseStrategy


ROOT = Path(__file__).resolve().parents[1]
NAMES = (wave.BTC, "ETH/USDT:USDT", "XRP/USDT:USDT", "ADA/USDT:USDT", "LINK/USDT:USDT", "APT/USDT:USDT")


def market(dates, prices):
    return pd.DataFrame({
        "timestamp": dates, "open": prices * 0.999, "high": prices * 1.01,
        "low": prices * 0.99, "close": prices, "volume": 10_000.0,
    })


def sample(days):
    rng = np.random.default_rng(26)
    shared = rng.normal(0.001, 0.009, len(days))
    return {
        name: market(days, (100 + j) * np.exp(np.cumsum(shared * (j + 2) / 4 + rng.normal(0, .008, len(days)))))
        for j, name in enumerate(NAMES)
    }


def rates(dates):
    dates = dates[dates == dates.floor("8h")]
    return {name: pd.DataFrame({"timestamp": dates, "funding_rate": j * 0.0001})
            for j, name in enumerate(NAMES)}


def frozen():
    specs, _ = wave.frozen_specs(ROOT / "configs/universe.yaml")
    return specs[wave.CANDIDATE]


def test_cutoff_pushes_down_and_checks_even_if_reader_returns_future(tmp_path, monkeypatch):
    path = tmp_path / "mixed.parquet"
    before = wave.ERA_A.start
    after = wave.CUTOFF + pd.Timedelta(days=8)
    frame = market(pd.DatetimeIndex([before, after]), np.array([100.0, 900.0]))
    frame.to_parquet(path, index=False)
    assert wave.read_bounded(path, wave.ERA_A)["timestamp"].tolist() == [before]
    reader = Mock(return_value=Mock(to_pandas=Mock(return_value=frame)))
    monkeypatch.setattr(wave.pq, "read_table", reader)
    with pytest.raises(ValueError, match="escaped the cutoff"):
        wave.read_bounded(path, wave.ERA_A)
    assert ("timestamp", "<=", wave.CUTOFF.to_pydatetime()) in reader.call_args.kwargs["filters"]
    reader.reset_mock()
    for era in (wave.Era("bingx", before, before, after),
                wave.Era("binance", wave.ERA_B.warmup, wave.ERA_B.start, wave.CUTOFF)):
        with pytest.raises(ValueError, match="outside the sample-in cutoff"):
            wave.read_bounded(path, era)
    reader.assert_not_called()


@pytest.mark.parametrize("kind", [1, 2])
def test_neutral_targets_and_future_prices_and_funding_do_not_change_prefix(kind):
    days = pd.date_range("2025-01-01", periods=390, freq=wave.BAR, tz="UTC")
    cutoff = days[-8]
    data, fees = sample(days), rates(days)
    spoiled = {key: frame.copy() for key, frame in data.items()}
    spoiled_rates = {key: frame.copy() for key, frame in fees.items()}
    for frame in spoiled.values():
        frame.loc[frame["timestamp"] > cutoff, ["open", "high", "low", "close"]] *= 7
    for frame in spoiled_rates.values():
        frame.loc[frame["timestamp"] >= cutoff, "funding_rate"] = 9.0
    baseline = wave.NeutralFactor(kind, 0.20, fees)
    altered = wave.NeutralFactor(kind, 0.20, spoiled_rates)
    for ts in days[-14:-7]:
        weights = baseline.compute_targets(data, ts)
        alternative = altered.compute_targets(spoiled, ts)
        assert tuple(weights) == tuple(alternative)
        np.testing.assert_array_equal(list(weights.values()), list(alternative.values()))
        assert 0 < sum(map(abs, weights.values())) <= 1.20 + 1e-12
        assert max(map(abs, weights.values())) <= 0.30 + 1e-12
        assert abs(sum(weights.values())) < 1e-12
        if kind == 2:
            beta = baseline.last_diagnostics["estimated_beta_by_symbol"]
            assert abs(sum(weights[name] * beta[name] for name in weights)) < 1e-12


def test_dynamic_listing_requires_lookback_without_poisoning_older_names():
    days = pd.date_range("2025-01-01", periods=420, freq=wave.BAR, tz="UTC")
    data = sample(days)
    late = NAMES[-1]
    data[late] = data[late].iloc[30:]
    trend = wave.DynamicCovariance(NAMES)
    assert late not in trend.compute_targets(data, days[390])
    old = trend.compute_targets(data, days[391])
    assert late in old and all(np.isfinite(list(old.values())))
    copy = {name: frame.copy() for name, frame in data.items()}
    for frame in copy.values():
        frame.loc[frame["timestamp"] > days[391], "close"] *= 50
    np.testing.assert_array_equal(list(old.values()), list(trend.compute_targets(copy, days[391]).values()))
    cross = wave.NeutralFactor(2, 0.15, {})
    assert late not in cross.compute_targets(data, days[119])
    assert late in cross.compute_targets(data, days[120])


def test_additional_exchange_band_reduces_turnover_using_shared_engine(tmp_path):
    dates = pd.date_range("2025-01-01", periods=24, freq=wave.BAR, tz="UTC")
    era = wave.Era("bingx", dates[0], dates[0], dates[-1])
    prices = {wave.BTC: market(dates, np.full(len(dates), 100.0))}
    spec = frozen()
    risk = spec["risk"].model_copy(update={"rebalance_every_n_bars": 1})
    costs = spec["costs"].model_copy(update={"taker_fee": 0, "slippage_bps": 0})

    class Oscillate(BaseStrategy):
        def compute_targets(self, history, bar_ts):
            return {wave.BTC: 0.07 if dates.get_loc(bar_ts) % 2 == 0 else 0.14}

    output = {}
    for label in ("S3-A0", *wave.BANDS):
        _, eval_run = wave.replay(prices, {}, spec, era, tmp_path, Oscillate(), wave.risk_config(risk, label), costs)
        output[label] = eval_run.summary(era.start, era.end)["ann_turnover_x"]
    assert all(output[label] < output["S3-A0"] for label in wave.BANDS)


def test_local_synthetic_grid_generates_trials_and_physical_cases(tmp_path):
    dates = pd.date_range("2025-01-01", periods=390, freq=wave.BAR, tz="UTC")
    era = wave.Era("bingx", dates[0], dates[363], dates[-1])
    store = ParquetStore(tmp_path)
    for name, frame in sample(dates).items():
        store.save_ohlcv("bingx", name, "4h", frame)
    for name, frame in rates(dates).items():
        store.save_funding("bingx", name, frame)
    steps = dict.fromkeys(NAMES, {"step_size": 0.001, "min_amt": 0.001, "min_cost_usd": 2.0})
    result = wave._run_era("A", era, NAMES[:4], NAMES, frozen(), tmp_path, steps)
    assert set(result["standalone"]) == set(wave.CONFIGS)
    assert len(result["combinations"]) == 8
    assert len(result["trial_records"]) == 44
    assert len({row["config_hash"] for row in result["trial_records"]}) == 44
    assert set(result["physical"]["results"]) == {"300", "1000", "3000"}
    assert all(row["metadata"]["end_utc"] == dates[-1].isoformat() for row in result["trial_records"])
    card = wave.score({"A": result, "B": result})
    full = wave.render({"cutoff_utc": wave.CUTOFF.isoformat(), "methodology": {}, "eras": {"A": result}, "scorecard": card})
    assert all(section in full for section in ("Data coverage", "Single-account netted", "Mode A", "PASS / FAIL"))
