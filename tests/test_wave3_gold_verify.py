"""Focused causal, cache isolation and real-funding accounting tests for QC-028."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from quantcore.data.store import ParquetStore
from quantcore.research import wave3_gold_verify as gold


ROOT = Path(__file__).resolve().parents[1]
NAMES = (gold.BTC, "ETH/USDT:USDT", "XRP/USDT:USDT", "SOL/USDT:USDT", "LTC/USDT:USDT", "APT/USDT:USDT")


def candle(dates, values):
    return pd.DataFrame({"timestamp": dates, "open": values * 0.999, "high": values * 1.02,
                         "low": values * 0.98, "close": values, "volume": 20_000.0})


def dataset(dates):
    rng = np.random.default_rng(28)
    common = rng.normal(0.001, 0.01, len(dates))
    panel = {
        symbol: candle(dates, (100 + i) * np.exp(np.cumsum(common * (i + 2) / 4 + rng.normal(0, .008, len(dates)))))
        for i, symbol in enumerate(NAMES)
    }
    expected = dates[dates == dates.floor("8h")]
    fees = {s: pd.DataFrame({"timestamp": expected, "funding_rate": i / 10_000})
            for i, s in enumerate(NAMES)}
    return panel, fees


def frozen():
    specs, _ = gold.frozen_specs(ROOT / "configs/universe.yaml")
    return specs[gold.CANDIDATE]


def test_last_complete_bar_and_parquet_cutoff_guard(tmp_path, monkeypatch):
    last = gold.ERA_A.end
    beyond = last + gold.BAR
    sample = candle(pd.DatetimeIndex([last, beyond]), np.array([100.0, 900.0]))
    path = tmp_path / "mixed.parquet"
    sample.to_parquet(path, index=False)
    assert gold._read_bounded(path, gold.ERA_A)["timestamp"].tolist() == [last]

    reader = Mock(return_value=Mock(to_pandas=Mock(return_value=sample)))
    monkeypatch.setattr(gold.pq, "read_table", reader)
    with pytest.raises(ValueError, match="escaped"):
        gold._read_bounded(path, gold.ERA_A)
    assert ("timestamp", "<=", last.to_pydatetime()) in reader.call_args.kwargs["filters"]
    reader.reset_mock()
    with pytest.raises(ValueError, match="cutoff"):
        gold._read_bounded(path, gold.Era("binance", last, last, beyond))
    reader.assert_not_called()


def test_public_pagination_rejects_future_response(monkeypatch):
    end = gold.ERA_A.end
    era = gold.Era("binance", end - gold.BAR, end - gold.BAR, end)
    mock = Mock(return_value=[[(end + pd.Timedelta(days=8)).value // 1_000_000]])
    monkeypatch.setattr(gold, "_request", mock)
    with pytest.raises(ValueError, match="escaped"):
        gold._fetch_window("klines", "BTCUSDT", era, end, stride=14_400_000, stamp=lambda row: row[0])
    assert mock.call_args.args[1]["endTime"] == end.value // 1_000_000


def test_funding_keeps_scheduled_observed_values_only():
    settle = pd.Timestamp("2025-03-01T00:00Z")
    data = pd.DataFrame({
        "timestamp": [settle + pd.Timedelta(milliseconds=200), settle + gold.BAR, settle + 2 * gold.BAR],
        "funding_rate": [0.0011, 0.0022, -0.0033],
    })
    normalized, exclusions = gold._normalize_funding(data)
    assert normalized["timestamp"].tolist() == [settle, settle + 2 * gold.BAR]
    assert normalized["funding_rate"].tolist() == [0.0011, -0.0033]
    assert exclusions == 1


def test_prepare_does_not_replace_present_caches(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    scratch = tmp_path / "scratch"
    old = ParquetStore(repo / "data/binance_hist")
    temp = ParquetStore(scratch)
    symbol = "SOL/USDT:USDT"
    existing = (
        old.ohlcv_path("binance", symbol, "4h"), old.funding_path("binance", symbol),
        old.funding_path(gold.A_FUNDING, symbol), temp.ohlcv_path("binance", symbol, "4h"),
    )
    for path in existing:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"original cache sentinel")
    forbidden = Mock(side_effect=AssertionError("existing cache must not be replaced"))
    monkeypatch.setattr(gold, "_fetch_prices", forbidden)
    monkeypatch.setattr(gold, "_fetch_funding", forbidden)
    gold.prepare(repo, scratch, (symbol,))
    assert all(path.read_bytes() == b"original cache sentinel" for path in existing)
    forbidden.assert_not_called()
    with pytest.raises(ValueError, match="outside"):
        gold.prepare(repo, repo / "data/temp", (symbol,))


def test_neutral_tapes_use_only_available_bars_and_slow_ema_changes_scores():
    dates = pd.date_range("2025-01-01", periods=400, freq=gold.BAR, tz="UTC")
    start, boundary = dates[367], dates[388]
    era = gold.Era("binance", dates[0], start, boundary)
    prices, funding = dataset(dates)
    future_prices = {s: frame.copy() for s, frame in prices.items()}
    future_funding = {s: frame.copy() for s, frame in funding.items()}
    for frame in future_prices.values():
        frame.loc[frame["timestamp"] > boundary, "close"] *= 500
    for frame in future_funding.values():
        frame.loc[frame["timestamp"] >= boundary, "funding_rate"] = -4.0
    initial = gold.neutral_tapes(prices, funding, era, gold.C_MODELS)
    changed = gold.neutral_tapes(future_prices, future_funding, era, gold.C_MODELS)
    for label, strategy in initial.items():
        assert strategy.tape == changed[label].tape
        assert sum(map(abs, strategy.tape[boundary].values())) > 0
        assert max(abs(sum(row.values())) for row in strategy.tape.values()) < 1e-12
    assert initial["S3-C1-15"].tape[boundary] != initial["S3-C1-15-slow"].tape[boundary]
    spec = frozen()
    assert gold.risk_for(spec, "S3-C1-15-slow").rebalance_every_n_bars == 6
    assert gold.risk_for(spec, "S3-A-3pp").rebalance_deadband_weight == 0.03
    assert gold.risk_for(spec, gold.REFERENCE).rebalance_deadband_weight == 0.06


def test_synthetic_real_rate_replay_records_costs_combos_and_exclusions(tmp_path, monkeypatch):
    dates = pd.date_range("2025-01-01", periods=400, freq=gold.BAR, tz="UTC")
    era = gold.Era("binance", dates[0], dates[367], dates[-1])
    repo = tmp_path / "repo"
    scratch = tmp_path / "scratch"
    store = ParquetStore(scratch)
    archive = ParquetStore(repo / "data/binance_hist")
    panel, funding = dataset(dates)
    for name in NAMES:
        store.save_ohlcv("binance", name, "4h", panel[name])
        archive.save_funding(gold.A_FUNDING, name, funding[name])
    spec = frozen()
    core = NAMES[:4]
    stand = gold._standalone(repo, scratch, "A", era, core, NAMES, spec)
    assert len(stand["trial_records"]) == 12
    assert all(row["observed_8h"] and not row["missing_8h"] for row in stand["coverage"].values())
    picked = gold.select_models(stand["standalone"])
    results = gold._portfolio_and_loo(repo, scratch, "A", era, core, NAMES, spec, *picked)
    assert len(results["combinations"]) == 6 and len(results["leave_one_out"]) == len(NAMES)
    records = [*stand["trial_records"], *results["trial_records"]]
    assert len(records) == len({row["config_hash"] for row in records}) == 30
    for row in records:
        metrics = row["metrics"]
        assert metrics["fallback_held_settlements"] == 0
        assert metrics["price_pnl_usd"] + metrics["funding_usd"] - metrics["execution_cost_usd"] == pytest.approx(
            metrics["net_pnl_usd"], abs=1e-6,
        )
    monkeypatch.setattr(gold, "ERA_A", era)
    rules = dict.fromkeys(NAMES, {"step_size": 0.001, "min_amt": 0.001, "min_cost_usd": 2.0})
    monkeypatch.setattr(gold, "public_rules", lambda _: rules)
    physical = gold.physical(repo, scratch, core, NAMES, spec, *picked)
    expected = {gold.REFERENCE, picked[0], *results["combinations"]}
    assert len(physical["trial_records"]) == 32
    assert all(set(models) == expected for models in physical["results"].values())
