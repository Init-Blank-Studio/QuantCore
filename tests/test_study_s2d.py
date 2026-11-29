"""Synthetic checks for QC-017's bounded replay and execution audit."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from quantcore.analytics.metrics import configuration_hash
from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderIntent, VenueCostConfig
from quantcore.data.store import ParquetStore
from quantcore.research import strategy2_bakeoff as bakeoff
from quantcore.research import study_s2d as study
from quantcore.research.live_readiness_1a import _wick_audit
from quantcore.research.tier_comparison import tier_configuration
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy


ROOT = Path(__file__).resolve().parents[1]
BAR = pd.Timedelta(hours=4)
SYMBOLS = ("BTC/USDT:USDT", "ETH/USDT:USDT", "BNB/USDT:USDT")


def candles(index, prices):
    return pd.DataFrame({
        "timestamp": index, "open": prices, "high": prices * 1.02,
        "low": prices * 0.98, "close": prices, "volume": 100.0,
    })


def panel(index):
    t = np.arange(len(index))
    return {
        symbol: candles(index, (100 + 10 * i) * np.exp((0.003 + i * 0.0003) * t + 0.025 * np.sin(t / 5 + i)))
        for i, symbol in enumerate(SYMBOLS)
    }


def frozen_spec():
    return study._registered_config(ROOT / "configs/universe.yaml", ROOT / "configs/research_freeze.yaml")[0]


def test_qc017_parquet_cutoff_rejects_rows_even_if_predicate_is_ignored(tmp_path, monkeypatch):
    start = study.ERA_A.start
    cutoff = study.BINGX_CUTOFF
    leaked = cutoff + pd.Timedelta(seconds=1)
    frame = candles(pd.DatetimeIndex([start, leaked]), np.array([100.0, 999.0]))
    store = ParquetStore(tmp_path)
    symbol = SYMBOLS[0]
    store.save_ohlcv("bingx", symbol, "4h", frame)
    assert bakeoff._bounded_cache(store.ohlcv_path("bingx", symbol, "4h"), study.ERA_A)["timestamp"].tolist() == [start]

    reader = Mock(return_value=Mock(to_pandas=Mock(return_value=frame)))
    monkeypatch.setattr(bakeoff.pq, "read_table", reader)
    with pytest.raises(ValueError, match="observation exceeds the hard cutoff"):
        study._load_era(tmp_path, study.ERA_A, (symbol,))
    assert ("timestamp", "<=", cutoff.to_pydatetime()) in reader.call_args.kwargs["filters"]
    reader.reset_mock()
    with pytest.raises(ValueError, match="request exceeds the hard cutoff"):
        study._load_era(tmp_path, study.Era("bingx", study.ERA_A.warmup, start, leaked), (symbol,))
    reader.assert_not_called()


def test_grid_is_causal_across_all_27_points_and_matches_reference():
    index = pd.date_range("2024-01-01", periods=380, freq=BAR, tz="UTC")
    pivot = index[-6]
    rng = np.random.default_rng(17)
    common = rng.normal(0.009, 0.05, len(index))
    original = {symbol: candles(index, 100 * np.exp(np.cumsum(common + rng.normal(0, 0.01, len(index)))))
                for symbol in SYMBOLS}
    modified = {symbol: frame.copy() for symbol, frame in original.items()}
    for frame in modified.values():
        frame.loc[frame["timestamp"] > pivot, ["open", "high", "low", "close"]] *= 4
    assert len(set(study.GRID)) == 27
    configuration_hashes = set()
    spec = study._study_spec(frozen_spec())
    vectors = set()
    for point in study.GRID:
        model = point.strategy()
        assert model.shrinkage == pytest.approx(1 - point.shrinkage)
        result = model.compute_targets(original, pivot)
        compare = point.strategy().compute_targets(modified, pivot)
        np.testing.assert_array_equal(list(result.values()), list(compare.values()), strict=True)
        assert sum(map(abs, result.values())) <= 1.20 + 1e-12
        assert max(map(abs, result.values())) <= 0.30 + 1e-12
        configuration_hashes.add(configuration_hash(tier_configuration({**spec, "strategy": model})))
        vectors.add(tuple(result.values()))
    assert len(configuration_hashes) == 27
    assert len(vectors) > 1
    expected = CovVolTargetTSMOMStrategy().compute_targets(original, pivot)
    assert expected == study.REFERENCE.strategy().compute_targets(original, pivot)


def test_wick_audit_simultaneously_uses_long_low_short_high_and_counts_liquidation():
    stamp = pd.Timestamp("2023-02-09T00:00Z")
    long, short, _ = SYMBOLS
    market = {
        long: pd.DataFrame({"timestamp": [stamp], "open": [100], "low": [10], "high": [110]}),
        short: pd.DataFrame({"timestamp": [stamp], "open": [100], "low": [90], "high": [250]}),
    }
    snap = SimpleNamespace(timestamp=stamp, positions={long: 1, short: -1}, cash_usd=245, equity_usd=245)
    result = SimpleNamespace(ledger=SimpleNamespace(snapshots=[snap]))
    wick = _wick_audit(result, market, 245)
    assert wick["min_margin_ratio"] == pytest.approx(5 / 260)
    assert wick["worst_intraday_dd_pct"] == pytest.approx(100 * (1 - 5 / 245))
    assert wick["simulated_liquidation_count"] == 1
    combined = study._aggregate_wicks({"A": {"wick": wick}, "B": {"wick": wick}})
    assert combined["simulated_liquidation_count"] == 2 and combined["audited_position_bars"] == 2


def rules():
    return {
        "step_size": 0.1, "min_amt": 0.1, "eff_min_notional_usd": 10, "min_cost_usd": 10, "mid": 100,
        "asks_base": [[101, 0.15], [102, 0.20]], "bids_base": [[99, 0.15], [98, 0.20]],
    }


def test_mode_a_observes_post_rounding_minimum_and_snapshot_depth():
    stamp = pd.Timestamp("2023-02-09T00:00Z")
    symbol = SYMBOLS[0]
    current_rules = {symbol: rules()}
    broker = study.SmallCapitalBroker(VenueCostConfig(), current_rules, dynamic=study.MODE_A.dynamic, use_l2=True)
    ledger = PortfolioLedger(250)

    def order(qty, cid):
        return OrderIntent(
            client_order_id=cid, timestamp=stamp.to_pydatetime(), symbol=symbol, side="buy",
            qty=qty, decision_price=100, reason="test",
        )

    assert broker.submit_order(order(0.19, "step"), ledger, 100) is None
    assert broker.attempts[-1]["reason"] == "strategy_min_after_rounding"
    fill = broker.submit_order(order(0.39, "filled"), ledger, 100)
    assert fill.qty == pytest.approx(0.30) and fill.fill_price == pytest.approx(101.50)
    assert broker.submit_order(order(0.51, "depth"), ledger, 100) is None
    assert broker.attempts[-1]["reason"] == "insufficient_l2_depth"
    assert ledger.position_qty(symbol) == pytest.approx(0.30)


def test_reference_executes_exactly_four_hours_later_with_delay(tmp_path):
    dates = pd.date_range("2024-01-01", periods=375, freq=BAR, tz="UTC")
    market = panel(dates)
    spec = study._study_spec(frozen_spec())
    args = (market, {}, spec, spec["costs"], dates[362], dates[-1], tmp_path)
    regular, _ = study._run(*args, strategy=study.REFERENCE.strategy())
    delayed, _ = study._run(*args, strategy=study.REFERENCE.strategy(), engine_type=study.DelayedEngine)
    assert regular.ledger.fills[0].timestamp == dates[363]
    assert delayed.ledger.fills[0].timestamp == dates[364]


def test_synthetic_era_replays_all_cases_and_builds_report(tmp_path):
    era = study.Era("bingx", pd.Timestamp("2025-01-01T00:00Z"), pd.Timestamp("2025-04-01T00:00Z"),
                    pd.Timestamp("2025-04-04T23:59:59Z"))
    dates = pd.date_range(era.warmup, era.end, freq=BAR)
    settles = pd.date_range(era.warmup, era.end, freq="8h")
    store = ParquetStore(tmp_path)
    for symbol, frame in panel(dates).items():
        store.save_ohlcv("bingx", symbol, "4h", frame)
        store.save_funding("binance_proxy", symbol, pd.DataFrame({"timestamp": settles, "funding_rate": 0.0001}))
    frozen = frozen_spec()
    spec = study._study_spec(frozen)
    actual = study._study_era(
        tmp_path, era, {"Full": (era.start, era.end)}, SYMBOLS, frozen, spec, dict.fromkeys(SYMBOLS, rules()),
    )
    assert len(actual["plateau"]["grid"]) == 27
    assert set(actual["plateau"]["delay"]) == {"taker_1x", "taker_2x"}
    assert actual["wick"]["audited_position_bars"] > 0
    assert len(actual["robustness"]["exclusions"]) == 3
    assert set(actual["small_capital"]["account_cases"]) == {"200", "250", "300"}
    eras = {"A": actual, "B": actual}
    configuration = tier_configuration(spec)
    report = study.render_report({
        "eras": eras, "wick_combined": study._aggregate_wicks(eras),
        "bingx_cutoff_utc": study.BINGX_CUTOFF.isoformat(), "frozen_1a_fingerprint": study.FINGERPRINT,
        "s2d_fingerprint": configuration_hash(configuration), "l2_snapshot_utc": None, "methodology": {},
    })
    for section in ("27-point plateau", "Mode A small-capital", "Full-universe robustness", "2% margin"):
        assert section in report
