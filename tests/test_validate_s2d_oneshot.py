"""Synthetic coverage for the QC-019 one-shot seal and preregistered checks."""

from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import ccxt
import numpy as np
import pandas as pd
import pytest

from quantcore.analytics.metrics import configuration_hash
from quantcore.data.store import ParquetStore
from quantcore.ops.state_db import StateDB
from quantcore.research import validate_s2d_oneshot as audit
from quantcore.research.tier_comparison import tier_configuration
from quantcore.research.validate_1a import assert_accounting, assert_no_warmup_fills


ROOT = Path(__file__).resolve().parents[1]
TOP = ("BTC/USDT:USDT", "ETH/USDT:USDT", "BNB/USDT:USDT")
SIDE = ("DOT/USDT:USDT", "ATOM/USDT:USDT", "NEAR/USDT:USDT")


def frozen():
    specs, _ = audit.frozen_specs(ROOT / "configs/universe.yaml")
    return specs[audit.CANDIDATE]


def test_actual_frozen_fingerprint_rejects_parameter_drift():
    spec = audit._study_spec(frozen())
    assert configuration_hash(audit._assert_frozen(spec)) == audit.FINGERPRINT
    spec["strategy"].covariance_bars += 1
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        audit._assert_frozen(spec)


def test_warmup_and_accounting_checks_reject_contamination():
    stamp = pd.Timestamp("2025-06-08T00:00Z")
    assert_no_warmup_fills([SimpleNamespace(timestamp=stamp)], stamp)
    with pytest.raises(AssertionError, match="warmup"):
        assert_no_warmup_fills([SimpleNamespace(timestamp=stamp - timedelta(hours=4))], stamp)
    metrics = {"price_pnl_usd": 12, "funding_usd": -3, "execution_cost_usd": 2, "net_pnl_usd": 7,
               "long_price_pnl_usd": 7, "short_price_pnl_usd": 5}
    assert_accounting(metrics)
    with pytest.raises(AssertionError, match="execution cost"):
        assert_accounting({**metrics, "net_pnl_usd": 8})
    with pytest.raises(AssertionError, match="long and short"):
        assert_accounting({**metrics, "short_price_pnl_usd": 0})


def test_preregistered_gates_at_boundaries():
    top = {
        "taker_1x": {"sharpe": 1, "return_pct": 0, "short_price_pnl_usd": 1,
                     "max_drawdown_pct": 24.9999, "fallback_held_settlements": 0},
        "taker_2x": {"sharpe": 0.0001, "fallback_held_settlements": 0},
    }
    side = {cost: {period: {"sharpe": 0.0001} for period in ("Full", "Bear")} for cost in audit.COST_NAMES}
    benchmarks = {"BTC BH": {"return_pct": -1, "sharpe": 0.9999}, "Top-12 EW": {"return_pct": -2, "sharpe": 0}}
    wick = {"audited_position_bars": 1, "missing_position_bars": 0, "simulated_liquidation_count": 0}

    def check(top, side, benchmarks, wick):
        return {gate: row["status"] for gate, row in audit.score_validation(top, side, benchmarks, wick).items()}

    assert check(top, side, benchmarks, wick) == dict.fromkeys(audit.CRITERIA, "PASS")
    assert check({**top, "taker_2x": {**top["taker_2x"], "fallback_held_settlements": 1}},
                 side, benchmarks, wick)["S1"] == "FAIL"
    assert check(top, side, benchmarks, {**wick, "missing_position_bars": 1})["S2"] == "FAIL"
    assert check(top, side, benchmarks, {**wick, "simulated_liquidation_count": 1})["S2"] == "FAIL"
    same_benchmark = {"BTC BH": {**benchmarks["BTC BH"], "return_pct": 0}, "Top-12 EW": benchmarks["Top-12 EW"]}
    assert check(top, side, same_benchmark, wick)["S3"] == "FAIL"
    broken_top, broken_side = deepcopy((top, side))
    broken_top["taker_2x"]["sharpe"] = 0
    broken_top["taker_1x"]["short_price_pnl_usd"] = 0
    broken_top["taker_1x"]["max_drawdown_pct"] = 25
    broken_side["taker_2x"]["Bear"]["sharpe"] = 0
    assert check(broken_top, broken_side, benchmarks, wick) == dict.fromkeys(audit.CRITERIA, "FAIL")


@pytest.fixture
def offline(tmp_path, monkeypatch):
    start = pd.Timestamp("2025-03-20T00:00Z")
    begin = pd.Timestamp("2025-01-01T00:00Z")
    bear = pd.Timestamp("2025-04-01T00:00Z")
    end = pd.Timestamp("2025-04-08T23:59:59Z")
    for name, value in {"HISTORY_START": begin, "FULL_START": start, "BEAR_START": bear, "END": end}.items():
        monkeypatch.setattr(audit, name, value)
    model = {**frozen(), "symbols": list(TOP)}
    monkeypatch.setattr(audit, "frozen_specs", lambda _: ({audit.CANDIDATE: model}, SIDE))
    monkeypatch.setattr(audit, "FINGERPRINT", configuration_hash(tier_configuration(audit._study_spec(model))))
    forbidden = Mock(side_effect=AssertionError("offline validation opened a network client or a database"))
    monkeypatch.setattr(ccxt, "bingx", forbidden)
    monkeypatch.setattr(ccxt, "binance", forbidden)
    monkeypatch.setattr(StateDB, "__init__", forbidden)

    reports = tmp_path / "reports"
    reports.mkdir()
    rule = {
        "step_size": 0.001, "min_amt": 0.001, "eff_min_notional_usd": 4, "min_cost_usd": 4,
        "mid": 100, "asks_base": [[100.02, 10]], "bids_base": [[99.98, 10]],
    }
    (reports / audit.MICROSTRUCTURE_FILE).write_text(
        json.dumps({"symbols": dict.fromkeys(TOP, rule), "captured_at_utc": "snapshot"}), encoding="utf-8",
    )
    store = ParquetStore(tmp_path / "data")
    times = pd.date_range(begin, end + audit.BAR, freq=audit.BAR)
    settle = pd.date_range(begin, end, freq="8h")
    t = np.arange(len(times))
    for index, symbol in enumerate((*TOP, *SIDE)):
        close = 100 * np.exp((index - 2) * 0.0018 * t + 0.03 * np.sin(t / 9 + index))
        store.save_ohlcv("bingx", symbol, "4h", pd.DataFrame({
            "timestamp": times, "open": close, "high": close * 1.01, "low": close * 0.99,
            "close": close, "volume": 1.0,
        }))
        store.save_funding("bingx", symbol, pd.DataFrame({"timestamp": settle, "funding_rate": 0.0001}))
    registry = tmp_path / "experiments" / "trials.jsonl"
    registry.parent.mkdir()
    registry.write_bytes(b'{"existing": true}\n')
    return tmp_path, reports, forbidden


def test_synthetic_offline_end_to_end_and_single_shot_lock(offline, monkeypatch):
    workspace, reports, forbidden = offline
    first_read = audit._read_window
    lock = reports / audit.LOCK_NAME
    seen = []

    def check_seal(path, first):
        seen.append(json.loads(lock.read_text(encoding="utf-8"))["status"])
        return first_read(path, first)

    monkeypatch.setattr(audit, "_read_window", check_seal)
    report = audit.run_validate_s2d_oneshot(workspace)
    assert set(seen) == {"started"}
    assert set(report["scorecard"]) == {"S1", "S2", "S3", "S4"}
    assert report["top12"]["small_capital_l2"]["initial_capital_usd"] == 300
    assert report["top12"]["wick"]["audited_position_bars"] > 0
    assert report["top12"]["strategies"]["S2-D"]["taker_1x"]["fallback_held_settlements"] == 0
    assert len(report["secondary12"]["leave_one_out"]["runs"]) == len(SIDE)
    assert json.loads((reports / audit.REPORT_FILES[0]).read_text(encoding="utf-8")) == report
    assert (reports / audit.REPORT_FILES[1]).read_text(encoding="utf-8") == audit.render_report(report)
    completed = json.loads(lock.read_text(encoding="utf-8"))
    assert completed["status"] == "completed" and completed["passed"] == report["passed"]
    calls = len(seen)
    with pytest.raises(FileExistsError, match="already opened"):
        audit.run_validate_s2d_oneshot(workspace)
    assert len(seen) == calls
    assert (workspace / "experiments/trials.jsonl").read_bytes() == b'{"existing": true}\n'
    forbidden.assert_not_called()


def test_failed_open_keeps_lock_and_blocks_replay(offline, monkeypatch):
    workspace, reports, _ = offline
    interrupted = Mock(side_effect=RuntimeError("interrupted test"))
    monkeypatch.setattr(audit, "_run_opened", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        audit.run_validate_s2d_oneshot(workspace)
    lock = json.loads((reports / audit.LOCK_NAME).read_text(encoding="utf-8"))
    assert lock["status"] == "failed" and lock["error_type"] == "RuntimeError"
    with pytest.raises(FileExistsError, match="already opened"):
        audit.run_validate_s2d_oneshot(workspace)
    interrupted.assert_called_once()


def test_fingerprint_failure_does_not_open_the_window(offline, monkeypatch):
    workspace, reports, _ = offline
    monkeypatch.setattr(audit, "FINGERPRINT", "unexpected")
    read_window = Mock(side_effect=AssertionError("cache must stay unopened"))
    monkeypatch.setattr(audit, "_read_window", read_window)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        audit.run_validate_s2d_oneshot(workspace)
    assert not (reports / audit.LOCK_NAME).exists()
    read_window.assert_not_called()
