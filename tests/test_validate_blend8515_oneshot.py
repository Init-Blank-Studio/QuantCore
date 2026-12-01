"""Synthetic-only tests for QC-032; they never read real exam data or open its lock."""

import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.research import validate_blend8515_oneshot as qc
from quantcore.research.wave3_oi_basis import feature_frame

ROOT = Path(__file__).resolve().parents[1]
BTC, ETH = "BTC/USDT:USDT", "ETH/USDT:USDT"


def test_exclusive_lock_refuses_all_replays(tmp_path):
    lock = tmp_path / qc.LOCK_REL
    lock.parent.mkdir()
    qc.one_shot_claim(lock, {"frozen_strategy_sha256": "fixture", "actual_start_utc": qc.EXAM_START.isoformat()})
    initial = json.loads(lock.read_text(encoding="utf-8"))
    assert initial["status"] == "RUNNING"
    with pytest.raises(FileExistsError, match="already opened"):
        qc.run_exam(tmp_path, None)
    with pytest.raises(FileExistsError):
        qc.one_shot_claim(lock, {"frozen_strategy_sha256": "new"})
    qc.one_shot_finish(lock, "COMPLETE")
    final = json.loads(lock.read_text(encoding="utf-8"))
    assert final["status"] == "COMPLETE" and final["frozen_strategy_sha256"] == "fixture"
    assert final["started_utc"] == initial["started_utc"] and final["finished_utc"]
    with pytest.raises(FileExistsError):
        qc.run_exam(tmp_path, None)


def test_strategy_fingerprint_stability_and_change_detection(tmp_path):
    # The QC-032 result is sealed against its historical code. The running
    # engine and risk manager have since received the QC-043 safety fixes.
    frozen_commit = "551aceea740ae4a3d83b0a1251249508757ef34b"
    for name in qc.FROZEN_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(subprocess.check_output(["git", "cat-file", "blob", f"{frozen_commit}:{name}"], cwd=ROOT))
    actual, sources = qc.fingerprint(tmp_path)
    assert actual == qc.PINNED_FROZEN_SHA256
    assert len(sources) == 20

    safety_fix = "src/quantcore/risk/manager.py"
    (tmp_path / safety_fix).write_bytes((ROOT / safety_fix).read_bytes())
    with pytest.raises(ValueError, match="frozen strategy dependency fingerprint changed"):
        qc.run_exam(tmp_path, None)
    f = tmp_path / "strategy.py"
    f.write_bytes(b"synthetic=1")
    stable, _ = qc.fingerprint(tmp_path, ("strategy.py",))
    assert qc.fingerprint(tmp_path, ("strategy.py",))[0] == stable
    f.write_bytes(b"synthetic=2")
    assert qc.fingerprint(tmp_path, ("strategy.py",))[0] != stable


def test_cache_path_isolation_and_bounded_parquet(tmp_path, monkeypatch):
    legacy = tmp_path / "data/derivatives"
    legacy.mkdir(parents=True)
    sentinel = legacy / "sentinel"
    sentinel.write_bytes(b"preserve")
    path = qc.cache_file(tmp_path, "oi", BTC, qc.DATA_START)
    assert path.is_relative_to(tmp_path / qc.CACHE_REL) and not path.is_relative_to(legacy)
    with pytest.raises(ValueError):
        qc.cache_file(tmp_path, "../derivatives", BTC, qc.DATA_START)
    with pytest.raises(ValueError):
        qc.cache_file(tmp_path, "oi", "../BTCUSDT", qc.DATA_START)
    with pytest.raises(ValueError, match="partial terminal month"):
        qc.archive_url("spot", "BTCUSDT", qc.DATA_END.normalize().replace(day=1), False)
    with pytest.raises(ValueError, match="prohibited"):
        qc.archive_url("oi", "BTCUSDT", qc.DATA_END.ceil("D"), True)
    path.parent.mkdir(parents=True)
    outside = qc.DATA_START - qc.BAR
    raw = pd.DataFrame({"timestamp": [outside, qc.DATA_START], "open_interest": [50., 100.]})
    raw.to_parquet(path)
    a, b = qc.periods()[0]
    assert qc.read_partition(tmp_path, "oi", BTC, a, b)["timestamp"].tolist() == [qc.DATA_START]

    def leak(original, *, filters):
        assert original == path and (("timestamp", "<=", b.to_pydatetime()) in filters)
        return raw

    monkeypatch.setattr(pd, "read_parquet", leak)
    with pytest.raises(ValueError, match="out-of-window"):
        qc.read_partition(tmp_path, "oi", BTC, a, b)
    assert sentinel.read_bytes() == b"preserve" and list(legacy.iterdir()) == [sentinel]


def sources(index, offset=0):
    t = np.arange(len(index))
    price = 100 * np.exp(0.001 * t + (offset + 2) * 0.003 * np.sin(t / 4))
    perp = pd.DataFrame({"timestamp": index, "open": price, "high": price * 1.01, "low": price * 0.99,
                         "close": price, "volume": 100., "quote_volume": 100 * price, "taker_buy_volume": 50.})
    spot = perp.assign(close=price * (1 + 0.01 * np.sin(t / 12)))
    funds = pd.DataFrame({"timestamp": index[::2], "funding_rate": 0.0002})
    oi = pd.DataFrame({"timestamp": index, "open_interest": 100 + np.sin(t),
                       "open_interest_quote": 1e5, "long_short_ratio": 1.})
    return spot, perp, funds, oi


def test_frozen_feature_translation_and_prefix_invariance():
    index = pd.date_range(qc.DATA_START, periods=80, freq=qc.BAR)
    raw = sources(index)
    expected_data = [frame.assign(timestamp=frame["timestamp"] - qc.FEATURE_SHIFT) for frame in raw]
    expected = feature_frame(*expected_data, index[0] - qc.FEATURE_SHIFT, index[-1] - qc.FEATURE_SHIFT)
    expected.index += qc.FEATURE_SHIFT
    actual = qc.translated_features(*raw, start=index[0], end=index[-1])
    pd.testing.assert_frame_equal(actual, expected)
    last = index[58]
    old = [frame.loc[frame["timestamp"] <= last] for frame in raw]
    prefix = qc.translated_features(*old, start=index[0], end=last)
    pd.testing.assert_frame_equal(actual.loc[:last], prefix)


def test_preregistered_thresholds_are_strict_and_count_only_verified_wicks():
    continuous = {"return_pct": 35.0, "sharpe": 1.0, "max_drawdown_pct": 20.0, "short_price_pnl_usd": 0}
    wick = {"audited_position_bars": 4, "simulated_liquidation_count": 0, "missing_position_bars": 1}
    physical = {**continuous, "return_pct": 35.1, "sharpe": 1.1, "wick": wick}
    cases = {"taker_2x": {"continuous": {qc.BASE: continuous, qc.BLEND: continuous},
                         "physical_300": {qc.BLEND: physical}}}
    result = qc.score(cases)
    assert result["gates"] == {"G1": False, "G2": True, "G3": True}
    cases["taker_2x"]["continuous"][qc.BLEND] = dict(
        return_pct=35.1, sharpe=1.1, max_drawdown_pct=19.9, short_price_pnl_usd=1,
    )
    assert qc.score(cases)["verdict"] == "PASS"
    wick["audited_position_bars"] = 0
    assert qc.score(cases)["verdict"] == "FAIL"


def test_synthetic_end_to_end_and_same_physical_broker(tmp_path):
    stamps = pd.date_range(qc.DATA_START, periods=395, freq=qc.BAR)
    symbols = (BTC, ETH)
    frames = {k: {} for k in qc.KINDS}
    for i, symbol in enumerate(symbols):
        for kind, data in zip(qc.KINDS, sources(stamps, i), strict=True):
            frames[kind][symbol] = data
    assert qc.data_preflight(frames, symbols) == stamps[-1]
    units = {"step_size": 0.001, "min_amt": 0.001, "min_cost_usd": 2, "taker_fee": .0005}
    spec = {"id": "test032", "symbols": symbols, "costs": VenueCostConfig(),
            "risk": RiskConfig(allow_short=True)}
    facts = qc.evaluate_once(frames, spec, dict.fromkeys(symbols, units), qc.EXAM_START, stamps[-1], tmp_path)
    assert len(facts["trial_records"]) == 10
    assert set(facts["results"]["taker_2x"]["continuous"]) == {qc.BASE, qc.CANDIDATE, qc.BLEND}
    for mode in ("taker_1x", "taker_2x"):
        physical = facts["results"][mode]["physical_300"][qc.BLEND]
        assert physical["attempts"] == physical["fill_count"] + sum(physical["skip_reasons"].values())
    assert facts["coverage"][BTC]["oi"]["missing_pct"] == 0
    synthetic = {**facts, "actual_start_utc": qc.EXAM_START.isoformat(), "actual_end_utc": stamps[-1].isoformat(),
                 "research_log_entry": {"frozen_strategy_sha256": qc.PINNED_FROZEN_SHA256}}
    assert "第三次开封" in qc.render(synthetic)
    assert json.dumps(synthetic, allow_nan=False)


def test_claim_is_retained_even_if_evaluation_fails(tmp_path, monkeypatch):
    (tmp_path / "reports").mkdir()
    manifests = qc.safe_cache_root(tmp_path)
    manifests.mkdir(parents=True)
    (manifests / qc.PREP_MANIFEST).write_text("{}")
    monkeypatch.setattr(qc, "fingerprint", lambda _: (qc.PINNED_FROZEN_SHA256, {}))
    monkeypatch.setattr(qc, "read_public_rules", lambda *args: ({}, "synthetic"))
    monkeypatch.setattr(qc, "read_cache", lambda *args: ({}, {}))
    monkeypatch.setattr(qc, "data_preflight", lambda *args: qc.EXAM_END)
    monkeypatch.setattr(qc, "evaluate_once", lambda *args: pytest.fail("fixture failure"))
    with pytest.raises(pytest.fail.Exception, match="fixture failure"):
        qc.run_exam(tmp_path, {"symbols": (), "risk": RiskConfig()})
    assert json.loads((tmp_path / qc.LOCK_REL).read_text(encoding="utf-8"))["status"] == "ERROR_LOCKED"
    with pytest.raises(FileExistsError):
        qc.run_exam(tmp_path, {"symbols": ()})
