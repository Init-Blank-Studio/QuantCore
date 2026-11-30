"""Local QC-029 tests for cutoff, timing and immutable research behavior."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.data import derivatives_feed as feed
from quantcore.research import wave3_oi_basis as frozen
from quantcore.research import wave3_oi_fullhist as qc

BTC = "BTC/USDT:USDT"


def test_download_plan_never_crosses_cutoff_or_sui_listing():
    plan = qc.oi_partitions((BTC, qc.SUI))
    btc = [(left, right) for symbol, left, right in plan if symbol == BTC]
    sui = [(left, right) for symbol, left, right in plan if symbol == qc.SUI]
    assert len(btc) == 42 and len(sui) == 25
    assert btc[0][0] == qc.FULL_START and sui[0][0] == qc.SUI_START
    assert btc[-1][1] == sui[-1][1] == qc.CUTOFF
    assert all(qc.FULL_START <= left <= right <= qc.CUTOFF for _, left, right in plan)


def test_cache_only_obeys_pushdown_and_replay_guard(tmp_path, monkeypatch):
    path = feed.cache_path(tmp_path, "oi", BTC, qc.FULL_START)
    path.parent.mkdir(parents=True)
    outside = pd.Timestamp("2025-06-08T00:00:00Z")
    fake = pd.DataFrame({"timestamp": [qc.FULL_START, outside]})
    fake.to_parquet(path)
    with pytest.raises(ValueError, match="frozen full-history"):
        qc.guard_replay_window(qc.FULL_START, qc.LAST_BAR + qc.BAR)
    rows, counts = qc.fetch_oi(tmp_path, (BTC,), 1, download=False)
    assert rows[BTC]["timestamp"].tolist() == [qc.FULL_START]
    assert counts[BTC] == {"cached": 1, "uncached": 41}

    def read_ignoring_filter(path_arg, *, filters):
        assert path_arg == path
        assert ("timestamp", "<=", pd.Timestamp("2021-12-31T23:59:59Z").to_pydatetime()) in filters
        return fake

    monkeypatch.setattr(pd, "read_parquet", read_ignoring_filter)
    with pytest.raises(ValueError, match="out-of-window"):
        qc.fetch_oi(tmp_path, (BTC,), 1, download=False)


@pytest.mark.parametrize("share", [0.85, 0.80])
def test_blend_updates_slow_leg_only_every_twelve_bars(share):
    when = pd.date_range(qc.FULL_START, periods=4, freq="24h")
    fast = SimpleNamespace(compute_targets=lambda history, stamp: {BTC: 0.20})
    calls = []

    def slow_targets(history, stamp):
        calls.append(stamp)
        return {BTC: -0.30}

    slow = SimpleNamespace(compute_targets=slow_targets, rebalance_every_n_bars=12)
    strategy = qc.BlendedS2D("fixture", share, slow, fast=fast)
    for stamp in when:
        assert strategy.compute_targets({}, stamp)[BTC] == pytest.approx(share * 0.2 - (1 - share) * 0.3)
    assert calls == [when[0], when[2]]


def test_crowding_flags_prefix_invariant_discard_missing_and_require_aligned_funding():
    times = pd.date_range(qc.FULL_START, periods=45, freq="4h")
    base = np.r_[100 + 0.2 * np.sin(np.arange(42)), 140, 150, np.nan]
    funding = np.r_[np.zeros(42), 0.002, -0.002, 0.003]
    frame = pd.DataFrame({"open_interest": base, "funding_24h": funding}, index=times)
    actual = qc.crowding_flags(frame)
    assert actual.loc[times[42]].to_dict() == {"long": True, "short": False}
    assert actual.loc[times[43]].to_dict() == {"long": False, "short": True}
    assert not actual.loc[times[44]].any()
    pd.testing.assert_frame_equal(actual.iloc[:43], qc.crowding_flags(frame.iloc[:43]))
    altered = frame.copy()
    altered.iloc[1, 0] = np.nan
    assert not qc.crowding_flags(altered).loc[times[42]].any()


def test_brake_never_changes_target_side_and_keeps_missing_target_unmodified():
    symbols = ("long", "short", "misaligned", "missing", "flat")
    t = qc.FULL_START
    original = dict(zip(symbols, (0.2, -0.3, 0.3, -0.2, 0), strict=True))
    fast = SimpleNamespace(compute_targets=lambda *args: original)
    flags = {
        symbol: pd.DataFrame({"long": [long], "short": [short]}, index=[t])
        for symbol, long, short in (("long", True, False), ("short", False, True),
                                    ("misaligned", False, True), ("flat", True, True))
    }
    model = qc.OIBrake(flags, fast=fast)
    actual = model.compute_targets({}, t)
    assert actual == {"long": 0.10, "short": -0.15, "misaligned": 0.3, "missing": -0.2, "flat": 0}
    assert original["long"] == 0.2
    assert sum(model.activations.values()) == 2


def test_final_gate_requires_both_regimes_and_both_combo_improvements():
    def row(ret, sharpe, dd):
        return {"return_pct": ret, "sharpe": sharpe, "max_drawdown_pct": dd}

    stress = {
        qc.BASE: {"windows": {"全期": row(10, 1, 15)}},
        qc.CANDIDATE: {"windows": {"bear": row(5, 0.5, 8), "chop": row(-1, -0.1, 5)}},
        **{n: {"windows": {"全期": row(15, 1.1, 12)}} for n in (*qc.BLENDS, qc.BRAKE)},
    }
    costs = {"taker_2x": stress}
    assert qc.grade(costs, ("bear", "chop"))["verdict"] == "FINAL FAIL"
    stress[qc.CANDIDATE]["windows"]["chop"] = row(2, 0.2, 5)
    assert qc.grade(costs, ("bear", "chop"))["verdict"] == "FINAL PASS"
    for n in (*qc.BLENDS, qc.BRAKE):
        stress[n]["windows"]["全期"] = row(10, 1, 12)
    assert qc.grade(costs, ("bear", "chop"))["verdict"] == "FINAL FAIL"


def test_frozen_factors_and_research_end_to_end(tmp_path):
    assert qc.DerivativeStrategy is frozen.DerivativeStrategy
    assert qc.signals is frozen.signals
    stamps = pd.date_range("2021-10-01", periods=650, freq="4h", tz="UTC")
    index = np.arange(len(stamps))
    symbols = (BTC, "ETH/USDT:USDT")
    frames = {kind: {} for kind in ("spot", "perp", "funding", "oi")}
    for i, symbol in enumerate(symbols):
        close = 100 * np.exp(0.001 * index + i * 0.002 * np.sin(index))
        bar = pd.DataFrame({"timestamp": stamps, "open": close, "high": close * 1.01,
                            "low": close * 0.99, "close": close, "volume": 100,
                            "quote_volume": 100 * close, "taker_buy_volume": 60})
        frames["perp"][symbol] = bar
        frames["spot"][symbol] = bar.assign(close=close * (1 + 0.01 * np.sin(index / 5)))
        frames["funding"][symbol] = pd.DataFrame({"timestamp": stamps[::2], "funding_rate": 0.0004})
        frames["oi"][symbol] = pd.DataFrame({"timestamp": stamps, "open_interest": 100 + np.sin(index),
                                            "open_interest_quote": 1000 + index, "long_short_ratio": 1})
    start = pd.Timestamp("2022-01-01T00:00:00Z")
    spec = {"id": "fixture029", "symbols": symbols,
            "risk": RiskConfig(allow_short=True), "costs": VenueCostConfig()}
    result = qc.study(frames, spec, start, stamps[-1], tmp_path)
    assert len(result["trial_records"]) == 10
    assert result["coverage"][BTC]["full_grid"]["missing_pct"] == 0
    assert "2022 熊市" in result["models"]["taker_2x"]["BLEND-85-15"]["correlation_vs_s2d"]
    assert "FINAL FAIL" in qc.render(result)
    for trial in result["trial_records"]:
        row = trial["metrics"]["全期"]
        assert row["net_pnl_usd"] == pytest.approx(
            row["price_pnl_usd"] + row["funding_usd"] - row["execution_cost_usd"], abs=1e-6,
        )
