"""QC-034 offline risk, causality and full-pool reporting regressions."""

import json

import numpy as np
import pandas as pd
import pytest

from quantcore.research import wave4_kelly_frontier as study


def test_circular_bootstrap_matches_direct_paths_and_reproduces():
    returns = np.array([-.31, .12, -.18, .24, -.09, .03, -.25])
    count, seed, block, horizons = 300, 123, 3, (8, 15)
    kwargs = {"paths": count, "seed": seed, "horizons": horizons}
    actual = study.circular_bootstrap(returns, block, **kwargs)
    assert actual == study.circular_bootstrap(returns, block, **kwargs)

    starts = np.random.default_rng(seed).integers(len(returns), size=(5, count))
    chosen = (starts.T[:, :, None] + np.arange(block)) % len(returns)
    draws = returns[chosen].reshape(count, -1)
    for horizon in horizons:
        levels = np.column_stack((np.ones(count), np.cumprod(1 + draws[:, :horizon], axis=1)))
        dd = (1 - levels / np.maximum.accumulate(levels, axis=1)).max(axis=1)
        result = actual[str(horizon)]
        assert result["p_soft_dd_25"] == pytest.approx((dd >= .25).mean())
        assert result["p_hard_dd_40"] == pytest.approx((dd >= .40).mean())
        assert result["p_floor_250"] == pytest.approx((levels.min(axis=1) < 150 / 250 - 1e-14).mean())
        assert result["p_floor_300"] == pytest.approx((levels.min(axis=1) < 150 / 300 - 1e-14).mean())
        assert result["end_equity_multiple_p5_p50_p95"] == pytest.approx(
            np.quantile(levels[:, -1], [.05, .50, .95]),
        )
        assert result["expected_geometric_cagr"] == pytest.approx(
            np.expm1(np.log(levels[:, -1]).mean() * study.BARS_PER_YEAR / horizon),
        )

    short, long = (actual[str(n)] for n in horizons)
    for row in (short, long):
        assert row["p_soft_dd_25"] >= row["p_hard_dd_40"]
        assert row["p_floor_250"] >= row["p_floor_300"]
    for key in ("p_soft_dd_25", "p_hard_dd_40", "p_floor_250", "p_floor_300"):
        assert long[key] >= short[key]


def test_floor_strict_and_drawdown_inclusive():
    row = study.circular_bootstrap([-.40], 1, paths=100, horizons=(1,))["1"]
    assert row["p_hard_dd_40"] == 1
    assert row["p_floor_250"] == 0
    assert row["p_floor_300"] == 0


def test_guard_pushes_down_boundary_and_rejects_oos_before_read(tmp_path, monkeypatch):
    stamp = study.LAST
    symbol = "BTC/USDT:USDT"
    cache = tmp_path / "data/derivatives/perp/BTCUSDT"
    cache.mkdir(parents=True)
    path = cache / "2025-05.parquet"
    pd.DataFrame({"timestamp": [stamp, stamp + study.BAR, study.OOS_START], "close": [100, 8, 1]}).to_parquet(path)
    first = study.LAST.normalize()
    result = study.guarded_partition(tmp_path, "perp", symbol, first, stamp)
    assert result["timestamp"].tolist() == [stamp]

    def forbidden(*args, **kwargs):
        pytest.fail("A post-cutoff request must never reach read_parquet")

    monkeypatch.setattr(study.pd, "read_parquet", forbidden)
    for limit in (stamp + study.BAR, study.OOS_START):
        with pytest.raises(ValueError, match="authorized sample"):
            study.guarded_partition(tmp_path, "perp", symbol, first, limit)


def test_kelly_uses_skew_and_positive_wealth_domain():
    returns = [.2, -.1]
    result = study.kelly_frontier(returns)
    assert result["fractions"]["full"]["multiple"] == pytest.approx(2.5)
    assert result["fractions"]["half"]["multiple"] == pytest.approx(1.25)
    assert result["fractions"]["quarter"]["implied_annual_vol"] == pytest.approx(
        np.std(returns) * .625 * np.sqrt(study.BARS_PER_YEAR),
    )
    assert result["kurtosis"] == pytest.approx(1.0)
    assert study.kelly_frontier([-.01, -.02])["fractions"]["full"]["multiple"] == 0


def test_registry_counts_all_trials_but_never_calibrates_from_oos(tmp_path):
    path = tmp_path / "trials.jsonl"
    rows = [
        {"config_hash": f"test{i}", "metadata": {"split": split, "end_utc": end}, "metrics": {"sharpe": value}}
        for i, (split, end, value) in enumerate((
            ("is_qc033", "2025-05-31T23:59:59Z", .69),
            ("oos_qc032", "2026-01-01", 800),
            ("is_bad", "2025-06-08", 500),
            ("is_qc028", "2025-05-31", 1.21),
        ))
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    initial_bytes = path.read_bytes()
    result, pool = study.registry_calibration(path)
    assert result == {"registry_rows": 4, "unique_config_hashes": 4,
                      "excluded_by_sample_label_or_end": 2, "sample_in_sharpes": 2}
    assert pool == [.69, 1.21]
    assert path.read_bytes() == initial_bytes


def test_cscv_detects_stable_vs_flipping_ranks():
    tiled = np.tile([-.005, .005], 32)
    stable = np.column_stack((tiled + .02, tiled, tiled - .02))
    assert study.cscv_pbo(stable)["pbo"] == 0
    switches = np.repeat([.02, -.02] * 4, 8)
    flipping = np.column_stack((tiled + switches, tiled - switches))
    assert study.cscv_pbo(flipping)["pbo"] > 0


def test_backup_cache_repairs_only_missing_sample_in_candles(tmp_path):
    last = study.LAST
    gap = last - study.BAR
    first = gap - study.BAR

    def frame(times, prices):
        return pd.DataFrame({"timestamp": times, "open": prices, "high": prices,
                             "low": prices, "close": prices, "volume": 10.0})

    primary = frame([first, last], [100.0, 101.0]).assign(quote_volume=1000.0)
    cache = tmp_path / "data/binance_hist/ohlcv/binance/swap"
    cache.mkdir(parents=True)
    file = cache / "BTC_USDT__USDT_4h.parquet"
    stamps = [first, gap, last, last + study.BAR, study.OOS_START]
    frame(stamps, [1.0, 102.0, 1.0, 5.0, 8.0]).to_parquet(file)
    frozen = file.read_bytes()
    filled, replaced = study.fill_perp_gaps(tmp_path, "BTC/USDT:USDT", primary)
    assert replaced == [gap.isoformat()]
    assert filled["timestamp"].tolist() == [first, gap, last]
    assert filled["close"].tolist() == [100.0, 102.0, 101.0]
    assert file.read_bytes() == frozen
