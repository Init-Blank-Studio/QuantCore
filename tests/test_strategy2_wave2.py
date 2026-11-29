"""Causality, target risk, OOS guards, risk parity and end-to-end QC-018 checks."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.research import strategy2_bakeoff as common
from quantcore.research import strategy2_wave2 as study

BTC = study.BTC_SWAP
SYMBOLS = (BTC, "B", "C", "D", "E", "F", "G", "H")
IDX = pd.date_range("2025-01-01", periods=191, freq="4h", tz="UTC")


def candles(timestamps, close):
    close = np.asarray(close)
    return pd.DataFrame({
        "timestamp": timestamps, "open": close, "high": close * 1.002,
        "low": close * 0.998, "close": close, "volume": 1.0,
    })


def panel(index, symbols=SYMBOLS):
    t = np.arange(len(index))
    return {
        sym: candles(index, 100 * np.exp((i - 3.5) * 0.001 * t + 0.0015 * np.sin(t)))
        for i, sym in enumerate(symbols)
    }


def funding_data(symbols, dates, rates):
    return {
        symbol: pd.DataFrame({"timestamp": dates, "funding_rate": float(rate)})
        for symbol, rate in zip(symbols, rates, strict=True)
    }


def test_slow_xsec_causal_ranking_and_dollar_neutral():
    full = panel(IDX)
    t = IDX[-4]
    trimmed = {s: f[f["timestamp"] <= t] for s, f in full.items()}
    model = study.SlowXsecDispersion()
    targets = model.compute_targets(full, t)
    assert targets == model.compute_targets(trimmed, t)
    assert {s for s, w in targets.items() if w > 0} == set(SYMBOLS[-3:])
    assert {s for s, w in targets.items() if w < 0} == set(SYMBOLS[:3])
    assert sum(w for w in targets.values() if w > 0) == pytest.approx(0.50)
    assert sum(w for w in targets.values() if w < 0) == pytest.approx(-0.50)
    assert not any(model.compute_targets(dict(list(full.items())[:5]), t).values())


def test_trend_filtered_carry_uses_only_three_scheduled_past_rates():
    t = IDX[-3].floor("8h")
    window = pd.date_range(end=t + pd.Timedelta(hours=8), periods=6, freq="8h")
    history = panel(IDX)
    # Positive rates only on declining names, negative rates only on rising names.
    rates = funding_data(SYMBOLS, window, [0.001, -0.001, 0.001, 0, 0.001, -0.001, -0.001, -0.001])
    rates["C"] = rates["C"].drop(index=1)  # missing one of the three completed settlements
    before = {s: f[f["timestamp"] < t] for s, f in rates.items()}
    for frame in rates.values():
        frame.loc[frame["timestamp"] >= t, "funding_rate"] = 0.09
    model = study.TrendFilteredFunding(study.SettledFunding(rates))
    targets = model.compute_targets(history, t)
    past = {s: f[f["timestamp"] <= t] for s, f in history.items()}
    assert targets == study.TrendFilteredFunding(study.SettledFunding(before)).compute_targets(past, t)
    assert set(s for s, w in targets.items() if w < 0) == {BTC}
    assert set(s for s, w in targets.items() if w > 0) == {"F", "G", "H"}
    assert max(map(abs, targets.values())) <= 0.25 + 1e-12
    assert sum(map(abs, targets.values())) == pytest.approx(1)


@pytest.mark.parametrize("direction", [-1, 1])
def test_turtle_replays_closed_exit_between_rebalances(direction):
    mid = 100 + 0.12 * np.sin(np.arange(len(IDX)))
    mid[122] = 100 + direction * 12
    mid[124] = 100 - direction * 4
    full = {symbol: candles(IDX, mid) for symbol in SYMBOLS}
    past = {s: f.iloc[:123] for s, f in full.items()}
    model = study.SlowTurtleChannel()
    entry = model.compute_targets(full, IDX[122])
    assert entry == study.SlowTurtleChannel().compute_targets(past, IDX[122])
    assert sum(abs(w) for w in entry.values()) == pytest.approx(1.20)
    assert all(0 < w * direction <= 0.25 for w in entry.values())
    assert not any(model.compute_targets(full, IDX[128]).values())


def test_turtle_excludes_current_high_and_low_from_entry_channel():
    mid = 100 + 0.12 * np.sin(np.arange(len(IDX)))
    mid[122] = 120
    frame = candles(IDX, mid)
    frame.loc[122, "high"] = 500
    result = study.SlowTurtleChannel().compute_targets({BTC: frame}, IDX[122])
    assert result[BTC] == pytest.approx(0.25)


def test_parquet_pushdown_and_hard_guard(tmp_path, monkeypatch):
    end = study.BINGX_CUTOFF
    frame = pd.DataFrame({"timestamp": [end - pd.Timedelta(seconds=1), end, end + pd.Timedelta(seconds=1)]})
    path = tmp_path / "bounded.parquet"
    frame.to_parquet(path)
    assert common._bounded_cache(path, study.ERA_A)["timestamp"].tolist() == frame["timestamp"][:2].tolist()
    with pytest.raises(ValueError, match="request exceeds the hard cutoff"):
        common._bounded_cache(path, replace(study.ERA_A, end=end + pd.Timedelta(seconds=1)))
    original = common.pq.read_table

    def leak(*args, filters):
        assert ("timestamp", "<=", end.to_pydatetime()) in filters
        return original(*args)

    monkeypatch.setattr(common.pq, "read_table", leak)
    with pytest.raises(ValueError, match="observation exceeds the hard cutoff"):
        common._bounded_cache(path, study.ERA_A)


def test_parity_zero_residual_and_strictly_prior_weights():
    dates = pd.date_range("2025-01-01", periods=70, tz="UTC")
    sample = pd.DataFrame({
        "1A": np.resize([-0.02, 0.02], len(dates)),
        "candidate": np.resize([-2e-12, 2e-12], len(dates)),
    }, index=dates)
    mixed, weights = study.causal_risk_parity(sample)
    assert (weights.iloc[:2] == 0.5).all().all()
    assert (weights["1A"].iloc[2:] == 1).all()
    assert (weights["candidate"].iloc[2:] == 0).all()
    pd.testing.assert_series_equal(mixed.iloc[2:], sample["1A"].iloc[2:], check_names=False)
    changed = sample.copy()
    changed.iloc[63, 1] = 0.2
    _, changed_weights = study.causal_risk_parity(changed)
    pd.testing.assert_frame_equal(weights.iloc[:64], changed_weights.iloc[:64])
    assert changed_weights.iloc[64]["candidate"] > 0
    zeros = sample * 0
    _, zero_weights = study.causal_risk_parity(zeros)
    assert (zero_weights.iloc[2:] == 0).all().all()
    # Once the previous 60 days are idle, older volatility cannot activate a sleeve.
    restarted = zeros.copy()
    restarted.iloc[:4, 1] = [0.03, -0.03, 0.03, -0.03]
    _, restarted_weights = study.causal_risk_parity(restarted)
    assert restarted_weights.iloc[63]["candidate"] == 1
    assert restarted_weights.iloc[64]["candidate"] == 0


def test_two_era_synthetic_end_to_end(tmp_path):
    dates = pd.date_range("2023-07-01", periods=445, freq="4h", tz="UTC")
    start, end = dates[365], dates[-1]
    uses = {"A": study.ERA_A, "B": study.ERA_B}
    eras = {name: replace(era, warmup=dates[0], start=start, end=end) for name, era in uses.items()}
    windows = {
        "A": {"Full": (start, end)},
        "B": {"Full": (start, end), study.BEAR: (start, dates[395]), study.CHOP: (dates[400], end)},
    }
    settlements = pd.date_range(dates[0], end, freq="8h")
    rates = funding_data(SYMBOLS, settlements, [0.0005] * 4 + [-0.0005] * 4)

    def loader(era, symbols):
        assert era.end == end
        return panel(dates, symbols), rates, {}

    spec = {
        "id": "synthetic", "risk": RiskConfig(allow_short=True, min_order_notional_usd=0,
                                               max_net_exposure=1.2, max_gross_exposure=1.2),
        "costs": VenueCostConfig(),
    }
    report = study.screen(spec, eras, dict.fromkeys(eras, SYMBOLS), windows, loader, tmp_path)
    assert len(report["trials"]) == 27
    assert set(report["scorecard"]) == set(study.CANDIDATES)
    assert set(report["portfolios"][study.TrendFilteredFunding.name]) == {"A", "B", study.CHOP}
    funding = report["results"]["A"][study.TrendFilteredFunding.name]["taker_1x"]["Full"]
    assert funding["funding_usd"] > 0
    assert funding["price_pnl_usd"] + funding["carry_net_after_cost"] == pytest.approx(funding["net_pnl_usd"])
    assert funding["long_price_pnl_usd"] + funding["short_price_pnl_usd"] == pytest.approx(funding["price_pnl_usd"])
    assert "P1–P4" in study.render(report)
