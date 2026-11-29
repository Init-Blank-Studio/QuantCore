from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from quantcore.research import validate_1a as validation

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
UNIVERSE = CONFIGS / "universe.yaml"


def test_frozen_fingerprint_rejects_parameter_change(monkeypatch):
    builder = validation.build_paper_tier_specs

    def changed(*args):
        specs = builder(*args)
        candidate = next(spec for spec in specs if spec["id"] == validation.CANDIDATE)
        candidate["risk"] = candidate["risk"].model_copy(update={"max_trailing_drawdown_pct": 0.24})
        return specs

    monkeypatch.setattr(validation, "build_paper_tier_specs", changed)
    with pytest.raises(ValueError, match="fingerprint"):
        validation.frozen_specs(UNIVERSE)


def test_universe_overlap_rejected_before_loading_data(tmp_path):
    universe = yaml.safe_load(UNIVERSE.read_text(encoding="utf-8"))
    universe["secondary12_swap"][0] = universe["top12_swap"][0]
    altered = tmp_path / "overlap.yaml"
    altered.write_text(yaml.safe_dump(universe), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        validation.frozen_specs(altered)


def test_warmup_fills_and_both_accounting_identities():
    start = pd.Timestamp("2025-06-08T00:00:00Z")
    validation.assert_no_warmup_fills([SimpleNamespace(timestamp=start)], start)
    with pytest.raises(AssertionError, match="warmup"):
        validation.assert_no_warmup_fills([SimpleNamespace(timestamp=start - pd.Timedelta(hours=4))], start)
    valid = {
        "net_pnl_usd": 12, "funding_usd": -2, "price_pnl_usd": 15,
        "execution_cost_usd": 1, "long_price_pnl_usd": -4, "short_price_pnl_usd": 19,
    }
    validation.assert_accounting(valid)
    with pytest.raises(AssertionError, match="net PnL"):
        validation.assert_accounting({**valid, "net_pnl_usd": 13})
    with pytest.raises(AssertionError, match="long and short"):
        validation.assert_accounting({**valid, "short_price_pnl_usd": 18})


def test_scorecard_strict_boundaries_and_two_independent_benchmarks():
    top = {
        "taker_1x": {"sharpe": 0.4, "short_price_pnl_usd": 0.1, "max_drawdown_pct": 24.9, "return_pct": 3},
        "taker_2x": {"sharpe": 0.01}, "maker_reference": {"sharpe": -5},
    }
    cross = {cost: {window: {"sharpe": 0.01} for window in ("Full", "Bear_OOS_span")}
             for cost in ("taker_1x", "taker_2x")}
    bench = {"btc": {"sharpe": -1, "return_pct": -20}, "ew": {"sharpe": 0.3, "return_pct": 2}}
    statuses = lambda a, b, c: {key: item["status"] for key, item in validation.score_validation(a, b, c).items()}
    assert statuses(top, cross, bench) == {key: "PASS" for key in validation.CRITERIA}

    changed = deepcopy(top)
    changed["taker_2x"]["sharpe"] = 0
    changed["taker_1x"].update(short_price_pnl_usd=0, max_drawdown_pct=25)
    cross["taker_2x"]["Bear_OOS_span"]["sharpe"] = 0
    assert statuses(changed, cross, bench) == {key: "FAIL" for key in validation.CRITERIA}
    assert statuses(top, cross, {**bench, "ew": {"sharpe": 0.4, "return_pct": 2}})["C3"] == "FAIL"
    assert statuses(top, cross, {**bench, "btc": {"sharpe": -1, "return_pct": 3}})["C3"] == "FAIL"


@pytest.fixture
def synthetic_cache(monkeypatch):
    start = pd.Timestamp("2023-03-03", tz="UTC")
    bear = pd.Timestamp("2023-03-24", tz="UTC")
    is_end = pd.Timestamp("2023-03-20T23:59:59Z")
    end = pd.Timestamp("2023-04-16T23:59:59Z")
    windows = {"Full": (start, end), "IS_span": (start, is_end), "Bear_OOS_span": (bear, end)}
    for key, value in {
        "FULL_START": start, "BEAR_START": bear, "IS_END": is_end, "END": end, "WINDOWS": windows,
    }.items():
        monkeypatch.setattr(validation, key, value)

    universe = yaml.safe_load(UNIVERSE.read_text(encoding="utf-8"))
    timestamps = pd.date_range(validation.HISTORY_START, end, freq="4h")
    t = np.arange(len(timestamps), dtype=float)
    panel = {}
    for i, symbol in enumerate(universe["top12_swap"] + universe["secondary12_swap"]):
        trend = 0.0007 if i % 3 else -0.0006
        opens = (10 + i) * np.exp(trend * t + 0.025 * np.sin(t / (8 + i) + i))
        closes = opens * (1 + 0.002 * np.cos(t / 9 + i))
        panel[symbol] = pd.DataFrame({
            "timestamp": timestamps, "open": opens, "close": closes,
            "high": np.maximum(opens, closes) * 1.001, "low": np.minimum(opens, closes) * 0.999,
            "volume": 100_000.0,
        })
    rate_times = timestamps[timestamps.hour % 8 == 0][::2]
    funding = pd.DataFrame({"timestamp": rate_times, "funding_rate": 0.0001})

    class Cache:
        def load_ohlcv(self, venue, symbol, timeframe):
            assert (venue, timeframe) == ("bingx", "4h")
            return panel[symbol]

        def load_funding(self, venue, symbol):
            assert venue == "bingx"
            return funding

    monkeypatch.setattr(validation, "ParquetStore", lambda path: Cache())
    monkeypatch.setattr(validation, "BingXFeed", lambda **kwargs: pytest.fail("Unexpected network client"))
    return Cache()


def test_one_shot_synthetic_end_to_end_and_preregistration_unchanged(tmp_path, synthetic_cache):
    import json

    preregistrations = [CONFIGS / "paper_preregistration.yaml", CONFIGS / "paper_preregistration_tsmom.yaml"]
    originals = [p.read_bytes() for p in preregistrations]
    reports = tmp_path / "reports"
    registry = tmp_path / "trials.jsonl"
    kwargs = {"universe_path": UNIVERSE, "report_dir": reports, "registry_path": registry}
    report = validation.run_validate_1a(**kwargs)
    assert [p.read_bytes() for p in preregistrations] == originals
    top = report["weapon_1"]
    assert set(top["benchmarks"]) == {"benchmark_btc_bh", "benchmark_top12_ew"}
    assert set(top["strategies"][validation.CANDIDATE]) == {"taker_1x", "taker_2x", "maker_reference"}
    result = top["strategies"][validation.CANDIDATE]["taker_1x"]
    assert result["fills"] > 0 and 0 < result["funding_fallback_pct"] < 100
    assert result["observed_held_settlements"] > 0
    validation.assert_accounting(result)
    cross = report["weapon_2"]
    assert set(cross["strategies"]["taker_1x"]) == {"Full", "IS_span", "Bear_OOS_span"}
    assert cross["leave_one_out"]["excluded_symbol"] in cross["ohlcv_coverage"]
    assert set(report["scorecard"]) == {"C1", "C2", "C3", "C4"}
    assert json.loads((reports / "validate_1a_report.json").read_text(encoding="utf-8")) == report
    markdown = (reports / "validate_1a_report.md").read_text(encoding="utf-8")
    for label in ("预登记 4 项门槛", "武器 1", "武器 2", "留一币", "空头价格", "去最好 10 日"):
        assert label in markdown
    history = registry.read_text().splitlines()
    assert len(history) == 1
    assert json.loads(history[0])["metadata"]["split"] == "one_shot_oos_qc011"
    with pytest.raises(ValueError, match="already registered"):
        validation.run_validate_1a(**kwargs)
    assert registry.read_text().splitlines() == history


def test_missing_primary_funding_does_not_consume_the_one_shot(tmp_path, synthetic_cache, monkeypatch):
    original = type(synthetic_cache).load_funding

    def missing(self, venue, symbol):
        return None if symbol == validation.BTC else original(self, venue, symbol)

    monkeypatch.setattr(type(synthetic_cache), "load_funding", missing)
    registry = tmp_path / "trials.jsonl"
    with pytest.raises(ValueError, match="lacks BingX funding observations"):
        validation.run_validate_1a(
            universe_path=UNIVERSE, report_dir=tmp_path / "reports", registry_path=registry,
        )
    assert not registry.exists()
    assert not registry.with_name(registry.name + ".qc011.lock").exists()


def test_cli_passes_the_download_flag_without_running_the_study(monkeypatch):
    from typer.testing import CliRunner

    from quantcore.ops import cli

    arguments = []

    def mocked_run(*, download_secondary):
        arguments.append(download_secondary)
        return {"scorecard": {"C1": {"status": "PASS"}}}

    monkeypatch.setattr(cli, "run_validate_1a", mocked_run)
    runner = CliRunner()
    for flags in ([], ["--download-secondary"]):
        result = runner.invoke(cli.app, ["validate-1a", *flags])
        assert result.exit_code == 0, result.output
        assert "PASS" in result.output
    assert arguments == [False, True]
