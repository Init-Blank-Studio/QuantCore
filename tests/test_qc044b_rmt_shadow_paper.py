"""QC-044b paper-only registration and six-tier CLI acceptance."""
from contextlib import closing
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from quantcore.analytics.metrics import configuration_hash
from quantcore.data.live_oi_feed import OIBatch
from quantcore.ops import cli, live_canary, live_runner
from quantcore.ops.alerts import format_paper_alert
from quantcore.ops.state_db import StateDB
from quantcore.research.tier_comparison import S2D_TIER, tier_configuration
from quantcore.strategies.tsmom_cov_oi_blend import BLEND_TIER
from quantcore.strategies.tsmom_cov_rmt import RMT_TIER, TsmomCovRmtStrategy, rmt_code_fingerprint

ROOT = Path(__file__).resolve().parents[1]
UNIVERSE = Path("configs/universe.yaml")
START = pd.Timestamp("2026-12-01T16:00:00Z")
BAR = pd.Timedelta(hours=4)
LEGACY = {
    "tier3a_balanced_ls_swap": "2b203a464d61e398d4f0d908dc07dcfdd3ce47ecff997e7f2f75a932bee77b79",
    "tier1_conservative_top4_spot": "618a909eb443ba8b65b210330f50358bde0be92eba65536e687af4a39337286c",
    "tsmom_multispeed": "1b6dbfd20cb0c9683816724ad8e4a516afb0a763d53dd31f3355c6cb4b5a0bdf",
    S2D_TIER: "ea1432c6ce4d22cb86de11cec5b9f1814287af03f1449554f42caf5ece4d9816",
    BLEND_TIER: "7b1d08d8c9fce4f8f58e7c5727f0085f8506dc4beff166f11eda88dbf4296620",
}


@pytest.fixture
def offline(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    for path in (UNIVERSE, *live_runner.DEFAULT_REGISTRATION_PATHS):
        shutil.copyfile(ROOT / path, tmp_path / path)
    monkeypatch.chdir(tmp_path)

    dates = pd.date_range(START - 430 * BAR, START + 2 * BAR, freq=BAR)
    steps = np.arange(len(dates))
    raw = 100 * np.exp(.004 * steps + .018 * np.sin(steps / 3))
    prices = pd.DataFrame({"timestamp": dates, "open": raw, "high": raw, "low": raw, "close": raw, "volume": 100.})
    funding = pd.DataFrame({"timestamp": dates[dates.hour % 8 == 0], "funding_rate": .0001})
    sync = Mock()
    monkeypatch.setattr(live_runner, "BingXFeed", lambda **_: SimpleNamespace(
        sync_ohlcv=sync, sync_recent_funding=Mock(),
    ))
    monkeypatch.setattr(live_runner.ParquetStore, "load_ohlcv", lambda *_: prices)
    monkeypatch.setattr(live_runner.ParquetStore, "load_funding", lambda *_: funding)
    oi = Mock(return_value=OIBatch(error="Synthetic OI source unavailable"))
    monkeypatch.setattr(live_runner, "fetch_live_oi", oi)
    send = Mock(side_effect=AssertionError("Telegram must remain disabled"))
    monkeypatch.setattr(cli, "send_telegram_message", send)
    return dict(db_path=tmp_path / "paper.db", report_path=tmp_path / "paper.md",
                data_path=tmp_path / "fixture"), sync, oi, send


def test_six_tier_cli_waits_until_p3_first_bar_closes(offline, monkeypatch):
    options, _, _, send = offline
    now = START - pd.Timedelta(seconds=1)
    monkeypatch.setattr(cli, "run_paper_update", lambda tier_id: live_runner.run_paper_update(
        tier_id, **options, now_utc=now,
    ))
    runner = CliRunner()

    def step():
        result = runner.invoke(cli.app, ["paper-step", "--tier", "all", "--no-notify"])
        assert result.exit_code == 0, (result.exception, result.output)
        return json.loads(result.output)

    first = step()
    assert tuple(first["tiers"]) == (*LEGACY, RMT_TIER)
    assert first["tiers"][RMT_TIER]["bars_processed"] == 0
    assert first["tiers"][RMT_TIER]["waiting_for_first_complete_bar"]
    alert = format_paper_alert(first)
    assert "👑 S2-D（主力）" in alert
    assert "⚪ P3  等待首根 4H" in alert
    assert [line.split()[1] for line in alert.splitlines() if line.startswith(("⚪ ", "🟢 ", "🔴 "))][1:] == [
        "P3", "BLEND", "1A", "主策略", "纯现货",
    ]
    run_id = f"paper_{RMT_TIER}"
    with closing(StateDB(options["db_path"])) as db:
        registered = dict(db.conn.execute("SELECT run_id, fingerprint FROM paper_registration"))
        expected = {}
        for path in live_runner.DEFAULT_REGISTRATION_PATHS:
            plan = live_runner._paper_plan(UNIVERSE, path)
            expected.update({f"paper_{name}": plan.fingerprint for name in plan.specs})
        assert registered == expected
        assert db.paper_bar_range(run_id) == (None, None)
    now = START + BAR - pd.Timedelta(seconds=1)
    assert step()["tiers"][RMT_TIER]["bars_processed"] == 0
    now = START + BAR
    after = step()["tiers"][RMT_TIER]
    assert after["bars_processed"] == 1 and not after["waiting_for_first_complete_bar"]
    assert after["new_fills"] == []
    assert after["prev_equity_usd"] is None
    assert "P3     $1,000.00 ｜ 首根 ｜ DD 0.00%" in format_paper_alert({"tiers": {**first["tiers"], RMT_TIER: after}})
    assert after["last_processed_close_utc"] == now.isoformat()
    with closing(StateDB(options["db_path"])) as db:
        assert db.paper_bar_range(run_id) == (START.isoformat(), START.isoformat())
        assert any(db.load_engine_state(run_id)["pending_targets"].values())
    assert step()["tiers"][RMT_TIER]["bars_processed"] == 0
    assert f"## {RMT_TIER}" in options["report_path"].read_text(encoding="utf-8")
    send.assert_not_called()


def test_old_fingerprints_and_default_canary_are_unchanged(offline):
    declarations, new_plan = {}, live_runner._paper_plan(UNIVERSE, live_runner.RMT_REGISTRATION_PATH)
    for path in live_runner.DEFAULT_REGISTRATION_PATHS:
        if path != live_runner.RMT_REGISTRATION_PATH:
            plan = live_runner._paper_plan(UNIVERSE, path)
            declarations.update({name: configuration_hash(tier_configuration(spec)) for name, spec in plan.specs.items()})
    assert declarations == LEGACY
    spec = new_plan.specs[RMT_TIER]
    expected = live_runner._paper_plan(UNIVERSE, Path("configs/paper_preregistration_s2d.yaml")).specs[S2D_TIER]
    assert isinstance(spec["strategy"], TsmomCovRmtStrategy)
    assert (spec["risk"], spec["costs"], spec["symbols"]) == (expected["risk"], expected["costs"], expected["symbols"])
    assert new_plan.start == live_runner.RMT_START == START
    registration = yaml.safe_load(live_runner.RMT_REGISTRATION_PATH.read_text(encoding="utf-8"))
    assert registration["strategy_code_sha256"] == rmt_code_fingerprint()
    assert configuration_hash(registration) == new_plan.fingerprint
    assert live_canary.CANARY_CONFIG == Path("configs/live_canary_tsmom.yaml")
    assert set(live_canary.CANARY_TARGETS) == {"tsmom_multispeed", S2D_TIER, BLEND_TIER}


@pytest.mark.parametrize("key,value", [
    ("registered_start_utc", "2026-12-01T12:00:00+00:00"),
    ("strategy_code_sha256", "0" * 64),
    ("run_id", "paper_tsmom_cov_vol_target"),
])
def test_registration_rejects_drift(offline, key, value):
    path = live_runner.RMT_REGISTRATION_PATH
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg[key] = value
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="P3 RMT code or preregistration drift"):
        live_runner._paper_plan(UNIVERSE, path)


def test_p3_has_362_bar_warmup_and_no_oi_dependency(offline, monkeypatch):
    options, _, oi, _ = offline
    load = live_runner.ParquetStore.load_ohlcv
    monkeypatch.setattr(live_runner.ParquetStore, "load_ohlcv", lambda *args: load(*args).loc[
        lambda frame: frame["timestamp"] != START - BAR
    ])
    outcome = live_runner.run_paper_update(RMT_TIER, **options, now_utc=START + BAR)
    assert outcome["bars_processed"] == 0
    assert outcome["blocked_at_utc"] == START.isoformat()
    assert len(outcome["missing_symbols"]) == 12
    oi.assert_not_called()
