"""QC-021 forward registration and isolated Canary checks."""

from contextlib import closing
import json
from pathlib import Path
import shutil
from unittest.mock import Mock

import pandas as pd
import pytest
from typer.testing import CliRunner
import yaml

from quantcore.analytics.metrics import configuration_hash
from quantcore.core.ledger import PortfolioLedger
from quantcore.execution.bingx_broker import BingXBroker
from quantcore.ops import cli, live_canary, live_runner
from quantcore.ops.alerts import format_paper_alert
from quantcore.ops.state_db import StateDB
from quantcore.research.tier_comparison import S2D_TIER, build_paper_tier_specs, tier_configuration
from quantcore.strategies.tsmom_cov_oi_blend import BLEND_TIER
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy


ROOT = Path(__file__).resolve().parents[1]
START = pd.Timestamp("2026-11-30T00:00:00Z")
BAR = live_runner.BAR
CANARY = Path("configs/live_canary_s2d.yaml")
NEW = Path("configs/paper_preregistration_s2d.yaml")
LABEL = "【旗舰候选 S2-D｜协方差多速趋势】"
OLDER = ("tier3a_balanced_ls_swap", "tier1_conservative_top4_spot", "tsmom_multispeed")


def test_all_tier_fingerprints_and_pinned_covariance_defaults():
    universe = yaml.safe_load((ROOT / "configs/universe.yaml").read_text(encoding="utf-8"))
    specs = {row["id"]: row for row in build_paper_tier_specs(
        universe["top4_spot"], universe["top12_spot"], universe["top12_swap"],
    )}
    declarations = {}
    for path in live_runner.DEFAULT_REGISTRATION_PATHS:
        file = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
        declarations.update(file["tiers"])
    assert tuple(declarations) == (*OLDER, S2D_TIER, BLEND_TIER, live_runner.RMT_TIER)
    for name, fingerprint in declarations.items():
        assert configuration_hash(tier_configuration(specs[name])) == fingerprint

    spec = specs[S2D_TIER]
    expect = specs["tier3a_balanced_ls_swap"]
    assert isinstance(spec["strategy"], CovVolTargetTSMOMStrategy)
    assert spec["symbols"] == expect["symbols"] and spec["symbols"] == specs["tsmom_multispeed"]["symbols"]
    assert spec["risk"] == expect["risk"] and spec["costs"] == expect["costs"]
    assert spec["strategy"].backtest_history_bars == 362
    config = tier_configuration(spec)
    parameters = config["strategy"]["parameters"]
    assert (parameters["target_portfolio_ann_vol"], parameters["covariance_bars"], parameters["shrinkage"]) == (
        0.25, 90, 0.30,
    )
    spec["strategy"].covariance_bars += 1
    assert configuration_hash(tier_configuration(spec)) != declarations[S2D_TIER]
    s2d_prereg = yaml.safe_load((ROOT / NEW).read_text(encoding="utf-8"))
    old_prereg = yaml.safe_load((ROOT / "configs/paper_preregistration_tsmom.yaml").read_text(encoding="utf-8"))
    assert pd.Timestamp(s2d_prereg["start_utc"]) == START
    assert s2d_prereg["benchmarks"] == old_prereg["benchmarks"]
    assert {k: v for k, v in s2d_prereg["stop_criteria"].items() if k != "note"} == {
        k: v for k, v in old_prereg["stop_criteria"].items() if k != "note"
    }


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    universe_path = Path("configs/universe.yaml")
    for source in (*live_runner.DEFAULT_REGISTRATION_PATHS, universe_path, CANARY, live_canary.CANARY_CONFIG):
        shutil.copyfile(ROOT / source, tmp_path / source)
    monkeypatch.chdir(tmp_path)
    dates = pd.date_range(START - 370 * BAR, START + 3 * BAR, freq=BAR)
    marks = pd.Series([100 * (1.002 ** i) for i in range(len(dates))])
    candles = pd.DataFrame({
        "timestamp": dates, "open": marks, "close": marks * 1.001, "high": marks * 1.003,
        "low": marks * 0.998, "volume": 1_000,
    })
    sync = Mock()
    monkeypatch.setattr(live_runner.BingXFeed, "sync_ohlcv", sync)
    monkeypatch.setattr(live_runner.BingXFeed, "sync_recent_funding", Mock(return_value=0))
    monkeypatch.setattr(live_runner.ParquetStore, "load_ohlcv", lambda *_: candles)
    monkeypatch.setattr(live_runner.ParquetStore, "load_funding", lambda *_: None)
    options = {
        "universe_path": universe_path, "db_path": tmp_path / "paper.db",
        "report_path": tmp_path / "forward.md", "data_path": tmp_path / "paper_cache",
    }
    return options, sync, candles


def _old_states(path):
    with closing(StateDB(path)) as db:
        return {
            name: (
                db.paper_bar_range(f"paper_{name}"), db.load_engine_state(f"paper_{name}"),
                db.paper_report_rows(f"paper_{name}"),
            ) for name in OLDER
        }


def test_six_tier_cli_and_s2d_has_no_backfill_with_362_causal_bars(workspace, monkeypatch):
    options, sync, _ = workspace
    now = START + BAR - pd.Timedelta(seconds=1)
    actual = live_runner.run_paper_update
    monkeypatch.setattr(cli, "run_paper_update", lambda tier_id: actual(tier_id, **options, now_utc=now))
    started = CliRunner().invoke(cli.app, ["paper-step", "--tier", "all"])
    assert started.exit_code == 0, started.output
    before = json.loads(started.output)["tiers"]
    assert tuple(before) == (*OLDER, S2D_TIER, BLEND_TIER, live_runner.RMT_TIER)
    assert all(before[name]["bars_processed"] > 0 for name in OLDER)
    assert before[S2D_TIER]["waiting_for_first_complete_bar"] and before[S2D_TIER]["bars_processed"] == 0
    assert LABEL in format_paper_alert({"tiers": before})
    assert "等待首根完整 4H K 线" in format_paper_alert(before[S2D_TIER])

    old_state = _old_states(options["db_path"])
    sync.reset_mock()
    selected = dict(tier_id=S2D_TIER, **options)
    waiting = actual(**selected, now_utc=now)
    sync.assert_not_called()
    assert waiting["registered_start_utc"] == START.isoformat()
    assert _old_states(options["db_path"]) == old_state

    observed_windows = []
    calculate = CovVolTargetTSMOMStrategy.compute_targets

    def observe(self, history, stamp):
        observed_windows.append({s: (len(bars), bars.index[0], bars.index[-1]) for s, bars in history.items()})
        return calculate(self, history, stamp)

    monkeypatch.setattr(CovVolTargetTSMOMStrategy, "compute_targets", observe)
    first = actual(**selected, now_utc=START + BAR)
    assert first["bars_processed"] == 1 and first["new_fills"] == []
    assert first["last_processed_close_utc"] == (START + BAR).isoformat()
    assert first["benchmark_btc_bh_return_pct"] == first["benchmark_top12_ew_return_pct"] == 0
    assert LABEL in format_paper_alert(first)
    assert len(observed_windows) == 1 and len(observed_windows[0]) == 12
    assert set(observed_windows[0].values()) == {(362, START - 361 * BAR, START)}
    assert set(call.kwargs["start_utc"] for call in sync.call_args_list) == {(START - 362 * BAR).isoformat()}
    assert actual(**selected, now_utc=START + BAR)["bars_processed"] == 0
    second = actual(**selected, now_utc=START + 2 * BAR)
    assert second["bars_processed"] == 1 and second["new_fills"]
    assert _old_states(options["db_path"]) == old_state

    with closing(StateDB(options["db_path"])) as db:
        assert db.paper_bar_range(f"paper_{S2D_TIER}") == (START.isoformat(), (START + BAR).isoformat())
        actual_fingerprints = dict(db.conn.execute("SELECT run_id, fingerprint FROM paper_registration"))
    expected = {}
    for registration in live_runner.DEFAULT_REGISTRATION_PATHS:
        doc = yaml.safe_load(registration.read_text(encoding="utf-8"))
        expected.update({f"paper_{name}": configuration_hash(doc) for name in doc["tiers"]})
    assert actual_fingerprints == expected


def test_s2d_incomplete_warmup_does_not_commit_first_bar(workspace, monkeypatch):
    options, _, candles = workspace
    missing = candles.loc[candles["timestamp"] != START - BAR]
    monkeypatch.setattr(live_runner.ParquetStore, "load_ohlcv", lambda *_: missing)
    result = live_runner.run_paper_update(S2D_TIER, **options, now_utc=START + BAR)
    assert result["bars_processed"] == 0 and result["blocked_at_utc"] == START.isoformat()
    assert len(result["missing_symbols"]) == 12
    with closing(StateDB(options["db_path"])) as db:
        assert db.paper_bar_range(f"paper_{S2D_TIER}") == (None, None)


def test_canary_cli_config_dry_run_and_double_confirmation(workspace, monkeypatch):
    options, _, _ = workspace
    config, spec = live_canary._load_plan(CANARY, options["universe_path"], options["db_path"])
    assert config.db_path == Path("data/quantcore_live_s2d.db") and config.report_path.name == "live_canary_s2d_report.md"
    assert config.strategy_fingerprint == configuration_hash(tier_configuration(spec))
    kwargs = {
        "universe_path": options["universe_path"], "paper_db_path": options["db_path"],
        "now_utc": START + BAR, "feed": Mock(),
    }
    venue = Mock()
    venue.load_markets.return_value = {
        symbol: {"info": {"stepSize": 0.001}, "contractSize": 1, "limits": {"amount": {"min": 0.001}}}
        for symbol in spec["symbols"]
    }
    broker = BingXBroker(state_db=None, run_id=config.run_id, costs=spec["costs"],
                         live=False, confirm_live=False, exchange=venue)
    step = Mock(side_effect=lambda **arguments: live_canary.run_live_canary_step(**arguments, **kwargs, broker=broker))
    flatten = Mock()
    monkeypatch.setattr(cli, "run_live_canary_step", step)
    monkeypatch.setattr(cli, "emergency_flatten_canary", flatten)
    cli_runner = CliRunner()
    for name in ("live-step", "emergency-flatten"):
        refused = cli_runner.invoke(cli.app, [name, "--config", str(CANARY), "--live"])
        assert refused.exit_code == 2 and "拒绝实盘" in refused.output
    step.assert_not_called()
    flatten.assert_not_called()
    assert not config.db_path.exists()

    dry = cli_runner.invoke(cli.app, ["live-step", "--config", str(CANARY)])
    assert dry.exit_code == 0, dry.output
    output = json.loads(dry.output)
    assert output["dry_run"] and output["bars_processed"] == 1
    assert output["run_id"] == "live_canary_tsmom_cov_vol_target_dry_run"
    assert config.db_path.is_file() and config.report_path.is_file()
    assert "演练战报" in config.report_path.read_text(encoding="utf-8")
    assert not Path("data/quantcore_live.db").exists() and not options["db_path"].exists()
    venue.create_order.assert_not_called()
    venue.fetch_balance.assert_not_called()
    with closing(StateDB(config.db_path)) as db:
        assert db.load_engine_state(output["run_id"]) is not None
        assert db.load_engine_state(config.run_id) is None

    def flatten_dry(**parameters):
        return live_canary.emergency_flatten_canary(**parameters, **{
            k: v for k, v in kwargs.items() if k != "feed"
        }, broker=broker)

    flatten.side_effect = flatten_dry
    response = cli_runner.invoke(cli.app, ["emergency-flatten", "--config", str(CANARY)])
    assert response.exit_code == 0, response.output
    assert json.loads(response.output)["dry_run"]
    assert flatten.call_args.kwargs["config_path"] == CANARY
    venue.create_order.assert_not_called()

    with live_canary._writer_lock(config.db_path.resolve()):
        busy = cli_runner.invoke(cli.app, ["live-step", "--config", str(CANARY)])
    assert busy.exit_code == 1 and json.loads(busy.output)["error_type"] == "RuntimeError"


@pytest.mark.parametrize("key,value,reason", [
    ("strategy_fingerprint", "0" * 64, "fingerprint"),
    ("db_path", "data/quantcore_live.db", "quantcore_live_s2d.db"),
    ("report_path", "reports/live_canary_report.md", "report path"),
    ("run_id", "live_canary_tsmom_multispeed", "execution contract"),
])
def test_canary_rejects_mixed_tier_configuration(workspace, key, value, reason):
    options, _, _ = workspace
    config = yaml.safe_load(CANARY.read_text(encoding="utf-8"))
    bad = Path("configs/custom_canary.yaml")
    bad.write_text(yaml.safe_dump({**config, key: value}), encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        live_canary._load_plan(bad, options["universe_path"], options["db_path"])


def test_s2d_paper_gap_uses_its_own_account(tmp_path):
    paper = tmp_path / "paper.db"
    stamp = (START + BAR).to_pydatetime()
    start = START.to_pydatetime()
    with closing(StateDB(paper)) as db:
        for account, final in ((live_canary.PAPER_RUN, 125.0), (f"paper_{S2D_TIER}", 110.0)):
            ledger = PortfolioLedger(100)
            db.record_snapshot(account, ledger.mark_to_market(start, {}, halted=False))
            ledger.cash_usd = final
            db.record_snapshot(account, ledger.mark_to_market(stamp, {}, halted=False))
    run_id = f"live_canary_{S2D_TIER}"
    with closing(StateDB(tmp_path / "live.db")) as db:
        ledger = PortfolioLedger(300)
        db.record_snapshot(run_id, ledger.mark_to_market(start, {}, halted=False))
        ledger.cash_usd = 360
        db.record_snapshot(run_id, ledger.mark_to_market(stamp, {}, halted=False))
        result = live_canary._paper_gap(paper, db, run_id, pd.Timestamp(stamp), paper_run=f"paper_{S2D_TIER}")
    assert result["paper_return_pct"] == pytest.approx(10)
    assert result["return_gap_pp"] == pytest.approx(10)
