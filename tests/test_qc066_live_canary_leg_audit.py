from contextlib import closing
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys

import pandas as pd
import pytest

from quantcore.data.store import ParquetStore
from quantcore.ops.state_db import StateDB

AUDIT_FILE = Path(__file__).resolve().parents[1] / "scripts/qc066_live_canary_leg_audit.py"
SPEC = importlib.util.spec_from_file_location("qc066_live_canary_leg_audit", AUDIT_FILE)
audit = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = audit
SPEC.loader.exec_module(audit)


class FixtureStrategy:
    backtest_history_bars = 2

    def compute_targets(self, history, stamp):
        assert len(history) == 12
        assert all(frame.index[-1] == stamp for frame in history.values())
        return {s: .08 if s == audit.SYMBOLS[-1] else .02 for s in audit.SYMBOLS}


def test_readonly_wal_leg_audit_with_snapshot_and_fill(tmp_path, monkeypatch, capsys):
    db_path = tmp_path / "live.db"
    stamp = audit.START + 4 * audit.BAR
    earlier, later = stamp - audit.BAR, stamp + audit.BAR
    symbol = audit.SYMBOLS[-1]
    sold = audit.SYMBOLS[1]
    real_strategy, risk = audit.plan()
    assert real_strategy.name == "tsmom_cov_vol_target"
    monkeypatch.setattr(audit, "plan", lambda: (FixtureStrategy(), risk))
    store = ParquetStore(tmp_path)
    for s in audit.SYMBOLS:
        path = store.ohlcv_path("bingx", s, "4h")
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"timestamp": [earlier, stamp, later, later + audit.BAR],
                      "close": [100., 101., 102., 999.]}).to_parquet(path, index=False)
    path = tmp_path / "rules.json"
    path.write_text(json.dumps({"code": 0, "data": [
        {"symbol": s.replace("/USDT:USDT", "-USDT"), "quantityPrecision": 1,
         "tradeMinQuantity": "0.1", "tradeMinUSDT": "5"} for s in audit.SYMBOLS
    ]}), encoding="utf-8")
    with closing(StateDB(db_path)) as writer:
        db = writer.conn
        db.execute("PRAGMA wal_autocheckpoint=0")
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        with db:
            for t in (stamp, later):
                ts = t.isoformat()
                db.execute("INSERT INTO processed_bars VALUES (?, ?, ?)", (audit.RUN, ts, ts))
                db.execute(
                    "INSERT INTO snapshots VALUES (NULL,?,?,?,?,?,?,?,?,?,?)",
                    (audit.RUN, ts, 299.8, 299.8, 0., 0., 0., 0,
                     json.dumps({symbol: .25}), json.dumps({symbol: 25 / 299.8})),
                )
            db.execute("INSERT INTO engine_state VALUES (?,?,?,?,?)",
                       (audit.RUN, later.isoformat(), "{}", '{"bar_counter":2}', "{}"))
            t = stamp.isoformat()
            db.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?)",
                       ("checked", audit.RUN, t, symbol, "buy", .3, 100., "filled", "private_id", "rebalance"))
            db.execute("INSERT INTO fills VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                       ("checked", "private_id", t, symbol, "buy", .25, 100., 100.4, .10, 40., 0., "rebalance"))
            db.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?)",
                       ("maybe", audit.RUN, t, sold, "sell", .2, 100., "rejected", None, "rebalance"))
        files = [db_path, db_path.with_name("live.db-wal"), db_path.with_name("live.db-shm")]
        before = [f.read_bytes() for f in files]
        assert audit.main(["--live-db", str(db_path), "--market-dir", str(tmp_path),
                           "--rules-json", str(path), "--json"]) == 0
        output = capsys.readouterr().out
        assert "private_id" not in output
        report = json.loads(output)
        assert [f.read_bytes() for f in files] == before
    assert len(report["legs"]) == 24
    matched = {(r["bar_open_utc"], r["symbol"]): r for r in report["legs"]}
    filled = matched[stamp.isoformat(), symbol]
    assert filled["target_weight"] == .08 and filled["current_weight"] == 0
    assert filled["reason"] == "ordered" and filled["filled_qty"] == .25
    assert filled["decision_mark_source"] == "ledger"
    assert filled["minimum_notional_usd"] == 11.
    assert filled["estimated_rounded_qty"] == .2
    assert matched[stamp.isoformat(), sold]["reason"] == "submission_unverified"
    quiet = matched[stamp.isoformat(), audit.SYMBOLS[0]]
    assert quiet["reason"] == "below_deadband_6pct"
    assert quiet["decision_mark_source"] == "cached_4h_close_proxy"
    assert matched[later.isoformat(), symbol]["reason"] == "non_rebalance_bar"


def test_rejects_env_and_missing_input_without_creating_file(tmp_path, capsys):
    hidden = tmp_path / ".env"
    with pytest.raises(ValueError):
        audit.read_ledger(hidden)
    missing = tmp_path / "missing.db"
    with pytest.raises(SystemExit) as exc:
        audit.main(["--live-db", str(missing)])
    assert exc.value.code == 1
    assert not list(tmp_path.iterdir())
    assert audit.main(["--self-check"]) == 0
    assert "PASS" in capsys.readouterr().out


def test_vps_override_files_are_explicit_and_defaults_stay_safe():
    directory = Path(__file__).resolve().parents[1] / "deploy/systemd"
    service = directory / "quantcore-canary.service"
    timer = directory / "quantcore-canary.timer"
    assert "--no-live" in service.read_text(encoding="utf-8")
    assert ":07:00 UTC" in timer.read_text(encoding="utf-8")
    assert service.with_name(service.name + ".live-override.example").read_text(encoding="utf-8") == (
        "[Service]\nExecStart=\nExecStart=/usr/bin/flock --wait 600 /var/lib/quantcore/market-data.lock "
        "/usr/local/bin/uv run --frozen qc live-step --config configs/live_canary_s2d.yaml "
        "--live --i-confirm-live-orders --notify\n"
    )
    assert timer.with_name(timer.name + ".live-override.example").read_text(encoding="utf-8") == (
        "[Timer]\nOnCalendar=\nOnCalendar=*-*-* 00,04,08,12,16,20:01:00 UTC\n"
        "AccuracySec=1s\nRandomizedDelaySec=0\n"
    )
