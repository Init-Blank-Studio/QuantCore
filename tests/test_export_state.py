"""State export tests using only temporary repositories and an active WAL."""

from contextlib import closing
import hashlib
import json
from pathlib import Path
import runpy
import sqlite3
from zipfile import ZipFile

import pytest


EXPORT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "deploy/export_state.py"))["export_state"]


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "repo"
    for folder in ("data/ohlcv", "data/funding", "data/binance_hist", "reports", "experiments", "logs", "notes"):
        (root / folder).mkdir(parents=True)
    return root, tmp_path / "backup"


def test_live_wal_is_in_export_and_manifest_hashes_match(workspace, tmp_path, capsys):
    root, out = workspace
    paper = root / "data/quantcore_paper.db"
    for name in ("experiments/trials.jsonl", "reports/validate_oneshot.lock.json", "reports/forward.md",
                 "logs/run.json", "notes/private.json", "data/.env", ".env", "KILL_SWITCH",
                 "reports/live.canary.lock", "data/ohlcv/candles.parquet"):
        (root / name).write_bytes(b"synthetic content")
    for name in ("quantcore_live.db", "quantcore_live_s2d.db"):
        with closing(sqlite3.connect(root / "data" / name)) as database:
            database.execute("CREATE TABLE temp_state(x)")
    with closing(sqlite3.connect(paper)) as source:
        assert source.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        source.execute("PRAGMA wal_autocheckpoint=0")
        source.execute("CREATE TABLE snapshots(run_id TEXT, timestamp TEXT)")
        source.execute("INSERT INTO snapshots VALUES ('paper_s2d', '2026-01-01T00:00:00+00:00')")
        source.commit()
        source.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        source.execute("INSERT INTO snapshots VALUES ('paper_s2d', '2026-01-01T04:00:00+00:00')")
        source.execute("INSERT INTO snapshots VALUES ('paper_1a', '2026-01-01T04:00:00+00:00')")
        source.commit()
        wal = paper.with_name(paper.name + "-wal")
        before = wal.read_bytes()
        assert before
        archive, marker = EXPORT(root, out)
        assert wal.read_bytes() == before
        with ZipFile(archive) as bundle:
            assert bundle.testzip() is None
            content = json.loads(bundle.read("manifest.json"))
            assert bundle.read("manifest.json") == marker.read_bytes()
            assert set(bundle.namelist()) == {
                "manifest.json", "data/quantcore_paper.db", "data/quantcore_live.db", "data/quantcore_live_s2d.db",
                "experiments/trials.jsonl", "reports/validate_oneshot.lock.json", "reports/forward.md",
            }
            assert {row["path"] for row in content["files"]} == set(bundle.namelist()) - {"manifest.json"}
            for row in content["files"]:
                payload = bundle.read(row["path"])
                assert len(payload) == row["size"] and hashlib.sha256(payload).hexdigest() == row["sha256"]
            saved = tmp_path / "restored.db"
            saved.write_bytes(bundle.read("data/quantcore_paper.db"))
        with closing(sqlite3.connect(saved)) as copy:
            assert copy.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            assert copy.execute("SELECT COUNT(*) FROM snapshots").fetchone() == (3,)
        recorded = content["sqlite"]["data/quantcore_paper.db"]
        assert recorded["integrity_check"] == "ok"
        assert recorded["latest_snapshot_by_run_id"] == dict.fromkeys(
            ("paper_s2d", "paper_1a"), "2026-01-01T04:00:00+00:00",
        )
    assert "KILL_SWITCH" in capsys.readouterr().err


def test_market_cache_opt_in_and_inside_path_refusal(workspace):
    root, out = workspace
    inside = root / "copies"
    with pytest.raises(ValueError, match="outside"):
        EXPORT(root, inside)
    assert not inside.exists()
    files = [f"data/{folder}/cache.parquet" for folder in ("ohlcv", "funding", "binance_hist")]
    for name in (*files, "data/binance_hist/.env", "data/funding/private.canary.lock"):
        (root / name).write_bytes(b"synthetic")
    archive, marker = EXPORT(root, out, include_market_cache=True)
    assert json.loads(marker.read_bytes())["includes_market_cache"] is True
    with ZipFile(archive) as bundle:
        assert set(bundle.namelist()) == {*files, "manifest.json"}
