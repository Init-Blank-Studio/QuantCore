#!/usr/bin/env python3
"""Export QuantCore runtime state into a backup outside the repository."""

from __future__ import annotations

import sys

if sys.version_info < (3, 12):
    print("Python 3.12+ is required. Run: uv run --frozen --no-env-file python deploy/export_state.py --out \"$env:USERPROFILE\\QuantCore-backups\"", file=sys.stderr)
    raise SystemExit(2)

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


DB_SUFFIXES = {".db", ".sqlite", ".sqlite3"}
MARKET_DIRS = ("ohlcv", "funding", "binance_hist")


def _private_component(name: str) -> bool:
    name = name.casefold()
    return (name == ".env" or name.startswith(".env.") or name in {"logs", "notes"}
            or name.endswith(".canary.lock"))


def _files(root: Path, directory: Path):
    if directory.is_symlink() or not directory.is_dir() or directory.resolve() != directory:
        return
    for parent, dirs, names in os.walk(directory, followlinks=False):
        parent = Path(parent)
        dirs[:] = sorted(d for d in dirs if not _private_component(d) and not (parent / d).is_symlink()
                         and (parent / d).resolve() == parent / d)
        for name in sorted(names):
            path = parent / name
            if (not _private_component(name) and not path.is_symlink() and path.resolve().is_relative_to(root)
                    and stat.S_ISREG(path.stat().st_mode)):
                yield path


def _backup_database(source: Path, target: Path) -> dict:
    # mode=ro still participates in the live WAL. immutable=1 would ignore it.
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
        with closing(sqlite3.connect(target)) as dst:
            src.backup(dst)
            checks = dst.execute("PRAGMA integrity_check").fetchall()
            if checks != [("ok",)]:
                raise ValueError(f"SQLite integrity check failed for {source.name}")
            has_snapshots = dst.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='snapshots'"
            ).fetchone()
            watermarks = (dict(dst.execute("SELECT run_id, MAX(timestamp) FROM snapshots GROUP BY run_id"))
                          if has_snapshots else {})
            dst.execute("PRAGMA journal_mode=DELETE")
    return {"integrity_check": "ok", "latest_snapshot_by_run_id": watermarks}


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def export_state(root: Path, out: Path, *, include_market_cache: bool = False) -> tuple[Path, Path]:
    root, out = root.resolve(), out.resolve()
    if out.is_relative_to(root):
        raise ValueError("--out must be outside the QuantCore repository")
    if (root / "KILL_SWITCH").exists():
        print("WARNING: KILL_SWITCH is active at source; recreate it separately on the target if needed.",
              file=sys.stderr)
    out.mkdir(parents=True, exist_ok=True)
    data = root / "data"
    selected = {
        path: True for path in _files(root, data) if path.suffix.casefold() in DB_SUFFIXES
    }
    selected.update((p, False) for p in _files(root, root / "experiments") if p.suffix.casefold() == ".jsonl")
    selected.update((p, False) for p in _files(root, root / "reports") if p.suffix.casefold() in {".md", ".json"})
    if include_market_cache:
        for name in MARKET_DIRS:
            for path in _files(root, data / name):
                if path.suffix.casefold() == ".parquet":
                    selected.setdefault(path, False)
    now = datetime.now(timezone.utc)
    archive_name = f"quantcore-state-{now:%Y%m%dT%H%M%S%fZ}.zip"
    manifest = {"created_at_utc": now.isoformat(), "archive": archive_name,
                "includes_market_cache": include_market_cache, "files": [], "sqlite": {}}
    archive, manifest_path = out / archive_name, out / "manifest.json"
    with TemporaryDirectory(dir=out, prefix=".qc-export-") as temp:
        stage = Path(temp)
        with ZipFile(stage / archive_name, "x", compression=ZIP_DEFLATED) as bundle:
            for source, is_db in sorted(selected.items()):
                relative = source.relative_to(root).as_posix()
                copy = stage / "payload"
                try:
                    if is_db:
                        manifest["sqlite"][relative] = _backup_database(source, copy)
                    else:
                        shutil.copyfile(source, copy)
                    manifest["files"].append({
                        "path": relative, "size": copy.stat().st_size, "sha256": _digest(copy),
                    })
                    bundle.write(copy, relative)
                finally:
                    copy.unlink(missing_ok=True)
            serialized = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
            bundle.writestr("manifest.json", serialized.encode("utf-8"))
        marker = stage / manifest_path.name
        marker.write_bytes(serialized.encode("utf-8"))
        (stage / archive_name).chmod(0o600)
        marker.chmod(0o600)
        (stage / archive_name).replace(archive)
        marker.replace(manifest_path)
    return archive, manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--include-market-cache", action="store_true")
    args = parser.parse_args()
    try:
        archive, manifest = export_state(Path(__file__).resolve().parents[1], args.out,
                                         include_market_cache=args.include_market_cache)
    except (OSError, sqlite3.Error, ValueError) as exc:
        parser.exit(1, f"State export failed: {exc}\n")
    print(archive)
    print(manifest)


if __name__ == "__main__":
    main()
