"""Export Lighter archive evidence to two read-only-source tax workpapers."""

from __future__ import annotations

import argparse
import codecs
import csv
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
from tempfile import TemporaryDirectory
from typing import BinaryIO


PNL_TYPES = frozenset({"FILL", "FEE", "FUNDING", "LIQUIDATION", "ADL"})
TRANSFER_TYPES = frozenset({"DEPOSIT", "WITHDRAWAL", "INTERNAL_TRANSFER"})
STATUSES = ("MATCHED", "UNRECONCILED", "DUPLICATE_SKIPPED")
AMOUNTS = ("quantity_raw", "price_raw", "notional_raw", "fee_raw", "realized_pnl_raw", "funding_raw")
DETAILS = ("market", "side", "asset", "venue_event_id", "tx_hash", "chain_id")
EUR_BASIS = {
    "FILL": "notional_raw",
    "FEE": "fee_raw",
    "FUNDING": "funding_raw",
    "LIQUIDATION": "realized_pnl_raw",
    "ADL": "realized_pnl_raw",
    "DEPOSIT": "quantity_raw",
    "WITHDRAWAL": "quantity_raw",
    "INTERNAL_TRANSFER": "quantity_raw",
}
COLUMNS = (
    "utc_timestamp", "event_type", "market", "side", "asset", *AMOUNTS,
    "venue_event_id", "tx_hash", "chain_id",
    "eur_fx_date", "eur_fx_rate", "eur_fx_source", "eur_value", "eur_value_basis",
    "raw_record_sha256", "reconciliation_status",
)
TAX_NOTE = (
    "本导出仅作遵循德国联邦财政部（BMF）2025-03-06 记录留存指引的原始凭据底稿。"
    "税务定性与申报判断须交德国持牌税务师（Steuerberater）核定。"
)
TIMESTAMP = re.compile(
    r"(?P<seconds>[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})"
    r"(?:\.(?P<fraction>[0-9]{1,9}))?(?P<offset>Z|[+-][0-9]{2}:[0-9]{2})"
)
AMOUNT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
ASSET = re.compile(r"[A-Z0-9][A-Z0-9._-]{0,31}")
TABLE = "lighter_tax_events"


@dataclass(frozen=True)
class Event:
    timestamp: str
    time_key: tuple[str, str]
    kind: str
    details: dict[str, str]
    amounts: dict[str, Decimal | None]
    digest: str
    status: str

    @property
    def key(self) -> tuple[str, str]:
        return self.kind, self.details["venue_event_id"]

    def content(self) -> tuple:
        return self.time_key, self.details, self.amounts


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_state(path: Path) -> tuple[int, int, int, int] | None:
    try:
        info = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{path.name} must be a regular file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _hash_stream(source: BinaryIO, target: BinaryIO | None = None) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
        if target is not None:
            target.write(chunk)
    return digest.hexdigest()


def _hash_file(path: Path, copy_to: Path | None = None) -> str:
    with path.open("rb") as stream:
        if copy_to is None:
            return _hash_stream(stream)
        with copy_to.open("xb") as target:
            return _hash_stream(stream, target)


def _read_stable(path: Path) -> tuple[bytes, dict]:
    before = _file_state(path)
    if before is None:
        raise FileNotFoundError(path)
    raw = path.read_bytes()
    if _file_state(path) != before or len(raw) != before[2]:
        raise ValueError(f"{path.name} changed during read")
    return raw, {"file": path.name, "sha256": _sha(raw), "bytes": len(raw)}


def _db_records(db: Path):
    # Directly connecting to an archived WAL can touch its shared-memory file.
    # SQLite receives only a private DB+WAL copy and rebuilds its own SHM.
    wal = db.with_name(db.name + "-wal")
    journal = db.with_name(db.name + "-journal")
    paths = (db, wal, journal)
    states = tuple(map(_file_state, paths))
    if states[0] is None:
        raise FileNotFoundError(db)
    if states[2] is not None:
        raise ValueError("Rollback journal present; supply a stable SQLite WAL archive")
    with TemporaryDirectory(prefix="lighter-tax-sqlite-") as directory:
        private = Path(directory) / "archive.sqlite"
        copies = (private, private.with_name(private.name + "-wal"))
        hashes = [_hash_file(p, q) if s is not None else None
                  for p, q, s in zip(paths[:2], copies, states[:2], strict=True)]
        if (tuple(map(_file_state, paths)) != states
                or [_hash_file(p) if s is not None else None
                    for p, s in zip(paths[:2], states[:2], strict=True)] != hashes
                or tuple(map(_file_state, paths)) != states):
            raise ValueError("SQLite DB/WAL changed during capture; retry with a stable archive")
        evidence = {
            "file": db.name, "sha256": hashes[0], "bytes": states[0][2],
            "wal_file": wal.name if states[1] else None, "wal_sha256": hashes[1],
            "wal_bytes": states[1][2] if states[1] else None,
        }
        connection = sqlite3.connect(private.as_uri() + "?mode=ro", uri=True)
        try:
            connection.execute("PRAGMA query_only=ON")
            connection.execute("PRAGMA trusted_schema=OFF")
            connection.execute("BEGIN")
            row = connection.execute(
                "SELECT type, sql FROM sqlite_schema WHERE name = ?", (TABLE,)
            ).fetchone()
            if row is None or row[0] != "table" or not row[1].upper().startswith("CREATE TABLE"):
                raise ValueError(f"Expected a regular {TABLE} table containing raw_json TEXT")
            if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("SQLite integrity check failed")
            records = []
            for (record,) in connection.execute("SELECT raw_json FROM lighter_tax_events"):
                if not isinstance(record, str):
                    raise ValueError("SQLite raw_json must be TEXT")
                records.append(record.encode("utf-8"))
            return records, evidence
        finally:
            connection.close()


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Repeated JSON key {key!r}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON number {value}")


def _decimal(value, field, *, required=False) -> Decimal | None:
    if value is None or value == "":
        if required:
            raise ValueError(f"{field} is required")
        return None
    # In-memory floats already lost source precision. JSON floats are parsed as Decimal.
    if type(value) not in (int, str, Decimal):
        raise ValueError(f"{field} must be an exact decimal")
    raw = str(value)
    if len(raw) > 1024 or not AMOUNT.fullmatch(raw):
        raise ValueError(f"{field} must be a finite decimal")
    try:
        number = Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError(f"{field} must be a finite decimal") from exc
    if (not number.is_finite() or abs(number.adjusted()) > 1000
            or abs(number.as_tuple().exponent) > 1000):
        raise ValueError(f"{field} is outside the supported decimal precision")
    return number


def _text(value, label, *, required=False) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str) or value != value.strip():
        raise ValueError(f"{label} must be a text field without surrounding whitespace")
    if (required and not value) or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"{label} is missing or contains control characters")
    if value and value[0] in "=+-@":
        raise ValueError(f"{label} has an unsafe spreadsheet prefix")
    return value


def _asset(value) -> str:
    value = _text(value, "asset", required=True)
    if not ASSET.fullmatch(value):
        raise ValueError("asset must be an uppercase settlement asset code")
    return value


def _timestamp(value: str) -> tuple[str, tuple[str, str]]:
    match = TIMESTAMP.fullmatch(_text(value, "utc_timestamp", required=True))
    if not match:
        raise ValueError("utc_timestamp must be RFC3339 with an explicit offset")
    offset = match["offset"]
    if offset != "Z" and (int(offset[1:3]) > 23 or int(offset[4:]) > 59 or offset == "-00:00"):
        raise ValueError("utc_timestamp must have a known, valid offset")
    seconds = datetime.fromisoformat(match["seconds"] + offset).astimezone(timezone.utc)
    base = seconds.isoformat(timespec="seconds").removesuffix("+00:00")
    fraction = (match["fraction"] or "").rstrip("0")
    return base + ("." + fraction if fraction else "") + "Z", (base, fraction.ljust(9, "0"))


def _event(record: bytes) -> Event:
    row = json.loads(record.decode("utf-8"), parse_float=Decimal,
                     parse_constant=_invalid_constant, object_pairs_hook=_unique_pairs)
    if not isinstance(row, dict):
        raise ValueError("Raw event must be a JSON object")
    stamp, time_key = _timestamp(row.get("utc_timestamp"))
    kind = _text(row.get("event_type"), "event_type", required=True)
    if kind not in PNL_TYPES | TRANSFER_TYPES:
        raise ValueError(f"Unrecognized event_type {kind!r}")
    details = {}
    for key in DETAILS:
        value = row.get(key)
        if key in ("chain_id", "venue_event_id") and type(value) is int:
            value = str(value)
        details[key] = _asset(value) if key == "asset" else _text(value, key, required=key == "venue_event_id")
    amounts = {key: _decimal(row.get(key), key) for key in AMOUNTS}
    status = _text(row.get("reconciliation_status", "UNRECONCILED"), "reconciliation_status")
    if status not in STATUSES:
        raise ValueError("Invalid reconciliation_status")
    return Event(stamp, time_key, kind, details, amounts, _sha(record), status)


def _fx(raw: bytes) -> dict[tuple[str, str], tuple[Decimal, str]]:
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    expected = {"date", "asset", "eur_rate", "source"}
    if reader.fieldnames is None or len(reader.fieldnames) != 4 or set(reader.fieldnames) != expected:
        raise ValueError("FX CSV columns must be date,asset,eur_rate,source")
    rates = {}
    for row in reader:
        if set(row) != expected or any(v is None for v in row.values()):
            raise ValueError(f"Malformed FX CSV row {reader.line_num}")
        day = row["date"]
        if date.fromisoformat(day).isoformat() != day:
            raise ValueError(f"FX date must be YYYY-MM-DD at line {reader.line_num}")
        key = day, _asset(row["asset"])
        rate = _decimal(row["eur_rate"], "eur_rate", required=True)
        source = _text(row["source"], "FX source", required=True)
        if rate <= 0 or key in rates:
            raise ValueError(f"Non-positive or duplicate FX rate at line {reader.line_num}")
        rates[key] = rate, source
    return rates


def _collect(records, year: int):
    selected, duplicates = {}, 0
    for raw in records:
        event = _event(raw)
        if int(event.timestamp[:4]) != year:
            continue
        previous = selected.get(event.key)
        if previous is not None:
            if event.content() != previous.content():
                raise ValueError(f"Conflicting duplicate for {event.key}")
            duplicates += 1
        # Prefer an explicit match over an unreviewed archive entry. The raw
        # hash is a stable tiebreaker independent of source ordering.
        if previous is None or (STATUSES.index(event.status), event.digest) < (
            STATUSES.index(previous.status), previous.digest
        ):
            selected[event.key] = event
    events = sorted(selected.values(), key=lambda event: (event.time_key, event.key))
    if any(event.status == "DUPLICATE_SKIPPED" for event in events):
        raise ValueError("Duplicate-only archive entry has no retained primary record")
    return events, duplicates


def _format(value: Decimal | None) -> str:
    return "" if value is None else format(value, "f")


def _make_row(event: Event, fx):
    day = event.timestamp[:10]
    basis = EUR_BASIS[event.kind]
    amount = event.amounts[basis]
    found = fx.get((day, event.details["asset"]))
    rate, source = found if found else (None, "")
    if rate is None:
        value = "MISSING_FX"
    elif amount is None:
        value = "MISSING_AMOUNT"
    else:
        with localcontext() as context:
            context.prec = len(amount.as_tuple().digits) + len(rate.as_tuple().digits)
            value = _format(amount * rate)
    return {
        "utc_timestamp": event.timestamp, "event_type": event.kind, **event.details,
        **{key: _format(number) for key, number in event.amounts.items()},
        "eur_fx_date": day, "eur_fx_rate": _format(rate), "eur_fx_source": source,
        "eur_value": value, "eur_value_basis": basis, "raw_record_sha256": event.digest,
        "reconciliation_status": event.status,
    }, found is None, amount is None


def _publish(out_dir: Path, tables, manifest: dict) -> None:
    targets = [out_dir / item for item in (*tables, "manifest.json")]
    if any(os.path.lexists(p) for p in targets):
        raise FileExistsError("Export already exists; choose a fresh archive directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    created = []
    with TemporaryDirectory(prefix=".lighter-tax-stage-", dir=out_dir) as directory:
        stage = Path(directory)
        for name, rows in tables.items():
            path = stage / name
            with path.open("x", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\r\n")
                writer.writeheader()
                writer.writerows(rows)
                stream.flush()
                os.fsync(stream.fileno())
            manifest["outputs"][name] = {
                "sha256": _hash_file(path), "bytes": path.stat().st_size, "rows": len(rows),
            }
        with (stage / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            for target in targets:
                # The staging files are on this filesystem. Link exclusively,
                # with the complete manifest published last as the commit marker.
                os.link(stage / target.name, target)
                created.append(target)
        except OSError:
            for target in reversed(created):
                target.unlink()
            raise


def export_tax_csv(
    *, year: int, out_dir: str | Path, db: str | Path | None = None,
    raw_events: str | Path | None = None, fx_csv: str | Path | None = None,
    exported_utc: datetime | None = None,
) -> dict:
    """Export a calendar year from a Lighter archive, returning the manifest."""
    if type(year) is not int or not 1 <= year <= 9999:
        raise ValueError("year must be a calendar year")
    if db is None and raw_events is None:
        raise ValueError("Supply --db and/or --raw-events")
    when = exported_utc if exported_utc is not None else datetime.now(timezone.utc)
    if when.utcoffset() is None:
        raise ValueError("exported_utc requires timezone information")
    sources, records = {}, []
    if db is not None:
        records, sources["db"] = _db_records(Path(db).absolute())
    if raw_events is not None:
        raw, sources["raw_events"] = _read_stable(Path(raw_events))
        raw = raw.removeprefix(codecs.BOM_UTF8)
        records.extend(record.removesuffix(b"\r") for record in raw.split(b"\n") if record.strip())
    rates = {}
    if fx_csv is not None:
        raw, sources["fx_csv"] = _read_stable(Path(fx_csv))
        rates = _fx(raw)
    events, duplicates = _collect(records, year)
    pnl_name = f"lighter_tax_pnl_events_{year:04d}.csv"
    transfer_name = f"lighter_tax_transfers_{year:04d}.csv"
    tables = {pnl_name: [], transfer_name: []}
    missing_fx = missing_amount = unmatched = 0
    for event in events:
        row, fx_missing, amount_missing = _make_row(event, rates)
        tables[pnl_name if event.kind in PNL_TYPES else transfer_name].append(row)
        missing_fx += fx_missing
        missing_amount += amount_missing
        unmatched += event.status == "UNRECONCILED"
    manifest = {
        "schema_version": 1,
        "exported_utc": when.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "year": year, "sources": sources, "outputs": {},
        "rows": len(events), "duplicates_skipped": duplicates, "missing_fx_rows": missing_fx,
        "missing_amount_rows": missing_amount, "unreconciled_rows": unmatched,
        "reconciliation_status_counts": {
            "MATCHED": len(events) - unmatched, "UNRECONCILED": unmatched, "DUPLICATE_SKIPPED": duplicates,
        },
        "warnings": [name for name, count in (
            ("MISSING_FX", missing_fx), ("MISSING_AMOUNT", missing_amount), ("UNRECONCILED", unmatched),
        ) if count],
        "raw_record_digest_scope": "Exact UTF-8 JSON text, excluding file BOM and record line ending",
        "fx_convention": "EUR per unit of settlement asset, exact UTC event date",
        "tax_note": TAX_NOTE,
    }
    _publish(Path(out_dir), tables, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="Archived SQLite DB with lighter_tax_events(raw_json)")
    parser.add_argument("--raw-events", type=Path, help="Archived input JSONL")
    parser.add_argument("--fx-csv", type=Path, help="Offline CSV with date,asset,eur_rate,source")
    parser.add_argument("--year", type=int, required=True, help="UTC calendar year")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        data = export_tax_csv(**vars(args))
    except (ValueError, sqlite3.Error, OSError, csv.Error, InvalidOperation, OverflowError) as exc:
        print(f"Lighter tax export failed: {exc}", file=sys.stderr)
        return 2
    print(
        f"Exported {data['rows']} rows, skipped {data['duplicates_skipped']} duplicates, "
        f"{data['missing_fx_rows']} missing FX, {data['unreconciled_rows']} unreconciled."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
