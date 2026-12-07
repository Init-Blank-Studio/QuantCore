from __future__ import annotations

import codecs
import csv
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from quantcore.ops import lighter_tax_export as tax


YEAR = 2026
STAMP = datetime(2026, 12, 31, 12, tzinfo=timezone.utc)
PNL = "lighter_tax_pnl_events_2026.csv"
TRANSFERS = "lighter_tax_transfers_2026.csv"


def event(kind="FILL", key="t1", **changes):
    return {
        "utc_timestamp": "2026-03-10T09:00:00Z",
        "event_type": kind,
        "market": "BTC-PERP",
        "side": "BUY",
        "asset": "USDC",
        "quantity_raw": "0.001234567890123456789012345678901234500",
        "price_raw": "19999.00000000000000000001",
        "notional_raw": "12.123456789123456789012345678901234500",
        "fee_raw": "0.10000000",
        "realized_pnl_raw": "-1.235",
        "funding_raw": "-0.012500",
        "venue_event_id": key,
        "tx_hash": "0xabc",
        "chain_id": 1,
        "reconciliation_status": "MATCHED",
        **changes,
    }


def raw_file(path, records):
    payload = b"".join(
        (json.dumps(row, ensure_ascii=False) if isinstance(row, dict) else row).encode("utf-8") + b"\r\n"
        for row in records
    )
    path.write_bytes(payload)
    return path


def rates_file(path, rate="0.923456789012345678901234567890", source="归档官方汇率"):
    path.write_text(f"date,asset,eur_rate,source\n2026-03-10,USDC,{rate},{source}\n", encoding="utf-8-sig")
    return path


def read_rows(directory, name):
    payload = (directory / name).read_bytes()
    assert payload.startswith(codecs.BOM_UTF8)
    with (directory / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def hash_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_event_categories_exact_decimals_and_manifest(tmp_path):
    kinds = ("FILL", "FEE", "FUNDING", "LIQUIDATION", "ADL", "DEPOSIT", "WITHDRAWAL", "INTERNAL_TRANSFER")
    fx = rates_file(tmp_path / "fx.csv")
    raw = raw_file(tmp_path / "archive.jsonl", [event(k, "same-id") for k in kinds])
    out = tmp_path / "out"
    data = tax.export_tax_csv(raw_events=raw, fx_csv=fx, year=YEAR, out_dir=out, exported_utc=STAMP)
    pnl = {r["event_type"]: r for r in read_rows(out, PNL)}
    moves = {r["event_type"]: r for r in read_rows(out, TRANSFERS)}
    assert set(pnl) == set(kinds[:5])
    assert set(moves) == set(kinds[5:])
    fill = pnl["FILL"]
    source = event()
    for name in tax.AMOUNTS:
        assert fill[name] == source[name]
    assert fill["chain_id"] == "1"
    assert fill["eur_fx_date"] == "2026-03-10"
    assert fill["eur_fx_source"] == "归档官方汇率"
    # Exact expected product derived using integer coefficients, not decimal context rounding.
    a = Decimal(source["notional_raw"]).as_tuple()
    b = Decimal(fill["eur_fx_rate"]).as_tuple()
    product = int("".join(map(str, a.digits))) * int("".join(map(str, b.digits)))
    exact = Decimal((0, tuple(map(int, str(product))), a.exponent + b.exponent))
    assert fill["eur_value"] == format(exact, "f")
    assert pnl["FUNDING"]["eur_value"].startswith("-")
    assert moves["WITHDRAWAL"]["eur_value_basis"] == "quantity_raw"
    assert fill["raw_record_sha256"] == hashlib.sha256(raw.read_bytes().split(b"\r\n", 1)[0]).hexdigest()
    assert data["rows"] == 8
    assert data["duplicates_skipped"] == 0
    assert data["warnings"] == []
    assert data["sources"]["raw_events"]["sha256"] == hash_of(raw)
    assert data["sources"]["fx_csv"]["sha256"] == hash_of(fx)
    assert data["outputs"][PNL]["rows"] == 5
    assert data["outputs"][TRANSFERS]["rows"] == 3
    for name in (PNL, TRANSFERS):
        assert data["outputs"][name]["sha256"] == hash_of(out / name)
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8")) == data
    assert "BMF" in data["tax_note"] and "Steuerberater" in data["tax_note"]
    second = tmp_path / "second"
    tax.export_tax_csv(raw_events=raw, fx_csv=fx, year=YEAR, out_dir=second, exported_utc=STAMP)
    assert (out / "manifest.json").read_bytes() == (second / "manifest.json").read_bytes()


def test_utc_year_fractional_order_and_missing_fx(tmp_path):
    records = [
        event(key="outside-left", utc_timestamp="2026-01-01T00:01:00+01:00"),
        event(key="first", utc_timestamp="2025-12-31T23:59:59-00:01"),
        event(key="same-second-later", utc_timestamp="2026-06-07T06:00:00.000000003+02:00"),
        event(key="same-second", utc_timestamp="2026-06-07T04:00:00Z"),
        event(key="last", utc_timestamp="2027-01-01T00:59:59.999999999+01:00",
              reconciliation_status="UNRECONCILED"),
        event(key="outside-right", utc_timestamp="2026-12-31T23:59:59-01:00"),
    ]
    raw = raw_file(tmp_path / "raw.jsonl", records)
    out = tmp_path / "out"
    data = tax.export_tax_csv(raw_events=raw, year=YEAR, out_dir=out)
    rows = read_rows(out, PNL)
    assert [r["venue_event_id"] for r in rows] == ["first", "same-second", "same-second-later", "last"]
    assert rows[-1]["utc_timestamp"] == "2026-12-31T23:59:59.999999999Z"
    assert rows[-1]["eur_fx_date"] == "2026-12-31"
    assert all(r["eur_value"] == "MISSING_FX" and r["eur_fx_rate"] == "" for r in rows)
    assert data["missing_fx_rows"] == 4 and data["unreconciled_rows"] == 1
    assert data["warnings"] == ["MISSING_FX", "UNRECONCILED"]


def test_readonly_wal_sees_commits_preserves_database_and_sidecars(tmp_path, monkeypatch):
    db = tmp_path / "source.sqlite"
    connect = sqlite3.connect
    with connect(db) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE lighter_tax_events(raw_json TEXT NOT NULL)")
        writer.execute("INSERT INTO lighter_tax_events VALUES (?)", (json.dumps(event(key="wal-visible")),))
        writer.commit()
        writer.execute("BEGIN")
        writer.execute("INSERT INTO lighter_tax_events VALUES (?)", (json.dumps(event(key="not-committed")),))
        shm = Path(str(db) + "-shm")
        shm_before = (shm.stat().st_mtime_ns, shm.stat().st_size)
        candidates = [db, Path(str(db) + "-wal")]
        before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in candidates}
        calls = []

        def observe(database, **kwargs):
            calls.append((database, kwargs))
            return connect(database, **kwargs)

        monkeypatch.setattr(tax.sqlite3, "connect", observe)
        out = tmp_path / "out"
        data = tax.export_tax_csv(db=db, out_dir=out, year=YEAR)
        assert [r["venue_event_id"] for r in read_rows(out, PNL)] == ["wal-visible"]
        assert len(calls) == 1
        assert calls[0][0].startswith("file:") and calls[0][0].endswith("?mode=ro")
        assert "archive.sqlite" in calls[0][0] and calls[0][1] == {"uri": True}
        assert data["sources"]["db"]["sha256"] == hashlib.sha256(before[db][1]).hexdigest()
        assert data["sources"]["db"]["wal_sha256"] == hashlib.sha256(before[candidates[1]][1]).hexdigest()
        assert before == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in candidates}
        assert shm_before == (shm.stat().st_mtime_ns, shm.stat().st_size)
        writer.rollback()
    writer.close()


def test_db_and_jsonl_dedup_prefer_explicit_match(tmp_path):
    db = tmp_path / "db.sqlite"
    duplicate = event(reconciliation_status="UNRECONCILED")
    with sqlite3.connect(db) as writer:
        writer.execute("CREATE TABLE lighter_tax_events(raw_json TEXT)")
        writer.execute("INSERT INTO lighter_tax_events VALUES (?)", (json.dumps(duplicate),))
    writer.close()
    raw = raw_file(tmp_path / "raw.jsonl", [event(), event(reconciliation_status="DUPLICATE_SKIPPED"),
                                            event("FUNDING")])
    out = tmp_path / "out"
    data = tax.export_tax_csv(db=db, raw_events=raw, out_dir=out, year=YEAR)
    assert data["rows"] == 2 and data["duplicates_skipped"] == 2
    assert data["reconciliation_status_counts"] == {"MATCHED": 2, "UNRECONCILED": 0, "DUPLICATE_SKIPPED": 2}
    assert [r["reconciliation_status"] for r in read_rows(out, PNL)] == ["MATCHED", "MATCHED"]


def test_conflicting_duplicates_and_orphan_skip_fail_closed(tmp_path):
    raw = raw_file(tmp_path / "raw.jsonl", [event(), event(price_raw="1000")])
    out = tmp_path / "rejected"
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        tax.export_tax_csv(raw_events=raw, out_dir=out, year=YEAR)
    assert not out.exists()
    raw_file(raw, [event(reconciliation_status="DUPLICATE_SKIPPED")])
    with pytest.raises(ValueError, match="no retained primary"):
        tax.export_tax_csv(raw_events=raw, out_dir=out, year=YEAR)
    assert not out.exists()


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Inf", "1_000", "1e1001", True, {"number": 7}])
def test_bad_amount_fails_before_publication(tmp_path, bad):
    raw = raw_file(tmp_path / "raw.jsonl", [event(), event(key="bad", price_raw=bad)])
    out = tmp_path / "rejected"
    with pytest.raises(ValueError, match="price_raw"):
        tax.export_tax_csv(raw_events=raw, out_dir=out, year=YEAR)
    assert not out.exists()


def test_unquoted_number_preserves_precision_and_nonfinite_json_rejected(tmp_path):
    value = "0.0123456789012345678901234567890000"
    sample = json.dumps(event(price_raw="REPLACE_ME"))
    raw = raw_file(tmp_path / "raw.jsonl", [sample.replace('"REPLACE_ME"', value)])
    out = tmp_path / "one"
    tax.export_tax_csv(raw_events=raw, out_dir=out, year=YEAR)
    assert read_rows(out, PNL)[0]["price_raw"] == value
    raw_file(raw, [sample.replace('"REPLACE_ME"', "NaN")])
    with pytest.raises(ValueError, match="Invalid JSON number"):
        tax.export_tax_csv(raw_events=raw, out_dir=tmp_path / "two", year=YEAR)


def test_absent_basis_is_visible_and_invalid_fx_rejected(tmp_path):
    raw = raw_file(tmp_path / "raw.jsonl", [event("ADL", realized_pnl_raw=None)])
    fx = rates_file(tmp_path / "fx.csv")
    out = tmp_path / "out"
    data = tax.export_tax_csv(raw_events=raw, fx_csv=fx, out_dir=out, year=YEAR)
    assert read_rows(out, PNL)[0]["eur_value"] == "MISSING_AMOUNT"
    assert data["warnings"] == ["MISSING_AMOUNT"]
    assert data["missing_amount_rows"] == 1
    rates_file(fx, rate="0")
    with pytest.raises(ValueError, match="Non-positive"):
        tax.export_tax_csv(raw_events=raw, fx_csv=fx, out_dir=tmp_path / "invalid", year=YEAR)


def test_immutable_publication_and_cli_errors(tmp_path, capsys):
    raw = raw_file(tmp_path / "raw.jsonl", [event()])
    out = tmp_path / "out"
    argv = ["--raw-events", str(raw), "--year", str(YEAR), "--out-dir", str(out)]
    assert tax.main(argv) == 0
    assert "1 missing FX" in capsys.readouterr().out
    hashes = {p.name: hash_of(p) for p in out.iterdir()}
    assert tax.main(argv) == 2
    assert "already exists" in capsys.readouterr().err
    assert hashes == {p.name: hash_of(p) for p in out.iterdir()}


def test_spreadsheet_formula_and_empty_source_do_not_fake_results(tmp_path):
    raw = raw_file(tmp_path / "raw.jsonl", [event(market="=1+2")])
    with pytest.raises(ValueError, match="unsafe spreadsheet prefix"):
        tax.export_tax_csv(raw_events=raw, out_dir=tmp_path / "invalid", year=YEAR)
    db = tmp_path / "absent.sqlite"
    with pytest.raises(FileNotFoundError):
        tax.export_tax_csv(db=db, out_dir=tmp_path / "missing", year=YEAR)
    assert not db.exists()

def test_readonly_archive_without_shm_does_not_create_source_sidecars(tmp_path):
    writer_db = tmp_path / "writer.sqlite"
    archive = tmp_path / "archived.sqlite"
    archived_wal = Path(str(archive) + "-wal")
    writer = sqlite3.connect(writer_db)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE lighter_tax_events(raw_json TEXT)")
        writer.execute("INSERT INTO lighter_tax_events VALUES (?)", (json.dumps(event()),))
        writer.commit()
        archive.write_bytes(writer_db.read_bytes())
        archived_wal.write_bytes(Path(str(writer_db) + "-wal").read_bytes())
    finally:
        writer.close()
    try:
        for path in (archive, archived_wal):
            path.chmod(0o444)
        before = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in (archive, archived_wal)}
        assert tax.export_tax_csv(db=archive, year=YEAR, out_dir=tmp_path / "out")["rows"] == 1
        assert before == {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in (archive, archived_wal)}
        assert not Path(str(archive) + "-shm").exists()
    finally:
        for path in (archive, archived_wal):
            path.chmod(0o666)


def test_partial_publication_keeps_no_csv_or_manifest(tmp_path, monkeypatch):
    raw = raw_file(tmp_path / "raw.jsonl", [event()])
    out = tmp_path / "out"
    out.mkdir()
    existing = out / "independent.txt"
    existing.write_text("unchanged", encoding="utf-8")
    link = tax.os.link

    def stop_after_first(src, dst):
        if dst.name == TRANSFERS:
            raise OSError("injected publication failure")
        return link(src, dst)

    monkeypatch.setattr(tax.os, "link", stop_after_first)
    with pytest.raises(OSError, match="publication failure"):
        tax.export_tax_csv(raw_events=raw, year=YEAR, out_dir=out)
    assert list(out.iterdir()) == [existing]
    assert existing.read_text(encoding="utf-8") == "unchanged"
