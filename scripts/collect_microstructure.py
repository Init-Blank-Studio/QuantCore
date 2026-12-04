#!/usr/bin/env python3
"""Run the public microstructure collector or inspect its local database."""

import argparse
import asyncio
import json
import sqlite3
from pathlib import Path

from quantcore.data.microstructure_collector import DEFAULT_DB, DEFAULT_SYMBOLS, collect_once, parse_symbols, status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="Collect once and print a JSON summary")
    mode.add_argument("--status", action="store_true", help="Inspect existing data without network requests")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--symbols", type=parse_symbols, default=DEFAULT_SYMBOLS,
                        help="Up to 12 comma-separated perpetual base assets; Deribit collects BTC and ETH")
    parser.add_argument("--timeout", type=float, default=10, help="Per-request timeout in seconds")
    parser.add_argument("--max-db-mb", type=float, default=1024, help="Disk limit in MiB, including SQLite sidecars")
    parser.add_argument("--retention-days", type=int, default=365)
    parser.add_argument("--no-ratios", action="store_true", help="Skip optional Binance long/short and taker ratios")
    args = parser.parse_args(argv)
    try:
        if args.status:
            result = status(args.db)
        else:
            result = asyncio.run(collect_once(
                args.db, symbols=args.symbols, timeout=args.timeout, max_db_mb=args.max_db_mb,
                retention_days=args.retention_days, ratios=not args.no_ratios,
            ))
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        # Keep potentially sensitive paths and upstream exception messages out of service logs.
        safe_message = str(exc) if isinstance(exc, RuntimeError) else None
        print(json.dumps({"error": type(exc).__name__, "detail": safe_message}, separators=(",", ":")))
        return 2
    print(json.dumps(result, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
