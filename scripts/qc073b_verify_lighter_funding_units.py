"""Cross-check recent Lighter funding settlements using public GETs only."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import sys

import httpx

API = "https://mainnet.zklighter.elliot.ai/api/v1/"
ROUTES = {"orderBookDetails", "fundings", "candles", "funding-rates"}
CORE = "BTC ETH SOL BNB XRP DOGE ADA AVAX LINK SUI LTC TRX".split()
HOUR = 3_600_000
ROOT = Path(__file__).resolve().parents[1]
FUNDING_DOC = "https://docs.lighter.xyz/trading/funding"


def get(client, route, key, **params):
    if route not in ROUTES:
        raise ValueError(f"Unexpected public API route: {route}")
    response = client.get(API + route, params=params)
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != 200 or not isinstance(payload.get(key), list):
        raise ValueError(f"{route} returned invalid public data")
    return payload[key]


def dec(value):
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("Non-finite funding or price field")
    return result


def sign(value):
    return int(value > 0) - int(value < 0)


def utc(stamp):
    return datetime.fromtimestamp(stamp / 1000, tz=timezone.utc).isoformat()


def choose_markets(markets, rates):
    available = [s for s in CORE if s in markets and s in rates]
    picked = [s for s in ("BTC", "ETH", "XRP", "SUI") if s in available]
    for side in (-1, 1):
        choices = [s for s in available if sign(rates[s]) == side]
        if choices and not any(s in choices for s in picked):
            picked.append(max(choices, key=lambda s: abs(rates[s])))
    for symbol in available:
        if len(picked) >= 3:
            break
        if symbol not in picked:
            picked.append(symbol)
    if len(picked) < 3:
        raise ValueError("Fewer than three core markets have verifiable public data")
    return picked


def evaluate(raw, close, snapshot, stamp):
    direction = raw["direction"]
    if direction not in ("long", "short"):
        raise ValueError("Unknown funding direction")
    rate, value = dec(raw["rate"]), dec(raw["value"])
    if close <= 0:
        raise ValueError("Nonpositive hourly close")
    side = 1 if direction == "long" else -1
    # Raw history normally carries magnitudes. A negative raw field is never
    # compatible with a long-pays event, irrespective of snapshot drift.
    sign_conflict = side == 1 and (rate < 0 or value < 0)
    implied = abs(rate) / 100 * close
    ratio = abs(value) / implied if implied else None
    # Use half the last reported digit for rate/value rounding. Three percent
    # covers basis between the trade close used here and the official index.
    rate_error = Decimal(1).scaleb(rate.as_tuple().exponent) / 2 / 100 * close
    value_error = Decimal(1).scaleb(value.as_tuple().exponent) / 2
    allowed = implied * Decimal(".03") + rate_error + value_error
    if not rate or not value:
        units = "NO_NONZERO_EVIDENCE" if abs(abs(value) - implied) <= allowed else "CONFLICT"
    else:
        correct = abs(abs(value) - implied) <= allowed
        # Reject cases where rounding alone could make a wrong scale plausible.
        units = ("SUPPORTED" if correct and Decimal(".5") < ratio < Decimal("1.5")
                 else "CONFLICT" if not correct else "INCONCLUSIVE")
    signed = side * abs(value)
    market_sign = sign(snapshot)
    return {
        "settled_at_utc": utc(stamp),
        "raw": {field: raw[field] for field in ("timestamp", "direction", "rate", "value")},
        "preceding_1h_close": str(close),
        "implied_usdc_per_base": str(implied),
        "value_to_implied_ratio": float(ratio) if ratio is not None else None,
        "max_rounding_and_basis_error_usdc": str(allowed),
        "units_check": units,
        "signed_rate_decimal": str(side * abs(rate) / 100),
        "signed_per_unit_usdc": str(signed),
        "long_one_base_cashflow_usdc": str(-signed),
        "short_one_base_cashflow_usdc": str(signed),
        "pays": direction if signed else "neither",
        "raw_sign_conflict": sign_conflict,
        "current_snapshot_sign_matches": market_sign == side if market_sign and signed else None,
    }


def audit(client, now):
    end = int(now.timestamp() * 1000) // HOUR * HOUR
    markets = {}
    for row in get(client, "orderBookDetails", "order_book_details"):
        symbol = row["symbol"]
        if (symbol in CORE and row["market_type"] == "perp" and row["status"] == "active"
                and row["is_frozen"] is False and row["market_deployer"] == "lighter"):
            if symbol in markets:
                raise ValueError(f"Duplicate active market: {symbol}")
            markets[symbol] = int(row["market_id"])
    rates = {}
    for row in get(client, "funding-rates", "funding_rates"):
        symbol = row["symbol"]
        if (row["exchange"] == "lighter" and symbol in markets
                and int(row["market_id"]) == markets[symbol]):
            if symbol in rates:
                raise ValueError(f"Duplicate current funding rate: {symbol}")
            rates[symbol] = dec(row["rate"])
    chosen = choose_markets(markets, rates)
    results = {}
    for symbol in chosen:
        params = dict(market_id=markets[symbol], resolution="1h", count_back=0)
        history = get(client, "fundings", "fundings", **params, start_timestamp=end - 26 * HOUR,
                      end_timestamp=end + 1_000)
        candles = get(client, "candles", "c", **params, start_timestamp=end - 26 * HOUR - 1,
                      end_timestamp=end - 1)
        closes = {int(row["t"]) + HOUR: dec(row["c"]) for row in candles if int(row["t"]) < end}
        by_hour = {}
        for raw in history:
            stamp = int(raw["timestamp"]) * 1000
            if stamp % HOUR or stamp in by_hour:
                raise ValueError(f"Duplicate or misaligned funding hour: {symbol}")
            if end - 24 * HOUR < stamp <= end and stamp in closes:
                by_hour[stamp] = evaluate(raw, closes[stamp], rates[symbol], stamp)
        recent = [row for _, row in sorted(by_hour.items(), reverse=True)]
        # Keep the latest settlement and the newest example of each pay side.
        rows = recent[:1]
        for direction in ("long", "short"):
            item = next((r for r in recent if r["pays"] == direction), None)
            if item is not None and item not in rows:
                rows.append(item)
        results[symbol + "-USDT"] = {
            "market_id": markets[symbol],
            "current_funding_rates_decimal": str(rates[symbol]),
            "latest_settlement_age_hours": (end - max(by_hour)) // HOUR if by_hour else None,
            "matched_events": len(by_hour),
            "units_conflicts": [r for r in recent if r["units_check"] == "CONFLICT"],
            "raw_sign_conflicts": [r for r in recent if r["raw_sign_conflict"]],
            "evidence": rows,
        }
    all_rows = [r for item in results.values() for r in item["evidence"]]
    supported = [r for r in all_rows if r["units_check"] == "SUPPORTED"]
    corroborated = {r["pays"] for r in supported if r["current_snapshot_sign_matches"]}
    conflicts = any(item["raw_sign_conflicts"] or item["units_conflicts"] for item in results.values())
    usable = sum(any(r["units_check"] == "SUPPORTED" for r in item["evidence"])
                 and item["latest_settlement_age_hours"] <= 1 for item in results.values())
    status = ("ALERT_UNIT_OR_RAW_SIGN_CONFLICT" if conflicts
              else "SUPPORTED_PUBLIC" if usable >= 3 and corroborated == {"long", "short"}
              else "INCONCLUSIVE")
    return {
        "observed_utc": now.isoformat(),
        "status": status,
        "official_payment_formula": "-signed_position_base * index_price * signed_rate_decimal",
        "official_funding_doc": FUNDING_DOC,
        "reference": "trade candle close immediately before the settlement; index price is authoritative",
        "snapshot_note": "funding-rates has no settlement timestamp; a current sign mismatch can be a later change",
        "payers_corroborated_by_current_snapshot": sorted(corroborated),
        "accounts_or_private_history_used": False,
        "markets": results,
    }


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="optionally save JSON to a new file outside the repository")
    args = cli.parse_args(argv)
    out = None
    if args.out:
        out = args.out.absolute()
        if (out != out.resolve() or out.is_relative_to(ROOT) or out.suffix.lower() != ".json"
                or any(part.lower().startswith(".env") for part in out.parts)):
            cli.error("--out must be a new non-aliased .json file outside the repository")
    try:
        with httpx.Client(timeout=12., trust_env=False, follow_redirects=False) as client:
            result = audit(client, datetime.now(timezone.utc))
        report = json.dumps(result, indent=2, allow_nan=False)
        if out is not None:
            with out.open("x", encoding="utf-8") as file:
                file.write(report + "\n")
        print(report)
    except (httpx.HTTPError, OSError, ArithmeticError, ValueError, TypeError, KeyError) as exc:
        cli.exit(1, f"Lighter public verification failed: {exc}\n")
    if result["status"].startswith("ALERT"):
        print("ALERT: funding unit or raw sign evidence conflicts with the expected convention", file=sys.stderr)
        return 2
    return 0 if result["status"] == "SUPPORTED_PUBLIC" else 3


if __name__ == "__main__":
    raise SystemExit(main())
