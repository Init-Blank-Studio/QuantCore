"""Read-only BingX account capability check and incremental Paper/Live step runner."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import ccxt
import pandas as pd
import yaml

from quantcore.analytics.metrics import configuration_hash
from quantcore.data.bingx_feed import BingXFeed
from quantcore.data.store import ParquetStore
from quantcore.engine.runner import PortfolioEngine
from quantcore.execution.bingx_time import bingx_error_summary, sync_bingx_time
from quantcore.execution.simulated import SimulatedBroker
from quantcore.ops.state_db import StateDB
from quantcore.research.tier_comparison import build_tier_specs, tier_configuration


def load_dotenv_file(env_path: Path = Path(".env")) -> dict[str, str]:
    """Minimal zero-dependency .env parser (does not leak secrets to logs)."""
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            loaded[k] = v
    return loaded


def _account_fees(exchange: Any, symbols: list[str]) -> dict[str, Any]:
    try:
        if exchange.has.get("fetchTradingFees"):
            fees = exchange.fetch_trading_fees()
        elif exchange.has.get("fetchTradingFee"):
            fees = {symbol: exchange.fetch_trading_fee(symbol) for symbol in symbols}
        else:
            return {"source": "configured_fallback", "reason": "unsupported"}
        selected = {
            symbol: {field: fees[symbol].get(field) for field in ("maker", "taker")}
            for symbol in symbols if symbol in fees
        }
        return {
            "source": "account" if len(selected) == len(symbols) else "partial_account",
            "rates": selected, "fallback_symbols": [s for s in symbols if s not in selected],
        }
    except Exception as exc:
        return {"source": "configured_fallback", **bingx_error_summary(exc)}


def _key_permissions(exchange: Any) -> dict[str, Any] | str:
    query = getattr(exchange, "account_v1_private_get_account_apipermissions", None)
    if query is None:
        return "unavailable_via_api"
    try:
        data = query().get("data", {})
        withdrawals = data.get("enableWithdrawals")
        if not isinstance(withdrawals, bool):
            return "unavailable_via_api"
        return {field: data[field] for field in (
            "enableWithdrawals", "enableReading", "enableFutures",
            "enableSpotAndMarginTrading", "ipRestrict",
        ) if isinstance(data.get(field), bool)}
    except (ccxt.NotSupported, NotImplementedError):
        return "unavailable_via_api"
    except ccxt.BadRequest as exc:
        error = bingx_error_summary(exc)
        if error.get("bingx_code") in {100400, 100404}:
            return "unavailable_via_api"
        return {"status": "query_failed", **error}
    except Exception as exc:
        return {"status": "query_failed", **bingx_error_summary(exc)}


def check_bingx_account_readonly(env_path: Path = Path(".env")) -> dict[str, Any]:
    """Query authenticated capabilities using read-only endpoints."""
    file_values = load_dotenv_file(env_path)
    api_key = os.environ.get("BINGX_API_KEY", file_values.get("BINGX_API_KEY", "")).strip()
    api_secret = os.environ.get("BINGX_API_SECRET", file_values.get("BINGX_API_SECRET", "")).strip()
    if not api_key or not api_secret:
        raise ValueError("Missing BingX API credentials in the environment or .env")

    result: dict[str, Any] = {
        "kill_switch_active": Path("KILL_SWITCH").exists(),
        "key_permissions": "unavailable_via_api",
        "warnings": [],
    }
    pairs = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    for market_type in ("spot", "swap"):
        exchange = ccxt.bingx({
            "apiKey": api_key, "secret": api_secret, "enableRateLimit": True,
            "timeout": 15000, "verbose": False,
            "options": {"defaultType": market_type, "adjustForTimeDifference": True},
        })
        symbols = [s + ":USDT" for s in pairs] if market_type == "swap" else pairs
        entry: dict[str, Any] = {"ok": True}
        errors = {}
        try:
            sync_bingx_time(exchange)
        except Exception as exc:
            entry["time_sync"] = {"ok": False, **bingx_error_summary(exc)}
        else:
            entry["time_sync"] = {"ok": True}
        try:
            balance = exchange.fetch_balance()
            entry["nonzero_balances"] = {
                asset: float(amount) for asset, amount in (balance.get("total") or {}).items()
                if amount is not None and abs(float(amount)) > 1e-8
            }
        except Exception as exc:
            errors["balances"] = bingx_error_summary(exc)

        entry["fees"] = _account_fees(exchange, symbols)
        if entry["fees"]["source"] != "account":
            entry["fees"]["configured_fallback"] = yaml.safe_load(
                Path("configs/universe.yaml").read_text(encoding="utf-8")
            )["costs"][market_type]

        if market_type == "swap":
            try:
                entry["open_positions"] = [
                    {key: position.get(key) for key in (
                        "symbol", "side", "contracts", "notional", "unrealizedPnl",
                    )}
                    for position in exchange.fetch_positions()
                    if abs(float(position.get("contracts") or 0)) > 1e-12
                ]
            except Exception as exc:
                errors["positions"] = bingx_error_summary(exc)
            try:
                markets = exchange.load_markets()
                entry["market_status"] = {
                    symbol: markets.get(symbol, {}).get("active") for symbol in symbols
                }
            except Exception as exc:
                errors["markets"] = bingx_error_summary(exc)
            result["key_permissions"] = _key_permissions(exchange)
            if isinstance(result["key_permissions"], dict) and result["key_permissions"].get("enableWithdrawals"):
                result["warnings"].append("WARNING: withdrawal permission is enabled on the current API key.")

        entry.update(ok=not errors, errors=errors)
        result[market_type] = entry
    return result


BAR = pd.Timedelta(hours=4)
PAPER_TIERS = ("tier3a_balanced_ls_swap", "tier1_conservative_top4_spot")


def _paper_plan(universe_path: Path, registration_path: Path):
    universe = yaml.safe_load(universe_path.read_text(encoding="utf-8"))
    registered = yaml.safe_load(registration_path.read_text(encoding="utf-8"))
    start = pd.to_datetime(registered["start_utc"], utc=True)
    if start != start.floor("4h") or registered["timeframe"] != "4h":
        raise ValueError("The registered start must align with the 4H UTC grid")
    if tuple(registered["tiers"]) != PAPER_TIERS:
        raise ValueError("The preregistration must contain the primary and control tiers")
    specs = build_tier_specs(universe["top4_spot"], universe["top12_spot"], universe["top12_swap"])
    specs = {spec["id"]: spec for spec in specs if spec["id"] in PAPER_TIERS}
    for tier, fingerprint in registered["tiers"].items():
        if configuration_hash(tier_configuration(specs[tier])) != fingerprint:
            raise ValueError(f"Configuration drift from paper preregistration for {tier}")
    return start, specs, configuration_hash(registered)


def _advance_paper(db, spec, prices, rates, start, latest):
    run_id = f"paper_{spec['id']}"
    _, watermark = db.paper_bar_range(run_id)
    if watermark and pd.Timestamp(watermark) < start:
        raise ValueError(f"{run_id} already contains bars before the preregistered start")
    next_bar = pd.Timestamp(watermark) + BAR if watermark else start
    engine = PortfolioEngine(
        run_id=run_id, strategy=spec["strategy"], risk_config=spec["risk"],
        broker=SimulatedBroker(spec["costs"]), state_db=db,
        is_swap=spec["is_swap"], default_funding_rate_8h=spec["costs"].funding_rate_8h_default,
    )
    processed = 0
    halt_triggered = False
    missing = []
    blocked_at = None
    for timestamp in pd.date_range(next_bar, latest, freq=BAR):
        missing = [symbol for symbol in spec["symbols"] if timestamp not in prices[symbol].index]
        if missing:
            blocked_at = timestamp.isoformat()
            break
        opens = {s: float(prices[s].at[timestamp, "open"]) for s in spec["symbols"]}
        closes = {s: float(prices[s].at[timestamp, "close"]) for s in spec["symbols"]}
        histories = {s: prices[s].loc[:timestamp].tail(300) for s in spec["symbols"]}
        was_halted = engine.risk_manager.halted
        was_permanent = engine.risk_manager.permanent_halt
        snapshot = engine.step_bar(
            bar_ts=timestamp, open_prices=opens, close_prices=closes, causal_history=histories,
            funding_rates={s: rates.get(s, {}).get(timestamp, engine.default_funding_rate_8h) for s in closes},
            persist_paper_fills=True,
        )
        halt_triggered |= (snapshot.halted and not was_halted) or (
            engine.risk_manager.permanent_halt and not was_permanent
        )
        processed += 1
    return {
        "tier_id": spec["id"], "bars_processed": processed, "missing_symbols": missing,
        "blocked_at_utc": blocked_at, "halt_triggered": halt_triggered,
        "new_fills": [
            {"symbol": fill.symbol, "side": fill.side.value, "qty": fill.qty, "fill_price": fill.fill_price}
            for fill in engine.ledger.fills
        ],
    }


def _paper_report(db, btc, latest, report_path, updates):
    lines = [
        "# QuantCore 4H Forward Paper",
        "",
        f"Latest complete 4H close (UTC) {latest + BAR:%Y-%m-%d %H:%M}",
        "",
        "BTC benchmark uses spot close prices over each account's recorded window.",
        "",
        *[f"Missing candle for {tier} at {update['blocked_at_utc']}: "
          f"{', '.join(update['missing_symbols'])}"
          for tier, update in updates.items() if update["blocked_at_utc"]],
    ]
    summaries = {}
    lines.append(f"Kill switch active {Path('KILL_SWITCH').exists()}")
    for tier in PAPER_TIERS:
        run_id = f"paper_{tier}"
        first_bar, last_bar = db.paper_bar_range(run_id)
        state = db.load_engine_state(run_id)
        rows = db.paper_report_rows(run_id)
        lines.extend(["", f"## {tier}", ""])
        if not last_bar or not rows["snapshot"]:
            lines.append("Waiting for the first complete registered bar.")
            continue
        _, equity, cash, gross, net, drawdown, halted, positions = rows["snapshot"]
        ledger, risk = state["ledger"], state["risk"]
        start_cash = ledger["initial_cash_usd"]
        quantities = json.loads(positions)
        weights = rows["weights"]
        current_positions = [
            {"symbol": symbol, "weight": weights.get(symbol, 0.0), "qty": qty}
            for symbol, qty in quantities.items() if qty != 0
        ]
        current_positions.sort(key=lambda position: abs(position["weight"]), reverse=True)
        start_ts, last_ts = pd.Timestamp(first_bar), pd.Timestamp(last_bar)
        benchmark = (
            (float(btc.at[last_ts, "close"]) / float(btc.at[start_ts, "close"]) - 1) * 100
            if start_ts in btc.index and last_ts in btc.index else None
        )
        summary = {
            "bar_ts_utc": last_bar,
            "last_processed_close_utc": (last_ts + BAR).isoformat(),
            "equity_usd": round(equity, 2), "cash_usd": round(cash, 2),
            "initial_equity_usd": start_cash,
            "total_pnl_usd": round(equity - start_cash, 2),
            "total_return_pct": (equity / start_cash - 1) * 100,
            "positions": current_positions,
            "gross_exposure": gross, "net_exposure": net, "halted": bool(halted),
            "permanent_halt": bool(risk.get("permanent_halt")),
            "drawdown_pct": drawdown,
            "daily_change_pct": (
                equity / ledger["day_start_equity_usd"] - 1
                if ledger.get("day_start_equity_usd", 0) > 0 else None
            ),
            "total_fills_for_tier": rows["total_fills"],
            "total_fills_in_db": db.count_fills(),
            "next_bar_target_weights": {
                sym: round(weight, 4) for sym, weight in state["pending_targets"].items()
                if abs(weight) >= 0.01
            },
        }
        summaries[tier] = summary
        soft_peak = risk.get("risk_peak_equity") or equity
        soft_dd = max(0.0, 1 - equity / soft_peak) if soft_peak > 0 else 0.0
        benchmark_text = f"{benchmark:+.2f}%" if benchmark is not None else "unavailable"
        shortfall = rows["avg_shortfall_bps"]
        lines.extend([
            f"- Account close (UTC) {summary['last_processed_close_utc']}",
            f"- Equity {equity:,.2f} USD · Cash {cash:,.2f} USD · Gross {gross:.2%} · Net {net:.2%}",
            f"- Net return {(equity / start_cash - 1) * 100:+.2f}% · BTC {benchmark_text}",
            f"- Fees {ledger['total_fees_usd']:,.2f} USD · Funding cashflow {ledger['total_funding_usd']:+,.2f} USD",
            f"- Mean implementation shortfall {shortfall:.2f} bps" if shortfall is not None else "- No fills",
            f"- Soft drawdown {soft_dd:.2%} · Lifetime drawdown {drawdown:.2%} · "
            f"Halted {bool(halted)} · Permanent halt {bool(risk.get('permanent_halt'))}",
            f"- Halt reason {risk.get('halt_reason') or 'none'}",
            "",
            "Positions",
            *[f"- {symbol} {qty:+.8g}" for symbol, qty in quantities.items()],
            "",
            "| UTC bar open | Client order ID | Symbol | Side | Quantity | Fill price |",
            "|---|---|---|---|---:|---:|",
            *[f"| {ts} | {cid} | {symbol} | {side} | {qty:.8g} | {price:.8g} |"
              for ts, cid, symbol, side, qty, price in rows["fills"]],
        ])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=report_path.parent, delete=False,
    ) as tmp:
        temporary = Path(tmp.name)
        tmp.write("\n".join(lines) + "\n")
    try:
        temporary.replace(report_path)
    finally:
        temporary.unlink(missing_ok=True)
    return summaries


def run_paper_update(
    tier_id: str = PAPER_TIERS[0],
    universe_path: Path = Path("configs/universe.yaml"),
    db_path: Path = Path("data/quantcore_paper.db"),
    *,
    registration_path: Path = Path("configs/paper_preregistration.yaml"),
    report_path: Path = Path("reports/forward_paper_report.md"),
    data_path: Path = Path("data"),
    now_utc: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Advance registered paper accounts without creating an authenticated client."""
    start, specs, fingerprint = _paper_plan(universe_path, registration_path)
    tiers = PAPER_TIERS if tier_id == "all" else (tier_id,)
    if any(tier not in specs for tier in tiers):
        raise ValueError(f"Choose a registered tier or all: {', '.join(PAPER_TIERS)}")
    now = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.to_datetime(now_utc, utc=True)
    latest = now.floor("4h") - BAR
    db = StateDB(db_path)
    try:
        for tier in tiers:
            db.verify_paper_registration(f"paper_{tier}", fingerprint)

        store = ParquetStore(data_path)
        feed = BingXFeed(store=store)
        required = {"BTC/USDT"} | {s for tier in tiers for s in specs[tier]["symbols"]}
        repairs = {}
        for tier in tiers:
            _, watermark = db.paper_bar_range(f"paper_{tier}")
            next_bar = pd.Timestamp(watermark) + BAR if watermark else start
            for symbol in specs[tier]["symbols"]:
                repairs[symbol] = min(repairs.get(symbol, next_bar), next_bar)
        prices, rates = {}, {}
        for symbol in sorted(required):
            if latest >= start:
                feed.sync_ohlcv(
                    symbol, "4h", start_utc=(start - 300 * BAR).isoformat(),
                    repair_from_utc=repairs.get(symbol),
                )
                frame = store.load_ohlcv("bingx", symbol, "4h")
                prices[symbol] = frame.set_index("timestamp").sort_index()
            else:
                prices[symbol] = pd.DataFrame()
            if symbol.endswith(":USDT"):
                history = store.load_funding("bingx", symbol)
                if history is not None and not history.empty:
                    rates[symbol] = dict(zip(history["timestamp"], history["funding_rate"]))
        updates = {tier: _advance_paper(db, specs[tier], prices, rates, start, latest) for tier in tiers}
        for update in updates.values():
            if update["blocked_at_utc"]:
                print(f"Paper missing {update['missing_symbols']} at {update['blocked_at_utc']}", file=sys.stderr)
        snapshots = _paper_report(db, prices["BTC/USDT"], latest, report_path, updates)
        for tier in updates:
            updates[tier].update(snapshots.get(tier, {}))
        if tier_id != "all":
            return updates[tier_id]
        return {"tiers": updates, "latest_complete_close_utc": (latest + BAR).isoformat()}
    finally:
        db.close()
