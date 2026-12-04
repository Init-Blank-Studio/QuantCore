"""Read-only BingX account capability check and incremental Paper/Live step runner."""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import ccxt
import pandas as pd
import yaml

from quantcore.analytics.attribution import bar_price_pnl, equal_weight_daily_returns
from quantcore.analytics.metrics import configuration_hash
from quantcore.data.bingx_feed import BingXFeed
from quantcore.data.store import ParquetStore
from quantcore.engine.runner import PortfolioEngine
from quantcore.execution.bingx_time import bingx_error_summary, sync_bingx_time
from quantcore.execution.simulated import SimulatedBroker
from quantcore.ops.state_db import StateDB
from quantcore.data.live_oi_feed import fetch_live_oi
from quantcore.strategies.tsmom_cov_oi_blend import BLEND_START, BLEND_TIER, blend_code_fingerprint
from quantcore.strategies.tsmom_cov_rmt import RMT_TIER, rmt_code_fingerprint
from quantcore.research.tier_comparison import S2D_TIER, build_paper_tier_specs, tier_configuration


def load_dotenv_file(
    env_path: Path = Path(".env"), *, allowed_keys: set[str] | None = None,
) -> dict[str, str]:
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
        if k and (allowed_keys is None or k in allowed_keys):
            loaded[k] = v.strip().strip('"').strip("'")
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
        raw = query()
        data = (
            raw.get("data", {})
            if isinstance(raw, dict) and isinstance(raw.get("data"), dict)
            else (raw if isinstance(raw, dict) else {})
        )
        withdrawals = data.get("enableWithdrawals")
        if isinstance(withdrawals, bool):
            return {field: data[field] for field in (
                "enableWithdrawals", "enableReading", "enableFutures",
                "enableSpotAndMarginTrading", "ipRestrict",
            ) if isinstance(data.get(field), bool)}
        perms = data.get("permissions")
        if isinstance(perms, list) and perms and all(isinstance(code, int) and not isinstance(code, bool) for code in perms):
            # Real BingX apiPermissions returns integer codes (2=Read, 3=Perpetual Futures)
            # without an enableWithdrawals bool. Cross-verify with apiRestrictions using a
            # strict fail-closed whitelist so any extra permission code is rejected.
            restrictions_query = getattr(exchange, "account_v1_private_get_account_apirestrictions", None)
            restrictions_raw = restrictions_query() if restrictions_query is not None else {}
            rdata = (
                restrictions_raw.get("data", {})
                if isinstance(restrictions_raw, dict) and isinstance(restrictions_raw.get("data"), dict)
                else (restrictions_raw if isinstance(restrictions_raw, dict) else {})
            )
            perm_set = set(perms)
            if (
                perm_set.issubset({2, 3})
                and 2 in perm_set
                and rdata.get("enableReading") is True
                and rdata.get("permitsUniversalTransfer") is False
                and rdata.get("enableSpotAndMarginTrading") is False
                and rdata.get("enableWithdrawals") is not True
            ):
                out: dict[str, Any] = {
                    "enableWithdrawals": False,
                    "enableReading": True,
                    "enableFutures": bool(3 in perm_set and rdata.get("enableFutures") is True),
                    "enableSpotAndMarginTrading": False,
                    "permitsUniversalTransfer": False,
                    "permissions": sorted(perm_set),
                }
                if isinstance(rdata.get("ipRestrict"), bool):
                    out["ipRestrict"] = rdata["ipRestrict"]
                return out
            return {
                "enableWithdrawals": True if rdata.get("enableWithdrawals") is True else None,
                "permissions": sorted(perm_set),
                "status": "non_whitelisted_permissions",
            }
        return "unavailable_via_api"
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
RMT_START = pd.Timestamp("2026-12-01T16:00:00+00:00")
RMT_REGISTRATION_PATH = Path("configs/paper_preregistration_s2d_rmt.yaml")
DEFAULT_REGISTRATION_PATHS = (
    Path("configs/paper_preregistration.yaml"),
    Path("configs/paper_preregistration_tsmom.yaml"),
    Path("configs/paper_preregistration_s2d.yaml"),
    Path("configs/paper_preregistration_blend8515.yaml"),
    RMT_REGISTRATION_PATH,
)
PAPER_TIERS = ("tier3a_balanced_ls_swap", "tier1_conservative_top4_spot")
_FULL_WARMUP_TIERS = {S2D_TIER, BLEND_TIER, RMT_TIER}


@dataclass
class _PaperPlan:
    start: pd.Timestamp
    specs: dict[str, dict[str, Any]]
    fingerprint: str
    top12_swap: list[str]
    stop_criteria: dict[str, Any]


def _paper_plan(universe_path: Path, registration_path: Path) -> _PaperPlan:
    universe = yaml.safe_load(universe_path.read_text(encoding="utf-8"))
    registered = yaml.safe_load(registration_path.read_text(encoding="utf-8"))
    start = pd.to_datetime(registered["start_utc"], utc=True)
    if pd.isna(start) or start != start.floor("4h") or registered["timeframe"] != "4h":
        raise ValueError("The registered start must align with the 4H UTC grid")
    declared = registered["tiers"]
    if not isinstance(declared, dict) or not declared:
        raise ValueError("The preregistration must declare at least one paper tier")
    allowed = {*PAPER_TIERS, "tsmom_multispeed", *_FULL_WARMUP_TIERS}
    if BLEND_TIER in declared and (
        start != BLEND_START or registered.get("registered_start_utc") != start.isoformat()
        or registered.get("tier_id") != BLEND_TIER or registered.get("run_id") != f"paper_{BLEND_TIER}"
        or registered.get("strategy_code_sha256") != blend_code_fingerprint()
    ):
        raise ValueError("BLEND-85-15 code or preregistration drift")
    if RMT_TIER in declared and (
        set(declared) != {RMT_TIER} or start != RMT_START or registered.get("registered_start_utc") != start.isoformat()
        or registered.get("tier_id") != RMT_TIER or registered.get("run_id") != f"paper_{RMT_TIER}"
        or registered.get("strategy_code_sha256") != rmt_code_fingerprint()
    ):
        raise ValueError("P3 RMT code or preregistration drift")
    specs = {
        spec["id"]: spec for spec in build_paper_tier_specs(
            universe["top4_spot"], universe["top12_spot"], universe["top12_swap"],
        )
        if spec["id"] in allowed
    }
    for tier, fingerprint in declared.items():
        if tier not in specs or configuration_hash(tier_configuration(specs[tier])) != fingerprint:
            raise ValueError(f"Configuration drift from paper preregistration for {tier}")
    return _PaperPlan(
        start, {tier: specs[tier] for tier in declared}, configuration_hash(registered),
        universe["top12_swap"], registered.get("stop_criteria") or {},
    )


def _history_bars(spec) -> int:
    return max(300, int(getattr(spec["strategy"], "backtest_history_bars", 300)))


def _advance_paper(db, spec, prices, rates, start, latest, data_path):
    run_id = f"paper_{spec['id']}"
    first_bar, watermark = db.paper_bar_range(run_id)
    is_blend = spec["id"] == BLEND_TIER
    first_checked = first_bar if spec["id"] in _FULL_WARMUP_TIERS else watermark
    if first_checked and pd.Timestamp(first_checked) < start:
        raise ValueError(f"{run_id} already contains bars before the preregistered start")
    next_bar = pd.Timestamp(watermark) + BAR if watermark else start
    engine = PortfolioEngine(
        run_id=run_id, strategy=spec["strategy"], risk_config=spec["risk"],
        broker=SimulatedBroker(spec["costs"]), state_db=db,
        is_swap=spec["is_swap"], default_funding_rate_8h=spec["costs"].funding_rate_8h_default,
    )
    history_bars = _history_bars(spec)
    processed = 0
    halt_triggered = False
    missing = []
    blocked_at = None
    oi_status = {"oi_fallback_active": False, "oi_fallback_reason": None} if is_blend else {}
    if is_blend and next_bar <= latest:
        strategy = spec["strategy"]
        batch = fetch_live_oi(spec["symbols"], latest, data_path)
        strategy.prepare_forward(spec["symbols"], batch, data_path, run_id, anchor=start)
    for timestamp in pd.date_range(next_bar, latest, freq=BAR):
        if spec["id"] in _FULL_WARMUP_TIERS:
            window = pd.date_range(end=timestamp, periods=history_bars, freq=BAR)
            missing = [symbol for symbol in spec["symbols"] if not window.isin(prices[symbol].index).all()]
        else:
            missing = [symbol for symbol in spec["symbols"] if timestamp not in prices[symbol].index]
        if missing:
            blocked_at = timestamp.isoformat()
            break
        opens = {s: float(prices[s].at[timestamp, "open"]) for s in spec["symbols"]}
        closes = {s: float(prices[s].at[timestamp, "close"]) for s in spec["symbols"]}
        histories = {s: prices[s].loc[:timestamp].tail(history_bars) for s in spec["symbols"]}
        if is_blend:
            oi_status = strategy.check_forward(timestamp, data_path, run_id)
        was_halted = engine.risk_manager.halted
        was_permanent = engine.risk_manager.permanent_halt
        snapshot = engine.step_bar(
            bar_ts=timestamp, open_prices=opens, close_prices=closes, causal_history=histories,
            funding_rates={s: rates.get(s, {}).get(timestamp, engine.default_funding_rate_8h) for s in closes},
            estimated_funding_symbols={s for s in closes if timestamp not in rates.get(s, {})},
            persist_paper_fills=True,
        )
        halt_triggered |= (snapshot.halted and not was_halted) or (
            engine.risk_manager.permanent_halt and not was_permanent
        )
        processed += 1
    return {
        **oi_status,
        "tier_id": spec["id"], "bars_processed": processed, "missing_symbols": missing,
        "blocked_at_utc": blocked_at, "halt_triggered": halt_triggered,
        "waiting_for_first_complete_bar": latest < start,
        "funding_observed_settlements": engine.ledger.funding_observed_settlements,
        "funding_estimated_settlements": engine.ledger.funding_estimated_settlements,
        "new_fills": [
            {"symbol": fill.symbol, "side": fill.side.value, "qty": fill.qty, "fill_price": fill.fill_price}
            for fill in engine.ledger.fills
        ],
    }


def _paper_price_attribution(db, run_id, prices):
    previous_positions, previous_closes = {}, {}
    long_pnl = short_pnl = 0.0
    for ts, positions in db.paper_position_history(run_id):
        timestamp = pd.Timestamp(ts)
        symbols = previous_positions.keys() | positions.keys()
        if any(symbol not in prices or timestamp not in prices[symbol].index for symbol in symbols):
            return None, None
        opens = {symbol: float(prices[symbol].at[timestamp, "open"]) for symbol in symbols}
        closes = {symbol: float(prices[symbol].at[timestamp, "close"]) for symbol in symbols}
        long_bar, short_bar, _ = bar_price_pnl(previous_positions, positions, previous_closes, opens, closes)
        long_pnl += long_bar
        short_pnl += short_bar
        previous_positions, previous_closes = positions, closes
    return long_pnl, short_pnl


def _paper_benchmarks(prices, top12_swap, first, last):
    btc_returns = None
    top12_returns = None
    btc = prices.get("BTC/USDT", pd.DataFrame())
    if first in btc.index and last in btc.index:
        btc_returns = float(btc.at[last, "close"] / btc.at[first, "close"] - 1) * 100
    if top12_swap and all(s in prices and not prices[s].empty for s in top12_swap):
        grid = pd.date_range(first, last, freq=BAR)
        closes = pd.DataFrame({s: prices[s]["close"].reindex(grid) for s in top12_swap})
        if not closes.isna().any().any():
            daily = equal_weight_daily_returns(closes, closes.iloc[0])
            top12_returns = float((1.0 + daily).prod() - 1.0) * 100
    return btc_returns, top12_returns


_EMPTY_SNAPSHOT_DELTAS = dict.fromkeys((
    "prev_equity_usd", "delta_equity_usd", "delta_return_pct", "prev_drawdown_pct", "delta_drawdown_pp",
    "previous_snapshot_interval_hours",
))


def _snapshot_deltas(db, run_id, stamp, equity, drawdown):
    """Compare distinct committed snapshots in this run, using the unrounded equity."""
    stamp = pd.Timestamp(stamp)
    label = stamp.isoformat()
    result = _EMPTY_SNAPSHOT_DELTAS.copy()
    if db is None or not db.conn.execute(
        "SELECT 1 FROM snapshots WHERE run_id = ? AND timestamp = ? LIMIT 1", (run_id, label),
    ).fetchone():
        return result
    previous = db.conn.execute(
        """SELECT timestamp, equity_usd, drawdown_pct FROM snapshots
           WHERE run_id = ? AND timestamp < ? ORDER BY timestamp DESC, id DESC LIMIT 1""",
        (run_id, label),
    ).fetchone()
    if previous is None:
        return result
    prior, prev_equity, prev_drawdown = previous
    interval = (stamp - pd.Timestamp(prior)).total_seconds() / 3600
    if interval <= 0 or not all(math.isfinite(value) for value in (equity, drawdown, prev_equity, prev_drawdown)):
        return result
    delta_equity = equity - prev_equity
    return {
        "prev_equity_usd": prev_equity,
        "delta_equity_usd": delta_equity,
        "delta_return_pct": delta_equity / prev_equity * 100 if prev_equity > 0 else None,
        "prev_drawdown_pct": prev_drawdown,
        "delta_drawdown_pp": (drawdown - prev_drawdown) * 100,
        "previous_snapshot_interval_hours": interval,
    }


def _paper_report(db, prices, latest, report_path, updates, plans):
    lines = [
        "# QuantCore 4H Forward Paper",
        "",
        f"Latest complete 4H close (UTC) {latest + BAR:%Y-%m-%d %H:%M}",
        "",
        "BTC BH uses spot closes. Top-12 EW resets weights daily using swap closes. "
        "Both benchmarks start at each account’s first recorded close.",
        "",
        *[f"Missing candle for {tier} at {update['blocked_at_utc']}: "
          f"{', '.join(update['missing_symbols'])}"
          for tier, update in updates.items() if update["blocked_at_utc"]],
    ]
    summaries = {}
    lines.append(f"Kill switch active {Path('KILL_SWITCH').exists()}")
    for tier, plan in plans.items():
        run_id = f"paper_{tier}"
        first_bar, last_bar = db.paper_bar_range(run_id)
        state = db.load_engine_state(run_id)
        rows = db.paper_report_rows(run_id)
        lines.extend(["", f"## {tier}", ""])
        lines.append(f"- Registered first bar open (UTC) {plan.start.isoformat()}")
        for key, value in plan.stop_criteria.items():
            lines.append(f"- {key} = {value}")
        if plan.stop_criteria:
            config = plan.specs[tier]["risk"]
            lines.append(f"- Engine trailing cooldown threshold {config.max_trailing_drawdown_pct:.0%}")
        ledger = state["ledger"] if state is not None else {}
        funding_observed = int(ledger.get("funding_observed_settlements", 0))
        funding_estimated = int(ledger.get("funding_estimated_settlements", 0))
        lines.append(f"- Funding settlements {funding_observed} observed · {funding_estimated} estimated")
        update = updates.get(tier, {})
        if update.get("oi_fallback_active"):
            lines.append(f"- oi_fallback_active: true · {update['oi_fallback_reason']}")
        failures = update.get("funding_refresh_failures", {})
        for symbol, error in sorted(failures.items()):
            lines.append(f"- Funding refresh failed for {symbol} ({error}); applied estimated rates where held.")
        if not last_bar or not rows["snapshot"]:
            lines.append("Waiting for the first complete registered bar.")
            continue
        snapshot_ts, equity, cash, gross, net, drawdown, halted, positions = rows["snapshot"]
        risk = state["risk"]
        start_cash = ledger["initial_cash_usd"]
        quantities = json.loads(positions)
        weights = rows["weights"]
        current_positions = [
            {"symbol": symbol, "weight": weights.get(symbol, 0.0), "qty": qty}
            for symbol, qty in quantities.items() if qty != 0
        ]
        current_positions.sort(key=lambda position: abs(position["weight"]), reverse=True)
        start_ts, last_ts = pd.Timestamp(first_bar), pd.Timestamp(last_bar)
        benchmark, top12 = _paper_benchmarks(prices, plan.top12_swap, start_ts, last_ts)
        long_pnl, short_pnl = _paper_price_attribution(db, run_id, prices)
        summary = {
            "benchmark_btc_bh_return_pct": benchmark,
            "benchmark_top12_ew_return_pct": top12,
            "long_price_pnl_usd": long_pnl,
            "short_price_pnl_usd": short_pnl,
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
            **_snapshot_deltas(db, run_id, snapshot_ts, equity, drawdown),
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
        def formatted(value, suffix):
            return f"{value:+,.2f}{suffix}" if value is not None else "unavailable"
        shortfall = rows["avg_shortfall_bps"]
        lines.extend([
            f"- Account close (UTC) {summary['last_processed_close_utc']}",
            f"- Equity {equity:,.2f} USD · Cash {cash:,.2f} USD · Gross {gross:.2%} · Net {net:.2%}",
            f"- Net return {(equity / start_cash - 1) * 100:+.2f}% · BTC BH {formatted(benchmark, '%')}"
            f" · Top-12 EW {formatted(top12, '%')}",
            f"- Long price PnL {formatted(long_pnl, ' USD')} · Short price PnL {formatted(short_pnl, ' USD')}",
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
    registration_path: Path = DEFAULT_REGISTRATION_PATHS[0],
    extra_registration_paths: tuple[Path, ...] = (),
    report_path: Path = Path("reports/forward_paper_report.md"),
    data_path: Path = Path("data"),
    now_utc: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Advance registered paper accounts without creating an authenticated client."""
    registration_path = Path(registration_path)
    paths = (
        tuple(path for path in DEFAULT_REGISTRATION_PATHS if path.is_file())
        if registration_path == DEFAULT_REGISTRATION_PATHS[0] else (registration_path,)
    )
    plans = {}
    for path in dict.fromkeys((*paths, *extra_registration_paths)):
        plan = _paper_plan(universe_path, path)
        for tier in plan.specs:
            if tier in plans:
                raise ValueError(f"Paper tier declared in more than one preregistration: {tier}")
            plans[tier] = plan
    tiers = tuple(plans) if tier_id == "all" else (tier_id,)
    if not tiers or any(tier not in plans for tier in tiers):
        raise ValueError(f"Choose a registered tier or all: {', '.join(plans)}")
    now = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.to_datetime(now_utc, utc=True)
    latest = now.floor("4h") - BAR
    db = StateDB(db_path)
    try:
        for tier in tiers:
            db.verify_paper_registration(f"paper_{tier}", plans[tier].fingerprint)

        store = ParquetStore(data_path)
        fetch_starts, repairs = {}, {}
        required = set()
        swap_trading_symbols = set()
        for tier, plan in plans.items():
            spec = plan.specs[tier]
            first_bar, watermark = db.paper_bar_range(f"paper_{tier}")
            ready = tier in tiers and latest >= plan.start
            if not ready and not watermark:
                continue
            benchmarks = {"BTC/USDT", *plan.top12_swap}
            required.update(benchmarks | set(spec["symbols"]))
            if not ready:
                continue
            history_bars = _history_bars(spec)
            if spec["is_swap"]:
                swap_trading_symbols.update(spec["symbols"])
            next_bar = pd.Timestamp(watermark) + BAR if watermark else plan.start
            for symbol in benchmarks | set(spec["symbols"]):
                start = plan.start - history_bars * BAR
                fetch_starts[symbol] = min(fetch_starts.get(symbol, start), start)
                if symbol in spec["symbols"]:
                    repair = min(next_bar - (history_bars - 1) * BAR, latest)
                else:
                    repair = pd.Timestamp(first_bar) if first_bar else plan.start
                repairs[symbol] = min(repairs.get(symbol, repair), repair)

        prices, rates, funding_failures = {}, {}, {}
        if fetch_starts:
            feed = BingXFeed(store=store)
            for symbol, start in sorted(fetch_starts.items()):
                feed.sync_ohlcv(symbol, "4h", start_utc=start.isoformat(), repair_from_utc=repairs[symbol])
        for symbol in sorted(required):
            if symbol in fetch_starts or store.ohlcv_path("bingx", symbol, "4h").is_file():
                frame = store.load_ohlcv("bingx", symbol, "4h").set_index("timestamp").sort_index()
                prices[symbol] = frame.loc[:latest]
            if symbol in swap_trading_symbols and symbol.endswith(":USDT"):
                try:
                    feed.sync_recent_funding(symbol, limit=20)
                except (ccxt.BaseError, TimeoutError, ConnectionError) as exc:
                    error = type(exc).__name__
                    funding_failures[symbol] = error
                    print(f"Paper funding refresh failed for {symbol} ({error}); using estimated rates",
                          file=sys.stderr)
                    continue
                history = store.load_funding("bingx", symbol)
                if history is not None and not history.empty:
                    rates[symbol] = dict(zip(history["timestamp"], history["funding_rate"]))
        updates = {
            tier: _advance_paper(db, plans[tier].specs[tier], prices, rates, plans[tier].start, latest, data_path)
            for tier in tiers
        }
        kill_switch_active = Path("KILL_SWITCH").exists()
        for tier, update in updates.items():
            update.update(
                _EMPTY_SNAPSHOT_DELTAS, kill_switch_active=kill_switch_active, notification_utc=now.isoformat(),
            )
            update["registered_start_utc"] = plans[tier].start.isoformat()
            update["funding_refresh_failures"] = {
                symbol: funding_failures[symbol] for symbol in plans[tier].specs[tier]["symbols"]
                if symbol in funding_failures
            }
            if update["waiting_for_first_complete_bar"]:
                update["latest_complete_close_utc"] = (latest + BAR).isoformat()
            if update["blocked_at_utc"]:
                print(f"Paper missing {update['missing_symbols']} at {update['blocked_at_utc']}", file=sys.stderr)
        snapshots = _paper_report(db, prices, latest, report_path, updates, plans)
        for tier in updates:
            updates[tier].update(snapshots.get(tier, {}))
        if tier_id != "all":
            return updates[tier_id]
        return {
            "tiers": updates, "latest_complete_close_utc": (latest + BAR).isoformat(),
            "kill_switch_active": kill_switch_active, "notification_utc": now.isoformat(),
        }
    finally:
        db.close()
