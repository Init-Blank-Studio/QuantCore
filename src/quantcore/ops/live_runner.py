"""Read-only BingX account capability check and incremental Paper/Live step runner."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import ccxt
import pandas as pd
import yaml

from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.data.bingx_feed import BingXFeed
from quantcore.data.store import ParquetStore
from quantcore.engine.runner import PortfolioEngine
from quantcore.execution.bingx_broker import BingXBroker
from quantcore.ops.state_db import StateDB
from quantcore.research.tier_comparison import build_tier_specs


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
        if k and k not in os.environ:
            os.environ[k] = v
        loaded[k] = v
    return loaded


def check_bingx_account_readonly(env_path: Path = Path(".env")) -> dict[str, Any]:
    """Read-only authenticated probe for user's BingX account (places ZERO orders)."""
    load_dotenv_file(env_path)
    api_key = os.environ.get("BINGX_API_KEY", "").strip()
    api_secret = os.environ.get("BINGX_API_SECRET", "").strip()
    if not api_key or not api_secret:
        raise ValueError("Missing BINGX_API_KEY or BINGX_API_SECRET in .env (copy from .env.example first).")

    result: dict[str, Any] = {"spot": {}, "swap": {}}
    for mtype in ("spot", "swap"):
        ex = ccxt.bingx(
            {
                "apiKey": api_key,
                "secret": api_secret,
                "enableRateLimit": True,
                "timeout": 15000,
                "options": {"defaultType": mtype},
            }
        )
        try:
            bal = ex.fetch_balance()
            totals = {
                k: float(v)
                for k, v in (bal.get("total") or {}).items()
                if v is not None and float(v) > 1e-8
            }
            entry: dict[str, Any] = {"ok": True, "nonzero_balances": totals}
            if mtype == "swap":
                positions = []
                for p in ex.fetch_positions():
                    c = float(p.get("contracts") or 0.0)
                    if abs(c) > 1e-12:
                        positions.append(
                            {
                                "symbol": p.get("symbol"),
                                "side": p.get("side"),
                                "contracts": c,
                                "notional": p.get("notional"),
                                "unrealizedPnl": p.get("unrealizedPnl"),
                            }
                        )
                entry["open_positions"] = positions
            result[mtype] = entry
        except Exception as exc:
            result[mtype] = {"ok": False, "error": str(exc)}
    return result


def run_paper_update(
    tier_id: str = "tier3a_balanced_ls_swap",
    universe_path: Path = Path("configs/universe.yaml"),
    db_path: Path = Path("data/quantcore_paper.db"),
) -> dict[str, Any]:
    """Fetch latest closed BingX 4H bars and advance the persistent SQLite paper ledger."""
    cfg = yaml.safe_load(universe_path.read_text(encoding="utf-8"))
    top12_swap: list[str] = cfg["top12_swap"]
    specs = {s["id"]: s for s in build_tier_specs(top12_swap[:4], top12_swap, top12_swap)}
    if tier_id not in specs:
        raise ValueError(f"Unknown tier_id={tier_id}. Choices: {sorted(specs.keys())}")
    spec = specs[tier_id]

    store = ParquetStore(Path("data"))
    feed = BingXFeed(store=store)
    data_map: dict[str, pd.DataFrame] = {}
    recent_start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    for sym in spec["symbols"]:
        feed.sync_ohlcv(sym, "4h", start_utc=recent_start)
        data_map[sym] = store.load_ohlcv("bingx", sym, "4h")

    db = StateDB(db_path)
    try:
        broker = BingXBroker(
            state_db=db,
            run_id=f"paper_{tier_id}",
            costs=spec["costs"],
            live=False,
            confirm_live=False,
            is_swap=spec["is_swap"],
        )
        engine = PortfolioEngine(
            run_id=f"paper_{tier_id}",
            strategy=spec["strategy"],
            risk_config=spec["risk"],
            broker=broker,
            state_db=db,
            is_swap=spec["is_swap"],
            default_funding_rate_8h=spec["costs"].funding_rate_8h_default,
        )
        # Process latest closed bar
        latest_ts = min(df["timestamp"].iloc[-1] for df in data_map.values())
        opens = {sym: float(df[df["timestamp"] <= latest_ts]["open"].iloc[-1]) for sym, df in data_map.items()}
        closes = {sym: float(df[df["timestamp"] <= latest_ts]["close"].iloc[-1]) for sym, df in data_map.items()}
        causal = {sym: df[df["timestamp"] <= latest_ts].iloc[-300:] for sym, df in data_map.items()}
        snap = engine.step_bar(bar_ts=latest_ts, open_prices=opens, close_prices=closes, causal_history=causal)
        return {
            "tier_id": tier_id,
            "bar_ts_utc": latest_ts.isoformat(),
            "equity_usd": round(snap.equity_usd, 2),
            "cash_usd": round(snap.cash_usd, 2),
            "halted": snap.halted,
            "next_bar_target_weights": {k: round(v, 4) for k, v in engine.pending_targets.items() if abs(v) >= 0.01},
            "total_fills_in_db": db.count_fills(),
        }
    finally:
        db.close()
