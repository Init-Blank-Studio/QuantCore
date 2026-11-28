"""Read-only BingX market specification, fee, funding, and L2 spread auditor."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ccxt
import yaml


def compute_vwap_slippage_bps(
    levels: list[list[float]],
    notional_usd: float,
    mid_price: float,
    side: str,
) -> float | None:
    """Compute volume-weighted execution slippage in bps vs mid_price for a notional order."""
    if not levels or mid_price <= 0 or notional_usd <= 0:
        return None
    remaining_usd = notional_usd
    total_qty = 0.0
    total_cost = 0.0
    for price, qty in levels:
        level_usd = price * qty
        if level_usd <= 0:
            continue
        take_usd = min(remaining_usd, level_usd)
        take_qty = take_usd / price
        total_qty += take_qty
        total_cost += take_usd
        remaining_usd -= take_usd
        if remaining_usd <= 1e-9:
            break
    if remaining_usd > 1e-6 or total_qty <= 0:
        return None  # Insufficient depth in fetched L2 levels
    vwap = total_cost / total_qty
    if side == "buy":
        return ((vwap - mid_price) / mid_price) * 10_000.0
    return ((mid_price - vwap) / mid_price) * 10_000.0


def probe_bingx(
    universe_path: Path = Path("configs/universe.yaml"),
    output_path: Path = Path("reports/bingx_venue_audit.json"),
    order_sizes_usd: tuple[float, ...] = (100.0, 500.0, 1000.0),
) -> dict[str, Any]:
    """Audit BingX public market specs, fees, funding rates, and live L2 spreads."""
    cfg = yaml.safe_load(universe_path.read_text(encoding="utf-8"))
    spot_symbols: list[str] = cfg.get("top12_spot", [])
    swap_symbols: list[str] = cfg.get("top12_swap", [])

    exchange = ccxt.bingx({"enableRateLimit": True, "timeout": 15000})
    markets = exchange.load_markets()

    usdt_spot_count = sum(
        1 for m in markets.values() if m.get("spot") and m.get("quote") == "USDT" and m.get("active")
    )
    usdc_spot_count = sum(
        1 for m in markets.values() if m.get("spot") and m.get("quote") == "USDC" and m.get("active")
    )
    usdt_swap_count = sum(
        1 for m in markets.values() if m.get("swap") and m.get("quote") == "USDT" and m.get("active")
    )

    def inspect_symbol(sym: str, is_swap: bool) -> dict[str, Any]:
        m = markets.get(sym)
        if not m:
            return {"symbol": sym, "available": False}
        limits = m.get("limits", {}) or {}
        cost_min = (limits.get("cost") or {}).get("min")
        amt_min = (limits.get("amount") or {}).get("min")
        precision = m.get("precision", {}) or {}

        ob_info: dict[str, Any] = {}
        try:
            ob = exchange.fetch_order_book(sym, limit=20)
            bids = ob.get("bids") or []
            asks = ob.get("asks") or []
            if bids and asks:
                best_bid = float(bids[0][0])
                best_ask = float(asks[0][0])
                mid = 0.5 * (best_bid + best_ask)
                top_spread_bps = ((best_ask - best_bid) / mid) * 10_000.0 if mid > 0 else None
                slip = {}
                for sz in order_sizes_usd:
                    b_bps = compute_vwap_slippage_bps(asks, sz, mid, "buy")
                    s_bps = compute_vwap_slippage_bps(bids, sz, mid, "sell")
                    slip[str(int(sz))] = {
                        "buy_bps": round(b_bps, 3) if b_bps is not None else None,
                        "sell_bps": round(s_bps, 3) if s_bps is not None else None,
                    }
                ob_info = {
                    "mid": mid,
                    "top_spread_bps": round(top_spread_bps, 3) if top_spread_bps is not None else None,
                    "impact_bps": slip,
                }
        except Exception as exc:
            ob_info = {"error": str(exc)}

        funding_rate: float | None = None
        if is_swap:
            try:
                fr = exchange.fetch_funding_rate(sym)
                if fr and fr.get("fundingRate") is not None:
                    funding_rate = float(fr["fundingRate"])
            except Exception:
                funding_rate = None

        # Effective minimum notional in USD
        mid_px = ob_info.get("mid")
        eff_min_notional = cost_min
        if amt_min is not None and mid_px:
            amt_usd = float(amt_min) * float(mid_px)
            if eff_min_notional is None or amt_usd > eff_min_notional:
                eff_min_notional = round(amt_usd, 4)

        return {
            "symbol": sym,
            "available": True,
            "active": bool(m.get("active")),
            "type": "swap" if is_swap else "spot",
            "maker_fee": m.get("maker"),
            "taker_fee": m.get("taker"),
            "min_amount": amt_min,
            "min_cost_raw": cost_min,
            "effective_min_notional_usd": eff_min_notional,
            "precision_amount": precision.get("amount"),
            "precision_price": precision.get("price"),
            "contract_size": m.get("contractSize") if is_swap else None,
            "funding_rate_8h": funding_rate,
            "orderbook": ob_info,
        }

    spot_results = []
    for s in spot_symbols:
        spot_results.append(inspect_symbol(s, is_swap=False))
        time.sleep(0.05)

    swap_results = []
    for s in swap_symbols:
        swap_results.append(inspect_symbol(s, is_swap=True))
        time.sleep(0.05)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "exchange": "bingx",
        "market_counts": {
            "active_usdt_spot": usdt_spot_count,
            "active_usdc_spot": usdc_spot_count,
            "active_usdt_swap": usdt_swap_count,
        },
        "spot": spot_results,
        "swap": swap_results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = probe_bingx()
    print(json.dumps(res["market_counts"], indent=2))
    print("\n--- SPOT ---")
    for r in res["spot"]:
        ob = r.get("orderbook", {})
        imp500 = (ob.get("impact_bps") or {}).get("500", {})
        print(
            f"{r['symbol']:12s} | avail={r['available']} | fee={r.get('maker_fee')}/{r.get('taker_fee')} "
            f"| minNotional=${r.get('effective_min_notional_usd')} | spread={ob.get('top_spread_bps')}bps "
            f"| $500_buy={imp500.get('buy_bps')}bps"
        )
    print("\n--- PERP SWAP ---")
    for r in res["swap"]:
        ob = r.get("orderbook", {})
        imp500 = (ob.get("impact_bps") or {}).get("500", {})
        fr = r.get("funding_rate_8h")
        fr_str = f"{fr*100:.4f}%" if fr is not None else "N/A"
        print(
            f"{r['symbol']:16s} | avail={r['available']} | fee={r.get('maker_fee')}/{r.get('taker_fee')} "
            f"| minNotional=${r.get('effective_min_notional_usd')} | spread={ob.get('top_spread_bps')}bps "
            f"| $500_buy={imp500.get('buy_bps')}bps | fund8h={fr_str}"
        )
