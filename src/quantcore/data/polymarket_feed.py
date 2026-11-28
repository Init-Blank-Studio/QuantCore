"""Public read-only Polymarket Gamma + CLOB historical market & probability feed.

Strictly read-only (no trading, no geo-bypass, no private keys). Used solely as an
external alternative-data signal source for regulated exchange research and execution.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd


GAMMA_BASE = "https://gamma-api.polymarket.com"
CLOB_BASE = "https://clob.polymarket.com"

# Objective, pre-registered topic keywords for unbiased crypto & macro market discovery
CRYPTO_KEYWORDS = (
    "bitcoin",
    "btc",
    "ethereum",
    "eth ",
    "solana",
    "sol ",
    "crypto",
    "xrp",
    "dogecoin",
    "bnb",
)
MACRO_KEYWORDS = (
    "fed ",
    "fomc",
    "federal reserve",
    "interest rate",
    "rate cut",
    "rate hike",
    "cpi",
    "inflation",
    "recession",
    "tariff",
    "sec ",
    "etf",
)


@dataclass(frozen=True)
class PolymarketMarket:
    market_id: str
    slug: str
    question: str
    category: str  # "crypto" or "macro"
    yes_token_id: str
    volume_usd: float
    liquidity_usd: float
    start_date: str | None
    end_date: str | None
    closed: bool


def prob_to_logit(p: np.ndarray | pd.Series, eps: float = 0.01) -> np.ndarray:
    """Convert raw probability p in [0, 1] into additive log-odds space."""
    clipped = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


class PolymarketPublicFeed:
    """Read-only client for Polymarket Gamma metadata and CLOB prices-history."""

    def __init__(self, cache_dir: Path = Path("data/polymarket"), timeout: float = 20.0) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = httpx.Client(
            timeout=timeout,
            headers={"User-Agent": "QuantCore-Research/0.1 (read-only)"},
            follow_redirects=True,
        )

    def close(self) -> None:
        self.client.close()

    def _classify(self, text: str) -> str | None:
        low = f" {text.lower()} "
        if any(k in low for k in CRYPTO_KEYWORDS):
            return "crypto"
        if any(k in low for k in MACRO_KEYWORDS):
            return "macro"
        return None

    def discover_markets(
        self,
        min_volume_usd: float = 100_000.0,
        max_pages: int = 12,
        page_size: int = 100,
        include_closed: bool = True,
    ) -> list[PolymarketMarket]:
        """Discover liquid crypto & macro Polymarket markets objectively by volume."""
        discovered: dict[str, PolymarketMarket] = {}
        closed_modes = [False, True] if include_closed else [False]

        for closed_flag in closed_modes:
            for page in range(max_pages):
                params: dict[str, Any] = {
                    "limit": page_size,
                    "offset": page * page_size,
                    "order": "volumeNum",
                    "ascending": "false",
                    "closed": str(closed_flag).lower(),
                }
                resp = self.client.get(f"{GAMMA_BASE}/markets", params=params)
                resp.raise_for_status()
                items = resp.json()
                if not items:
                    break

                stopped_below_vol = False
                for m in items:
                    vol = float(m.get("volumeNum") or m.get("volume") or 0.0)
                    if vol < min_volume_usd:
                        stopped_below_vol = True
                        continue
                    question = str(m.get("question") or "")
                    slug = str(m.get("slug") or "")
                    cat = self._classify(f"{question} {slug}")
                    if cat is None:
                        continue

                    clob_ids_raw = m.get("clobTokenIds")
                    if isinstance(clob_ids_raw, str):
                        try:
                            clob_ids = json.loads(clob_ids_raw)
                        except json.JSONDecodeError:
                            clob_ids = []
                    elif isinstance(clob_ids_raw, list):
                        clob_ids = clob_ids_raw
                    else:
                        clob_ids = []

                    if not clob_ids:
                        continue
                    yes_token = str(clob_ids[0])
                    mid = str(m.get("id") or yes_token)
                    discovered[mid] = PolymarketMarket(
                        market_id=mid,
                        slug=slug,
                        question=question,
                        category=cat,
                        yes_token_id=yes_token,
                        volume_usd=vol,
                        liquidity_usd=float(m.get("liquidityNum") or m.get("liquidity") or 0.0),
                        start_date=m.get("startDate"),
                        end_date=m.get("endDate"),
                        closed=bool(m.get("closed")),
                    )
                if stopped_below_vol:
                    break
                time.sleep(0.08)

        markets = sorted(discovered.values(), key=lambda x: x.volume_usd, reverse=True)
        meta_path = self.cache_dir / "discovered_markets.json"
        meta_path.write_text(
            json.dumps([m.__dict__ for m in markets], indent=2),
            encoding="utf-8",
        )
        return markets

    def fetch_price_history(
        self,
        yes_token_id: str,
        interval: str = "max",
        fidelity_min: int = 60,
    ) -> pd.DataFrame:
        """Fetch historical probability time series for a YES token from CLOB API."""
        cache_file = self.cache_dir / f"token_{yes_token_id[:24]}_{fidelity_min}m.parquet"
        if cache_file.exists():
            df = pd.read_parquet(cache_file)
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            return df

        params = {
            "market": yes_token_id,
            "interval": interval,
            "fidelity": fidelity_min,
        }
        resp = self.client.get(f"{CLOB_BASE}/prices-history", params=params)
        resp.raise_for_status()
        payload = resp.json()
        history = payload.get("history") or []
        if not history:
            return pd.DataFrame(columns=["timestamp", "prob", "logit"])

        df = pd.DataFrame(history)
        df = df.rename(columns={"t": "timestamp", "p": "prob"})
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(int), unit="s", utc=True)
        df["prob"] = df["prob"].astype(float)
        df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        df["logit"] = prob_to_logit(df["prob"])
        df.to_parquet(cache_file, index=False)
        return df
