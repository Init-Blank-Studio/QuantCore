"""Public Binance inputs for the forward OI overlay."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import httpx
import numpy as np
import pandas as pd

BAR = pd.Timedelta(hours=4)
WINDOW = 42
LIMIT = 60
FUTURES = "https://fapi.binance.com"
SPOT = "https://api.binance.com"


@dataclass(frozen=True)
class OIBatch:
    markets: dict[str, pd.DataFrame] = field(default_factory=dict)
    error: str | None = None


def _get(client, url, params):
    for attempt in range(2):
        try:
            response = client.get(url, params=params)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list):
                raise ValueError("Unexpected public Binance response")
            return payload
        except (httpx.TimeoutException, httpx.NetworkError, httpx.HTTPStatusError) as exc:
            if attempt or isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                raise
            sleep(0.25 * 2**attempt)


def _series(rows, parse, *, positive=False):
    values = {}
    for stamp, value in map(parse, rows):
        value = float(value)
        if not np.isfinite(value) or positive and value <= 0:
            raise ValueError("Invalid Binance observation")
        if stamp in values and values[stamp] != value:
            raise ValueError("Conflicting Binance observations")
        values[stamp] = value
    return pd.Series(values, dtype=float).sort_index()


def _ms(stamp):
    return int(stamp.timestamp() * 1000)


def _market(client, symbol, latest):
    name = symbol.split(":")[0].replace("/", "")
    if not name.isascii() or not name.isalnum():
        raise ValueError("Invalid Binance market")
    grid = pd.date_range(end=latest, periods=LIMIT, freq=BAR)
    close_bound = _ms(latest + BAR) - 1
    common = {"symbol": name, "startTime": _ms(grid[0])}
    candles = {**common, "interval": "4h", "limit": LIMIT, "endTime": close_bound}

    def candle_values(rows):
        closed = (row for row in rows if int(row[6]) == int(row[0]) + int(BAR.total_seconds() * 1000) - 1
                  and int(row[6]) <= close_bound)
        return _series(closed, lambda row: (int(row[0]), row[4]), positive=True)

    perp = candle_values(_get(client, FUTURES + "/fapi/v1/klines", candles))
    spot = candle_values(_get(client, SPOT + "/api/v3/klines", candles))
    oi = _get(client, FUTURES + "/futures/data/openInterestHist", {
        **common, "limit": LIMIT, "period": "4h", "endTime": _ms(latest),
    })
    funding = _get(client, FUTURES + "/fapi/v1/fundingRate", {
        **common, "limit": LIMIT, "endTime": _ms(latest) - 1,
    })
    if any(row["symbol"] != name for row in (*oi, *funding)):
        raise ValueError("Unexpected market in Binance public data")
    interest = _series(oi, lambda row: (int(row["timestamp"]), row["sumOpenInterest"]), positive=True)
    # QC-032 uses real settlement timestamps floored to seconds, then exact 8H slots.
    rates = _series(funding, lambda row: (int(row["fundingTime"]) // 1000 * 1000, row["fundingRate"]))
    # Use explicit unit conversion so pandas 2.x and 3.x produce the same grid.
    timestamps = grid.as_unit("ms").asi8
    frame = pd.DataFrame({
        "spot": spot.reindex(timestamps).to_numpy(),
        "close": perp.reindex(timestamps).to_numpy(),
        "open_interest": interest.reindex(timestamps, method="pad", tolerance=300_000).to_numpy(),
        "funding_rate": rates.reindex(timestamps).to_numpy(),
    }, index=grid)
    return frame


def market_features(market):
    """S3-B2 features, with separate data availability for the failover gate."""
    expected = pd.Series(market.index.hour % 8 == 0, index=market.index)
    rates = market["funding_rate"].where(expected)
    settlements = rates.notna().rolling(6).sum().shift(1)
    mean_funding = rates.where(expected, 0).rolling(6).sum().shift(1) / 3
    basis = (market["close"] - market["spot"]) / market["spot"]
    prior = basis.shift(1).rolling(WINDOW)
    features = pd.DataFrame({
        "basis_z": (basis - prior.median()) / prior.std().where(lambda sigma: sigma > 0),
        "funding_24h": mean_funding.where(settlements.eq(3)),
        "price_change": market["close"].pct_change(6, fill_method=None),
        "oi_change": market["open_interest"].pct_change(6, fill_method=None).where(
            market["open_interest"].notna().rolling(7).sum().eq(7)
        ),
    })
    available = market[["spot", "close", "open_interest"]].notna().all(axis=1)
    available = available.rolling(WINDOW + 1).sum().eq(WINDOW + 1) & settlements.eq(3)
    return features, available


def _cache_batch(cache, markets, latest):
    payload = {
        "latest_bar_open_utc": latest.isoformat(),
        "markets": {symbol: json.loads(frame.to_json(orient="split", date_format="iso", double_precision=15))
                    for symbol, frame in markets.items()},
    }
    _atomic_json(cache / "latest.json", payload)


def _atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fetch_live_oi(symbols, latest, data_path=Path("data")):
    """Get one fresh, bounded batch. Cached snapshots never mask an unavailable source."""
    cache = Path(data_path) / "derivatives_live"
    try:
        with httpx.Client(timeout=10.0, trust_env=False) as client:
            with ThreadPoolExecutor(max_workers=min(len(symbols), 12)) as pool:
                markets = dict(zip(symbols, pool.map(lambda s: _market(client, s, latest), symbols), strict=True))
        _cache_batch(cache, markets, latest)
    except (httpx.HTTPError, OSError, RuntimeError, TypeError, ValueError, KeyError, IndexError, OverflowError) as exc:
        return OIBatch(error=f"Binance OI/basis/funding unavailable ({type(exc).__name__})")
    return OIBatch(markets)


def load_outage(data_path, account):
    path = Path(data_path) / "derivatives_live" / f"{account}.outage.json"
    try:
        return pd.Timestamp(json.loads(path.read_text(encoding="utf-8"))["bar_open_utc"])
    except FileNotFoundError:
        return None


def save_outage(data_path, account, bar_ts):
    path = Path(data_path) / "derivatives_live" / f"{account}.outage.json"
    _atomic_json(path, {"bar_open_utc": bar_ts.isoformat()})
