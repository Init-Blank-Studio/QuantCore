"""QC-069a public perpetual-market snapshots and retail cost comparison."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
import json
import math
from pathlib import Path
import statistics
import sys
import time

sys.dont_write_bytecode = True

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/qc069a_multi_venue_cost_and_liquidity_audit"
CORE = "BTC ETH SOL BNB XRP DOGE ADA AVAX LINK SUI LTC TRX".split()
SIZES = (100, 300, 1000, 3000, 10000)
DEX = ("Hyperliquid", "Paradex", "Lighter", "dYdX v4")
HOSTS = {
    "Hyperliquid": "https://api.hyperliquid.xyz",
    "Paradex": "https://api.prod.paradex.trade",
    "Lighter": "https://mainnet.zklighter.elliot.ai",
    "dYdX v4": "https://indexer.dydx.trade",
    "BingX": "https://open-api.bingx.com",
    "MEXC": "https://contract.mexc.com",
    "Gate": "https://api.gateio.ws",
    "Bitget": "https://api.bitget.com",
    "Bybit": "https://api.bybit.com",
    "Binance": "https://fapi.binance.com",
    "Kraken": "https://futures.kraken.com",
}
USDT = {"productType": "USDT-FUTURES"}
LINEAR = {"category": "linear"}
BXQ = "/openApi/swap/v2/quote/"
GATE = "/api/v4/futures/usdt"
KR = "/derivatives/api/v3"


def utc():
    return datetime.now(timezone.utc)


def number(value, default=None):
    if value is None or value == "":
        return default
    out = float(value)
    if not math.isfinite(out):
        raise ValueError("Non-finite market field")
    return out


def decimals(value):
    return 10 ** -int(value) if value is not None else None


def bps(value):
    n = number(value)
    return n * 10_000 if n is not None else None


@dataclass(frozen=True)
class Market:
    coin: str
    native: str
    quote: str
    step: float | None = None
    qty_min: float | None = None
    usd_min: float | None = None
    multiplier: float = 1.
    funding_hours: float | None = None
    market_maker_bps: float | None = None
    market_taker_bps: float | None = None
    trading_metadata: dict | None = None


class Public:
    def __init__(self, client, venue):
        self.client, self.venue = client, venue
        self.last = 0.
        self.pace = 1.07 if venue == "BingX" else .28

    def request(self, route, params=None, *, info=None):
        for attempt in range(3):
            delay = self.last + self.pace - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.last = time.monotonic()
            url = HOSTS[self.venue] + route
            try:
                if info is not None:
                    if self.venue != "Hyperliquid" or route != "/info" or info.get("type") not in {"meta", "l2Book"}:
                        raise ValueError("Only read-only Hyperliquid Info queries may use POST")
                    response = self.client.post(url, json=info)
                else:
                    response = self.client.get(url, params=params)
                response.raise_for_status()
                packet = response.json()
                if isinstance(packet, dict):
                    code = packet.get("retCode", packet.get("code"))
                    if str(code) in {"429", "10006", "100410", "100411", "50011"}:
                        raise RuntimeError(f"public throttle code {code}")
                    if code is not None and str(code) not in {"0", "00000", "200"}:
                        raise ValueError(f"public response code {code}")
                    if packet.get("success") is False or packet.get("result") == "error":
                        raise ValueError("public response rejected")
                return packet
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise
            except (httpx.TransportError, RuntimeError):
                if attempt == 2:
                    raise
            self.last += .6 * (2**attempt)
        raise AssertionError("unreachable")


def listings(api):
    get, v = api.request, api.venue
    if v == "Hyperliquid":
        meta = get("/info", info={"type": "meta"})
        for r in meta["universe"]:
            if not r.get("isDelisted"):
                step = decimals(r["szDecimals"])
                yield Market(r["name"], r["name"], "USDC", step, step, 10., funding_hours=1.)
    elif v == "Paradex":
        for r in get("/v1/markets")["results"]:
            if r.get("asset_kind") == "PERP" and not r.get("expiry_at") and r.get("market_kind") == "cross":
                step = number(r["order_size_increment"])
                yield Market(r["base_currency"], r["symbol"], r["settlement_currency"], step, step,
                             number(r.get("min_notional")), funding_hours=number(r.get("funding_period_hours")),
                             trading_metadata={"fee_config": r.get("fee_config")})
    elif v == "Lighter":
        for r in get("/api/v1/orderBookDetails")["order_book_details"]:
            if r.get("market_type") == "perp" and r["status"] == "active" and not r.get("is_frozen"):
                yield Market(r["symbol"], str(r["market_id"]), "USD",
                             decimals(r["supported_size_decimals"]), number(r.get("min_base_amount")),
                             number(r.get("min_quote_amount")), funding_hours=1.,
                             market_maker_bps=bps(r.get("maker_fee")), market_taker_bps=bps(r.get("taker_fee")))
    elif v == "dYdX v4":
        for symbol, r in get("/v4/perpetualMarkets")["markets"].items():
            if r["status"] == "ACTIVE" and symbol.endswith("-USD"):
                step = number(r["stepSize"])
                yield Market(symbol.removesuffix("-USD"), symbol, "USDC", step, step, funding_hours=1.)
    elif v == "BingX":
        rows = get(BXQ + "contracts")["data"]
        schedule = get("/openApi/swap/v1/quote/tradingSchedule")["data"]
        if not schedule:
            raise ValueError("BingX TradFi classifications unavailable")
        tradfi = {r["symbol"] for r in schedule if str(r.get("contractType", "")).startswith("nonCrypto")}
        for r in rows:
            symbol = r["symbol"]
            if (r.get("currency") == "USDT" and symbol.endswith("-USDT") and symbol not in tradfi
                    and str(r["status"]) == "1" and not r.get("offTime")
                    and all(str(r.get(k)).lower() == "true" for k in ("apiStateOpen", "apiStateClose"))):
                yield Market(symbol.removesuffix("-USDT"), symbol, "USDT",
                             number(r.get("stepSize")) or decimals(r["quantityPrecision"]),
                             number(r.get("tradeMinQuantity")), number(r.get("tradeMinUSDT")),
                             market_maker_bps=bps(r.get("makerFeeRate")), market_taker_bps=bps(r.get("takerFeeRate")))
    elif v == "MEXC":
        for r in get("/api/v1/contract/detail")["data"]:
            if r["state"] == 0 and not r.get("isHidden") and r.get("settleCoin") == "USDT" and not r.get("automaticDelivery"):
                mult = number(r["contractSize"])
                yield Market(r["baseCoin"], r["symbol"], "USDT", number(r["volUnit"]) * mult, number(r["minVol"]) * mult,
                             multiplier=mult, market_maker_bps=bps(r.get("makerFeeRate")),
                             market_taker_bps=bps(r.get("takerFeeRate")),
                             trading_metadata={"api_allowed": r.get("apiAllowed"),
                                               "market_order_max_levels": r.get("marketOrderMaxLevel")})
    elif v == "Gate":
        for r in get(GATE + "/contracts"):
            symbol = r["name"]
            if (r["status"] == "trading" and not r.get("in_delisting") and symbol.endswith("_USDT")
                    and not r.get("is_pre_market")):
                multi = number(r["quanto_multiplier"])
                yield Market(symbol.removesuffix("_USDT"), symbol, "USDT",
                             multi if not r.get("enable_decimal") else None, number(r["order_size_min"]) * multi,
                             multiplier=multi, funding_hours=number(r["funding_interval"]) / 3600,
                             market_maker_bps=bps(r.get("maker_fee_rate")),
                             market_taker_bps=bps(r.get("taker_fee_rate")))
    elif v == "Bitget":
        for r in get("/api/v2/mix/market/contracts", USDT)["data"]:
            if (r["symbolStatus"] == "normal" and r["symbolType"] == "perpetual"
                    and r.get("isRwa") != "YES"):
                yield Market(r["baseCoin"], r["symbol"], "USDT", number(r["sizeMultiplier"]),
                             number(r["minTradeNum"]), number(r["minTradeUSDT"]),
                             funding_hours=number(r["fundInterval"]), market_maker_bps=bps(r["makerFeeRate"]),
                             market_taker_bps=bps(r["takerFeeRate"]))
    elif v == "Bybit":
        params = {**LINEAR, "limit": 1000}
        seen = set()
        while True:
            result = get("/v5/market/instruments-info", params)["result"]
            for r in result["list"]:
                if (r["status"] == "Trading" and r["contractType"] == "LinearPerpetual"
                        and r["settleCoin"] == "USDT" and not r.get("isPreListing")):
                    lot = r["lotSizeFilter"]
                    yield Market(r["baseCoin"], r["symbol"], "USDT", number(lot["qtyStep"]),
                                 number(lot["minOrderQty"]), number(lot.get("minNotionalValue")),
                                 funding_hours=number(r["fundingInterval"]) / 60)
            cursor = result.get("nextPageCursor")
            if not cursor:
                break
            if cursor in seen:
                raise ValueError("Bybit pagination loop")
            seen.add(cursor)
            params["cursor"] = cursor
    elif v == "Binance":
        for r in get("/fapi/v1/exchangeInfo")["symbols"]:
            if r["status"] == "TRADING" and r["contractType"] == "PERPETUAL" and r["marginAsset"] == "USDT":
                filters = {x["filterType"]: x for x in r["filters"]}
                lot = filters["MARKET_LOT_SIZE"]
                limit = filters["LOT_SIZE"]
                yield Market(r["baseAsset"], r["symbol"], "USDT",
                             number(lot.get("stepSize")) or number(limit.get("stepSize")), number(lot["minQty"]),
                             number(filters.get("MIN_NOTIONAL", {}).get("notional")),
                             trading_metadata={"limit_qty_step": number(limit.get("stepSize")),
                                               "limit_qty_min": number(limit.get("minQty"))})
    elif v == "Kraken":
        for r in get(KR + "/instruments")["instruments"]:
            if (r["symbol"].startswith("PF_") and r["tradeable"] and not r.get("suspended")
                    and not r.get("postOnly") and r.get("quote") == "USD"):
                step = decimals(r.get("contractValueTradePrecision"))
                yield Market(r["base"], r["symbol"], "USD", step, step,
                             trading_metadata={"permitted_platforms": r.get("platformsPermitted"),
                                               "countries_banned": r.get("countriesBanned")})


def raw_book(api, market, *, interactive=False):
    get, v, s = api.request, api.venue, market.native
    if v == "Hyperliquid":
        d = get("/info", info={"type": "l2Book", "coin": s})
        return [[(x["px"], x["sz"]) for x in side] for side in d["levels"]], d.get("time")
    if v == "Paradex":
        route = "/v1/orderbook/" + s + ("/interactive" if interactive else "")
        d = get(route, {"depth": 100})
        return (d["bids"], d["asks"]), d.get("last_updated_at")
    if v == "Lighter":
        d = get("/api/v1/orderBookOrders", {"market_id": s, "limit": 100})
        return [[(x["price"], x["remaining_base_amount"]) for x in d[k]] for k in ("bids", "asks")], None
    if v == "dYdX v4":
        d = get("/v4/orderbooks/perpetualMarket/" + s)
        return [[(x["price"], x["size"]) for x in d[k]] for k in ("bids", "asks")], None
    if v == "BingX":
        d = get(BXQ + "depth", {"symbol": s, "limit": 100})["data"]
        return (d.get("bidsCoin") or d["bids"], d.get("asksCoin") or d["asks"]), d.get("T")
    if v == "MEXC":
        d = get("/api/v1/contract/depth/" + s, {"limit": 100})["data"]
        return [[x[:2] for x in d[k]] for k in ("bids", "asks")], d.get("timestamp")
    if v == "Gate":
        d = get(GATE + "/order_book", {"contract": s, "limit": 100})
        return [[(x["p"], x["s"]) for x in d[k]] for k in ("bids", "asks")], number(d.get("update")) * 1000
    if v == "Bitget":
        d = get("/api/v2/mix/market/merge-depth", {**USDT, "symbol": s, "limit": 100,
                                                  "precision": "scale0"})["data"]
        return (d["bids"], d["asks"]), d.get("ts")
    if v == "Bybit":
        d = get("/v5/market/orderbook", {**LINEAR, "symbol": s, "limit": 100})["result"]
        return (d["b"], d["a"]), d.get("cts", d.get("ts"))
    if v == "Binance":
        d = get("/fapi/v1/depth", {"symbol": s, "limit": 100})
        return (d["bids"], d["asks"]), d.get("T", d.get("E"))
    if v == "Kraken":
        d = get(KR + "/orderbook", {"symbol": s})
        return (d["orderBook"]["bids"], d["orderBook"]["asks"]), None
    raise ValueError("Unknown venue")


def normalize(pair, stamp, received, multiplier):
    sides = {}
    for key, levels in zip(("sell", "buy"), pair, strict=True):
        combined = {}
        for price, qty in levels:
            p, q = number(price), abs(number(qty)) * multiplier
            if p <= 0 or q <= 0:
                continue
            combined[p] = combined.get(p, 0.) + q
        sides[key] = sorted(combined.items(), reverse=key == "sell")
        if not sides[key]:
            raise ValueError("Empty depth side")
    bid, ask = sides["sell"][0][0], sides["buy"][0][0]
    if bid > ask:
        raise ValueError("Crossed book")
    exchange = None
    if stamp is not None:
        exchange = datetime.fromtimestamp(number(stamp) / 1000, tz=timezone.utc)
        if not -30 <= (received - exchange).total_seconds() <= 180:
            raise ValueError("Stale public book")
    return {"received_utc": received.isoformat(), "exchange_utc": exchange.isoformat() if exchange else None,
            "mid": (ask + bid) / 2, "spread_bps": 20_000 * (ask - bid) / (ask + bid), "levels": sides}


def collect(venue):
    started = utc()
    out = {"started_utc": started.isoformat(), "errors": {}, "listed_core": [], "books": {}, "markets": {}}
    try:
        with httpx.Client(timeout=7., trust_env=False, follow_redirects=False) as client:
            api = Public(client, venue)
            markets = list(listings(api))
            if not markets:
                raise ValueError("Empty active market listing")
            out["active_perpetual_symbols"] = len({m.native for m in markets})
            out["active_distinct_base_assets"] = len({m.coin for m in markets})
            for coin in CORE:
                aliases = {coin, "XBT"} if coin == "BTC" else {coin}
                possible = [m for m in markets if m.coin in aliases]
                if not possible:
                    continue
                m = min(possible, key=lambda x: (not x.native.endswith("-USD-PERP"), x.native))
                out["listed_core"].append(coin)
                out["markets"][coin] = asdict(m)
                try:
                    pair, stamp = raw_book(api, m, interactive=venue == "Paradex")
                    out["books"][coin] = normalize(pair, stamp, utc(), m.multiplier)
                except (httpx.HTTPError, KeyError, ValueError, TypeError, RuntimeError) as exc:
                    out["errors"][coin] = str(exc)
                if venue == "Paradex":
                    try:
                        pair, stamp = raw_book(api, m)
                        out.setdefault("pro_public_books", {})[coin] = normalize(pair, stamp, utc(), m.multiplier)
                    except (httpx.HTTPError, KeyError, ValueError, TypeError, RuntimeError) as exc:
                        out["errors"][coin + "/PRO"] = str(exc)
    except (httpx.HTTPError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        out["errors"]["catalogue"] = str(exc)
    out["finished_utc"] = utc().isoformat()
    return venue, out


def sweep(book, side, notional, max_levels=None):
    requested = notional / book["mid"]
    used = cash = 0.
    levels = book["levels"][side]
    if max_levels is not None:
        levels = levels[:max_levels]
    for price, quantity in levels:
        size = min(quantity, max(0., requested - used))
        cash += price * size
        used += size
        if used >= requested * (1 - 1e-12):
            break
    full = used >= requested * (1 - 1e-12)
    cost = (1 if side == "buy" else -1) * (cash / used / book["mid"] - 1) * 10_000 if full else None
    return {"full": full, "visible_filled_usd": used * book["mid"], "vwap_impact_bps": cost}


def minimum(market, mid):
    step, qty, cash = (market[k] for k in ("step", "qty_min", "usd_min"))
    if qty is None and cash is None:
        return None
    floor = max(Decimal(str(qty or 0)), Decimal(str(cash or 0)) / Decimal(str(mid)))
    if step:
        quantum = Decimal(str(step))
        floor = (floor / quantum).to_integral_value(rounding=ROUND_CEILING) * quantum
    return float(floor * Decimal(str(mid)))


def stats(values):
    seq = sorted(values)
    def quantile(p):
        ix = (len(seq) - 1) * p
        i = int(ix)
        return seq[i] + (seq[min(i + 1, len(seq) - 1)] - seq[i]) * (ix - i)
    return {k: v for k, v in (("n", len(seq)), ("median", statistics.median(seq) if seq else None),
                             ("p75", quantile(.75) if seq else None), ("p90", quantile(.90) if seq else None),
                             ("max", seq[-1] if seq else None))}



# Verified work-order evidence and its account-scope limitations.
EVIDENCE = {
    "Hyperliquid": (
        1.5,
        4.5,
        "HyperCore 基础档，无质押或推荐折扣",
        "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees",
        "未核实",
        "官方前端条款 §1.6 点名美国、加拿大安大略及受适用制裁或出口管制的对象，并对受限地区国民设条件。未看到德国/EEA/EU 整体被点名。钱包或邮箱入场，附加筛查及个人准入未验证。",
        "https://app.hyperliquid.xyz/terms|https://app.hyperliquid.xyz/assets/TermsOfUse-pppxRNqN.js|https://hyperliquid.gitbook.io/hyperliquid-docs/onboarding/how-to-start-trading",
        "每小时结算，按 8h 标度计算",
        "EVM 钱包或委托 Agent 签名，官方 Python SDK",
        "hyperliquid",
        "https://github.com/hyperliquid-dex/hyperliquid-python-sdk|https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding|https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/error-responses",
    ),
    "Paradex": (
        0,
        0,
        "Retail UI/interactive JWT，300 ms 保护延迟及 RPI。Pro 0 为 0.5/4.5 bps，市场 fee_config 单列",
        "https://docs.paradex.trade/trading/trading-fees|https://docs.paradex.trade/trading/trader-profiles|https://docs.paradex.trade/trading/rpi|https://docs.paradex.trade/api/prod/markets/get-orderbook-interactive",
        "条款未点名，准入未核实",
        "受限名单未见德国或 EEA/EU 整体，另有适用法律和受限人士条件，适用于前端和 API。钱包接入，额外实名或筛查未核实。",
        "https://www.paradex.trade/terms-of-service|https://www.paradex.trade/restricted-persons",
        "连续按资金指数计提并按仓位结算，动态合约字段为 8h 标度",
        "钱包入场、Starknet 账户签名换 JWT，支持 token_usage=interactive；官方 paradex-py",
        "paradex",
        "https://docs.paradex.trade/risk/funding-mechanism|https://github.com/tradeparadex/paradex-py",
    ),
    "Lighter": (
        0,
        0,
        "Standard 普通单，Taker/撤改 300 ms，Maker 0 ms。Premium 零质押 0.4/2.8 bps、Taker 140 ms，撤单与 Post Only 无附加延迟。Plus 0.5/0.5 bps。Standard 高级单、TWAP、RFQ 为 1 bp",
        "https://docs.lighter.xyz/trading/trading-fees",
        "条款未点名，准入未核实",
        "ToS 列中国（按所在地或居民等条件），未见德国或 EEA/EU 整体。护照与居住地须分开理解，个人结论未验证。钱包接入，额外实名要求未核实。",
        "https://lighter.xyz/terms",
        "每小时结算",
        "Ethereum 钱包和 Lighter API 签名密钥；官方 lighter-python",
        "lighter",
        "https://docs.lighter.xyz/trading/funding|https://github.com/elliottech/lighter-python",
    ),
    "dYdX v4": (
        1,
        5,
        "主网零量链上费率 100/500 ppm。公开折扣配置没有在采样日生效的项目",
        "https://dydx-rest.publicnode.com/dydxprotocol/v4/feetiers/perpetual_fee_params|https://dydx-rest.publicnode.com/dydxprotocol/v4/feetiers/market_fee_discount_params|https://docs.dydx.community/dydx/modules/governance/governance-adjustable-parameters/fee-tiers",
        "条款未点名，准入未核实",
        "v4 软件及 DOS 前端列明美国、加拿大、英国或受制裁地区等，文件未点名德国/EEA/EU。前端仍可地理限制，钱包接入，额外实名要求未核实。",
        "https://dydx.exchange/v4-terms|https://help.dydx.trade/en/articles/166970-geo-restrictions-site-access",
        "每小时结算",
        "dYdX Chain/Cosmos 钱包签名及委托密钥，官方 dydx-v4-client；执行适配优先校验 v4",
        "dydx",
        "https://docs.dydx.xyz/interaction/endpoints|https://help.dydx.trade/en/articles/166992-default-funding-rates-on-dydx",
    ),
    "BingX": (
        2,
        5,
        "公开核心合约字段和现役基准相符",
        "https://bingxservice.zendesk.com/hc/en-001/articles/11263240298255-Perpetual-Futures-Fee-Schedule|https://open-api.bingx.com/openApi/swap/v2/quote/contracts",
        "已有账户实盘据工单，新开未核实",
        "官方客户协议未见将德国/EEA/EU 整体列入条款限制，官方有实名/KYC。工单报告既有实盘，德国新账户的永续资格、合同实体和衍生品监管授权未核实。",
        "https://bingx.com/en/support/articles/360033286474-user-agreement|https://bingx.com/de-de/support/articles/31029908285721-FAQs-on-Individual-Identity-Verification-KYC/",
        "常见 8h；部分合约可调整",
        "CEX 账户/KYC，私有 API Key/HMAC",
        "bingx",
        "https://github.com/BingX-API/api-ai-skills/blob/main/skills/swap-market/api-reference.md",
    ),
    "MEXC": (
        6,
        8,
        "普通 Futures API 非创新区 6/8 bps。官网示例 BTC 网页为 0/2 bps，行情目录可不同。当前德国账户价格未验证",
        "https://www.mexc.com/announcements/article/updates-to-api-futures-trading-fees-jun-1-2026-17827791535742|https://www.mexc.com/learn/article/mexc-fees-explained-complete-trading-futures-withdrawal-fees-guide/1|https://contract.mexc.com/api/v1/contract/detail|https://www.mexc.com/announcements/article/updates-to-futures-trading-fees-for-european-users-february-17-2025-17827791522065",
        "BaFin 曾调查，新开未核实",
        "官方协议列中国大陆等地区，未点名德国。BaFin 2023 对在德未经许可提供金融服务的嫌疑展开调查。历史欧洲费率公告不能证明当前准入；实名开户需平台确认。",
        "https://www.mexc.com/terms|https://bafin.de/SharedDocs/Veroeffentlichungen/EN/Verbrauchermitteilung/unerlaubte/2023/meldung_2023_10_17_mexc_en.html",
        "BTC collectCycle 实测 8h；其他合约可变",
        "CEX 账户/KYC，私有 API Key/HMAC",
        "mexc",
        "https://contract.mexc.com/api/v1/contract/funding_rate/BTC_USDT",
    ),
    "Gate": (
        None,
        None,
        "Global Crypto 永续普通账户费率未核实。使用公开逐合约 maker/taker 字段作独立场景。TradFi 费表另列",
        "https://www.gate.com/learn/articles/gate-futures-fees-and-funding-rates|https://api.gateio.ws/api/v4/futures/usdt/contracts",
        "德国新开未核实",
        "Gate EU 公布 MiCA CASP、现货费表及实名服务。未找到德国散户可开本次 Global 永续的依据，全球受限地区与 EU 合同分开核对。",
        "https://www.gate.com/en-eu/legal/user-agreement|https://www.gate.com/en-eu/fee|https://miniapp.gate.com/help/guide/faq/40959/restricted-locations",
        "逐市场 funding_interval，见 JSON",
        "CEX 账户/KYC，私有 API Key/HMAC",
        "gate",
        "https://www.gate.com/docs/developers/apiv4/en/",
    ),
    "Bitget": (
        2,
        6,
        "Global 普通永续，公开合约字段交叉核对",
        "https://www.bitget.com/de/support/articles/12560603892734",
        "德国新户明示禁止",
        "官方公告自 2026-01-16 停止德国居民新注册。既有德国用户另行通知，衍生品权限未核实。需要账户/KYC。",
        "https://www.bitget.com/support/articles/12560603848103|https://www.bitget.com/terms/legal/360014944032",
        "逐市场 fundInterval，见 JSON",
        "CEX 账户/KYC，API Key、签名和 passphrase",
        "bitget",
        "https://www.bitget.com/api-doc/contract/market/Get-Contract-Config",
    ),
    "Bybit": (
        2,
        5.5,
        "Global Non-VIP，Bybit EU 的现货/现货保证金费率不套到该永续簿",
        "https://www.bybit.com/en/help-center/article/Bybit-Fees-You-Need-to-Know",
        "德国永续未核实",
        "Global 和 Bybit EU 服务/实体分开。Bybit EU 官方列现货及现货保证金，未核实德国零售可开本次测的 Global USDT 永续。CEX 需实名。",
        "https://www.bybit.com/en/help-center/article/Service-Restricted-Countries|https://www.bybit.eu/en-EU/help-center/article/Everything-You-Need-to-Know-to-Get-Started-on-Bybit|https://www.bybit.eu/en-EU/help-center/article/Introduction-to-Spot-Margin-Trading",
        "逐市场 fundingInterval，见 JSON",
        "CEX 账户/KYC，私有 API Key/HMAC 或 RSA",
        "bybit",
        "https://bybit-exchange.github.io/docs/v5/market/instrument",
    ),
    "Binance": (
        2,
        5,
        "全球 USDⓈ-M VIP0 官方费率示例，无 BNB 折扣",
        "https://www.binance.com/de/support/faq/detail/360033544231",
        "历史明示禁开，未见官方恢复",
        "2021 官方公告德国停止新开 Futures/Derivatives；本轮未核实恢复。App 下载可用不代表衍生品可开。CEX 需实名。",
        "https://www.binance.com/en/support/announcement/detail/f72d0fff2bd24b488213fa30284dd4cd|https://www.binance.com/de/support-region-list",
        "常见 8h，可按合约调整",
        "CEX 账户/KYC，私有 API Key 签名",
        "binance",
        "https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Exchange-Information",
    ),
    "Kraken": (
        2,
        5,
        "Kraken Pro 线性 Multi-Collateral 入门费表；EEA 非加密促销不用于核心币。应以 EEA 账本实际费率为准",
        "https://www.kraken.com/de/pro/fees|https://support.kraken.com/articles/fees-for-derivatives-trading-eea",
        "官方 EEA 有条件开放，个人未验证",
        "Kraken 官方 EEA MiFID II 衍生品由 PEDSL-CY 提供，列 CySEC 342/17，德国不在其公开地理排除表。完整 KYC、适当性评估、税号等以官方流程为准。德国现货 MiCA 为单独实体。中国护照加德国居留的实际开通、具体币及 API 权限未验证。",
        "https://support.kraken.com/articles/derivatives-offerings-for-eea-clients|https://support.kraken.com/de/articles/360023786632-kraken-derivatives-eligibility|https://support.kraken.com/de/articles/updates-for-clients-in-germany|https://www.kraken.com/legal/eea-terms|https://www.cysec.gov.cy/en-GB/entities/investment-firms/cypriot/45914/|https://support.kraken.com/articles/derivatives-eligibility-requirements-eea",
        "PF 永续常见按小时结算，产品规格按合约核对",
        "CEX 账户/KYC，Futures API Key/签名，同账户权限另行核对",
        "krakenfutures",
        "https://docs.kraken.com/api/docs/futures-api/trading/get-instruments|https://support.kraken.com/gb/articles/perpetual-contract-specifications-for-clients-in-the-eea",
    ),
}
ESMA = 'https://www.esma.europa.eu/press-news/esma-news/esma-reminds-firms-their-obligations-under-cfd-product-intervention-measures'
BAFIN = 'https://bafin.de/SharedDocs/Veroeffentlichungen/EN/Aufsichtsrecht/Verfuegung/vf_20220930_Allgemeinverfuegung_Produktintervention_bezueglich_Futures_en.html'
MICA = 'https://www.esma.europa.eu/sites/default/files/2025-10/Joint_ESAs_Factsheet_on_crypto-assets.pdf'


def evidence(venue):
    keys = ("maker_bps", "taker_bps", "fee_scope", "fee_sources", "germany_status", "germany",
            "legal_sources", "funding", "authentication", "ccxt_id", "technical_sources")
    row = dict(zip(keys, EVIDENCE[venue], strict=True))
    for k in ("fee_sources", "legal_sources", "technical_sources"):
        row[k] = row[k].split("|")
    return row


def measure(venue, data):
    verified = evidence(venue)
    entries = {}
    for coin, book in data["books"].items():
        market = data["markets"][coin]
        step_min = minimum(market, book["mid"])
        maker_fee, taker_fee = verified["maker_bps"], verified["taker_bps"]
        if maker_fee is None:
            maker_fee, taker_fee = market["market_maker_bps"], market["market_taker_bps"]
        maximum = (market["trading_metadata"] or {}).get("market_order_max_levels")
        half = book["spread_bps"] / 2
        sizes = {}
        for n in SIZES:
            directions = {}
            for side in ("buy", "sell"):
                estimate = sweep(book, side, n, maximum)
                impact = estimate["vwap_impact_bps"]
                directions[side] = {
                    **estimate,
                    "beyond_minimum": n >= step_min if step_min is not None else None,
                    "taker_all_in_bps": taker_fee + impact if taker_fee is not None and impact is not None else None,
                    "lighter_premium_taker_illustrative_bps": impact + 2.8 if venue == "Lighter" and impact is not None else None,
                }
            sizes[str(n)] = directions
        entries[coin] = {
            "step_rounded_minimum_usd": step_min,
            "maker_fee_bps": maker_fee, "taker_fee_bps": taker_fee,
            "maker_comparison_fee_plus_half_spread_bps": maker_fee + half if maker_fee is not None else None,
            "passive_at_touch_if_filled_bps": maker_fee - half if maker_fee is not None else None,
            "l1_spread_bps": book["spread_bps"], "sizes": sizes,
        }
    aggregate = {}
    for n in SIZES:
        legs = [(coin, side, row["sizes"][str(n)][side]) for coin, row in entries.items() for side in ("buy", "sell")]
        ok = [leg for leg in legs if leg[2]["full"] and leg[2]["beyond_minimum"] is not False]
        worst = max(ok, key=lambda x: x[2]["vwap_impact_bps"], default=None)
        aggregate[str(n)] = {
            "qualified_sides": len(ok), "tested_sides": len(legs),
            "impact_bps": stats(x[2]["vwap_impact_bps"] for x in ok),
            "taker_all_in_bps": stats(x[2]["taker_all_in_bps"] for x in ok if x[2]["taker_all_in_bps"] is not None),
            "worst_impact": {"coin": worst[0], "side": worst[1], "bps": worst[2]["vwap_impact_bps"]} if worst else None,
            "insufficient_or_below_minimum": [{"coin": c, "side": s, **v} for c, s, v in legs if (c, s, v) not in ok],
        }
    pro_books = data.get("pro_public_books", {})
    pro_sizes = {}
    for n in SIZES if pro_books else ():
        pro_legs = [sweep(book, side, n) for book in pro_books.values() for side in ("buy", "sell")]
        pro_sizes[str(n)] = stats(leg["vwap_impact_bps"] + 4.5 for leg in pro_legs if leg["full"])
    worst_spread = max(entries, key=lambda c: entries[c]["l1_spread_bps"], default=None)
    return {
        **data, "evidence": verified, "fee_is_catalogue_scenario": verified["maker_bps"] is None,
        "per_coin": entries, "l1_spread_bps": stats(r["l1_spread_bps"] for r in entries.values()),
        "worst_spread_coin": worst_spread,
        "minimum_usd": stats(r["step_rounded_minimum_usd"] for r in entries.values() if r["step_rounded_minimum_usd"] is not None),
        "passes_6pct_300_1000": {str(equity): sum(r["step_rounded_minimum_usd"] is not None
                                                and r["step_rounded_minimum_usd"] <= equity * .06
                                                for r in entries.values()) for equity in (300, 1000)},
        "maker_comparison_bps": stats(r["maker_comparison_fee_plus_half_spread_bps"] for r in entries.values()
                                     if r["maker_comparison_fee_plus_half_spread_bps"] is not None),
        "sizes": aggregate, "paradex_pro_taker_bps": pro_sizes,
    }


def audit(raw):
    venues = {v: measure(v, raw[v]) for v in HOSTS}
    ranked = {}
    for n in SIZES:
        ranked[str(n)] = sorted(
            ({"venue": v, "median": d["sizes"][str(n)]["taker_all_in_bps"]["median"],
              "p90": d["sizes"][str(n)]["taker_all_in_bps"]["p90"]} for v, d in venues.items()
             if not d["fee_is_catalogue_scenario"] and d["sizes"][str(n)]["qualified_sides"] == 2 * len(CORE)
             and d["sizes"][str(n)]["taker_all_in_bps"]["n"] == 2 * len(CORE)),
            key=lambda r: r["median"],
        )
    return {"core": CORE, "sizes_usd": SIZES, "venues": venues, "rankings_with_verified_tier_and_full_24_sides": ranked,
            "regulatory_sources": [ESMA, BAFIN, MICA],
            "scope": "Global public order books; no login, residency/account decision, trade, or realized fill."}


def show(v):
    return "未核实" if v is None else f"{v:.2f}"


def refs(urls):
    return " ".join(f"[{i}]({url})" for i, url in enumerate(urls, 1))


def render(report):
    venues = report["venues"]
    start = min(r["started_utc"] for r in venues.values())
    end = max(r["finished_utc"] for r in venues.values())
    count = sum(len(row["books"]) for row in venues.values())
    lines = [
        "# QC-069a · 11 家永续场所费用、深度与德国准入",
        "",
        f"UTC {start} 至 {end}，实采 {count} 本公开订单簿。德国判断采用官方条款与监管披露。"
        "采集未登录、未交易，也未验证用户的 KYC 结果。",
        "",
        "L1 由本次 L2 的最高买价与最低卖价导出。按中价把 USD 名义额换成基础币数量，"
        "以快照档位顺序计算双侧 VWAP。USD、USDC、USDT 按报价面值比，不计换汇或稳定币基差。"
        "Taker 全包为费率加相对中价的 VWAP 冲击，冲击已含半价差。"
        "Maker 对照列按工单加半价差。若实盘被动挂在触价位并成交，静态成交价成本应为费率减半价差，"
        "排队、拒单、逆选、300 ms 延迟均无法由本批静态簿验证。"
        "资金费、链费和充提费分别处理。正负两侧等权，价格采样并非严格同步。",
        "",
        "| 场所 | 类型 | 12 币可测 | 活跃合约/基础资产 | 常规 Maker/Taker bps | L1 中位/P75/最差 bps | $1k Taker 中位/P90 | $10k Taker 中位/P90 | $18/$60 最小单可过 | 德国 |",
        "|---|---|---:|---:|---|---|---|---|---|---|",
    ]
    for venue, d in venues.items():
        e, s = d["evidence"], d["l1_spread_bps"]
        fees = f"{show(e['maker_bps'])}/{show(e['taker_bps'])}" if not d["fee_is_catalogue_scenario"] else "公开目录场景"
        worst = f"{d['worst_spread_coin']} {show(s['max'])}" if d["worst_spread_coin"] else "—"
        cost = [d["sizes"][n]["taker_all_in_bps"] for n in ("1000", "10000")]
        cost_text = " | ".join(f"{show(c['median'])}/{show(c['p90'])}" for c in cost)
        lines.append(
            f"| {venue} | {'DEX' if venue in DEX else 'CEX'} | {len(d['books'])}/12 | "
            f"{d.get('active_perpetual_symbols','—')}/{d.get('active_distinct_base_assets','—')} | {fees} | "
            f"{show(s['median'])}/{show(s['p75'])}/{worst} | {cost_text} | "
            f"{d['passes_6pct_300_1000']['300']}/{d['passes_6pct_300_1000']['1000']} | {e['germany_status']} |"
        )
    lines += [
        "", "活跃数以本次所测永续分区和该 API 的状态字段计，Hyperliquid 仅原生 HyperCore，Paradex 仅 cross，"
        "Kraken 仅 PF_ USD，CEX 主要为线性 USDT。个别目录仍含可交易的非加密标的，BingX 使用官方 TradFi 分类剔除。",
        "上表 $18/$60 是 $300/$1,000 本金对应 6% 目标腿的示例，只验证交易量下界。"
        "最低名义额按交易步长向上对齐。只提供最小数量或步长的交易所，用快照中价推算，订单模式、余额及风控另计。",
        "", "## 可比费率档的全包排名", "",
        "排名要求同档 12 币两侧全部可吃并达到可计算的最低额。MEXC 采用已公布的非创新区普通 API 档，Gate 采用全球公开目录场景，"
        "个人及德国账户费率未核实。公开行情排名与德国准入分别判断。",
        "",
    ]
    for n, rows in report["rankings_with_verified_tier_and_full_24_sides"].items():
        lines.append(f"- USD {int(n):,} Taker 中位 bps " +
                     "、".join(f"{row['venue']} {show(row['median'])}" for row in rows))
    lines += ["", "## 五档双侧冲击与单边全包", "",
              "| 场所 | 单腿 USD | 完整可测方向 | 冲击中位/P75/P90 bps | 最差方向 bps | Maker 指标中位 bps | Taker 全包中位/P75/P90 bps |",
              "|---|---:|---:|---|---|---:|---|"]
    for venue, d in venues.items():
        for n, item in d["sizes"].items():
            b, c = item["impact_bps"], item["taker_all_in_bps"]
            w = item["worst_impact"]
            worst = f"{w['coin']} {w['side']} {show(w['bps'])}" if w else "—"
            triplet = lambda x: "/".join(show(x[k]) for k in ("median", "p75", "p90"))
            lines.append(f"| {venue}{'*' if d['fee_is_catalogue_scenario'] else ''} | {int(n):,} | "
                         f"{item['qualified_sides']}/{item['tested_sides']} | {triplet(b)} | {worst} | "
                         f"{show(d['maker_comparison_bps']['median'])} | {triplet(c)} |")
    lines += ["", "* Gate 为目录场景。MEXC 每币目录费率与 API 档的差异见 JSON。缺量、最小额及异常分别在 JSON 留痕。公开簿的实际档位上限"
              "因交易所而异，覆盖不足只表示该次可见数据未满足指定金额。", "",
              "## 德国居民与本地开户", "",
              "MiCA 的 CASP 资质适用于其授权服务范围。衍生品若属 MiFID 金融工具，须看具体合同实体与相应权限。"
              "ESMA 提醒部分标为 perpetual futures 的产品可能落入 CFD 规则。BaFin 另对面向德国零售的特定期货"
              "限制额外缴款义务。对中国护照、德国居留和德国 IP 的组合，居住地、国籍、所在地及居住证明须"
              "按对应交易所条款区分。下表是公开资料核对。 " + refs(report["regulatory_sources"]), "",
              "| 场所 | 官方材料范围与 KYC | 文件 |", "|---|---|---|"]
    for venue, d in venues.items():
        e = d["evidence"]
        lines.append(f"| {venue} | {e['germany']} | {refs(e['legal_sources'])} |")
    lines += ["", "## 费率、资金费与接口适配", "",
              "本机 CCXT 4.5.94 注册了下列 adapter ID。公开盘口均由直接接口取得，"
              "私有下单、是否支持德国实体和 DEX 的账户类型能力没有联调。", "",
              "| 场所 | 手续费适用口径 | 资金费 | 认证/SDK | 依据 |", "|---|---|---|---|---|"]
    for venue, d in venues.items():
        e = d["evidence"]
        lines.append(f"| {venue} | {e['fee_scope']} | {e['funding']} | {e['authentication']}，CCXT {e['ccxt_id']} | "
                     f"{refs(e['fee_sources'] + e['technical_sources'])} |")
    pro = venues["Paradex"]["paradex_pro_taker_bps"]
    lines += ["", "Paradex Retail 用匿名实采 interactive/RPI 簿，Pro 0 用独立实采普通簿。"
              "JSON 同时给出 Lighter Premium 零质押的 Taker 静态场景。"]
    if pro:
        lines.append("Paradex Pro USD 1,000 / 10,000 的全包中位分别为 " +
                     " / ".join(f"{show(pro[n]['median'])} bps（{pro[n]['n']}/24）" for n in ("1000", "10000")) + "。")
    for venue, d in venues.items():
        lines += ["", f"### {venue} 逐币", "",
                  "| 币/原生合约 | 步长 / 最小量 | 最小名义额 USD | L1 bps | Maker/Taker bps | $100 / 300 / 1k / 3k / 10k 冲击 bps（买/卖） |",
                  "|---|---|---:|---:|---|---|"]
        for coin, m in d["markets"].items():
            row = d["per_coin"].get(coin)
            if row is None:
                lines.append(f"| {coin}/{m['native']} | 未核实 | 未核实 | 未采到 | 未核实 | 未采到 |")
                continue
            step = f"{m['step']:.9g}" if m["step"] is not None else "未核实"
            qty = f"{m['qty_min']:.9g}" if m["qty_min"] is not None else "未核实"
            impacts = " · ".join("/".join(show(side["vwap_impact_bps"]) if side["full"] else "缺量"
                                            for side in (size["buy"], size["sell"]))
                                 for size in row["sizes"].values())
            lines.append(f"| {coin}/{m['native']} | {step} / {qty} | {show(row['step_rounded_minimum_usd'])} | "
                         f"{show(row['l1_spread_bps'])} | {show(row['maker_fee_bps'])}/{show(row['taker_fee_bps'])} | {impacts} |")
        if d["errors"]:
            lines.append("\n失败字段见 JSON 的 errors。")
    return "\n".join(lines) + "\n"


def self_check():
    data = {"mid": 100., "levels": {"buy": [(100.1, 1), (102, 3)], "sell": [(99.9, 1), (98, 3)]}}
    assert abs(sweep(data, "buy", 200)["vwap_impact_bps"] - 105) < 1e-9
    assert abs(sweep(data, "sell", 200)["vwap_impact_bps"] - 105) < 1e-9
    assert not sweep(data, "buy", 500)["full"] and not sweep(data, "buy", 200, 1)["full"]
    assert abs(minimum({"step": .01, "qty_min": .015, "usd_min": 5}, 200) - 6) < 1e-10
    assert stats([1, 4, 9])["p75"] == 6.5
    assert EVIDENCE["Lighter"][0:2] == (0, 0)
    print("QC-069a self-check PASS")


def write_report(data):
    paths = OUT.with_suffix(".md"), OUT.with_suffix(".json")
    if any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError("QC-069a output already exists")
    content = render(data), json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    for path, text in zip(paths, content, strict=True):
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    with ThreadPoolExecutor(max_workers=11) as pool:
        raw = dict(pool.map(collect, HOSTS))
    data = audit(raw)
    write_report(data)
    print("QC-069a public books:", sum(len(x["books"]) for x in data["venues"].values()))


if __name__ == "__main__":
    main()
