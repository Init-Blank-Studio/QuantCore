"""QC-067a public depth and read-only Maker-First execution audit."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import file_digest
import json
import math
from pathlib import Path
from statistics import mean
import sys
import time

sys.dont_write_bytecode = True

import httpx

from quantcore.execution import maker_shadow as maker
from quantcore.ops.shadow_desk import CORE
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy


ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data/research_cache/vps_microstructure_20261207.db"
REPORT = ROOT / "reports/qc067_maker_and_capacity_audit"
PUBLIC = "https://open-api.bingx.com/openApi/swap/v2/quote/"
TRADFI = "https://open-api.bingx.com/openApi/swap/v1/quote/tradingSchedule"
DOCS = "https://github.com/BingX-API/api-ai-skills/blob/main/skills/swap-market/api-reference.md"
FORWARD = datetime(2026, 11, 29, tzinfo=timezone.utc)
AMOUNTS = (30, 100, 300, 1000, 3000, 10000)
CAPITALS = (1000, 3000, 10000, 30000)
CUTS = (10, 20)
GATE = .431
DEPTH_LEVELS = 100
EPS = 1e-8


def utc():
    return datetime.now(timezone.utc)


def number(value, *, positive=False):
    converted = float(value)
    if not math.isfinite(converted) or (positive and converted <= 0):
        raise ValueError("Invalid numeric market datum")
    return converted


def stats(values):
    data = list(values)
    return {
        "n": len(data), "mean": mean(data) if data else None,
        "p10": maker._percentile(data, .10), "median": maker._percentile(data, .50),
        "p75": maker._percentile(data, .75), "p90": maker._percentile(data, .90),
        "max": max(data, default=None), "min": min(data, default=None),
    }


def decision(touch, saving):
    return "PASS_TO_BROKER_DESIGN" if touch is not None and saving is not None and touch > GATE and saving > 0 else "STAY_TAKER"


def replay(path):
    rows = defaultdict(list)
    with maker._readonly_collector_db(path) as db:
        fields = "symbol, ts_utc, best_bid, best_ask, spread_bps, bid_depth5_usd, ask_depth5_usd"
        for row in db.execute(
            f"SELECT {fields} FROM {maker.BOOK_TABLE} WHERE ts_utc>=? ORDER BY symbol, ts_utc",
            (FORWARD.date().isoformat(),),
        ):
            stamp = maker._timestamp(row["ts_utc"])
            if stamp is None or stamp < FORWARD:
                continue
            rows[row["symbol"]].append(row)
    if not rows:
        raise ValueError("No forward BingX snapshots in the collector backup")
    if set(rows) != {name.split("-")[0] for name in CORE}:
        raise ValueError("Collector backup does not contain exactly the expected S2-D 12 symbols")
    results = {}
    all_depths = []
    all_markout, all_chase, all_extra = [], [], []
    for symbol, records in sorted(rows.items()):
        model = maker._observe_symbol(records, AMOUNTS)
        observations = [(maker._timestamp(row["ts_utc"]), maker._book(row["best_bid"], row["best_ask"]))
                        for row in records]
        books = [quote for _, quote in observations if quote is not None]
        depths = [min(bid, ask) for row in records
                  if (bid := maker._number(row["bid_depth5_usd"], minimum=0)) is not None
                  and (ask := maker._number(row["ask_depth5_usd"], minimum=0)) is not None]
        all_depths.extend(depths)
        slots = {stamp for stamp, quote in observations if quote is not None}
        markouts, reversal, chase, extra = [], [], [], []
        crossed = 0
        for i, ((t1, initial), (t2, later)) in enumerate(zip(observations, observations[1:])):
            if (not initial or not later or initial.ask <= initial.bid
                    or (t2 - t1).total_seconds() != maker.SNAPSHOT_SECONDS):
                continue
            following = None
            if i + 2 < len(observations):
                t3, quote = observations[i + 2]
                if (t3 - t2).total_seconds() == maker.SNAPSHOT_SECONDS:
                    following = quote
            for side, sign, limit, other in (("buy", 1, initial.bid, later.ask),
                                             ("sell", -1, initial.ask, later.bid)):
                strict, _ = maker._touch(side, limit, later)
                crossed += sign * (other - limit) < 0
                if strict and following is not None:
                    markouts.append(sign * (limit - following.mid) / initial.mid * 10_000)
                    reversal.append(sign * (later.mid - following.mid) / initial.mid * 10_000)
                elif not strict:
                    leg = maker._execution(side, initial, strict, later)
                    chase.append(leg["adverse_chase_bps"])
                    extra.append(leg["incremental_chase_bps"])
        model.update({
            "valid_books": len(books), "valid_slots": len(slots), "strict_crosses_excluding_equal": crossed,
            "maker_markout_15m_after_touch_bps": stats(markouts),
            "maker_touch_mid_move_15m_cost_bps": stats(reversal),
            "fallback_mid_slippage_bps": stats(chase), "fallback_incremental_vs_immediate_bps": stats(extra),
            "historical_weak_side_depth5_usd": stats(depths),
            "historical_depth5_coverage": {str(n): stats(d / n for d in depths) for n in AMOUNTS},
        })
        results[symbol] = model
        all_markout.extend(markouts)
        all_chase.extend(chase)
        all_extra.extend(extra)
    portfolio = {}
    for key in ("strict_touch_rate", "loose_touch_rate", "direct_taker_cost_bps",
                "maker_first_cost_bps", "net_saving_bps"):
        vals = [m[key] for m in results.values() if m[key] is not None]
        portfolio[key] = mean(vals) if vals else None
    portfolio.update({
        "eligible_legs": sum(m["eligible_legs"] for m in results.values()),
        "strict_touches": sum(m["strict_touches"] for m in results.values()),
        "loose_touches": sum(m["loose_touches"] for m in results.values()),
        "strict_crosses_excluding_equal": sum(m["strict_crosses_excluding_equal"] for m in results.values()),
        "fallback_mid_slippage_bps": stats(all_chase),
        "fallback_incremental_vs_immediate_bps": stats(all_extra),
        "maker_markout_15m_after_touch_bps": stats(all_markout),
    })
    portfolio["verdict"] = decision(portfolio["strict_touch_rate"], portfolio["net_saving_bps"])
    start = min(row["first_utc"] for row in results.values())
    end = max(row["last_utc"] for row in results.values())
    with path.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    return {
        "backup_name": path.name, "sha256": digest, "first_utc": start, "last_utc": end,
        "snapshot_seconds": maker.SNAPSHOT_SECONDS,
        "gate_strictly_greater_than": GATE,
        "fees_bps": {"maker": maker.MAKER_FEE_BPS, "taker": maker.TAKER_FEE_BPS},
        "valid_symbol_rows": sum(r["valid_books"] for r in results.values()),
        "distinct_quote_timestamps": len({maker._timestamp(r["ts_utc"]) for m in rows.values()
                                         for r in m if maker._book(r["best_bid"], r["best_ask"])}),
        "portfolio": portfolio, "symbols": results,
        "history_depth5_usd": stats(all_depths),
        "history_depth5_multiples": {str(n): stats(d / n for d in all_depths) for n in AMOUNTS},
    }


class PublicReads:
    def __init__(self, client):
        self.client = client
        self.next_request = 0.

    def get(self, route, **params):
        if route not in {"contracts", "ticker", "depth", "tradingSchedule"}:
            raise ValueError("Unexpected public route")
        for _ in range(3):
            delay = self.next_request - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.next_request = time.monotonic() + 1.07
            try:
                reply = self.client.get(TRADFI if route == "tradingSchedule" else PUBLIC + route, params=params)
                reply.raise_for_status()
                result = reply.json()
                if str(result["code"]) == "0":
                    return result["data"]
                error = f"BingX code {result['code']}"
                if str(result["code"]) not in {"429", "100410", "100411"}:
                    raise ValueError(error)
            except httpx.HTTPStatusError as exc:
                error = f"HTTP {exc.response.status_code}"
                if exc.response.status_code not in {429, 500, 502, 503, 504}:
                    raise
            except httpx.TransportError as exc:
                error = type(exc).__name__
        raise RuntimeError(f"BingX {route} failed after retries: {error}")


def market_pool(contracts, tickers, observed, non_crypto):
    threshold = int((observed - timedelta(days=60)).timestamp() * 1000)
    cutoff = int(FORWARD.timestamp() * 1000)
    active = {
        row["symbol"] for row in contracts
        if row.get("currency") == "USDT" and row.get("symbol", "").endswith("-USDT")
        and row["symbol"] not in non_crypto and str(row.get("status")) == "1" and not row.get("offTime")
        and all(str(row.get(field)).lower() == "true" for field in ("apiStateOpen", "apiStateClose"))
        and 0 < int(row.get("launchTime") or 0) <= threshold
    }
    ranking = {}
    for row in tickers:
        symbol = row.get("symbol")
        if symbol not in active or int(row.get("openTime") or 0) < cutoff:
            continue
        close = int(row.get("closeTime") or 0) / 1000
        if not -30 <= observed.timestamp() - close <= 120:
            continue
        turnover = maker._positive(row.get("quoteVolume"))
        if turnover is not None:
            ranking[symbol] = turnover
    shortlist = sorted(ranking, key=lambda s: (-ranking[s], s))[:40]
    if len(shortlist) != 40:
        raise ValueError(f"Only {len(shortlist)} eligible ticker-ranked contracts")
    return shortlist, ranking, active


def parse_depth(payload, observed):
    ts = datetime.fromtimestamp(int(payload["T"]) / 1000, tz=timezone.utc)
    if ts < FORWARD or not -30 <= (observed - ts).total_seconds() <= 120:
        raise ValueError("Invalid or stale public depth timestamp")
    parsed = {}
    for side, field, reverse in (("buy", "asks", False), ("sell", "bids", True)):
        rows = payload.get(field + "Coin") or payload[field]
        if not rows:
            raise ValueError("Empty depth side")
        levels = [(number(px, positive=True), number(qty, positive=True)) for px, qty in rows]
        if levels != sorted(levels, key=lambda r: r[0], reverse=reverse):
            raise ValueError("Depth levels are out of price order")
        parsed[side] = levels
    bid, ask = parsed["sell"][0][0], parsed["buy"][0][0]
    if bid > ask:
        raise ValueError("Crossed depth snapshot")
    return {"exchange_utc": ts.isoformat(), "received_utc": observed.isoformat(),
            "mid": (bid + ask) / 2, "best_bid": bid, "best_ask": ask, "levels": parsed}


def sweep(book, side, target):
    levels = book["levels"][side]
    dollars = quantity = 0.
    requested_qty = target / book["mid"]
    depth = math.fsum(q for _, q in levels) * book["mid"]
    for price, available in levels:
        traded = min(available, max(0., requested_qty - quantity))
        dollars += traded * price
        quantity += traded
        if quantity * book["mid"] >= target - EPS:
            break
    full = quantity * book["mid"] >= target - EPS
    vwap = dollars / quantity if quantity else None
    sign = 1 if side == "buy" else -1
    return {
        "filled": full, "covered_usd": quantity * book["mid"], "executed_quote_usd": dollars,
        "depth_multiple": depth / target,
        "depth_usd": depth, "vwap": vwap,
        "impact_bps": sign * (vwap / book["mid"] - 1) * 10_000 if full else None,
    }


def capacity(book, side, cutoff):
    sign = 1 if side == "buy" else -1
    maximum_vwap = book["mid"] * (1 + sign * cutoff / 10_000)
    quote = qty = 0.
    for price, size in book["levels"][side]:
        marginal = sign * (price - maximum_vwap)
        if marginal > 0:
            limit = max(0., -sign * (quote - qty * maximum_vwap) / marginal)
            if limit < size:
                return {"usd": (qty + limit) * book["mid"], "depth_exhausted": False}
        quote += size * price
        qty += size
    return {"usd": qty * book["mid"], "depth_exhausted": True}


def measure(books, group, notional):
    traded = []
    for symbol in group:
        if symbol not in books:
            continue
        for side in ("buy", "sell"):
            traded.append({"symbol": symbol, "side": side, **sweep(books[symbol], side, notional)})
    completed = [row for row in traded if row["filled"]]
    tails = {str(cut): [r for r in completed if r["impact_bps"] > cut] for cut in CUTS}
    coverage = len(traded) == 2 * len(group)
    worst = max(completed, key=lambda x: x["impact_bps"], default=None)
    healthy = coverage and len(completed) == len(traded) and worst["impact_bps"] <= 10
    return {
        "notional": notional, "expected_sides": 2 * len(group), "observed_sides": len(traded),
        "full_sides": len(completed), "impact_bps": stats(r["impact_bps"] for r in completed),
        "depth_multiple": stats(r["depth_multiple"] for r in traded),
        "worst_fully_filled": worst,
        "tails": tails, "partial": [r for r in traded if not r["filled"]],
        "snapshot_status": "HEALTHY_10BPS" if healthy else "INSUFFICIENT_BOOKS" if not coverage else "BREACH_10BPS",
        "sides": traded,
    }


def groups_for(books, groups):
    strategy = CovVolTargetTSMOMStrategy()
    # Raw per-asset signal <=1 times vol scaler <=1.5, divided by 12, then S2-D scales <=1.5.
    cap = min(strategy.max_weight, 1.5 / len(CORE) * strategy.max_scale)
    configs = {
        "S2-D": {"reference": strategy.max_gross / len(CORE), "single_leg_ceiling": cap},
        "N40": {"reference": .60 / 16, "single_leg_ceiling": .60 / 2},
    }
    out = {}
    for label, symbols in groups.items():
        ref, maximum = configs[label].values()
        stress = {"reference": ref, "single_leg_ceiling": maximum, "same_symbol_flip": 2 * maximum}
        frontiers = {}
        for cutoff in CUTS:
            sides = [{"symbol": symbol, "side": side, **capacity(books[symbol], side, cutoff)}
                     for symbol in symbols if symbol in books for side in ("buy", "sell")]
            worst = min(sides, key=lambda row: row["usd"], default=None)
            frontiers[str(cutoff)] = {
                "minimum_side": worst,
                "implied_equity_at_leg_ceiling_usd": worst["usd"] / maximum if worst and len(sides) == 2 * len(symbols) else None,
                "implied_equity_at_flip_ceiling_usd": worst["usd"] / (2 * maximum)
                if worst and len(sides) == 2 * len(symbols) else None,
                "sides": sides,
            }
        out[label] = {
            "symbols": symbols, "single_leg_6_sizes": {str(n): measure(books, symbols, n) for n in AMOUNTS},
            "equity_mappings": {str(n): {name: measure(books, symbols, n * weight)
                                       for name, weight in stress.items()} for n in CAPITALS},
            "weight_mapping": stress, "capacity": frontiers,
        }
    return out


def collect_capacity():
    with httpx.Client(timeout=7., trust_env=False, follow_redirects=False) as client:
        market = PublicReads(client)
        schedules = market.get("tradingSchedule")
        if not isinstance(schedules, list) or not schedules:
            raise ValueError("Missing BingX TradFi contract classifications")
        non_crypto = {r["symbol"] for r in schedules
                      if str(r.get("contractType", "")).startswith("nonCrypto")}
        if not non_crypto:
            raise ValueError("No verifiable BingX TradFi classifications")
        contracts, tickers = market.get("contracts"), market.get("ticker")
        started = utc()
        shortlist, ranking, active = market_pool(contracts, tickers, started, non_crypto)
        books, errors = {}, {}
        for symbol in sorted(set(CORE) | set(shortlist)):
            try:
                data = market.get("depth", symbol=symbol, limit=DEPTH_LEVELS)
                books[symbol] = parse_depth(data, utc())
            except (httpx.HTTPError, KeyError, TypeError, ValueError, RuntimeError) as exc:
                errors[symbol] = f"{type(exc).__name__}: {exc}"
    return {
        "started_utc": started.isoformat(), "finished_utc": utc().isoformat(),
        "source": PUBLIC + "depth", "requested_levels_per_side": DEPTH_LEVELS,
        "selection": "current_24h_quoteVolume_proxy_among_open_close_enabled_usdt_contracts_listed_60d",
        "ticker_ranked_contracts": len(ranking), "age_and_api_eligible_contracts": len(active),
        "venue_classified_non_crypto_contracts": len(non_crypto),
        "n40_rank": [{"symbol": s, "quote_volume_24h_usdt": ranking[s]} for s in shortlist],
        "depth_errors": errors, "books": books,
        "groups": groups_for(books, {"S2-D": list(CORE), "N40": shortlist}),
    }


def fmt(value, digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def symbol_side(row):
    return f"{row['symbol']} {'买' if row['side'] == 'buy' else '卖'}"


def tail_text(rows):
    if not rows:
        return "—"
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda x: (-x["impact_bps"], x["symbol"], x["side"])):
        groups[row["symbol"]].append(f"{row['side']} {row['impact_bps']:.2f}")
    return "、".join(f"{symbol} ({'/'.join(side)})" for symbol, side in groups.items())


def table_row(title, result):
    i = result["impact_bps"]
    d = result["depth_multiple"]
    worst = result["worst_fully_filled"]
    worst_value = f"{symbol_side(worst)} {worst['impact_bps']:.2f}" if worst else "—"
    return (f"| {title} | {result['full_sides']}/{result['expected_sides']} | {fmt(i['median'])} | "
            f"{fmt(i['p75'])} | {fmt(i['p90'])} | {worst_value} | {fmt(d['median'])} / {fmt(d['min'])} | "
            f"{len(result['tails']['10'])}/{len(result['tails']['20'])} |")


def render(data):
    r, l2 = data["maker"], data["l2"]
    p = r["portfolio"]
    lines = [
        "# QC-067a · Maker-First 实采回放与单腿容量核对", "",
        f"**{p['verdict']}** · 严格触及 {p['strict_touches']:,}/{p['eligible_legs']:,} "
        f"（{pct(p['strict_touch_rate'])}），闸门严格大于 43.1%。"
        f"净边际 {p['net_saving_bps']:+.2f} bps，需同时大于零。", "",
        "100× 指年赚金额 ×100。容量只反映当前盘口中的执行空间。", "",
        "## 德国 VPS 实采回放", "",
        f"盘口 UTC {r['first_utc']} 至 {r['last_utc']}，{r['distinct_quote_timestamps']} 个不同采样时刻，"
        f"{r['valid_symbol_rows']:,} 条有效币种快照。备份 SHA-256 为 {r['sha256']}。", "",
        "相邻两条必须间隔恰好 15 分钟。虚拟买单挂初始 bid，下一帧 ask ≤ 限价为严格触及；"
        "虚拟卖单挂初始 ask，下一帧 bid ≥ 限价为严格触及。排除等价触及后，严格穿过 "
        f"{p['strict_crosses_excluding_equal']:,} 腿。宽松触及仅作诊断。", "",
        f"QC-058 费率假设为 Maker 2 bps / Taker 5 bps。全 Taker 平均成本 "
        f"{fmt(p['direct_taker_cost_bps'])} bps，Maker-First {fmt(p['maker_first_cost_bps'])} bps。"
        "严格触及时按原限价记账，未成交则按下一帧对手一档追价。"
        "按币等权，两边等权模拟，未按真实策略订单频率或名义额加权。", "",
        "| 币 | 有效/原始快照 | 合格窗 | 严格触及 | 宽松触及 | 未触及转市价滑点均值 bps | 触及后 15m 逆选均值 bps | 净边际 bps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s, m in r["symbols"].items():
        lines.append(
            f"| {s} | {m['valid_books']}/{m['snapshots']} | {m['paired_windows']} | {pct(m['strict_touch_rate'])} | "
            f"{pct(m['loose_touch_rate'])} | {fmt(m['fallback_mid_slippage_bps']['mean'])} | "
            f"{fmt(m['maker_markout_15m_after_touch_bps']['mean'])} | {fmt(m['net_saving_bps'])} |"
        )
    m = p["maker_markout_15m_after_touch_bps"]
    chase = p["fallback_mid_slippage_bps"]
    extra = p["fallback_incremental_vs_immediate_bps"]
    lines += [
        "", f"未成交转市价共 {chase['n']:,} 腿，相对初始中价滑点均值 {fmt(chase['mean'])} bps、"
        f"中位 {fmt(chase['median'])}、P90 {fmt(chase['p90'])}；相对立即吃单额外追价均值 {fmt(extra['mean'])} bps。"
        f"有下一帧可观测的严格触及腿共 {m['n']:,}，成交限价至触及后 15 分钟中价的"
        f"有符号逆向选择成本均值 {fmt(m['mean'])} bps、中位 {fmt(m['median'])}、P90 {fmt(m['p90'])}（正值为不利）。"
        "该条件 markout 单列，未再次计入以同一到达中价衡量的净边际。", "",
        "15 分钟帧无法观察窗内穿越、队列排位、部分成交、取消竞态，也无法检验 15–60 秒挂单等待。"
        "15–30 秒实采前需同步 VPS 时钟，连续记录带交易所时间戳和序列号的 L1/L2，"
        "同步采逐笔成交方向与数量，并识别失序、缺帧、价位前方队列和撤单。"
        "按冻结策略实际意图做同到达时刻对照，覆盖 4H 边界及不同波动时段，保持只读影子探针。"
        "优先用公开行情 WebSocket 和逐笔成交流，15–30 秒定时采样作为归档。"
        "止损、熔断及 reduceOnly 平仓始终走 Taker 市价。", "",
        "### S2-D 历史前五档深度", "",
        "历史库仅保存两侧前五档汇总金额。这里只用较薄一侧的深度倍数，无法反推逐级 VWAP。", "",
        "| 单腿 USD | 样本 | 深度覆盖 P10 | 中位 | P90 | 最小 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for amount, v in r["history_depth5_multiples"].items():
        lines.append(f"| {amount} | {v['n']} | {fmt(v['p10'])} | {fmt(v['median'])} | {fmt(v['p90'])} | {fmt(v['min'])} |")
    lines += ["", "| 币 | 买盘前五档中位 USD | 卖盘前五档中位 USD | 较薄侧 P10 USD | 较薄侧最小 USD |",
              "|---|---:|---:|---:|---:|"]
    for s, m in r["symbols"].items():
        d = m["historical_weak_side_depth5_usd"]
        lines.append(f"| {s} | {fmt(m['bid_depth5_usd']['median'])} | {fmt(m['ask_depth5_usd']['median'])} | "
                     f"{fmt(d['p10'])} | {fmt(d['min'])} |")
    lines += [
        "", "## 当前 BingX 公开 L2 容量", "",
        f"UTC {l2['started_utc']} 至 {l2['finished_utc']}。每币各请求一份最多 100 档的盘口，"
        "用下单时中价将名义额换成基础币数量。逐档计算买、卖 VWAP，相对盘口中价报告流动性成本。"
        "各币顺序取样，统计按币×方向等权，未充足的腿单列。实测不包括佣金、排队、"
        "报价撤回、同向盘口相关性或交易所风险。", "",
        f"N40 容量代理用当前 24h 实测成交额，选已挂牌至少 60 天且 API 开平仓均启用的 USDT-M 币种永续，并据交易所分类排除 TradFi。"
        f"有 {l2['ticker_ranked_contracts']} 币可排序。冻结 N40 的 30 日排序、60 日连续样本及 60 日 beta "
        "跨入已退役 OOS，本单未读取该窗口。当前代理 Top-40 与冻结策略的实际名单和权重可能不同。"
        "本金映射使用参考权重、数学单腿上限和同币满幅翻仓压力三档。", "",
        f"行情字段与频控见 [BingX 公开合约行情文档]({DOCS})。", "",
        "当前 Top-40（24h 成交额从高到低）", "",
        "、".join(r["symbol"].split("-")[0] for r in l2["n40_rank"]), "",
    ]
    if l2["depth_errors"]:
        lines += ["未通过的盘口：" + "、".join(f"{s} {reason}" for s, reason in l2["depth_errors"].items()), ""]
    headers = [
        "| 单腿 USD / 场景 | 完整买卖腿 | 冲击中位 bps | P75 | P90 | 最差完整腿 bps | 深度倍数中位 / 最小 | >10/>20 bps 腿数 |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    labels = {"reference": "参考", "single_leg_ceiling": "单腿上限", "same_symbol_flip": "满幅翻仓"}
    for group, result in l2["groups"].items():
        weights = result["weight_mapping"]
        lines += [
            f"### {group}", "",
            f"参考权重 {pct(weights['reference'])}，单腿上限 {pct(weights['single_leg_ceiling'])}，"
            f"满幅翻仓 {pct(weights['same_symbol_flip'])}。"
            "S2-D 参考等分 120% 毛敞口，单腿上限来自原始 1.5× 波动率缩放、12 币及组合 1.5× 上限。"
            "N40 参考为 60% 毛敞口 / 16 腿，上限为一侧 30% 全集中。", "", *headers,
        ]
        for n, item in result["single_leg_6_sizes"].items():
            lines.append(table_row(f"{int(n):,}", item))
        for n, item in result["single_leg_6_sizes"].items():
            if item["tails"]["10"] or item["partial"]:
                lines += ["", f"单腿 USD {int(n):,} 超 10 bps 腿：{tail_text(item['tails']['10'])}；"
                          f"未完整成交通道：{', '.join(symbol_side(row) for row in item['partial']) or '—'}。"]
        lines += ["", *headers]
        for equity, mappings in result["equity_mappings"].items():
            for case, item in mappings.items():
                lines.append(table_row(f"本金 {int(equity):,} {labels[case]}，单腿 {fmt(item['notional'], 0)}", item))
        lines.append("")
        for eq in ("10000", "30000"):
            mappings = result["equity_mappings"][eq]
            for case in ("single_leg_ceiling", "same_symbol_flip"):
                item = mappings[case]
                lines.append(f"- 本金 USD {int(eq):,} {labels[case]} {item['snapshot_status']}。"
                             f"超 10 bps：{tail_text(item['tails']['10'])}。超 20 bps："
                             f"{tail_text(item['tails']['20'])}。")
        lines.append("")
        for cutoff, boundary in result["capacity"].items():
            weakest = boundary["minimum_side"]
            if weakest:
                limitation = "该盘口返回档位用尽，数值是可见下界" if weakest["depth_exhausted"] else "到达 VWAP 冲击线"
                lines.append(
                    f"- {cutoff} bps 瓶颈为 {symbol_side(weakest)}，单腿 USD {fmt(weakest['usd'], 0)}（{limitation}）。"
                    f"折算单腿上限本金 USD {fmt(boundary['implied_equity_at_leg_ceiling_usd'], 0)}，"
                    f"满幅翻仓本金 USD {fmt(boundary['implied_equity_at_flip_ceiling_usd'], 0)}。"
                )
        lines.append("")
    lines.append("健康判据为全部采样方向完整覆盖所测名义额，且最差 VWAP 冲击 ≤10 bps。持仓漂移或追加敞口可能突破映射压力档。"
                 "20 bps 作为高冲击警戒。容量瓶颈仅描述本次可见盘口。")
    return "\n".join(lines) + "\n"


def self_check():
    book = {"mid": 100., "levels": {"buy": [(100., 1.), (101., 2.)], "sell": [(100., 1.), (99., 2.)]}}
    assert abs(sweep(book, "buy", 200)["vwap"] - 100.5) < EPS
    assert abs(sweep(book, "sell", 200)["vwap"] - 99.5) < EPS
    assert not sweep(book, "buy", 500)["filled"]
    top = capacity(book, "buy", 10.)
    assert not top["depth_exhausted"] and abs(sweep(book, "buy", top["usd"])["impact_bps"] - 10) < EPS
    assert capacity(book, "sell", 100)["depth_exhausted"]
    assert decision(.431, 1.) == "STAY_TAKER" and decision(.50, 0.) == "STAY_TAKER"
    assert decision(.432, .1) == "PASS_TO_BROKER_DESIGN"
    assert maker._touch("buy", 99., maker._book(98., 99.)) == (True, True)
    assert maker._touch("buy", 99., maker._book(98., 100.)) == (False, True)
    print("QC-067a self-check PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    paths = REPORT.with_suffix(".md"), REPORT.with_suffix(".json")
    if any(p.exists() or p.is_symlink() for p in paths):
        parser.exit(1, "Fixed QC-067a reports already exist; refusing to overwrite.\n")
    measured = replay(args.db)
    print(f"Replay complete: {measured['portfolio']['verdict']}; collecting public L2", flush=True)
    data = {"maker": measured, "l2": collect_capacity()}
    report = render(data)
    encoded = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    for path, output in zip(paths, (report, encoded + "\n"), strict=True):
        with path.open("x", encoding="utf-8") as handle:
            handle.write(output)
    print(f"Public depth {len(data['l2']['books'])} books, {len(data['l2']['depth_errors'])} missing.")


if __name__ == "__main__":
    main()
