"""QC-016 bounded 1A execution replay and anonymous BingX market-data probe."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pandas as pd

from quantcore.data.binance_funding_proxy import PROXY_VENUE, validate_proxy_funding
from quantcore.data.store import ParquetStore
from quantcore.execution.maker_simulator import L2_BPS, POLICIES, Candle, MakerSimulator
from quantcore.research.live_readiness_1a import (
    HIST_END, HIST_START, HIST_TRADE, IS_HARD_CUTOFF, IS_START, IS_WARMUP,
    MICROSTRUCTURE_FILE, _bounded_frames, _daily_equity, _load_panel, _read_parquet,
    _registered_config, _run,
)
from quantcore.research.small_capital_1a import guard_bingx_sample
from quantcore.research.validate_1a import BAR, FINGERPRINT, _performance

CAPITAL = 300.0
POLL_INTERVAL = 3
HORIZONS = (3, 15, 30, 60)
BINGX_URL = "https://open-api.bingx.com"
BOOK_TICKER = "/openApi/swap/v2/quote/ticker"
LAST_PRICE = "/openApi/swap/v1/ticker/price"
API_REFERENCE = "https://github.com/BingX-API/api-ai-skills/blob/main/skills/swap-market/api-reference.md"


def load_bingx_inputs(store, symbols):
    panel, _ = _load_panel(
        store, "bingx", symbols, IS_WARMUP, IS_START, IS_HARD_CUTOFF,
        warmup_bars=362, allow_late_warmup=True,
    )
    proxy = {
        symbol: _read_parquet(
            store.funding_path(PROXY_VENUE, symbol), IS_WARMUP, IS_HARD_CUTOFF,
        )
        for symbol in symbols
    }
    panel, proxy = guard_bingx_sample(panel, proxy)
    funding = {symbol: validate_proxy_funding(frame) for symbol, frame in proxy.items()}
    require_funding(funding, symbols, IS_START, IS_HARD_CUTOFF)
    return panel, funding


def require_funding(funding, symbols, start, end):
    missing = [
        symbol for symbol in symbols
        if symbol not in funding or not funding[symbol]["timestamp"].between(start, end).any()
    ]
    if missing:
        raise ValueError(f"Missing bounded funding observations for {missing}")


def mean(values):
    return float(statistics.fmean(values)) if values else None


def percent(count, total):
    return 100 * count / total if total else None


def replay(panel, funding, spec, rules, start, end, work, *, strategy=None):
    panel = _bounded_frames(panel, min(f["timestamp"].min() for f in panel.values()), end)
    bars = {
        (row.timestamp, symbol): Candle(row.open, row.high, row.low, row.close)
        for symbol, frame in panel.items() for row in frame.itertuples(index=False)
        if start <= row.timestamp <= end
    }
    risk = spec["risk"].model_copy(update={
        "initial_capital_usd": CAPITAL, "min_order_notional_usd": 0,
    })
    metrics = {}
    for policy in POLICIES:
        broker = MakerSimulator(spec["costs"], policy, rules)
        broker.bars = bars
        result, _ = _run(
            panel, funding, spec, spec["costs"], start, end, work,
            strategy=strategy, risk=risk, broker=broker,
        )
        equity, daily = _daily_equity(result, CAPITAL)
        adverse = [
            -direction * (following.close / price - 1) * 10_000
            for stamp, symbol, direction, price in broker.maker_fills
            if (following := bars.get((stamp + BAR, symbol))) is not None
        ]
        counts = broker.counts
        fees = result.ledger.total_fees_usd
        metrics[policy] = {
            **_performance(daily, equity, CAPITAL),
            "counts": dict(counts),
            "fills": result.fills_count,
            "makers": counts["maker"],
            "chases": counts["taker_chase"],
            "expired": counts["expired"],
            "mandatory_rejected": counts["mandatory_rejected"],
            "flatten_or_risk_rejected": counts["flatten_or_risk_rejected"],
            "maker_fill_pct": percent(counts["maker"], counts["eligible"]),
            "taker_chase_pct": percent(counts["taker_chase"], counts["eligible"]),
            "maker_adverse_next_bar_close_bps": mean(adverse),
            "maker_markout_n": len(adverse),
            "chase_penalty_open_to_close_bps": mean(broker.chase_penalties),
            "fee_usd": fees,
            "taker_impact_usd": broker.taker_impact_usd,
            "fee_plus_impact_usd": fees + broker.taker_impact_usd,
            "execution_cost_usd": fees + broker.shortfall_usd,
            "funding_cashflow_usd": result.ledger.total_funding_usd,
            "observed_funding_settlements": result.ledger.funding_observed_settlements,
            "estimated_funding_settlements": result.ledger.funding_estimated_settlements,
        }
    baseline = metrics["taker_l2"]["cagr_pct"]
    for row in metrics.values():
        row["cagr_delta_vs_taker_bps"] = 100 * (row["cagr_pct"] - baseline)
    return metrics


def public_rows(client, endpoint, *, sleep=time.sleep):
    """One anonymous public endpoint with bounded retries on rate-limit responses."""
    for attempt in range(3):
        response = client.get(endpoint)
        if response.status_code != 429:
            response.raise_for_status()
            payload = response.json()
            code = str(payload.get("code"))
            if code == "0":
                rows = payload["data"]
                return rows if isinstance(rows, list) else [rows]
            if code != "100410":
                raise ValueError(f"BingX {endpoint}: {code} {payload.get('msg', '')}")
        if attempt < 2:
            retry_after = response.headers.get("Retry-After", "")
            delay = min(10, int(retry_after)) if retry_after.isdecimal() else 0
            sleep(max(2 ** attempt, delay))
    raise ValueError(f"BingX {endpoint}: rate limit after 3 attempts")


def sample_quotes(client, symbols, sleep):
    books = {
        row["symbol"]: row for row in public_rows(client, BOOK_TICKER, sleep=sleep)
        if "symbol" in row
    }
    lasts = {
        row["symbol"]: row for row in public_rows(client, LAST_PRICE, sleep=sleep)
        if "symbol" in row
    }
    output = {}
    for symbol in symbols:
        market_id = symbol.split(":")[0].replace("/", "-")
        if market_id not in books or market_id not in lasts:
            continue
        book, last = books[market_id], lasts[market_id]
        bid, ask, price = float(book["bidPrice"]), float(book["askPrice"]), float(last["price"])
        if (not all(math.isfinite(value) and value > 0 for value in (bid, ask, price))
                or bid >= ask):
            continue
        output[symbol] = {
            "bid": bid, "ask": ask, "last": price,
            "book_time_ms": int(book.get("closeTime") or 0),
            "trade_time_ms": int(last.get("time") or 0),
        }
    return output


def summarize_probe(samples, symbols, seconds):
    horizons = tuple(horizon for horizon in HORIZONS if horizon <= seconds)
    totals = {h: Counter() for h in horizons}
    rows = {}
    for symbol in symbols:
        quotes = {s["scheduled_s"]: s["quotes"][symbol] for s in samples if symbol in s["quotes"]}
        baseline = quotes.get(0)
        spreads = [(q["ask"] - q["bid"]) * 20_000 / (q["ask"] + q["bid"]) for q in quotes.values()]
        row = {"observations": len(quotes), "mean_spread_bps": mean(spreads), "sides": {}}
        for side, limit_key, direction in (("buy", "bid", 1), ("sell", "ask", -1)):
            limit = baseline[limit_key] if baseline else None
            first = next((
                slot for slot, quote in quotes.items()
                if slot > 0 and limit is not None
                and quote["trade_time_ms"] > max(baseline["book_time_ms"], baseline["trade_time_ms"])
                and direction * (quote["last"] - limit) < 0
            ), None)
            horizon_result = {}
            for horizon in horizons:
                crossed = first is not None and first <= horizon
                complete = baseline is not None and all(
                    k in quotes for k in range(POLL_INTERVAL, horizon + 1, POLL_INTERVAL)
                )
                status = True if crossed else False if complete else None
                horizon_result[str(horizon)] = status
                if status is not None:
                    totals[horizon]["known"] += 1
                    totals[horizon]["crossed"] += int(status)
            mark = quotes.get(first + 30) if first is not None else None
            midpoint = (mark["bid"] + mark["ask"]) / 2 if mark else None
            adverse = -direction * (midpoint / limit - 1) * 10_000 if midpoint is not None else None
            row["sides"][side] = {
                "initial_limit": limit, "first_cross_slot_s": first,
                "crossed_by_s": horizon_result, "adverse_30s_bps": adverse,
            }
        rows[symbol] = row
    return rows, {
        str(h): {
            "crosses": totals[h]["crossed"], "observable": totals[h]["known"],
            "planned": 2 * len(symbols),
            "cross_pct": (percent(totals[h]["crossed"], 2 * len(symbols))
                          if totals[h]["known"] == 2 * len(symbols) else None),
            "cross_pct_lower": percent(totals[h]["crossed"], 2 * len(symbols)),
            "cross_pct_upper": percent(
                totals[h]["crossed"] + 2 * len(symbols) - totals[h]["known"], 2 * len(symbols),
            ),
        }
        for h in horizons
    }


def run_probe(client, symbols, seconds, *, clock=time.monotonic, sleep=time.sleep):
    started = datetime.now(timezone.utc).isoformat()
    origin = clock()
    samples = []
    for slot in range(0, seconds + 1, POLL_INTERVAL):
        wait = origin + slot - clock()
        if wait > 0:
            sleep(wait)
        elapsed = clock() - origin
        sample = {"scheduled_s": slot, "started_elapsed_s": elapsed, "quotes": {}}
        if elapsed - slot >= POLL_INTERVAL:
            sample["error"] = "missed slot after prior request or backoff"
        else:
            try:
                quotes = sample_quotes(client, symbols, sleep)
                if clock() - origin - slot >= POLL_INTERVAL:
                    sample["error"] = "response arrived outside its polling slot"
                else:
                    sample["quotes"] = quotes
            except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
                sample["error"] = str(exc)
        sample["finished_elapsed_s"] = clock() - origin
        samples.append(sample)
    rows, aggregate = summarize_probe(samples, symbols, seconds)
    markouts = [s["adverse_30s_bps"] for row in rows.values() for s in row["sides"].values()
                if s["adverse_30s_bps"] is not None]
    return {
        "started_utc": started, "scheduled_seconds": seconds, "elapsed_seconds": clock() - origin,
        "poll_interval_seconds": POLL_INTERVAL, "api_reference": API_REFERENCE,
        "method": "One t=0 quote per symbol and side, strict newer last-price crossing on the scheduled grid. "
                  "30s markouts use the midpoint 10 slots later, within the probe window.",
        "endpoints": [BOOK_TICKER, LAST_PRICE],
        "aggregate": aggregate, "symbols": rows, "samples": samples,
        "mean_adverse_30s_bps": mean(markouts), "adverse_30s_n": len(markouts),
    }


def execution_rules(report_dir, symbols):
    snapshot = json.loads((report_dir / MICROSTRUCTURE_FILE).read_text(encoding="utf-8"))
    audit = json.loads((report_dir / "bingx_venue_audit.json").read_text(encoding="utf-8"))
    ticks = {row["symbol"]: row.get("precision_price") for row in audit["swap"]}
    rules = {
        symbol: {**row, "price_tick": ticks.get(symbol)}
        for symbol, row in snapshot["symbols"].items()
    }
    for symbol in symbols:
        if symbol not in rules or not rules[symbol]["price_tick"] or rules[symbol]["price_tick"] <= 0:
            raise ValueError(f"Missing captured BingX amount or price rules for {symbol}")
    return snapshot["captured_at_utc"], audit.get("generated_utc"), rules


def run_study(data_dir, report_dir, spec, historical_symbols):
    top = tuple(spec["symbols"])
    snapshot_stamp, tick_stamp, rules = execution_rules(report_dir, top)
    panel, proxy = load_bingx_inputs(ParquetStore(data_dir), top)
    historical, rates = _load_panel(
        ParquetStore(data_dir / "binance_hist"), "binance", historical_symbols,
        HIST_START, HIST_TRADE, HIST_END, warmup_bars=362,
    )
    require_funding(rates, historical_symbols, HIST_TRADE, HIST_END)
    with TemporaryDirectory() as directory:
        work = Path(directory)
        print("Replaying BingX sample-in", flush=True)
        bingx = replay(panel, proxy, spec, rules, IS_START, IS_HARD_CUTOFF, work)
        print("Replaying Binance 2020–2023", flush=True)
        binance = replay(historical, rates, spec, rules, HIST_TRADE, HIST_END, work)
    return {
        "fingerprint": FINGERPRINT, "capital_usd": CAPITAL, "policy": "mode_a_per_symbol_min",
        "taker_impact_bps": L2_BPS, "taker_fee_bps": 5, "maker_fee_bps": 2,
        "bingx_amount_rules_utc": snapshot_stamp, "bingx_price_rules_utc": tick_stamp,
        "bingx_is": {
            "window_utc": [IS_START.isoformat(), IS_HARD_CUTOFF.isoformat()],
            "symbols": list(top), "funding": "Binance USD-M proxy", "results": bingx,
        },
        "binance_history": {
            "window_utc": [HIST_TRADE.isoformat(), HIST_END.isoformat()],
            "symbols": list(historical_symbols), "funding": "Binance USD-M",
            "symbols_without_bingx_size_or_price_rules": sorted(set(historical_symbols) - rules.keys()),
            "results": binance,
        },
    }


def markdown(report, probe):
    def fmt(value):
        return "—" if value is None else f"{value:.2f}"

    lines = [
        "# QC-016 · 1A Maker 限价执行研究", "",
        "本金 300 USD。沿用冻结 1A 信号和风控及 mode_a 名义金额门槛。"
        "Taker 费率 5 bps，固定冲击 1.14 bps，Maker 费率 2 bps。", "",
    ]
    for key, title in (("bingx_is", "时代 A · BingX Top-12 样本内"), ("binance_history", "时代 B · Binance 历史 11 币")):
        era = report[key]
        lines.extend([
            f"## {title}", "", f"{' 至 '.join(era['window_utc'])}。资金费来源为 {era['funding']}。", "",
            "| 执行方式 | Maker % | 追单 % | 逆向漂移 bps | 追价 bps | 净收益 % | CAGR % | 相对 Taker CAGR bps | Sharpe | MaxDD % | 总执行成本 USD |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        columns = (
            "maker_fill_pct", "taker_chase_pct", "maker_adverse_next_bar_close_bps",
            "chase_penalty_open_to_close_bps", "return_pct", "cagr_pct", "cagr_delta_vs_taker_bps",
            "sharpe", "max_drawdown_pct", "execution_cost_usd",
        )
        for policy, row in era["results"].items():
            lines.append("| " + " | ".join((policy, *(fmt(row[k]) for k in columns))) + " |")
        lines.append("")
        lines.append("各组平仓或风控单因交易所数量或名义金额约束无法执行的笔数为 " + "、".join(
            f"{policy} {row['flatten_or_risk_rejected']}" for policy, row in era["results"].items()
        ) + "。")
        lines.append("")
    unknown = ", ".join(report["binance_history"]["symbols_without_bingx_size_or_price_rules"])
    lines.extend([
        "成交和追单比例以通过开盘时金额及数量筛选的委托为分母。总执行成本为费用加相对开盘价的带方向执行差额，包含限价改善和追单价差。"
        "正的逆向漂移代表成交后价格向不利方向移动，从成交价量到下一根 4H K 线收盘。", "",
        "完整平仓及风控单免除策略最低金额，仍受快照中的交易所门槛约束。混合策略对减仓和反转委托执行追单。"
        "各组独立重放成交后的组合状态，后续调仓规模与风控路径可能不同。", "",
        f"历史组缺少 BingX 规格的合约为 {unknown or '无'}。这些合约沿用 QC-013 的 7 USD 策略门槛及连续数量、连续报价假设。"
        "其它历史合约使用当前 BingX 快照，历史时点规格可能不同。缺失资金费结算沿用 1A 的既定回退值，次数见 JSON。", "",
        "严格击穿的一次性全额撮合无法观测开盘 Post-Only 拒单、排队、部分成交和精确成交时刻。"
        "收盘追单模拟采用该 K 线收盘参考价及固定冲击。", "",
        f"公开盘口端点与字段说明见 [BingX Swap Market Data API]({API_REFERENCE})。", "",
    ])
    if probe:
        lines.extend(["## BingX 公开盘口探针", ""])
        for horizon, row in probe["aggregate"].items():
            count = f"{row['crosses']}/{row['planned']}"
            if row["cross_pct"] is not None:
                lines.append(f"- {horizon} 秒，严格穿越 {count}（{fmt(row['cross_pct'])}%）。")
            else:
                unknown = row["planned"] - row["observable"]
                lines.append(
                    f"- {horizon} 秒，确认穿越 {count}。{unknown} 个方向受采样缺口影响，"
                    f"穿越比例范围 {fmt(row['cross_pct_lower'])}%–{fmt(row['cross_pct_upper'])}%。"
                )
        lines.extend([
            "",
            f"30 秒逆向漂移均值 {fmt(probe['mean_adverse_30s_bps'])} bps，可观测 {probe['adverse_30s_n']} 笔。"
            "盘口每 3 秒离散采样，窗口后段穿越可能缺少后续报价。穿越口径用于比较行情，无法确认排队成交。", "",
        ])
    verdict = report["verdict"]
    best = verdict["best_minimum_cagr_delta_policy"]
    deltas = verdict["cagr_delta_vs_taker_bps"]
    lines.extend([
        "## 裁决", "",
        f"两段中最弱表现最好的 Maker 方案为 {best}，相对 Taker 的 CAGR 差额分别为 "
        f"{deltas[best][0]:+.0f} 和 {deltas[best][1]:+.0f} bps/年。",
        verdict["conclusion"], "",
    ])
    return "\n".join(lines)


def study_verdict(report):
    deltas = {p: [report[k]["results"][p]["cagr_delta_vs_taker_bps"] for k in
                  ("bingx_is", "binance_history")] for p in POLICIES[1:]}
    best = max(deltas, key=lambda policy: min(deltas[policy]))
    return {
        "best_minimum_cagr_delta_policy": best, "cagr_delta_vs_taker_bps": deltas,
        "conclusion": ("1A 先维持 Taker。二期可做 Maker 的逐笔盘口影子验证，重点核实排队及部分成交。"
                       if min(deltas[best]) > 0 else
                       "1A 维持 Taker。至少一段实数窗口未见该 Maker 方案的净收益优势，当前证据不足以优先开发追单器。"),
    }


def write_new(path, value):
    with path.open("x", encoding="utf-8") as handle:
        handle.write(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-seconds", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    if args.probe_seconds < 0 or args.probe_seconds % POLL_INTERVAL:
        parser.error("--probe-seconds must be zero or a positive multiple of 3")
    spec, history = _registered_config(Path("configs/universe.yaml"), Path("configs/research_freeze.yaml"))
    names = ["maker_execution_1a.md", "maker_execution_1a.json"]
    if args.probe_seconds:
        names.append("bingx_maker_fill_probe.json")
    paths = {name: args.report_dir / name for name in names}
    if existing := [str(path) for path in paths.values() if path.exists()]:
        parser.error(f"Output files already exist: {existing}. Use a fresh report directory with the source snapshots.")
    probe = None
    if args.probe_seconds:
        print(f"Sampling BingX public top of book for {args.probe_seconds}s", flush=True)
        with httpx.Client(base_url=BINGX_URL, timeout=2.5, trust_env=False) as client:
            probe = run_probe(client, tuple(spec["symbols"]), args.probe_seconds)
        write_new(paths["bingx_maker_fill_probe.json"], json.dumps(probe, ensure_ascii=False, indent=2, allow_nan=False))
        print(f"Probe coverage: {probe['aggregate']}", flush=True)
    report = run_study(args.data_dir, args.report_dir, spec, history)
    report["verdict"] = study_verdict(report)
    if probe:
        report["probe_summary"] = {key: probe[key] for key in (
            "started_utc", "elapsed_seconds", "aggregate", "mean_adverse_30s_bps", "adverse_30s_n",
        )}
    write_new(paths["maker_execution_1a.json"], json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    write_new(paths["maker_execution_1a.md"], markdown(report, probe))
    print(f"Completed QC-016 in {args.report_dir}", flush=True)


if __name__ == "__main__":
    main()
