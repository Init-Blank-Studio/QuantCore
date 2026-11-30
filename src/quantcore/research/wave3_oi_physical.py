"""QC-031 physical lot-size replay, cross-margin wick audit and public OI capability check."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import numpy as np
import pandas as pd

from quantcore.core.ledger import PortfolioLedger
from quantcore.data.derivatives_feed import BAR, BINGX, CUTOFF, PublicClient
from quantcore.research.live_readiness_1a import (
    MAINTENANCE, _daily_equity, _run, _table, quantize_order, worst_wick,
)
from quantcore.research.small_capital_1a import SmallCapitalBroker, symbol_min_usd
from quantcore.research.study_s2e_combo import net_targets, wick_prices
from quantcore.research.validate_1a import _costs, _performance, frozen_specs
from quantcore.research.wave3_oi_basis import COST_BPS, DerivativeStrategy, signals
from quantcore.research.wave3_oi_fullhist import (
    BASE, CACHE, CANDIDATE, FULL_START, LAST_BAR, BlendedS2D, fetch_oi, guard_replay_window, load_existing,
)
from quantcore.research.wave3_oi_stress import prepare
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy

CAPITALS = (300, 500, 1000)
BLEND = "BLEND-85-15"
LEVERAGE = 2
BINGX_OI = "/openApi/swap/v2/quote/openInterest"
BINGX_HISTORY_PROBE = "/openApi/swap/v2/quote/openInterestHist"
BINANCE_HISTORY = "https://fapi.binance.com/futures/data/openInterestHist"
BINGX_DOC = "https://github.com/BingX-API/api-ai-skills/blob/main/skills/swap-market/api-reference.md"
BINANCE_DOC = "https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Open-Interest-Statistics"


def market_id(symbol):
    return symbol.split(":")[0].replace("/", "-")


def contract_rules(data, symbols):
    if not isinstance(data, list):
        raise ValueError("Invalid BingX contract list")
    by_id = {row["symbol"]: row for row in data}
    output = {}
    for symbol in symbols:
        row = by_id.get(market_id(symbol))
        if row is None or any(str(row.get(key)).lower() != "true" for key in ("apiStateOpen", "apiStateClose")):
            raise ValueError(f"No active BingX contract for {symbol}")
        decimals = int(row["quantityPrecision"])
        if not 0 <= decimals <= 18:
            raise ValueError(f"Incorrect BingX quantity precision for {symbol}")
        step = Decimal(str(row["stepSize"])) if row.get("stepSize") else Decimal(1).scaleb(-decimals)
        minimum = Decimal(str(row["tradeMinQuantity"]))
        notional = Decimal(str(row["tradeMinUSDT"]))
        rate = Decimal(str(row["takerFeeRate"]))
        if (not all(x.is_finite() for x in (step, minimum, notional, rate))
                or min(step, minimum) <= 0 or min(notional, rate) < 0 or rate >= Decimal("0.05")):
            raise ValueError(f"Invalid BingX quantity or fee rules for {symbol}")
        output[symbol] = {"step_size": float(step), "min_amt": float(minimum),
                          "min_cost_usd": float(notional), "taker_fee": float(rate)}
    return output


def dynamic_rules(rule, price):
    coin_min = Decimal(str(rule["min_amt"])) * Decimal(str(price))
    venue_min = max(coin_min, Decimal(str(rule["min_cost_usd"])))
    return {**rule, "eff_min_notional_usd": float(venue_min)}


class PhysicalBroker(SmallCapitalBroker):
    """Reuse frozen mode_a lot screening with the historical open as the dynamic mark."""

    def __init__(self, costs, rules):
        super().__init__(costs, rules, dynamic=True, use_l2=False)

    def _prepare_order(self, intent, execution_price):
        rule = dynamic_rules(self.rules[intent.symbol], execution_price)
        return quantize_order(intent.qty, execution_price, rule, symbol_min_usd(rule))

    def submit_order(self, intent, ledger, execution_price):
        original = self.costs
        self.costs = original.model_copy(update={"taker_fee": self.rules[intent.symbol]["taker_fee"]})
        try:
            return super().submit_order(intent, ledger, execution_price)
        finally:
            self.costs = original


def effective_targets(fast, slow, oi_available):
    """Fail closed to the exact 100% S2-D targets when the overlay is stale."""
    return net_targets(fast, slow, 0.85) if oi_available else dict(fast)


class TracedBlend(BlendedS2D):
    def __init__(self, choices, *, availability=None):
        super().__init__(BLEND, 0.85, DerivativeStrategy(CANDIDATE, choices))
        self.availability = availability
        self.changes = []
        self._healthy = True

    def compute_targets(self, history, bar_ts):
        healthy = self.availability is None or bool(self.availability.get(bar_ts, False))
        if not healthy:
            self.slow_targets = {}
            self.bucket = None
            self._healthy = False
            return effective_targets(self.fast.compute_targets(history, bar_ts), {}, False)
        # Re-enable after a scheduled slow refresh; this test path is also the historical behavior.
        if not self._healthy and self.anchor is not None:
            bars = (bar_ts - self.anchor) // BAR
            if bars % self.slow.rebalance_every_n_bars:
                return effective_targets(self.fast.compute_targets(history, bar_ts), {}, False)
        self._healthy = True
        previous = self.slow_targets
        targets = super().compute_targets(history, bar_ts)
        for symbol in sorted(previous.keys() | self.slow_targets.keys()):
            change = 0.15 * (self.slow_targets.get(symbol, 0.0) - previous.get(symbol, 0.0))
            if abs(change) > 1e-12:
                self.changes.append((bar_ts, symbol, change))
        return targets


def overlay_diagnostic(changes, snaps, candles, rules, attempts):
    nav = {pd.Timestamp(s.timestamp): s.equity_usd for s in snaps}
    submitted = {(pd.Timestamp(a["timestamp"]), a["symbol"]): a["reason"] for a in attempts}
    stats = Counter()
    for stamp, symbol, change in changes:
        intended = stamp + BAR
        if intended not in nav or intended not in candles[symbol] or nav[stamp] <= 0:
            continue
        price = candles[symbol][intended][0]
        rule = dynamic_rules(rules[symbol], price)
        dollars = abs(change) * nav[stamp]
        _, standalone_reason = quantize_order(dollars / price, price, rule, symbol_min_usd(rule))
        stats["overlay_target_changes"] += 1
        stats["isolated_changes_below_7_usd"] += int(dollars < 7)
        stats["isolated_changes_blocked"] += int(standalone_reason is not None)
        if (intended, symbol) not in submitted:
            stats["no_merged_intent"] += 1
        elif submitted[intended, symbol] is None:
            stats["merged_intent_accepted"] += 1
        else:
            stats["merged_intent_blocked"] += 1
    return dict(stats)


def wick_audit(result, candles, initial):
    """Replay entry bases from fills and mark each held coin to the same bar's adverse extreme."""
    fills = defaultdict(list)
    for fill in result.ledger.fills:
        fills[pd.Timestamp(fill.timestamp)].append(fill)
    positions = PortfolioLedger(initial)
    peak = initial
    audited = missing = breaches = 0
    worst_equity = None
    worst_ratio = worst_dd = worst_unrealized = worst_open_move = None
    max_initial_margin_use = None
    for snap in result.ledger.snapshots:
        stamp = pd.Timestamp(snap.timestamp)
        for fill in fills[stamp]:
            positions.apply_fill(
                client_order_id=fill.client_order_id, venue_order_id=fill.venue_order_id,
                timestamp=fill.timestamp, symbol=fill.symbol, side=fill.side, qty=fill.qty,
                decision_price=fill.decision_price, fill_price=fill.fill_price, fee_usd=fill.fee_usd,
                reason=fill.reason,
            )
        if snap.positions:
            samples = {s: candles[s][stamp] for s in snap.positions if stamp in candles[s]}
            marked = worst_wick(snap.cash_usd, snap.positions, samples, peak)
            if marked is None:
                missing += 1
            else:
                audited += 1
                breaches += int(marked["liquidation"])
                equity = marked["worst_intraday_equity_usd"]
                opening_move = unrealized = 0.0
                for symbol, qty in snap.positions.items():
                    opening, low, high = samples[symbol]
                    adverse = low if qty > 0 else high
                    pos = positions.positions[symbol]
                    if not math.isclose(pos.qty, qty, rel_tol=1e-12, abs_tol=1e-12):
                        raise AssertionError("Reconstructed wick cost basis does not match the engine")
                    unrealized += qty * (adverse - pos.avg_entry_price)
                    opening_move += qty * (adverse - opening)
                ratio = marked["min_margin_ratio"]
                drawdown = marked["worst_intraday_dd_pct"]
                worst_equity = equity if worst_equity is None else min(worst_equity, equity)
                worst_ratio = ratio if worst_ratio is None else min(worst_ratio, ratio)
                worst_dd = drawdown if worst_dd is None else max(worst_dd, drawdown)
                worst_unrealized = unrealized if worst_unrealized is None else min(worst_unrealized, unrealized)
                worst_open_move = opening_move if worst_open_move is None else min(worst_open_move, opening_move)
                if equity > 0:
                    use = marked["gross_notional_usd"] / LEVERAGE / equity
                    max_initial_margin_use = use if max_initial_margin_use is None else max(max_initial_margin_use, use)
        peak = max(peak, snap.equity_usd)
    return {
        "audited_position_bars": audited, "missing_position_bars": missing,
        "simulated_liquidation_count": breaches,
        "worst_intraday_equity_usd": worst_equity, "min_margin_ratio": worst_ratio,
        "worst_intraday_dd_pct": worst_dd, "worst_unrealized_pnl_usd": worst_unrealized,
        "worst_change_from_open_usd": worst_open_move, "max_2x_initial_margin_utilization": max_initial_margin_use,
    }


def physical_run(prices, funding, spec, model, capital, costs, rules, candles, start, end, work):
    broker = PhysicalBroker(costs, rules)
    risk = spec["risk"].model_copy(update={
        "initial_capital_usd": capital, "max_single_asset_weight": 0.30,
        "max_gross_exposure": 1.20, "rebalance_every_n_bars": 6, "min_order_notional_usd": 0,
    })
    result, _ = _run(prices, funding, spec, costs, start, end, work, strategy=model, risk=risk, broker=broker)
    equity, daily = _daily_equity(result, capital)
    rejected = Counter(a["reason"] for a in broker.attempts if a["reason"] is not None)
    if len(broker.attempts) != sum(rejected.values()) + result.fills_count:
        raise AssertionError("Physical order audit did not reconcile attempts to actual fills")
    stats = {
        **_performance(daily, equity, capital),
        "attempts": len(broker.attempts), "fill_count": result.fills_count,
        "skip_reasons": dict(rejected), "skip_pct": 100 * sum(rejected.values()) / len(broker.attempts)
        if broker.attempts else None,
        "execution_cost_usd": broker.slippage_dollars + result.ledger.total_fees_usd,
        "wick": wick_audit(result, candles, capital),
    }
    if isinstance(model, TracedBlend):
        stats["overlay"] = overlay_diagnostic(model.changes, result.ledger.snapshots, candles, rules, broker.attempts)
    return stats


def replay_grid(frames, spec, rules, start, end, work, capitals=CAPITALS):
    guard_replay_window(start, end)
    symbols = tuple(spec["symbols"])
    prices, funding, features = prepare(frames, symbols, end)
    choices = {s: signals(f) for s, f in features.items()}
    cost_config = spec["costs"].model_copy(update={
        "taker_fee": 0.0005, "slippage_bps": COST_BPS, "cost_multiplier": 1.0, "funding_rate_8h_default": 0.0,
    })
    candles = wick_prices(prices)
    results, trials = {}, []
    for amount in capitals:
        results[str(amount)] = {}
        for tier, costs in _costs(cost_config).items():
            if tier == "maker_reference":
                continue
            print(f"QC-031 replay {amount} USD {tier}", flush=True)
            metrics = {}
            for name, strategy in (
                (BASE, CovVolTargetTSMOMStrategy()), (BLEND, TracedBlend(choices)),
            ):
                value = physical_run(prices, funding, spec, strategy, amount, costs,
                                     rules, candles, start, end, work)
                metrics[name] = value
                trials.append({
                    "study": "QC-031", "split": "is_wave3_qc031", "capital_usd": amount,
                    "model": name, "cost_tier": tier, "start_utc": start.isoformat(),
                    "end_utc": end.isoformat(), "metrics": value,
                })
            results[str(amount)][tier] = metrics
    return results, trials


def cache_candle_gaps(perp, start, end):
    missing = {}
    union = set()
    for symbol, bars in perp.items():
        observed = pd.DatetimeIndex(bars["timestamp"])
        first = max(start, observed.min())
        absent = pd.date_range(first.ceil("4h"), end, freq=BAR).difference(observed)
        if len(absent):
            missing[symbol] = {"count": len(absent), "first_utc": absent[0].isoformat(),
                               "last_utc": absent[-1].isoformat()}
            union.update(absent)
    return {"by_symbol": missing, "missing_bar_union_count": len(union),
            "missing_bar_open_labels": [stamp.isoformat() for stamp in sorted(union)]}


def session_window(now):
    end = pd.Timestamp(now).floor("4h")
    start = end - pd.Timedelta(days=7)
    return pd.date_range(start, end - BAR, freq=BAR)


def parse_oi_history(payload, grid, symbol, *, time_field, value_field):
    expected = frozenset(grid)
    observations = {}
    conflicts = set()
    rows = payload if isinstance(payload, list) else [payload]
    for row in rows:
        try:
            if row["symbol"] != symbol:
                continue
            stamp = pd.to_datetime(int(row[time_field]), unit="ms", utc=True)
            value = float(row[value_field])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if stamp not in expected or not math.isfinite(value) or value <= 0:
            continue
        if stamp in observations and observations[stamp] != value:
            conflicts.add(stamp)
        observations[stamp] = value
    return pd.Series({stamp: value for stamp, value in observations.items() if stamp not in conflicts},
                     dtype=float).reindex(grid)


def paired_growth_correlation(x, y):
    pair = pd.concat([x.pct_change(fill_method=None), y.pct_change(fill_method=None)], axis=1).dropna()
    if len(pair) < 2 or (pair.std() <= 1e-12).any():
        return len(pair), None
    corr = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
    return len(pair), corr if math.isfinite(corr) else None


def capability(client, symbols, now):
    grid = session_window(now)
    params = {"period": "4h", "startTime": grid[0].value // 1_000_000,
              "endTime": (grid[-1] + BAR).value // 1_000_000 - 1, "limit": len(grid)}
    out = {}
    empty = pd.Series(np.nan, index=grid, dtype=float)
    for symbol in symbols:
        bx_id = market_id(symbol)
        bn_id = bx_id.replace("-", "")
        fields = {}
        bingx_series = empty
        for kind, route, query in (
            ("bingx_current", BINGX_OI, {"symbol": bx_id}),
            ("bingx_dated_query", BINGX_OI, {"symbol": bx_id, **params}),
            ("bingx_history_route", BINGX_HISTORY_PROBE, {"symbol": bx_id, **params}),
        ):
            try:
                payload = client.get(BINGX + route, params=query, bingx=True)
                values = payload.get("data") if str(payload.get("code")) == "0" else None
                if kind != "bingx_current":
                    candidate = parse_oi_history(values, grid, bx_id, time_field="time", value_field="openInterest")
                    if candidate.count() > bingx_series.count():
                        bingx_series = candidate
                one = values[0] if isinstance(values, list) and values else values
                current = isinstance(one, dict) and {"openInterest", "time"} <= one.keys()
                fields[kind] = {"code": payload.get("code"), "shape": type(values).__name__,
                                "has_oi_and_time": current,
                                "rows_returned": len(values) if isinstance(values, list) else int(values is not None)}
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                fields[kind] = {"error": type(exc).__name__}
        try:
            raw = json.loads(client.get(BINANCE_HISTORY, params={"symbol": bn_id, **params}))
            binance_series = parse_oi_history(raw, grid, bn_id, time_field="timestamp", value_field="sumOpenInterest")
            fields["binance_history"] = {"rows_on_4h_grid": int(binance_series.count()),
                                        "complete_7d_grid": bool(binance_series.notna().all()),
                                        "fields": sorted(raw[0]) if isinstance(raw, list) and raw else [],
                                        "status_code": 200}
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            binance_series = empty
            fields["binance_history"] = {"error": type(exc).__name__}
            if isinstance(exc, httpx.HTTPStatusError):
                fields["binance_history"]["status_code"] = exc.response.status_code
        matched, corr = paired_growth_correlation(bingx_series, binance_series)
        fields.update(bingx_history_4h_rows=int(bingx_series.count()),
                      aligned_4h_growth_pairs=matched, cross_venue_growth_pearson=corr)
        out[symbol] = fields
    return {
        "probe_utc": pd.Timestamp(now).isoformat(),
        "expected_points_per_symbol": len(grid), "symbols": out,
        "binance_complete_count": sum(row["binance_history"].get("complete_7d_grid", False) for row in out.values()),
        "bingx_history_complete_count": sum(row["bingx_history_4h_rows"] == len(grid) for row in out.values()),
        "bingx_snapshot_count": sum(row["bingx_current"].get("has_oi_and_time", False) for row in out.values()),
    }


def grade(results, probe, required_symbols):
    tiers = {}
    for capital, rows in results.items():
        scenarios = {}
        for tier, models in rows.items():
            base, blend = models[BASE], models[BLEND]
            margin_pass = all(m["wick"]["simulated_liquidation_count"] == 0
                              and m["wick"]["missing_position_bars"] == 0
                              and m["wick"]["audited_position_bars"] > 0
                              for m in (base, blend))
            ret = blend["return_pct"] - base["return_pct"]
            sharpe = blend["sharpe"] - base["sharpe"]
            dd = blend["max_drawdown_pct"] - base["max_drawdown_pct"]
            execution_pass = ret > 1e-9 and sharpe > 1e-9 and dd <= 1e-9
            scenarios[tier] = {
                "return_delta_pp": ret, "sharpe_delta": sharpe, "maxdd_delta_pp": dd,
                "execution_pass": execution_pass, "safe_wick": margin_pass, "passed": margin_pass and execution_pass,
            }
        tiers[capital] = {"cost_tiers": scenarios, "passed": all(x["passed"] for x in scenarios.values()),
                          "execution_pass": all(x["execution_pass"] for x in scenarios.values())}
    passing = sorted(int(c) for c, row in tiers.items() if row["passed"])
    execution_only = sorted(int(c) for c, row in tiers.items() if row["execution_pass"])
    source = probe["binance_complete_count"] == required_symbols
    if not source or not passing:
        status = "FAIL"
    elif passing[0] == min(map(int, results)):
        status = "READY_FOR_PAPER"
    else:
        status = "CAPITAL_GATED"
    return {"verdict": status, "capital": tiers, "smallest_passing_capital_usd": passing[0] if passing else None,
            "binance_cold_start_verified": source,
            "execution_passing_capitals_usd": execution_only}


def show_percent(value):
    return 100 * value if value is not None else None


def render(report):
    result, rules, probe, verdict = (report[k] for k in ("results", "contract_rules", "live_oi_probe", "scorecard"))
    lines = [
        "# QC-031 · BLEND-85-15 物理下单与插针体检", "",
        f"历史自 {report['start_utc']} 至开盘标签 {report['last_bar_open_utc']}，硬截止 {report['hard_cutoff_utc']}。",
        "历史只读复用 Binance 衍生品缓存。两套方案使用相同单账户、净额委托与开盘成交。"
        "合约数量步长和最低额用本次 BingX 公开规格，mode_a 逐根以开盘价计算 max(7 USD, 1.10 × 交易所有效最低额)。"
        "先检查名义额，再按步长向下取整并复验；Taker 合约费率加 1.14 bps 冲击，2× 同时翻倍。 "
        f"[BingX 合约和 OI API]({BINGX_DOC})", "",
        "跳单比以引擎提交至物理经纪层的净委托为分母，已被死区或调仓节奏挡掉的目标不计入。"
        "OI 腿门槛诊断用前收权益估算变化量，仅用于说明拆开会挡住多少，不独立执行该腿。"
        "逐币净额委托仍可能通过或因死区没有提交。", "",
        "插针在开盘成交后逐根同时对多头取 Low、空头取 High，按 QC-012 的权益/毛名义与 2% 维持保证金比较。"
        "最差浮盈亏相对真实成交均价，另列从开盘到插针的变化。2× 全仓初始保证金按毛名义/2。"
        "这里使用 Binance 成交价极值和统一维持率，审计触线计数代表模型内压力结果。", "",
        "## BingX 公开规格", "",
    ]
    lines.extend(_table(["币", "步长", "最低数量", "最低名义 USD", "Taker bps"], [
        [s, str(x["step_size"]), str(x["min_amt"]), x["min_cost_usd"], 10_000 * x["taker_fee"]]
        for s, x in rules.items()
    ]))
    lines.extend(["", "## 物理下单与插针", ""])
    lines.extend(_table(["本金", "成本", "方案", "收益 %", "Sharpe", "MaxDD %", "跳单 %", "成交",
                         "最差浮盈亏 USD", "开盘至插针损失 USD", "盘中回撤 %", "最低保证金 %", "触线", "缺持仓 K 线"], [
        [capital, tier, model, m["return_pct"], m["sharpe"], m["max_drawdown_pct"], m["skip_pct"], m["fill_count"],
         w["worst_unrealized_pnl_usd"], w["worst_change_from_open_usd"], w["worst_intraday_dd_pct"],
         show_percent(w["min_margin_ratio"]), w["simulated_liquidation_count"], w["missing_position_bars"]]
        for capital, tiers in result.items() for tier, models in tiers.items() for model, m in models.items()
        for w in [m["wick"]]
    ]))
    gaps = report["cached_perp_candle_gaps"]
    lines.extend(["", f"缓存价量缺口覆盖 {gaps['missing_bar_union_count']} 个不同的开盘标签，逐币如下。", ""])
    lines.extend(_table(["币", "缺根", "始 UTC", "末 UTC"], [
        [symbol, row["count"], row["first_utc"], row["last_utc"]] for symbol, row in gaps["by_symbol"].items()
    ]))
    lines.extend(["", "### OI 目标变化的过门槛诊断", ""])
    lines.extend(_table(["本金", "成本", "OI 目标变化数", "拆开 <$7", "拆开被拒", "同位合流通过",
                         "同位合流被拒", "无对应净委托"], [
        [capital, tier, *(row.get(k, 0) for k in ("overlay_target_changes", "isolated_changes_below_7_usd",
                                                  "isolated_changes_blocked", "merged_intent_accepted",
                                                  "merged_intent_blocked", "no_merged_intent"))]
        for capital, tiers in result.items() for tier, models in tiers.items() for row in [models[BLEND]["overlay"]]
    ]))
    lines.extend(["", "## 七天只读 OI 结构抽检", "",
                  "近期数据只在内存对齐，报告仅保留字段、覆盖及相关系数。"
                  "两所缺配对时，相关性留空。以下 Binance 样本是冷启动参考，不能替代两所对齐实测。 "
                  f"[Binance USD-M OI 历史 API]({BINANCE_DOC})", ""])
    lines.extend(_table(["币", "BingX 快照", "加时间区间后返回条数", "BingX 历史路由码",
                         "BingX 4H 样本", "Binance 4H 样本", "对齐增速数", "OI 增速相关"], [
        [symbol, row["bingx_current"].get("has_oi_and_time"), row["bingx_dated_query"].get("rows_returned"),
         row["bingx_history_route"].get("code", row["bingx_history_route"].get("error")),
         row["bingx_history_4h_rows"], row["binance_history"].get("rows_on_4h_grid"),
         row["aligned_4h_growth_pairs"], row["cross_venue_growth_pearson"]]
        for symbol, row in probe["symbols"].items()
    ]))
    lines.extend(["", "QC-027 冻结入场用 OI 的 24h 变化与基差 Z-score。若另算 OI 的 42 根 Z-score，"
                  "须有 42 根先验值和当前点，同一来源建窗。若 BingX 历史缺失，冷启动可用 Binance 公共历史，"
                  "或者按计划本地持续采样预热。后者需要验证跨所口径后才替换同源信号。"
                  "OI 失效时将慢腿归零并恢复 100% S2-D 目标，继续使用原账户和风险限制；"
                  "数据恢复后等慢腿下一个调仓点。目标级降级已测，生产接线仍待实装。", "",
                  "## 裁决", "",
                  "同档在 1× 和 2× 都须提高累计收益与 Sharpe、最大回撤不增加，并且两套策略均零插针触线、"
                  "持仓 K 线无缺口。纸盘数据路径要求 Top-12 Binance 七天网格均完整。", ""])
    lines.extend(_table(["本金", "成本", "Δ收益 pp", "ΔSharpe", "ΔMaxDD pp", "执行通过", "插针安全", "通过"], [
        [capital, tier, m["return_delta_pp"], m["sharpe_delta"], m["maxdd_delta_pp"], m["execution_pass"], m["safe_wick"], m["passed"]]
        for capital, tiers in verdict["capital"].items() for tier, m in tiers["cost_tiers"].items()
    ]))
    execution = "、".join(f"{n} USD" for n in verdict["execution_passing_capitals_usd"]) or "无"
    lines.extend(["", f"双档成本均通过执行对照的本金是 {execution}。",
                  f"**{verdict['verdict']}** · 最低通过全部门槛的本金 "
                  f"{verdict['smallest_passing_capital_usd'] or '无'}。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", choices=range(1, 13), type=int, default=12)
    args = parser.parse_args()
    outputs = [Path("reports/wave3_oi_physical.json"), Path("reports/wave3_oi_physical.md")]
    if any(path.exists() for path in outputs):
        parser.error("QC-031 reports already exist")
    spec = frozen_specs(Path("configs/universe.yaml"))[0]["tsmom_multispeed"]
    symbols = tuple(spec["symbols"])
    with httpx.Client(timeout=10.0, trust_env=False) as http:
        client = PublicClient(http, pace=1.05)
        packet = client.get(BINGX + "/openApi/swap/v2/quote/contracts", bingx=True)
        if str(packet.get("code")) != "0":
            raise ValueError("BingX public contract specification unavailable")
        rules = contract_rules(packet["data"], symbols)
        captured = datetime.now(timezone.utc)
        probe = capability(client, symbols, captured)
    oi, partitions = fetch_oi(CACHE, symbols, args.workers, download=False)
    if any(r.get("uncached") or r.get("request_failed") for r in partitions.values()):
        raise ValueError("QC-031 requires the existing QC-029 cache")
    historical = load_existing(CACHE, symbols)
    historical["oi"] = oi
    with TemporaryDirectory() as work:
        results, trials = replay_grid(historical, spec, rules, FULL_START, LAST_BAR, Path(work))
    report = {
        "study": "QC-031", "start_utc": FULL_START.isoformat(), "last_bar_open_utc": LAST_BAR.isoformat(),
        "hard_cutoff_utc": CUTOFF.isoformat(), "contract_rules": rules, "contract_rules_captured_utc": captured.isoformat(),
        "maintenance_margin": MAINTENANCE, "initial_margin_leverage": LEVERAGE,
        "results": results, "live_oi_probe": probe, "scorecard": grade(results, probe, len(symbols)),
        "trial_records": trials, "cache_partitions": partitions,
        "cached_perp_candle_gaps": cache_candle_gaps(historical["perp"], FULL_START, LAST_BAR),
    }
    for path, content in zip(outputs, (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                      render(report)), strict=True):
        with path.open("x", encoding="utf-8") as file:
            file.write(content)
    print("QC-031 finished", flush=True)


if __name__ == "__main__":
    main()
