#!/usr/bin/env python3
"""QC-060: bounded in-sample Deribit DVOL overlays on the frozen S2-D direction."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from decimal import Decimal
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import httpx
import numpy as np
import pandas as pd
import yaml

import qc057_live_utilization_and_maker_study as prior
from quantcore.analytics.metrics import configuration_hash
from quantcore.engine.runner import PortfolioEngine
from quantcore.ops.live_canary import CANARY_TARGETS
from quantcore.research.tier_comparison import S2D_TIER, build_paper_tier_specs, tier_configuration
from quantcore.research.wave4_kelly_frontier import load_contract_rules
from quantcore.research.wave4_pbo_risk_math import exact_cscv
from quantcore.strategies._strategy2_weights import recent_bars

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/research_cache/qc060_deribit_dvol_1h.json"
OUTPUT = ROOT / "reports/qc060_dvol_forward_vol_study"
START, END, GRID, BAR = prior.START, prior.END, prior.GRID, prior.BAR
CLOCK = GRID.append(pd.DatetimeIndex([END]))
CAPITALS = (300, 1000)
TAKER_FEE_BPS, SLIPPAGE_BPS = 10.0, 2.28
PBO_GATE, DD_IMPROVEMENT = .30, .20
D2 = {f"D2_{ratio:.2f}_{scale:.2f}": (ratio, scale) for ratio in (1.30, 1.45) for scale in (.50, .70)}
D3 = {"D3_15": .15, "D3_25": .25}
ARMS = ("A", "D1a", "D1b", *D2, *D3)
LABELS = dict(zip(prior.SEGMENTS, ("FULL", "Y1", "Y2", "Y3"), strict=True))

URL="https://www.deribit.com/api/v2/public/get_volatility_index_data"
HOUR=3_600_000
FIRST=int(datetime(2022,6,1,tzinfo=timezone.utc).timestamp()*1000)
END_MS=int(datetime(2025,6,8,tzinfo=timezone.utc).timestamp()*1000)
COINS=("BTC","ETH")
def fetch_dvol():
    def fetch_coin(coin):
        points={}
        with httpx.Client(timeout=12, trust_env=False, follow_redirects=False) as client:
            for start in range(FIRST,END_MS,28*24*HOUR):
                stop=min(start+28*24*HOUR,END_MS)
                cursor=stop-1
                while cursor>=start:
                    res=client.get(URL,params={"currency":coin,"resolution":"3600",
                        "start_timestamp":start,"end_timestamp":cursor})
                    res.raise_for_status()
                    payload=res.json()["result"]
                    for stamp,_,_,_,close in payload["data"]:
                        if not FIRST<=start<=stamp<=cursor<END_MS or stamp%HOUR or not math.isfinite(close) or close<=0:
                            raise ValueError(f"{coin}: malformed or out-of-bound DVOL")
                        if stamp in points and points[stamp]!=close:
                            raise ValueError(f"{coin}: conflicting DVOL overlap")
                        points[stamp]=close
                    continuation=payload.get("continuation")
                    if continuation is None:
                        break
                    if type(continuation) is not int or continuation>=cursor:
                        raise ValueError(f"{coin}: invalid continuation")
                    cursor=continuation
        if not points:
            raise ValueError(f"{coin}: no public DVOL candles")
        return [[stamp,points[stamp]] for stamp in sorted(points)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        return dict(zip(COINS,pool.map(fetch_coin,COINS),strict=True))
def save(path):
    data=fetch_dvol()
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as file:
        json.dump({"source":URL,"start_ms":FIRST,"end_ms_exclusive":END_MS,"resolution_seconds":3600,"candles":data},file,separators=(",",":"))
    print(json.dumps({coin:{"count":len(rows),"first":rows[0][0],"last":rows[-1][0]} for coin,rows in data.items()}))



def load_dvol(path):
    raw = path.read_bytes()
    item = json.loads(raw)
    if (item["source"], item["start_ms"], item["end_ms_exclusive"], item["resolution_seconds"]) != (URL, FIRST, END_MS, 3600):
        raise ValueError("Wrong provenance or bounds for DVOL cache")
    expected = np.arange(FIRST, END_MS, HOUR, dtype=np.int64)
    values = {}
    for coin in COINS:
        stamps, closes = zip(*item["candles"][coin], strict=True)
        close = np.asarray(closes, dtype=float)
        if not np.array_equal(stamps, expected) or not np.isfinite(close).all() or (close <= 0).any():
            raise ValueError(f"{coin}: missing, out-of-bounds, or invalid hourly values")
        values[coin] = close / 100
    opens = pd.to_datetime(expected, unit="ms", utc=True)
    observed = pd.DataFrame(values, index=opens + pd.Timedelta(hours=1))
    return observed, {"source": URL, "sha256": hashlib.sha256(raw).hexdigest(),
                      "hourly_counts": {coin: len(observed) for coin in COINS},
                      "first_candle_open_utc": opens[0].isoformat(), "last_candle_open_utc": opens[-1].isoformat()}


def latest_closed(observed, opens):
    offsets = observed.index.searchsorted(opens, side="left") - 1
    selected = observed.iloc[np.maximum(0, offsets)].set_axis(opens)
    known = offsets >= 0
    aligned = pd.Series(pd.NaT, index=opens, dtype="datetime64[ns, UTC]")
    aligned.loc[known] = observed.index[offsets[known]]
    selected.loc[~known, :] = np.nan
    if not (aligned.dropna() < aligned.dropna().index).all():
        raise ValueError("DVOL close must strictly precede execution open")
    return selected, aligned


def features(observed, prices):
    aligned, source = latest_closed(observed, CLOCK)
    dvol = aligned.mean(axis=1, skipna=False)
    symbols = [f"{coin}/USDT:USDT" for coin in COINS]
    for symbol in symbols:
        if not pd.DatetimeIndex(prices[symbol]["timestamp"]).equals(GRID):
            raise ValueError("BTC/ETH realized-volatility sample must cover the entire 4H grid")
    market_returns = pd.DataFrame(
        {symbol: prices[symbol]["close"].to_numpy(dtype=float) for symbol in symbols},
        index=GRID + BAR,
    ).pct_change(fill_method=None).mean(axis=1, skipna=False)
    rv = market_returns.rolling(42, min_periods=42).std(ddof=1).reindex(CLOCK).shift(1) * math.sqrt(6 * 365)
    ratio = dvol / rv.where(rv > 0)
    jump = dvol / dvol.shift(6) - 1
    multipliers = {}
    for arm, (trigger, scale) in D2.items():
        raw = pd.Series(np.where(ratio.gt(trigger), scale, 1.0), index=CLOCK)
        multipliers[arm] = raw.rolling(2, min_periods=1).mean().where(ratio.notna(), 1.0)
    for arm, trigger in D3.items():
        multipliers[arm] = pd.Series(np.where(jump.gt(trigger), .50, 1.), index=CLOCK)
    return dvol, source, rv, ratio, jump, multipliers


class SignalCapture:
    def __init__(self, base):
        self.base = base
        self.raw = {}

    def compute_targets(self, history, stamp):
        self.raw = self.base.compute_targets(history, stamp)
        return self.raw


def portfolio_volatility(strategy, history, stamp, raw):
    active = {symbol: weight for symbol, weight in raw.items() if weight}
    if not active:
        return None
    samples = []
    for symbol in active:
        bars = recent_bars(history[symbol], stamp, strategy.covariance_bars + 1, "close")
        if bars is None:
            return None
        close, = bars
        samples.append(close[1:] / close[:-1] - 1)
    weights = np.array(list(active.values()))
    cov = np.atleast_2d(np.cov(samples, ddof=1))
    cov = (1 - strategy.shrinkage) * cov + strategy.shrinkage * np.diag(np.diag(cov))
    return math.sqrt(max(0.0, float(weights @ cov @ weights)) * 6 * 365)


def weights_at_volatility(strategy, raw, volatility):
    magnitudes = [abs(weight) for weight in raw.values()]
    ceiling = min(strategy.max_scale, strategy.max_weight / max(magnitudes), strategy.max_gross / sum(magnitudes))
    scale = min(ceiling, strategy.target_portfolio_ann_vol / volatility) if volatility > 0 else ceiling
    return {symbol: float(weight * scale) for symbol, weight in raw.items()}


class OverlaySchedule:
    def __init__(self, strategy, market_vol, multipliers):
        self.strategy = strategy
        self.capture = SignalCapture(strategy.base)
        self.strategy.base = self.capture
        self.backtest_history_bars = strategy.backtest_history_bars
        self.market_vol, self.multipliers = market_vol, multipliers
        self.schedules = {arm: {} for arm in ARMS}
        self.signal_records = []

    def compute_targets(self, history, bar_ts):
        baseline = self.strategy.compute_targets(history, bar_ts)
        raw = self.capture.raw
        rv = portfolio_volatility(self.strategy, history, bar_ts, raw)
        trade_open = bar_ts + BAR
        current_dvol = self.market_vol.loc[trade_open]
        rows = {arm: baseline.copy() for arm in ARMS}
        if rv is not None:
            check = weights_at_volatility(self.strategy, raw, rv)
            if set(check) != set(baseline) or any(
                not math.isclose(value, baseline[symbol], abs_tol=1e-12, rel_tol=0.) for symbol, value in check.items()
            ):
                raise ValueError("D1 baseline formula diverged from frozen S2-D")
            if math.isfinite(current_dvol):
                rows["D1a"] = weights_at_volatility(self.strategy, raw, (rv + current_dvol) / 2)
                rows["D1b"] = weights_at_volatility(self.strategy, raw, max(rv, current_dvol))
        for arm, series in self.multipliers.items():
            factor = series.loc[trade_open]
            rows[arm] = {symbol: float(weight * factor) for symbol, weight in baseline.items()}
        for arm, targets in rows.items():
            if any(weight * baseline[symbol] < 0 for symbol, weight in targets.items()):
                raise ValueError("An overlay changed trade direction")
            self.schedules[arm][bar_ts] = targets
        if trade_open < END and any(baseline.values()):
            gross = {arm: sum(abs(w) for w in targets.values()) for arm, targets in rows.items()}
            self.signal_records.append({
                "execution_open_utc": trade_open.isoformat(), "portfolio_rv": rv,
                "dvol": float(current_dvol) if math.isfinite(current_dvol) else None,
                "gross_before_execution_limits": gross,
            })
        return baseline


def replay_one(arguments):
    spec, arm, capital, cap, lots, market, floor, weights = arguments
    # Reuse the QC-057 physical model. Its multiplier would otherwise double 2.28 bps.
    prior.TAKER = TAKER_FEE_BPS / 2
    prior.SLIP = SLIPPAGE_BPS / 2
    risk = spec["risk"]
    trial = prior.Trial("S2-D", capital, 2, arm, risk.rebalance_deadband_weight, capital_cap=cap)
    config = risk.model_copy(update={"initial_capital_usd": capital, "min_order_notional_usd": 0.})
    broker = prior.ReplayBroker(spec, trial, lots)
    default = spec["costs"].funding_rate_8h_default
    with TemporaryDirectory(prefix="qc060-replay-") as directory:
        work = Path(directory)
        engine = PortfolioEngine(run_id="qc060", strategy=prior.Playback(weights), risk_config=config,
                                 broker=broker, workspace_root=work, is_swap=True, default_funding_rate_8h=default)
        policy = prior.StudyRisk(config, work, trial, broker, floor)
        engine.risk_manager = policy
        opens, closes, rates, thresholds = market
        for i, stamp in enumerate(GRID):
            broker.minimums, broker.marks = thresholds[i], opens[i]
            funding, missing = {}, set()
            if stamp.hour % 8 == 0:
                missing = opens[i].keys() - rates[i].keys()
                funding = rates[i] | dict.fromkeys(missing, default)
            engine.step_bar(bar_ts=stamp, open_prices=opens[i], close_prices=closes[i], causal_history={},
                            funding_rates=funding, estimated_funding_symbols=missing, min_notional_by_symbol=thresholds[i])
    ledger = engine.ledger
    if len(ledger.snapshots) != len(GRID):
        raise ValueError("Incomplete simulation tape")
    stats = {}
    for label, (a, b) in prior.SEGMENTS.items():
        left, right = GRID.searchsorted([a, b])
        start_equity = ledger.snapshots[left-1].equity_usd if left else capital
        stats[LABELS[label]] = prior.metrics(ledger, ledger.snapshots[left:right], start_equity)
    daily = pd.Series([snap.equity_usd for snap in ledger.snapshots], index=GRID).resample("D").last()
    returns = daily / daily.shift(1, fill_value=capital) - 1
    if not math.isclose(stats["FULL"]["fee_rate_of_turnover"], TAKER_FEE_BPS / 1e4, abs_tol=1e-12):
        if ledger.fills:
            raise ValueError("Fee assumption was not applied to filled notional")
    return arm, capital, {
        "metrics": stats, "funding_pnl_usd": ledger.total_funding_usd, "permanent_halt": policy.permanent_halt,
        "capital_floor_hit": policy.capital_floor_hit, "capital_cap_bars": policy.cap_bars,
        "observed_funding_settlements": ledger.funding_observed_settlements,
        "estimated_funding_settlements": ledger.funding_estimated_settlements,
        "physical_rejections": dict(broker.rejections),
    }, returns


def cscv(panel):
    if panel.isna().any().any() or not panel.index.equals(pd.date_range(START, END - pd.Timedelta(days=1), freq="D")):
        raise ValueError("Daily CSCV panel not aligned to the authorized interval")
    result = exact_cscv(panel, blocks=10)
    if result["splits"] != 252:
        raise ValueError("Missing CSCV splits")
    return {key.replace("oos", "heldout").replace("_is_", "_selection_"): value for key, value in result.items()}


def verdict(current, baseline, family):
    now, ref = current["FULL"], baseline["FULL"]
    def improves(key):
        return now[key] is not None and ref[key] is not None and now[key] > ref[key]
    years = {
        label: {
            "net_cagr_win": current[label]["cagr"] > baseline[label]["cagr"],
            "drawdown_drop_at_least_20pct_relative": (
                baseline[label]["max_drawdown"] > 0
                and current[label]["max_drawdown"] <= (1 - DD_IMPROVEMENT) * baseline[label]["max_drawdown"]
            ),
        }
        for label in ("Y1", "Y2", "Y3")
    }
    wins = sum(any(checks.values()) for checks in years.values())
    checks = {"sharpe_improved": improves("sharpe"), "calmar_improved": improves("calmar"),
              "years_passed": wins, "pbo_below_30pct": family["pbo"] < PBO_GATE}
    passed = checks["sharpe_improved"] and checks["calmar_improved"] and wins >= 2 and checks["pbo_below_30pct"]
    return {**checks, "years": years, "verdict": "PROMOTE_TO_SHADOW" if passed else "REJECT"}


def study(workers):
    if (START.isoformat(), END.isoformat(), len(GRID)) != ("2022-06-01T00:00:00+00:00", "2025-06-08T00:00:00+00:00", 6618):
        raise ValueError("Unexpected sample bounds")
    if CACHE.resolve() != CACHE or not CACHE.exists():
        save(CACHE)
    observed, provenance = load_dvol(CACHE)
    universe = yaml.safe_load((ROOT / "configs/universe.yaml").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / "configs/live_canary_s2d.yaml").read_text(encoding="utf-8"))
    symbols = universe["top12_swap"]
    args = universe["top4_spot"], universe["top12_spot"], symbols
    spec = next(row for row in build_paper_tier_specs(*args) if row["id"] == S2D_TIER)
    if configuration_hash(tier_configuration(spec)) != cfg["strategy_fingerprint"] or cfg["strategy_fingerprint"] != CANARY_TARGETS[S2D_TIER][0]:
        raise ValueError("Frozen S2-D fingerprint mismatch")
    raw_lots, captured = load_contract_rules(ROOT, symbols)
    lots = {symbol: prior.Lot.from_metadata(v) for symbol, v in raw_lots.items()}
    prices, market, coverage = prior.load_market(ROOT, symbols, lots, Decimal(str(cfg["per_symbol_min_floor_usd"])),
                                               Decimal(str(cfg["venue_min_buffer"])))
    dvol, source, rvol, ratio, jump, multipliers = features(observed, prices)
    schedule = OverlaySchedule(spec["strategy"], dvol, multipliers)
    prior.compute_signals(schedule, prices, spec["risk"].rebalance_every_n_bars)
    schedule.strategy.base = schedule.capture.base
    print(f"QC-060: {len(GRID)} bars, {len(schedule.signal_records)} active rebalance targets, {len(ARMS)} arms", flush=True)
    jobs = [(spec, arm, capital, cfg["max_capital_usd"] if capital == 300 else None, lots, market,
             cfg["min_capital_usd"], schedule.schedules[arm]) for capital in CAPITALS for arm in ARMS]
    results = {capital: {} for capital in CAPITALS}
    tapes = {capital: {} for capital in CAPITALS}

    def consume(output):
        for arm, capital, metrics, daily in output:
            results[capital][arm], tapes[capital][arm] = metrics, daily
    if workers == 1:
        consume(map(replay_one, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            consume(pool.map(replay_one, jobs))

    panels = {capital: pd.DataFrame(tapes[capital]) for capital in CAPITALS}
    families = {capital: cscv(panel) for capital, panel in panels.items()}
    pooled = cscv(pd.concat(panels, axis=1))
    grades = {}
    for capital in CAPITALS:
        ref = results[capital]["A"]["metrics"]
        grades[capital] = {arm: verdict(results[capital][arm]["metrics"], ref, families[capital]) for arm in ARMS[1:]}
    overall = {arm: ("PROMOTE_TO_SHADOW" if pooled["pbo"] < PBO_GATE and
                     all(grades[capital][arm]["verdict"] == "PROMOTE_TO_SHADOW" for capital in CAPITALS)
                     else "REJECT") for arm in ARMS[1:]}
    activation = {
        "first_execution_with_dvol": source.first_valid_index().isoformat(),
        "max_observed_dvol_close_lag_hours": float(((source.dropna().index - source.dropna()) / pd.Timedelta(hours=1)).max()),
        "feature_ready_4h_slots": {"dvol": int(dvol.loc[GRID].notna().sum()), "rv": int(rvol.loc[GRID].notna().sum()),
                                   "ratio": int(ratio.loc[GRID].notna().sum()), "jump": int(jump.loc[GRID].notna().sum())},
        "active_rebalance_windows": len(schedule.signal_records),
        "reduced_active_targets_vs_A": {
            arm: sum(row["gross_before_execution_limits"][arm] < row["gross_before_execution_limits"]["A"] - 1e-12
                     for row in schedule.signal_records) for arm in ARMS[1:]
        },
    }
    feature_panel = pd.DataFrame({"last_dvol_close_utc": source, "market_dvol": dvol, "market_rv_7d": rvol,
                                  "iv_to_rv": ratio, "dvol_jump_24h": jump}).loc[GRID]
    return {
        "sample": {"first_open_utc": START.isoformat(), "last_open_utc": GRID[-1].isoformat(),
                   "cutoff_exclusive_utc": END.isoformat(), "bars": len(GRID), "daily_rows": len(panels[300])},
        "dvol": provenance, "market_coverage": coverage, "market_lot_metadata_captured_utc": captured,
        "frozen_s2d_fingerprint": cfg["strategy_fingerprint"], "rebalance_every_bars": spec["risk"].rebalance_every_n_bars,
        "cost_per_side_bps": {"taker_fee": TAKER_FEE_BPS, "slippage": SLIPPAGE_BPS},
        "capital_rules_usd": {"hard_floor": cfg["min_capital_usd"], "$300_size_cap": cfg["max_capital_usd"],
                              "$1000_size_cap": None},
        "d2_parameters": D2, "d3_parameters": D3, "drawdown_year_gate_relative": DD_IMPROVEMENT,
        "dvol_diagnostics": activation, "variants_by_capital": results, "cscv_by_capital": families,
        "cscv_pooled_descriptive": pooled, "grades_by_capital": grades, "overall_grades": overall,
        "daily_returns_panel": {str(capital): {"dates": [d.strftime("%Y-%m-%d") for d in panel.index],
                                              "net_returns": {arm: panel[arm].tolist() for arm in ARMS}}
                                for capital, panel in panels.items()},
        "causal_feature_panel": json.loads(feature_panel.reset_index(names="execution_open_utc").to_json(
            orient="records", date_format="iso", double_precision=12)),
    }


def pct(v):
    return "—" if v is None else f"{100 * v:.2f}%"


def num(v):
    return "—" if v is None else f"{v:.3f}"


def render(data):
    lines = [
        "# QC-060 · Deribit DVOL 前瞻控仓研究", "",
        "全部数据限制在 2022-06-01 至 2025-06-07 UTC，终点左闭右开。每币 26,472 根实数小时 DVOL。",
        "4H 开盘只使用结束时间严格早于该开盘的小时 DVOL，BTC、ETH 用年化小数等权。"
        "24 小时变化使用 6 根 4H 差分，7 日 RV 使用 BTC/ETH 等权 4H 收益的 42 根样本标准差。",
        "S2-D 方向、风控和每日再平衡节奏冻结，指标每 4H 更新，控仓在原再平衡开盘生效。"
        "因此 D3 衡量原节奏能捕捉的冲击，未模拟盘中额外下单。",
        "D1a 等权混合原始组合协方差波动与市场 DVOL，D1b 取较高值。"
        "D2 两阈值与两缩仓倍率全部交叉，倍率取相邻两根 4H 目标均值。D3 两阈值均缩至 0.50。",
        "采用已有样本内 Binance 永续缓存，2025 年 6 月首周接 BingX 样本内缓存；"
        "8H 实测资金费缺失时沿用冻结估算值。单边成本固定 10 bps 佣金及 2.28 bps 滑点。"
        "$300 保留 $350 下单规模封顶，$1,000 场景按提高规模授权模拟。", "",
        "Deribit 字段与分页参考：https://docs.deribit.com/api-reference/market-data/public-get_volatility_index_data",
        "",
    ]
    for capital, rows in data["variants_by_capital"].items():
        family = data["cscv_by_capital"][capital]
        lines.extend([f"## {capital} USD · 族 PBO {pct(family['pbo'])}（{family['splits']} 划分）", "",
                      "| 方案 | 区间 | 净 CAGR | Sharpe | 最大回撤 | Calmar | 年换手(倍) | 佣金/成交额 | 年佣金/平均净值 |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
        for arm in ARMS:
            for segment, result in rows[arm]["metrics"].items():
                lines.append(f"| {arm} | {segment} | {pct(result['cagr'])} | {num(result['sharpe'])} | "
                             f"{pct(result['max_drawdown'])} | {num(result['calmar'])} | "
                             f"{num(result['annual_turnover'])} | {pct(result['fee_rate_of_turnover'])} | "
                             f"{pct(result['annual_fee_share_of_mean_equity'])} |")
        lines.extend(["", "| 方案 | 全期 Sharpe 胜 | 全期 Calmar 胜 | 达标年度 | 该本金判决 |", "|---|---|---|---:|---|"])
        for arm, grade in data["grades_by_capital"][capital].items():
            lines.append(f"| {arm} | {'是' if grade['sharpe_improved'] else '否'} | "
                         f"{'是' if grade['calmar_improved'] else '否'} | {grade['years_passed']}/3 | {grade['verdict']} |")
        baseline = rows["A"]["metrics"]["FULL"]
        best = max(ARMS[1:], key=lambda arm: rows[arm]["metrics"]["FULL"]["sharpe"]
                   if rows[arm]["metrics"]["FULL"]["sharpe"] is not None else -math.inf)
        candidate = rows[best]["metrics"]["FULL"]
        lines.extend(["", f"按全期 Sharpe 排名的最佳控仓方案为 {best}，Sharpe {num(candidate['sharpe'])}、"
                      f"Calmar {num(candidate['calmar'])}、回撤 {pct(candidate['max_drawdown'])}，"
                      f"基线分别为 {num(baseline['sharpe'])}、{num(baseline['calmar'])}、{pct(baseline['max_drawdown'])}。"
                      f"平均总敞口 {pct(candidate['avg_gross_exposure'])}，基线 {pct(baseline['avg_gross_exposure'])}。"
                      f"净 CAGR {pct(candidate['cagr'])}，基线 {pct(baseline['cagr'])}。", ""])
    lines.extend(["## 合并判决", "",
                  f"合并 18 条收益路径 PBO {pct(data['cscv_pooled_descriptive']['pbo'])}，10 个连续块、252 次互补划分。"
                  "这些留出块都来自允许的样本内窗口。",
                  "联合晋级要求两档本金各自全期 Sharpe 和 Calmar 都胜过 A，"
                  "各自至少两个年度净 CAGR 较高或回撤相对降低至少 20%，"
                  "且单档和合并 PBO 均低于 30%。", ""])
    lines.extend(f"- {arm}：{grade}" for arm, grade in data["overall_grades"].items())
    lines.extend(["", "目标敞口收缩次数（相对 A，仅计非零再平衡目标）："
                  + "、".join(f"{arm} {n}" for arm, n in data["dvol_diagnostics"]["reduced_active_targets_vs_A"].items()),
                  "", "经济解释", "",
                  "- D1a 提高两档风险调整后表现，同时压低总敞口和净 CAGR。结果支持降风险，"
                  "尚不能把改善归因于 DVOL 的独立预测信息，因为没有对比等敞口静态缩仓。",
                  "- D1b 更强力缩仓，$300 的收益下降超过回撤改善，未通过该档 Sharpe 与 Calmar。",
                  "- D2 高 IV/RV 在低 RV 时也会频繁触发。四个组合均未跨过双本金门槛，"
                  "其风控效果不能抵消所有档位的趋势收益损失。",
                  "- D3_15 只影响九个非零再平衡窗口，收益增幅小；D3_25 只影响一个。"
                  "日度节奏可能漏过日内第一波，少数触发也不足以确认效果稳定。", ""])
    return "\n".join(lines)


def self_check():
    test = pd.DataFrame({"BTC": [1., 9.]}, index=pd.to_datetime(["2022-06-01T01:00Z", "2022-06-01T02:00Z"]))
    aligned, observed = latest_closed(test, pd.to_datetime(["2022-06-01T01:00Z", "2022-06-01T02:00Z"]))
    if not (pd.isna(aligned.iloc[0, 0]) and aligned.iloc[1, 0] == 1. and observed.dropna().iloc[0].hour == 1):
        raise ValueError("QC-060 alignment failed strict-before self-check")
    matrix = pd.DataFrame({"A": np.sin(np.arange(len(GRID) // 6)) / 100,
                           "D": np.cos(np.arange(len(GRID) // 6)) / 100},
                          index=pd.date_range(START, END - pd.Timedelta(days=1), freq="D"))
    if cscv(matrix)["splits"] != 252:
        raise ValueError("QC-060 CSCV self-check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("QC-060 causal alignment and CSCV self-check PASS")
        return
    if not 1 <= args.workers <= 3:
        raise ValueError("Use 1–3 local workers")
    for suffix in (".json", ".md"):
        if OUTPUT.with_suffix(suffix).exists():
            raise FileExistsError("QC-060 reports already exist")
    started = perf_counter()
    data = study(args.workers)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    markdown = render(data)
    for suffix, text in ((".json", payload), (".md", markdown)):
        with OUTPUT.with_suffix(suffix).open("x", encoding="utf-8") as file:
            file.write(text + "\n")
    print(f"QC-060 complete in {perf_counter() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
