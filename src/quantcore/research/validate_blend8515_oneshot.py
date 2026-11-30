"""QC-032 isolated data preparation and single-use frozen BLEND-85-15 evaluation."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import httpx
import numpy as np
import pandas as pd

from quantcore.data.derivatives_feed import ARCHIVE, CANDLE_COLUMNS, PRICE_COLUMNS, PublicClient, _csv, _epoch
from quantcore.research.validate_1a import frozen_specs
from quantcore.research.live_readiness_1a import _run, _table
from quantcore.research.study_s2e_combo import wick_prices
from quantcore.research.validate_1a import _costs, attribute_engine_run
from quantcore.research.wave3_oi_basis import COST_BPS, DerivativeStrategy, dependencies, feature_frame, signals
from quantcore.research.wave3_oi_fullhist import BASE, CANDIDATE
from quantcore.research.wave3_oi_physical import BLEND, TracedBlend, physical_run
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy


BAR = pd.Timedelta(hours=4)
DATA_START = pd.Timestamp("2025-06-01T00:00:00Z")
EXAM_START = pd.Timestamp("2025-06-08T00:00:00Z")
EXAM_END = pd.Timestamp("2026-11-28T20:00:00Z")
DATA_END = pd.Timestamp("2026-11-28T23:59:59.999999Z")
CACHE_REL = Path("data/derivatives_oos")
LOCK_REL = Path("reports/validate_blend8515_oneshot.lock.json")
JSON_REL = Path("reports/validate_blend8515_report.json")
MD_REL = Path("reports/validate_blend8515_report.md")
SPECS_REL = Path("reports/wave3_oi_physical.json")
KINDS = ("spot", "perp", "funding", "oi")
BINANCE_FUNDING = "https://fapi.binance.com/fapi/v1/fundingRate"
PREP_MANIFEST = "preparation.json"


def safe_cache_root(workspace):
    root = workspace.resolve()
    target = root / CACHE_REL
    if target.resolve() != target or not target.resolve().is_relative_to(root):
        raise ValueError("QC-032 requires the exclusive data/derivatives_oos directory")
    return target


def cache_file(workspace, kind, symbol, month):
    root = safe_cache_root(workspace)
    if kind not in KINDS or not DATA_START <= month <= EXAM_END or month.day != 1:
        raise ValueError("QC-032 disallowed cache coordinates")
    venue = symbol.split(":")[0].replace("/", "")
    if not venue.isalnum() or not venue.endswith("USDT"):
        raise ValueError("QC-032 unsupported symbol")
    path = root / kind / venue / f"{month:%Y-%m}.parquet"
    if path.resolve() != path or not path.resolve().is_relative_to(root):
        raise ValueError("QC-032 cache partition escapes its isolated root")
    return path


def window_guard(start, end):
    if not DATA_START <= start <= end <= DATA_END:
        raise ValueError("QC-032 data outside its authorized dates")


def clean_frame(frame, kind, start, end):
    window_guard(start, end)
    stamps = pd.to_datetime(frame["timestamp"], utc=True)
    if stamps.isna().any() or stamps.duplicated().any() or not stamps.between(start, end).all():
        raise ValueError("QC-032 received out-of-window or duplicate observations")
    if kind in {"spot", "perp"} and ((stamps > EXAM_END).any() or not stamps.eq(stamps.dt.floor("4h")).all()):
        raise ValueError("QC-032 received a candle after the last authorized open or off-grid")
    return frame.assign(timestamp=stamps).sort_values("timestamp").reset_index(drop=True)


def parse_archive(data, kind, name, start, end):
    window_guard(start, end)
    if kind in ("spot", "perp"):
        raw = _csv(data, header=None, names=CANDLE_COLUMNS, dtype=str)
        raw = raw.loc[~raw["timestamp"].str.lower().isin(("open_time", "open time"))]
        stamps = _epoch(raw["timestamp"])
        out = raw[["timestamp", *PRICE_COLUMNS]].assign(timestamp=stamps)
        out = out.loc[stamps.between(start, min(end, EXAM_END))].copy()
        out[PRICE_COLUMNS] = out[PRICE_COLUMNS].apply(pd.to_numeric, errors="raise")
        if (not np.isfinite(out[PRICE_COLUMNS]).all().all() or
                not out[["open", "high", "low", "close"]].gt(0).all().all() or
                not out[["volume", "quote_volume", "taker_buy_volume"]].ge(0).all().all() or
                not out["taker_buy_volume"].le(out["volume"] + 1e-8).all()):
            raise ValueError("Invalid QC-032 OHLCV data")
    elif kind == "funding":
        source = _csv(data)
        stamps = _epoch(source["calc_time"]).dt.floor("s")
        out = pd.DataFrame({"timestamp": stamps,
                            "funding_rate": pd.to_numeric(source["last_funding_rate"], errors="raise")})
        out = out.loc[stamps.between(start, end)]
        if not np.isfinite(out["funding_rate"]).all():
            raise ValueError("Invalid QC-032 funding rate")
    else:
        source = _csv(data)
        if not source["symbol"].eq(name).all():
            raise ValueError("QC-032 metrics symbol mismatch")
        stamps = pd.to_datetime(source["create_time"], utc=True, format="mixed")
        out = pd.DataFrame({"timestamp": stamps})
        for dest, key in (("open_interest", "sum_open_interest"),
                          ("open_interest_quote", "sum_open_interest_value"),
                          ("long_short_ratio", "count_long_short_ratio")):
            values = pd.to_numeric(source[key], errors="coerce")
            out[dest] = values.where(np.isfinite(values) & values.gt(0))
        out = out.loc[stamps.between(start, end)].drop_duplicates()
        out = out.loc[~out["timestamp"].duplicated(keep=False)]
    return clean_frame(out, kind, start, end)


def periods():
    return [(s, min(s + pd.offsets.MonthBegin() - pd.Timedelta(microseconds=1), DATA_END))
            for s in pd.date_range(DATA_START, DATA_END, freq="MS")]


def archive_url(kind, name, day, daily):
    if not DATA_START <= day <= DATA_END:
        raise ValueError("QC-032 prohibited archive date")
    if not daily and day.normalize().replace(day=1) == DATA_END.normalize().replace(day=1):
        raise ValueError("QC-032 prohibits a whole archive for the partial terminal month")
    venue = "spot" if kind == "spot" else "futures/um"
    cadence = "daily" if daily else "monthly"
    folder = {"spot": "klines", "perp": "klines", "funding": "fundingRate", "oi": "metrics"}[kind]
    is_candle = folder == "klines"
    date = day.strftime("%Y-%m-%d" if daily else "%Y-%m")
    return (f"{ARCHIVE}{venue}/{cadence}/{folder}/{name}{'/4h' if is_candle else ''}/"
            f"{name}-{'4h' if is_candle else folder}-{date}.zip")


def rest_funding(client, name, start, end):
    window_guard(start, end)
    raw = json.loads(client.get(BINANCE_FUNDING, params={
        "symbol": name, "startTime": start.value // 1_000_000,
        "endTime": end.value // 1_000_000, "limit": 1000,
    }))
    if not isinstance(raw, list) or not all(item.get("symbol") == name for item in raw):
        raise ValueError("Unexpected bounded Binance funding schema")
    frame = pd.DataFrame({
        "timestamp": pd.to_datetime([int(item["fundingTime"]) for item in raw], unit="ms", utc=True).floor("s"),
        "funding_rate": [float(item["fundingRate"]) for item in raw],
    })
    if not np.isfinite(frame["funding_rate"]).all():
        raise ValueError("Invalid REST funding rate")
    return clean_frame(frame, "funding", start, end)


def read_partition(workspace, kind, symbol, start, end):
    window_guard(start, end)
    path = cache_file(workspace, kind, symbol, start)
    if not path.is_file():
        return None
    frame = pd.read_parquet(path, filters=[("timestamp", ">=", start.to_pydatetime()),
                                           ("timestamp", "<=", end.to_pydatetime())])
    return clean_frame(frame, kind, start, end)


def download_partition(workspace, client, kind, symbol, start, end):
    if read_partition(workspace, kind, symbol, start, end) is not None:
        return {"cached": 1}
    name = symbol.split(":")[0].replace("/", "")
    partial_month = end == DATA_END
    pieces, stats = [], Counter()

    def archive_piece(day, through, daily):
        try:
            payload = client.get(archive_url(kind, name, day, daily), allow_missing=True)
            if payload is None:
                stats["archive_not_found"] += 1
                return None
            frame = parse_archive(payload, kind, name, day, through)
        except (httpx.HTTPError, RuntimeError):
            stats["request_failed"] += 1
            return None
        except (ValueError, KeyError, BadZipFile):
            stats["invalid_archive"] += 1
            return None
        stats["archive_fetched"] += 1
        return frame

    if kind == "funding":
        monthly = None if partial_month else archive_piece(start, end, False)
        if monthly is None:
            try:
                pieces.append(rest_funding(client, name, start, end))
                stats["bounded_rest_funding"] += 1
            except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError):
                stats["funding_rest_failed"] += 1
        else:
            pieces.append(monthly)
    else:
        monthly = None if partial_month or kind == "oi" else archive_piece(start, end, False)
        if monthly is not None:
            pieces.append(monthly)
        else:
            for day in pd.date_range(start, end.floor("D"), freq="D"):
                until = min(day + pd.Timedelta(days=1, microseconds=-1), end)
                item = archive_piece(day, until, True)
                if item is not None:
                    pieces.append(item)
    if pieces:
        combined = clean_frame(pd.concat(pieces, ignore_index=True), kind, start, end)
        path = cache_file(workspace, kind, symbol, start)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            combined.to_parquet(handle, index=False)
        stats["rows"] = len(combined)
    return dict(stats)


def prepare_cache(workspace, symbols, workers):
    root = safe_cache_root(workspace)
    root.mkdir(exist_ok=True, parents=True)
    manifest = root / PREP_MANIFEST
    if manifest.exists():
        raise FileExistsError("QC-032 preparation already sealed")
    tasks = [(kind, symbol, start, end) for kind in KINDS for start, end in periods() for symbol in symbols]
    counts = {kind: Counter() for kind in KINDS}
    with httpx.Client(timeout=12, trust_env=False, limits=httpx.Limits(max_connections=workers)) as http:
        public = PublicClient(http, pace=0.025)
        funding_public = PublicClient(http, pace=0.60)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(download_partition, workspace, funding_public if k == "funding" else public,
                                k, s, a, b): k for k, s, a, b in tasks}
            for number, job in enumerate(as_completed(jobs), 1):
                counts[jobs[job]].update(job.result())
                if number % 96 == 0 or number == len(tasks):
                    print(f"QC-032 blind data preparation {number}/{len(tasks)}", flush=True)
    with manifest.open("x", encoding="utf-8") as file:
        json.dump({"start_utc": DATA_START.isoformat(), "end_utc": DATA_END.isoformat(),
                   "symbols": list(symbols), "download_counts": counts}, file, indent=2)
    print("QC-032 blind data preparation sealed", flush=True)


FEATURE_SHIFT = pd.Timedelta(days=730)
FROZEN_FILES = (
    "src/quantcore/analytics/attribution.py",
    "src/quantcore/core/ledger.py",
    "src/quantcore/core/types.py",
    "src/quantcore/data/derivatives_feed.py",
    "src/quantcore/engine/runner.py",
    "src/quantcore/execution/base.py",
    "src/quantcore/execution/simulated.py",
    "src/quantcore/research/live_readiness_1a.py",
    "src/quantcore/research/small_capital_1a.py",
    "src/quantcore/research/strategy2_bakeoff.py",
    "src/quantcore/research/study_s2e_combo.py",
    "src/quantcore/research/validate_1a.py",
    "src/quantcore/research/wave3_oi_basis.py",
    "src/quantcore/research/wave3_oi_fullhist.py",
    "src/quantcore/research/wave3_oi_physical.py",
    "src/quantcore/risk/manager.py",
    "src/quantcore/strategies/_strategy2_weights.py",
    "src/quantcore/strategies/trend_vol_target.py",
    "src/quantcore/strategies/tsmom_cov_vol_target.py",
    "src/quantcore/strategies/tsmom_multispeed.py",
)
PINNED_FROZEN_SHA256 = "86b6abc172dd78300dca29c022d67b4ac6511cf3fd42ce4989a443255ffc92cb"
PREVIOUS_OPENINGS = ("QC-011 1A", "QC-019 S2-D")
PREREG = {
    "g1_return_min_pct": 35, "g1_sharpe_min": 1.0, "g1_max_dd_exclusive_pct": 20,
    "g1_short_price_pnl_exclusive_min": 0.0, "g3_return_min_pct": 35, "g3_sharpe_min": 1.0,
    "g3_max_liquidations": 0, "blend_fast_share": 0.85, "capital_physical_usd": 300,
    "taker_fee_bps_1x": 5, "slippage_bps_1x": 1.14,
}


def fingerprint(workspace, paths=FROZEN_FILES):
    files = {name: hashlib.sha256((workspace / name).read_bytes()).hexdigest() for name in sorted(paths)}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()
    return digest, files


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def one_shot_claim(path, metadata):
    """Exclusive creation blocks concurrent callers and persists even after a crash."""
    with path.open("x", encoding="utf-8") as file:
        json.dump({**metadata, "status": "RUNNING", "started_utc": utc_now()}, file, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def one_shot_finish(path, status):
    initial = json.loads(path.read_text(encoding="utf-8"))
    if initial.get("status") != "RUNNING":
        raise RuntimeError("QC-032 lock was already finalized")
    with path.open("r+", encoding="utf-8") as handle:
        json.dump({**initial, "status": status, "finished_utc": utc_now()}, handle, indent=2)
        handle.write("\n")
        handle.truncate()
        handle.flush()
        os.fsync(handle.fileno())


def verify_not_opened(workspace):
    if any(os.path.lexists(workspace / path) for path in (LOCK_REL, MD_REL, JSON_REL)):
        raise FileExistsError("QC-032 already opened or output already exists")


def translated_features(spot, perp, funding, oi, *, start, end):
    """Translate UTC labels for the frozen bounded calculator, then restore exact timestamps."""
    window_guard(start, end)
    datasets = []
    for kind, frame in zip(KINDS, (spot, perp, funding, oi), strict=True):
        if frame is None:
            datasets.append(None)
            continue
        selected = clean_frame(frame, kind, DATA_START, DATA_END)
        datasets.append(selected.assign(timestamp=selected["timestamp"] - FEATURE_SHIFT))
    # Integer UTC days preserve 4H/8H alignment, time deltas, and every observation.
    features = feature_frame(*datasets, start - FEATURE_SHIFT, end - FEATURE_SHIFT)
    return features.set_axis(features.index + FEATURE_SHIFT)


def read_cache(workspace, symbols):
    manifest = safe_cache_root(workspace) / PREP_MANIFEST
    if manifest.resolve() != manifest:
        raise ValueError("QC-032 manifest escaped its isolated root")
    prepared = json.loads(manifest.read_text(encoding="utf-8"))
    if (prepared.get("symbols") != list(symbols) or prepared.get("start_utc") != DATA_START.isoformat()
            or prepared.get("end_utc") != DATA_END.isoformat()):
        raise ValueError("QC-032 isolated cache manifest does not match the authorized exam")
    result = {k: {} for k in KINDS}
    for kind in KINDS:
        for symbol in symbols:
            frames = [
                part for start, end in periods()
                if (part := read_partition(workspace, kind, symbol, start, end)) is not None
            ]
            result[kind][symbol] = clean_frame(pd.concat(frames, ignore_index=True), kind, DATA_START, DATA_END) if frames else None
    return result, prepared


def data_preflight(frames, symbols):
    """Check only dates and availability, with no trading or metrics before the atomic claim."""
    price_ranges = []
    for symbol in symbols:
        for side in ("spot", "perp"):
            frame = frames[side][symbol]
            if frame is None or frame.empty:
                raise ValueError(f"No {side} candles for {symbol}")
            if EXAM_START not in set(frame["timestamp"]):
                raise ValueError(f"No common starting {side} candle for {symbol}")
            warm = pd.date_range(DATA_START, EXAM_START - BAR, freq=BAR)
            if not warm.isin(frame["timestamp"]).all():
                raise ValueError(f"Required 42-bar price warmup is incomplete for {symbol} {side}")
            price_ranges.append(frame["timestamp"].max())
    last = min(EXAM_END, *price_ranges)
    if last < EXAM_START:
        raise ValueError("No common exam period")
    return last


def read_public_rules(workspace, symbols):
    prior = json.loads((workspace / SPECS_REL).read_text(encoding="utf-8"))
    if prior.get("study") != "QC-031" or set(prior["contract_rules"]) != set(symbols):
        raise ValueError("QC-032 requires the audited QC-031 public BingX specifications")
    rules = prior["contract_rules"]
    for row in rules.values():
        values = [row[k] for k in ("step_size", "min_amt", "min_cost_usd", "taker_fee")]
        if not np.isfinite(values).all() or min(values[:2]) <= 0 or values[2] < 0 or values[3] != 0.0005:
            raise ValueError("BingX specification conflicts with preregistered fee or lot data")
    return rules, prior["contract_rules_captured_utc"]


def source_coverage(frames, features, symbols, start, end):
    grid = pd.date_range(start, end, freq=BAR)
    result = {}
    for symbol in symbols:
        row = {}
        for kind in ("spot", "perp", "funding", "oi"):
            source = frames[kind][symbol]
            if kind == "oi":
                stamps = features[symbol].index[features[symbol]["open_interest"].notna()]
            else:
                stamps = source["timestamp"] if source is not None else []
            expected = grid[grid.hour % 8 == 0] if kind == "funding" else grid
            available = expected.intersection(pd.DatetimeIndex(stamps))
            row[kind] = {"expected": len(expected), "observed": len(available),
                         "first_utc": available[0].isoformat() if len(available) else None,
                         "last_utc": available[-1].isoformat() if len(available) else None,
                         "missing_pct": 100 * (1 - len(available) / len(expected)) if len(expected) else None}
        result[symbol] = row
    return result


def continuous_evaluation(pnl, rates, spec, model, cost, start, end, work):
    is_factor = isinstance(model, DerivativeStrategy)
    updates = {"max_single_asset_weight": 0.25 if is_factor else 0.30,
               "max_gross_exposure": 1.0 if is_factor else 1.20,
               "rebalance_every_n_bars": getattr(model, "rebalance_every_n_bars", 6)}
    if is_factor:
        updates["rebalance_deadband_weight"] = model.deadband
    risk = spec["risk"].model_copy(update=updates)
    result, engine = _run(pnl, rates, spec, cost, start, end, work, strategy=model, risk=risk)
    return attribute_engine_run(result, engine, pnl, rates, spec, cost, start)


def score(results):
    stressed = results["taker_2x"]
    base, blend = (stressed["continuous"][name] for name in (BASE, BLEND))
    physical = stressed["physical_300"][BLEND]
    checks = {
        "G1": {"return_gt_35": blend["return_pct"] > PREREG["g1_return_min_pct"],
               "sharpe_gt_1": blend["sharpe"] > PREREG["g1_sharpe_min"],
               "maxdd_lt_20": blend["max_drawdown_pct"] < PREREG["g1_max_dd_exclusive_pct"],
               "short_price_pnl_positive": blend["short_price_pnl_usd"] > PREREG["g1_short_price_pnl_exclusive_min"]},
        "G2": {"sharpe_at_least_s2d": blend["sharpe"] >= base["sharpe"],
               "maxdd_at_most_s2d": blend["max_drawdown_pct"] <= base["max_drawdown_pct"]},
        "G3": {"return_gt_35": physical["return_pct"] > PREREG["g3_return_min_pct"],
               "sharpe_gt_1": physical["sharpe"] > PREREG["g3_sharpe_min"],
               "audited_wicks_exist": physical["wick"]["audited_position_bars"] > 0,
               "zero_audited_liquidations": physical["wick"]["simulated_liquidation_count"] == PREREG["g3_max_liquidations"]},
    }
    gates = {name: all(rules.values()) for name, rules in checks.items()}
    return {"verdict": "PASS" if all(gates.values()) else "FAIL", "gates": gates, "checks": checks,
            "delta_vs_s2d": {"sharpe": blend["sharpe"] - base["sharpe"],
                             "maxdd_pp": blend["max_drawdown_pct"] - base["max_drawdown_pct"],
                             "return_pp": blend["return_pct"] - base["return_pct"]}}


def evaluate_once(frames, spec, rules, start, end, work):
    if not EXAM_START <= start <= end <= EXAM_END:
        raise ValueError("QC-032 replay outside its exam interval")
    symbols = tuple(spec["symbols"])
    panel, rates, features = {}, {}, {}
    for symbol in symbols:
        spot, perp, funding, oi = (frames[kind][symbol] for kind in KINDS)
        features[symbol] = translated_features(spot, perp, funding, oi, start=DATA_START, end=end)
        panel[symbol] = perp.loc[perp["timestamp"] <= end]
        if funding is not None:
            rates[symbol] = funding.loc[funding["timestamp"].le(end) &
                                        funding["timestamp"].eq(funding["timestamp"].dt.floor("8h"))]
    choices = {symbol: signals(features[symbol]) for symbol in symbols}
    candles = wick_prices(panel)
    nominal = spec["costs"].model_copy(update={"taker_fee": 0.0005, "slippage_bps": COST_BPS,
                                               "cost_multiplier": 1.0, "funding_rate_8h_default": 0.0})
    results, trials = {}, []
    for tier, cost in _costs(nominal).items():
        if tier == "maker_reference":
            continue
        print(f"QC-032 one-shot execution {tier}", flush=True)
        evaluations = {
            name: continuous_evaluation(panel, rates, spec, strategy, cost, start, end, work)
            for name, strategy in (
                (BASE, CovVolTargetTSMOMStrategy()), (CANDIDATE, DerivativeStrategy(CANDIDATE, choices)),
                (BLEND, TracedBlend(choices)),
            )
        }
        continuous = {name: ev.summary(start, end) for name, ev in evaluations.items()}
        physical = {
            name: physical_run(panel, rates, spec, strategy, PREREG["capital_physical_usd"],
                               cost, rules, candles, start, end, work)
            for name, strategy in ((BASE, CovVolTargetTSMOMStrategy()), (BLEND, TracedBlend(choices)))
        }
        s3corr = dependencies(evaluations[BASE], evaluations[CANDIDATE], start, end)
        results[tier] = {"continuous": continuous, "physical_300": physical, "s3b2_vs_s2d_correlation": s3corr}
        for mode, group in (("continuous", continuous), ("physical_300", physical)):
            for name, row in group.items():
                trials.append({"study": "QC-032", "split": "bear_oos_oneshot_qc032", "cost_tier": tier,
                               "mode": mode, "model": name, "start_utc": start.isoformat(),
                               "end_utc": end.isoformat(), "metrics": row})
    return {"results": results, "trial_records": trials, "scorecard": score(results),
            "coverage": source_coverage(frames, features, symbols, start, end)}


def render(report):
    log = report["research_log_entry"]
    grade = report["scorecard"]
    lines = [
        "# QC-032 · BLEND-85-15 熊市单发大考", "",
        f"**{grade['verdict']}** · {report['actual_start_utc']} 至开盘标签 {report['actual_end_utc']}。", "",
        "这个冻结窗口此前已在 QC-011（1A）及 QC-019（S2-D）各开封一次。"
        "本次是第三次开封、第一次评估冻结 BLEND-85-15。策略与参数在开封前锁定。", "",
        f"冻结策略 SHA-256 为 {log['frozen_strategy_sha256']}。",
        "只使用隔离目录的 Binance 4H 现货、永续、资金费与 OI。6 月 1 日起提供 42 根因子预热。"
        "S2-D 仍要求原始 362 根历史，没有更早输入时等待积累。"
        "统一引擎下一根开盘执行，BingX Taker 每边 5 bps 加 1.14 bps，2× 同时翻倍。",
        "缺价格与 OI 不插值；资金费只用真实 8H 网格结算，未知现金流计零并单独计数。", "",
        "## 预注册裁决", "",
        "- G1。2× BLEND 净收益 >35%、Sharpe >1、MaxDD <20%，且空头价格损益为正。",
        "- G2。2× BLEND Sharpe 不低于 S2-D，且 MaxDD 不更深。",
        "- G3。300 USD 2× 物理回放净收益 >35%、Sharpe >1；可核查持仓柱零强平触线。缺持仓 K 线单独列明。", "",
    ]
    lines.extend(_table(["门槛", "通过", "失败子项"], [
        [k, ok, "、".join(rule for rule, passed in grade["checks"][k].items() if not passed)]
        for k, ok in grade["gates"].items()
    ]))
    fields = ("return_pct", "sharpe", "max_drawdown_pct", "short_price_pnl_usd", "long_price_pnl_usd",
              "funding_usd", "execution_cost_usd", "fills")
    lines.extend(["", "## 常规同窗对照", ""])
    lines.extend(_table(["成本", "策略", "累计 %", "Sharpe", "MaxDD %", "空头 USD", "多头 USD", "资金费 USD", "成本 USD", "成交"], [
        [tier, name, *(row[f] for f in fields)]
        for tier, cases in report["results"].items() for name, row in cases["continuous"].items()
    ]))
    lines.extend(["", "## S3-B2 与 S2-D 相关性", ""])
    lines.extend(_table(["成本", "4H", "日", "S2-D 回撤≥5% 的 4H"], [
        [tier, row["bar_4h_corr"], row["daily_corr"], row["base_drawdown_5pct_bar_corr"]]
        for tier, cases in report["results"].items() for row in [cases["s3b2_vs_s2d_correlation"]]
    ]))
    lines.extend(["", "## 300 USD 物理与插针对照", ""])
    lines.extend(_table(["成本", "策略", "累计 %", "Sharpe", "MaxDD %", "跳单 %", "成交", "盘中回撤 %",
                         "最低保证金 %", "触线根", "缺持仓柱"], [
        [tier, name, row["return_pct"], row["sharpe"], row["max_drawdown_pct"], row["skip_pct"],
         row["fill_count"], w["worst_intraday_dd_pct"],
         100 * w["min_margin_ratio"] if w["min_margin_ratio"] is not None else None,
         w["simulated_liquidation_count"], w["missing_position_bars"]]
        for tier, cases in report["results"].items() for name, row in cases["physical_300"].items()
        for w in [row["wick"]]
    ]))
    lines.extend(["", "BingX 规格复用 QC-031 的公开 Top-12 记录，沿用 mode_a、向下取整和 2% 维持率验算。", "",
                  "## 可得数据", ""])
    lines.extend(_table(["币", "现货缺失 %", "永续缺失 %", "8H 费率缺失 %", "4H OI 缺失 %"], [
        [s, *(row[k]["missing_pct"] for k in KINDS)] for s, row in report["coverage"].items()
    ]))
    lines.extend(["", "JSON 含逐币起止、执行结果和 research_log_entry。单发锁禁止重新评估。", ""])
    return "\n".join(lines)


def run_exam(workspace, spec):
    verify_not_opened(workspace)
    digest, files = fingerprint(workspace)
    if digest != PINNED_FROZEN_SHA256:
        raise ValueError("QC-032 frozen strategy dependency fingerprint changed")
    symbols = tuple(spec["symbols"])
    rules, capture = read_public_rules(workspace, symbols)
    frames, preparation = read_cache(workspace, symbols)
    end = data_preflight(frames, symbols)
    rules_sha = hashlib.sha256(json.dumps(rules, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()
    manifest_sha = hashlib.sha256((safe_cache_root(workspace) / PREP_MANIFEST).read_bytes()).hexdigest()
    meta = {"study": "QC-032", "frozen_strategy_sha256": digest, "strategy_files": files,
            "public_contract_rules_sha256": rules_sha, "prepared_cache_manifest_sha256": manifest_sha,
            "base_risk_config": spec["risk"].model_dump(mode="json"),
            "evaluation_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "requested_start_utc": EXAM_START.isoformat(), "requested_end_utc": EXAM_END.isoformat(),
            "actual_start_utc": EXAM_START.isoformat(), "actual_end_utc": end.isoformat(),
            "previous_openings": list(PREVIOUS_OPENINGS), "opening_number": 3,
            "first_blend8515_evaluation": True, "preregistered_gates": PREREG}
    lock = workspace / LOCK_REL
    one_shot_claim(lock, meta)
    try:
        with TemporaryDirectory() as work:
            facts = evaluate_once(frames, spec, rules, EXAM_START, end, Path(work))
    except BaseException:
        one_shot_finish(lock, "ERROR_LOCKED")
        raise
    one_shot_finish(lock, "COMPLETE")
    locked = json.loads(lock.read_text(encoding="utf-8"))
    report = {
        **facts, "study": "QC-032", "actual_start_utc": EXAM_START.isoformat(), "actual_end_utc": end.isoformat(),
        "requested_open_start_utc": EXAM_START.isoformat(), "requested_open_end_utc": EXAM_END.isoformat(),
        "contract_rules_qc031_captured_utc": capture, "preparation": preparation,
        "research_log_entry": {**locked, "verdict": facts["scorecard"]["verdict"]},
    }
    for path, text in (
        (workspace / JSON_REL, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
        (workspace / MD_REL, render(report)),
    ):
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)
    print("QC-032 one-shot COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-data", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    workspace = Path.cwd()
    try:
        verify_not_opened(workspace)
    except FileExistsError as exc:
        parser.error(str(exc))
    spec = frozen_specs(workspace / "configs/universe.yaml")[0]["tsmom_multispeed"]
    if args.prepare_data:
        prepare_cache(workspace, spec["symbols"], args.workers)
        return
    if args.preflight:
        digest, _ = fingerprint(workspace)
        if digest != PINNED_FROZEN_SHA256:
            raise ValueError("QC-032 frozen strategy dependency fingerprint changed")
        rules, _ = read_public_rules(workspace, spec["symbols"])
        frames, manifest = read_cache(workspace, spec["symbols"])
        end = data_preflight(frames, spec["symbols"])
        print(json.dumps({"frozen_strategy_sha256": digest, "last_common_open_utc": end.isoformat(),
                          "rules": len(rules), "archive_counts": manifest["download_counts"],
                          "source_rows": {kind: {s: len(rows) if rows is not None else 0
                                                 for s, rows in sources.items()}
                                          for kind, sources in frames.items()}}, ensure_ascii=False))
        return
    run_exam(workspace, spec)


if __name__ == "__main__":
    main()
