"""Read-only S2-D live leg attribution from the SQLite ledger and local 4H candles."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass
from decimal import Decimal
import json
import math
from pathlib import Path
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

import httpx
import pandas as pd

from quantcore.analytics.metrics import configuration_hash
from quantcore.data.store import ParquetStore
from quantcore.research.tier_comparison import S2D_TIER, build_paper_tier_specs, tier_configuration


RUN = "live_canary_tsmom_cov_vol_target"
START = pd.Timestamp("2026-12-04T00:00:00Z")
BAR = pd.Timedelta(hours=4)
COINS = "BTC ETH SOL BNB XRP DOGE ADA AVAX LINK SUI LTC TRX".split()
SYMBOLS = tuple(f"{coin}/USDT:USDT" for coin in COINS)
FINGERPRINT = "ea1432c6ce4d22cb86de11cec5b9f1814287af03f1449554f42caf5ece4d9816"
FLOOR = Decimal("7")
BUFFER = Decimal("1.10")
CAP = 350.
CONTRACTS = "https://open-api.bingx.com/openApi/swap/v2/quote/contracts"
EPS = 1e-12


@dataclass(frozen=True)
class Lot:
    step: Decimal
    minimum_quantity: Decimal
    minimum_cost: Decimal


def plan():
    spot = [s.split(":")[0] for s in SYMBOLS]
    spec = next(row for row in build_paper_tier_specs(spot[:4], spot, list(SYMBOLS)) if row["id"] == S2D_TIER)
    if configuration_hash(tier_configuration(spec)) != FINGERPRINT:
        raise ValueError("Frozen S2-D fingerprint mismatch")
    return spec["strategy"], spec["risk"]


def input_path(path):
    resolved = path.resolve()
    for candidate in (path, resolved):
        names = {p.casefold() for p in candidate.parts}
        if (any(p == ".env" or p.startswith(".env.") for p in names)
                or names & {"experiments", "notes", "董事会函"}
                or any(p.startswith("qc-064_") for p in names)):
            raise ValueError("Path outside audit input scope")
    return resolved


@contextmanager
def readonly_ledger(path):
    """Pin a stable private copy of DB+WAL so SQLite cannot write source sidecars."""
    path = input_path(path)
    if path.suffix.casefold() not in {".db", ".sqlite", ".sqlite3"}:
        raise ValueError("Expected SQLite input path")
    wal = path.with_name(path.name + "-wal")
    journal = path.with_name(path.name + "-journal")

    def identity(file):
        if input_path(file) != file:
            raise ValueError("SQLite source sidecars must be regular files")
        try:
            stat = file.stat()
        except FileNotFoundError:
            return None
        if not file.is_file():
            raise ValueError("SQLite source paths must be regular files")
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    with TemporaryDirectory(prefix="qc066-ledger-") as work:
        copy = Path(work) / "ledger.db"
        copy_wal = copy.with_name(copy.name + "-wal")
        for _ in range(3):
            before = tuple(identity(f) for f in (path, wal, journal))
            if before[0] is None:
                raise FileNotFoundError("Live SQLite ledger is absent")
            if before[2] is not None:
                continue
            try:
                shutil.copyfile(path, copy)
                if before[1] is not None:
                    shutil.copyfile(wal, copy_wal)
                else:
                    copy_wal.unlink(missing_ok=True)
            except FileNotFoundError:
                continue
            if before == tuple(identity(f) for f in (path, wal, journal)):
                break
        else:
            raise OSError("Live ledger changed while acquiring the snapshot")
        with closing(sqlite3.connect(copy.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            yield db


def read_ledger(path):
    with readonly_ledger(path) as db:
        rows = list(db.execute(
            """SELECT b.bar_ts, s.equity_usd, s.halted, s.positions_json, s.weights_json
               FROM processed_bars b LEFT JOIN snapshots s ON s.id=(
                   SELECT MAX(id) FROM snapshots WHERE run_id=b.run_id AND timestamp=b.bar_ts
               ) WHERE b.run_id=? ORDER BY b.bar_ts""", (RUN,),
        ))
        orders = list(db.execute(
            """SELECT o.timestamp, o.symbol, o.side, o.qty, o.decision_price, o.status,
                      o.venue_order_id, o.reason, f.qty AS filled_qty, f.fill_price, f.fee_usd,
                      f.reason AS fill_reason
               FROM orders o LEFT JOIN fills f ON f.client_order_id=o.client_order_id
               WHERE o.run_id=? ORDER BY o.timestamp, o.rowid""", (RUN,),
        ))
        state = db.execute("SELECT risk_json FROM engine_state WHERE run_id=?", (RUN,)).fetchone()
        risk = json.loads(state[0]) if state else {}
    return rows, orders, risk


def read_candles(root, first, last, warmup):
    store = ParquetStore(input_path(root))
    since = (first - (warmup - 1) * BAR).to_pydatetime()
    histories = {}
    missing = []
    for symbol in SYMBOLS:
        path = input_path(store.ohlcv_path("bingx", symbol, "4h"))
        if not path.is_file():
            missing.append(symbol)
            continue
        frame = pd.read_parquet(path, columns=["timestamp", "close"], filters=[
            ("timestamp", ">=", since), ("timestamp", "<=", last.to_pydatetime()),
        ])
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        if frame["timestamp"].duplicated().any():
            raise ValueError(f"Duplicate 4H cache bars for {symbol}")
        histories[symbol] = frame.set_index("timestamp").sort_index()
    return histories, missing


def lots_from(payload):
    if isinstance(payload, dict):
        if str(payload.get("code")) != "0":
            raise ValueError("BingX contract catalogue returned an error")
        payload = payload["data"]
    if not isinstance(payload, list):
        raise ValueError("Expected BingX public contract rows")
    symbols = dict(zip((f"{c}-USDT" for c in COINS), SYMBOLS, strict=True))
    lots = {}
    for row in payload:
        symbol = symbols.get(row.get("symbol"))
        if symbol is None:
            continue
        contract = Decimal(str(row.get("contractSize") or 1))
        step = Decimal(str(row["stepSize"])) if row.get("stepSize") else Decimal(1).scaleb(
            -int(row["quantityPrecision"])
        )
        minimum = Decimal(str(row["tradeMinQuantity"]))
        cost = Decimal(str(row["tradeMinUSDT"]))
        if (not all(n.is_finite() for n in (step, contract, minimum, cost))
                or min(step, contract) <= 0 or min(minimum, cost) < 0):
            raise ValueError(f"Invalid order rules for {symbol}")
        lots[symbol] = Lot(step * contract, minimum * contract, cost)
    return lots


def snapshot_context(row, orders):
    if row["equity_usd"] is None:
        return {}, {}, None
    post_equity = float(row["equity_usd"])
    positions = json.loads(row["positions_json"])
    weights = json.loads(row["weights_json"])
    marks = {s: weights[s] * post_equity / qty for s, qty in positions.items()
             if abs(qty) > EPS and s in weights}
    before = positions.copy()
    changes = []
    for order in orders:
        symbol = order["symbol"]
        marks.setdefault(symbol, order["decision_price"])
        if order["filled_qty"] is not None:
            qty = math.copysign(order["filled_qty"], 1 if order["side"] == "buy" else -1)
            before[symbol] = before.get(symbol, 0.) - qty
            changes.append(qty * (marks[symbol] - order["fill_price"]) - order["fee_usd"])
    equity = post_equity - math.fsum(changes)
    return before, marks, equity if math.isfinite(equity) and equity > 0 else None


def risk_targets(raw, equity, risk):
    # Live scales targets and the three ceilings together when the $350 cap is active.
    scale = min(1., CAP / equity)
    limit = risk.max_single_asset_weight
    weights = {s: max(-limit, min(limit, raw[s])) for s in SYMBOLS}
    gross, net = sum(abs(w) for w in weights.values()), abs(sum(weights.values()))
    if gross > risk.max_gross_exposure:
        scale *= risk.max_gross_exposure / gross
        net *= risk.max_gross_exposure / gross
    if net > risk.max_net_exposure:
        scale *= risk.max_net_exposure / net
    return {s: w * scale for s, w in weights.items()}


def gate(target, current, equity, mark, held, lot, deadband):
    """The risk-layer deadband precedes venue minima and downward amount precision."""
    minimum = float(FLOOR)
    if lot is not None and mark is not None:
        price = Decimal(str(mark))
        minimum = float(max(FLOOR, max(lot.minimum_cost, lot.minimum_quantity * price) * BUFFER))
    else:
        price = None
    if target is None or current is None or equity is None:
        return "inputs_unverified", minimum, None
    signed_delta = target - current
    notional = abs(signed_delta * equity)
    exit_leg = abs(target) < 1e-9 and abs(current) > 1e-9
    amount = notional / mark if mark else None
    rounded = (float((Decimal(str(amount)) // lot.step) * lot.step)
               if amount is not None and lot is not None else None)
    if notional <= EPS or (abs(signed_delta) < deadband and not exit_leg):
        return "below_deadband_6pct", minimum, rounded
    if notional < minimum and not (exit_leg and notional >= 1.):
        return "below_min_notional", minimum, rounded
    if rounded is None:
        return "venue_rules_unverified", minimum, None
    if rounded == 0:
        return "rounded_to_zero", minimum, rounded
    reducing = signed_delta * held < 0 and amount <= abs(held) + EPS
    if not reducing and (Decimal(str(rounded)) < lot.minimum_quantity
                         or Decimal(str(rounded)) * price < Decimal(str(minimum))):
        return "below_min_notional", minimum, rounded
    return "no_recorded_order", minimum, rounded


def causal_targets(strategy, histories, stamp):
    expected = pd.date_range(end=stamp, periods=strategy.backtest_history_bars, freq=BAR)
    windows = {}
    for s, frame in histories.items():
        window = frame.loc[expected[0]:stamp]
        if window.index.equals(expected) and all(math.isfinite(v) and v > 0 for v in window["close"]):
            windows[s] = window
    return strategy.compute_targets(windows, stamp) if len(windows) == len(SYMBOLS) else None


def audit(rows, orders, state, histories, lots, rules_source, strategy, risk):
    grouped = defaultdict(list)
    for order in orders:
        grouped[pd.Timestamp(order["timestamp"]).tz_convert("UTC")].append(order)
    # Live evaluates the cold, empty first bar only after it has a pending target.
    # A recovered journal or incomplete history can invalidate an inferred cadence.
    count = state.get("bar_counter")
    lead = len(rows) - count if type(count) is int else None
    if lead not in (0, 1) or any(row["halted"] != 0 for row in rows):
        lead = None
    result = []
    for i, row in enumerate(rows):
        stamp = pd.Timestamp(row["bar_ts"]).tz_convert("UTC")
        if stamp < START:
            continue
        records = grouped[stamp]
        before, marks, equity = snapshot_context(row, records)
        raw = causal_targets(strategy, histories, stamp)
        targets = risk_targets(raw, equity, risk) if raw is not None and equity is not None else {}
        rebalance = (i >= lead and (i - lead) % risk.rebalance_every_n_bars == 0) if lead is not None else None
        by_symbol = defaultdict(list)
        for record in records:
            by_symbol[record["symbol"]].append(record)
        for symbol in SYMBOLS:
            mark, market_source = marks.get(symbol), "ledger"
            frame = histories.get(symbol)
            if mark is None and frame is not None and stamp in frame.index:
                close = float(frame.at[stamp, "close"])
                if math.isfinite(close) and close > 0:
                    mark, market_source = close, "cached_4h_close_proxy"
            if mark is None:
                market_source = None
            held = before.get(symbol, 0.) if equity is not None else None
            current = (0. if abs(held) <= EPS else held * mark / equity if mark is not None else None
                       ) if held is not None else None
            target = targets.get(symbol)
            delta = abs(target - current) if target is not None and current is not None else None
            lot = lots.get(symbol)
            model, minimum, quantity = gate(target, current, equity, mark, held, lot, risk.rebalance_deadband_weight)
            notes = by_symbol[symbol]
            statuses = sorted({str(n["status"]).lower() for n in notes})
            confirmed = any(n["filled_qty"] is not None or n["venue_order_id"]
                            or str(n["status"]).lower() == "canceled" for n in notes)
            ordered = True if confirmed else None if notes else False
            if confirmed:
                reason = "ordered"
            elif notes:
                reason = "submission_unverified"
            elif rebalance is False:
                reason = "non_rebalance_bar"
            elif rebalance is None:
                reason = "cadence_unverified"
            else:
                reason = model
            result.append({
                "bar_open_utc": stamp.isoformat(), "symbol": symbol, "rebalance": rebalance,
                "strategy_weight": raw.get(symbol) if raw is not None else None,
                "target_weight": target, "current_weight": current, "abs_delta": delta,
                "at_or_above_deadband_6pct": delta >= risk.rebalance_deadband_weight if delta is not None else None,
                "current_weight_source": ("zero_holding" if current == 0 else market_source) if current is not None else None,
                "decision_mark": mark, "decision_mark_source": market_source,
                "minimum_notional_usd": minimum, "minimum_is_lower_bound": lot is None or mark is None,
                "step_qty": float(lot.step) if lot is not None else None, "estimated_rounded_qty": quantity,
                "rules_source": rules_source if lot is not None else None,
                "ordered": ordered, "reason": reason, "model_gate": model, "ledger_order_statuses": statuses,
                "ledger_order_qty": [n["qty"] for n in notes],
                "filled_qty": math.fsum(n["filled_qty"] for n in notes if n["filled_qty"] is not None),
            })
    return result


def render(result):
    print("S2-D 实盘 12 币逐腿核对（UTC K 线开盘时间）")
    print("UTC                币     目标%   当前%   |差|pp  动态下限  估算截整     下单   归因")
    for row in result["legs"]:
        def pct(k):
            value = row[k]
            return f"{100 * value:6.2f}" if value is not None else "     —"

        qty = row["estimated_rounded_qty"]
        sized = f"{qty:.8g}" if qty is not None else "—"
        minimum = f"{'≥' if row['minimum_is_lower_bound'] else ''}{row['minimum_notional_usd']:.2f}"
        ordered = {True: "是", False: "否", None: "待证"}[row["ordered"]]
        print(f"{row['bar_open_utc'][:16]:18} {row['symbol'].split('/')[0]:4}  "
              f"{pct('target_weight')}  {pct('current_weight')}  {pct('abs_delta')}  "
              f"{minimum:>8}  {sized:>10}   {ordered:4}  {row['reason']}")
    if not result["legs"]:
        print("没有符合起始日期的已处理实盘柱。")
    for note in result["notes"]:
        print(f"· {note}")


def self_check():
    _, risk = plan()
    lot = Lot(Decimal(".05"), Decimal(".05"), Decimal("5"))
    for target, equity, price, expected in (
        (.05, 300., 200., "below_deadband_6pct"),
        (.06, 100., 200., "below_min_notional"),
        (.06, 300., 500., "below_min_notional"),
        (.09, 300., 600., "rounded_to_zero"),
        (.10, 300., 100., "no_recorded_order"),
    ):
        # A sufficiently small lot minimum exercises post-step rounding separately.
        active = Lot(lot.step, Decimal("0"), lot.minimum_cost) if expected == "rounded_to_zero" else lot
        if gate(target, 0., equity, price, 0., active, risk.rebalance_deadband_weight)[0] != expected:
            raise RuntimeError(f"Unexpected self-check gate for {expected}")
    print("QC-066a self-check PASS")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-db", type=Path, default=Path("data/quantcore_live_s2d.db"))
    parser.add_argument("--market-dir", type=Path, default=Path("data"), help="ParquetStore root containing ohlcv/")
    rules = parser.add_mutually_exclusive_group()
    rules.add_argument("--rules-json", type=Path, help="Local copy of the public BingX contracts response")
    rules.add_argument("--current-rules", action="store_true", help="GET today's public metadata as an estimate")
    parser.add_argument("--json", action="store_true", help="Emit JSON to stdout")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.self_check:
        self_check()
        return 0
    try:
        strategy, risk = plan()
        rows, orders, state = read_ledger(args.live_db)
        stamps = [pd.Timestamp(row["bar_ts"]).tz_convert("UTC") for row in rows]
        stamps = [stamp for stamp in stamps if stamp >= START]
        histories, missing = (read_candles(args.market_dir, min(stamps), max(stamps), strategy.backtest_history_bars)
                              if stamps else ({}, []))
        source, lots = None, {}
        if args.rules_json:
            source = "supplied_public_contract_snapshot"
            lots = lots_from(json.loads(input_path(args.rules_json).read_text(encoding="utf-8")))
        elif args.current_rules and stamps:
            source = "current_public_rules_estimate"
            with httpx.Client(timeout=8., trust_env=False, follow_redirects=False) as client:
                response = client.get(CONTRACTS)
                response.raise_for_status()
                lots = lots_from(response.json())
        legs = audit(rows, orders, state, histories, lots, source, strategy, risk)
        result = {"run_id": RUN, "first_allowed_bar_utc": START.isoformat(), "legs": legs, "notes": [
            "历史逐腿报价、合约规则与风控逐柱计数并非全部落库。估算字段、未证实提交和无法归因的腿均单独标注。",
            "根据成交与同柱快照倒推下单前净值和仓位。缺实时参考价时，以缓存 4H 收盘价估算订单门槛。",
            "未提供合约规则时最小名义额仅展示 $7 下界，截整量留空。当前合约规则属于估算。",
            *(["缺少行情文件：" + ", ".join(missing)] if missing else []),
        ]}
        if args.json:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        else:
            render(result)
    except (OSError, sqlite3.Error, ValueError, ArithmeticError, KeyError, TypeError, httpx.HTTPError) as exc:
        parser.exit(1, f"QC-066a audit: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
