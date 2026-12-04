"""Quarter-hour BingX public-market alerts for existing QuantCore positions."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

import httpx

from quantcore.analytics.live_decay_monitor import BAR, CANARY, PAPER, number, readonly_ledger, snapshots, stamp

ASSETS = ("BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "LINK", "SUI", "LTC", "TRX")
HOST = "https://open-api.bingx.com"
DEFAULT_PAPER = Path("data/quantcore_paper.db")
COOLDOWN = timedelta(hours=1)
QUOTE_AGE = timedelta(minutes=2)
CLOCK_SKEW = timedelta(seconds=30)
EPS = 1e-12
LEVEL = {"OK": 0, "DATA_UNAVAILABLE": 0, "WARN": 1, "CRITICAL": 2}


@dataclass(frozen=True)
class Quote:
    price: float | None = None
    hour_open: float | None = None
    mark: float | None = None
    index: float | None = None


@dataclass(frozen=True)
class Account:
    name: str
    close: datetime
    equity: float
    cash: float
    positions: dict[str, float]
    live: bool = False


@dataclass(frozen=True)
class Finding:
    level: str
    kind: str
    detail: str


def _positive(value):
    price = number(value)
    if price <= 0:
        raise ValueError("Nonpositive price")
    return price


def _market_time(value):
    return datetime.fromtimestamp(number(value) / 1000, tz=timezone.utc)


def _recent(value, now):
    return -CLOCK_SKEW <= now - _market_time(value) <= QUOTE_AGE


def _api(client, endpoint, params=None, *, now=None):
    response = client.get(endpoint, params=params)
    response.raise_for_status()
    if now is not None:
        # Premium-index updateTime follows funding. Check HTTP response freshness instead.
        delay = int(response.headers.get("Age", "0"))
        received = stamp(parsedate_to_datetime(response.headers["Date"]))
        elapsed = now - received
        if delay < 0 or elapsed < -CLOCK_SKEW or max(elapsed, timedelta(seconds=delay)) > QUOTE_AGE:
            raise ValueError("Stale public market response")
    payload = response.json()
    if not isinstance(payload, dict) or payload.get("code") != 0:
        raise ValueError("BingX public feed error")
    return payload["data"]


FEED_ERRORS = (httpx.HTTPError, ValueError, TypeError, KeyError, OSError, OverflowError)


def _market_rows(client, endpoint, *, now=None):
    try:
        data = _api(client, endpoint, now=now)
        if not isinstance(data, list):
            raise ValueError("Expected public quote list")
        return {r.get("symbol"): r for r in data if isinstance(r, dict) and isinstance(r.get("symbol"), str)}
    except FEED_ERRORS:
        return {}


def _hour_open(client, symbol, anchor):
    start = int(anchor.timestamp() * 1000)
    try:
        rows = _api(client, "/openApi/swap/v3/quote/klines", {
            "symbol": symbol, "interval": "1m", "startTime": start, "endTime": start + 59999, "limit": 1,
        })
        for row in rows:
            if _market_time(row["time"]) == anchor:
                return _positive(row["open"])
    except FEED_ERRORS:
        pass
    return None


def collect_quotes(now, *, held_assets=(), transport=None):
    """Use only the public 1m open, latest trade and mark/index feeds."""
    anchor = now.replace(second=0, microsecond=0) - timedelta(hours=1)

    assets = tuple(dict.fromkeys((*ASSETS, *sorted(held_assets))))

    def market_quote(asset):
        symbol = f"{asset}-USDT"
        price = mark = index = None
        try:
            row = tickers.get(symbol, {})
            if _recent(row["time"], now):
                price = _positive(row["price"])
        except FEED_ERRORS:
            pass
        try:
            row = marks.get(symbol, {})
            mark, index = _positive(row["markPrice"]), _positive(row["indexPrice"])
        except FEED_ERRORS:
            pass
        hour_open = _hour_open(client, symbol, anchor) if asset in ASSETS else None
        return Quote(price, hour_open, mark, index)

    with httpx.Client(base_url=HOST, timeout=5, trust_env=False, transport=transport) as client:
        with ThreadPoolExecutor(max_workers=4) as pool:
            ticker_task = pool.submit(_market_rows, client, "/openApi/swap/v2/quote/price")
            marks = _market_rows(client, "/openApi/swap/v2/quote/premiumIndex", now=now)
            tickers = ticker_task.result()
            return dict(zip(assets, pool.map(market_quote, assets), strict=True))


def _position_asset(symbol):
    base = symbol.removesuffix("/USDT:USDT").removesuffix("/USDT").removesuffix("-USDT")
    return base


def load_accounts(workspace, paper_db=None):
    folder = workspace / "data"
    sources = [(paper_db or workspace / DEFAULT_PAPER, "Paper", list(PAPER), False)]
    sources += [(folder / db, "Canary", [tier], True) for tier, db in CANARY.items()]
    accounts, issues = [], []
    for path, group, tiers, live in sources:
        try:
            with readonly_ledger(path) as conn:
                for tier in tiers:
                    name = f"{group} {tier}"
                    run_id = f"{'live_canary' if live else 'paper'}_{PAPER[tier]}"
                    try:
                        rows = snapshots(conn, run_id, positions=True)
                        if not rows:
                            if not live:
                                issues.append(f"{name} 无持仓快照")
                            continue
                        close = next(reversed(rows))
                        row = rows[close]
                        parsed = json.loads(row["positions_json"])
                        if not isinstance(parsed, dict):
                            raise ValueError("Expected position mapping")
                        positions = {symbol: qty for symbol, raw in parsed.items() if (qty := number(raw)) != 0}
                        accounts.append(Account(name, close, _positive(row["equity_usd"]),
                                                number(row["cash_usd"]), positions, live))
                    except (sqlite3.Error, ValueError, TypeError, OverflowError):
                        issues.append(f"{name} 持仓快照无效")
        except FileNotFoundError:
            if not live:
                issues.append("Paper 账本缺失")
        except (OSError, sqlite3.Error, ValueError):
            issues.append(f"{group} {'/'.join(tiers)} 账本读取失败")
    return accounts, issues


def _threshold(magnitude, warning, critical):
    if magnitude >= critical - EPS:
        return "CRITICAL"
    return "WARN" if magnitude >= warning - EPS else None


def evaluate(quotes, accounts, now, issues=()):
    findings = []
    issues = list(issues)
    moves = {
        asset: quotes[asset].price / quotes[asset].hour_open - 1
        for asset in ASSETS if asset in quotes and quotes[asset].price and quotes[asset].hour_open
    }
    missing = [asset for asset in ASSETS if asset not in moves]
    if missing:
        issues.append(f"1H 行情缺失：{'、'.join(missing)}")
    for sign, direction in ((1, "上涨"), (-1, "下跌")):
        cohort = [asset for asset, change in moves.items() if sign * change > .03 + EPS]
        if len(cohort) >= 10:
            findings.append(Finding("WARN", "market_sync", f"{len(cohort)}/12 币 1H 同步{direction}逾 3%"))

    for book in accounts:
        age = now - book.close
        if age < timedelta(0) or age > BAR + timedelta(minutes=15):
            issues.append(f"{book.name} 快照超出盘中监控窗口")
            continue
        prices = {}
        for symbol, qty in book.positions.items():
            asset = _position_asset(symbol)
            change = moves.get(asset)
            if change is not None and qty * change < 0:
                thresholds = (.045, .075) if asset in ("BTC", "ETH") else (.06, .10)
                if level := _threshold(abs(change), *thresholds):
                    findings.append(Finding(level, "held_move", f"{book.name} {asset} 不利 1H {change:+.2%}"))
            quote = quotes.get(asset, Quote())
            if quote.price is not None:
                prices[symbol] = quote.price
            if quote.mark is None or quote.index is None:
                issues.append(f"{book.name} 持仓缺少有效标记价/指数价")
            else:
                deviation = abs(quote.mark / quote.index - 1)
                if level := _threshold(deviation, .015, .03):
                    findings.append(Finding(level, "mark_index", f"{book.name} {asset} 标记价偏离 {deviation:.2%}"))
        if book.live:
            if age > BAR or len(prices) != len(book.positions):
                issues.append(f"{book.name} 无法完整估算盘中净值")
            else:
                estimate = book.cash + sum(qty * prices[symbol] for symbol, qty in book.positions.items())
                loss = 1 - estimate / book.equity
                if level := _threshold(loss, .05, .08):
                    findings.append(Finding(level, "canary_drawdown", f"{book.name} 较 4H 净值额外回撤 {loss:.2%}"))

    findings.sort(key=lambda finding: LEVEL[finding.level], reverse=True)
    level = findings[0].level if findings else ("DATA_UNAVAILABLE" if issues else "OK")
    return {"level": level, "findings": [asdict(item) for item in findings], "issues": list(dict.fromkeys(issues))}


def _load_state(path):
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}, "OK"
    sent = state["last_sent"]
    previous = state["previous"]
    if previous not in LEVEL or any(level not in ("WARN", "CRITICAL") for level in sent):
        raise ValueError("Invalid watchdog state")
    return {level: stamp(at) for level, at in sent.items()}, previous


def _save_state(path, last_sent, previous):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"last_sent": {level: at.isoformat() for level, at in last_sent.items()}, "previous": previous}
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _arm(path):
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return "already_present"
    os.close(descriptor)
    return "armed"


def _telegram(message):
    from quantcore.ops.alerts import send_telegram_message

    return send_telegram_message(message, env_path=None)


def run_once(quotes, accounts, now, *, workspace, state, notify=False,
             auto_arm_kill_switch=False, sender=_telegram, issues=()):
    result = evaluate(quotes, accounts, now, issues)
    level = result["level"]
    result.update(as_of=now.isoformat(), notification="disabled", kill_switch="untouched")
    if auto_arm_kill_switch and level == "CRITICAL":
        try:
            result["kill_switch"] = _arm(workspace / "KILL_SWITCH")
        except OSError:
            result["kill_switch"] = "failed"
    if not notify:
        return result

    try:
        sent, previous = _load_state(state)
        if any(at > now for at in sent.values()):
            raise ValueError("Future watchdog alert state")
        last = sent.get(level)
        escalation = previous == "WARN" and level == "CRITICAL"
        if level in ("WARN", "CRITICAL"):
            if last is None or now - last >= COOLDOWN or escalation:
                details = [item["detail"] for item in result["findings"]]
                if result["issues"]:
                    details.append("数据覆盖不完整，详见卫士日志。")
                message = "\n".join([f"盘中风控 {level} · {now:%Y-%m-%d %H:%M} UTC", *details])
                if sender(message[:3900]).get("sent") is True:
                    sent[level] = now
                    result["notification"] = "sent"
                else:
                    result["notification"] = "failed"
                    return result
            else:
                result["notification"] = "cooldown"
        else:
            result["notification"] = "not_needed"
        if previous != level or result["notification"] == "sent":
            _save_state(state, sent, level)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        result["issues"].append("告警状态读取或保存失败")
        if result["notification"] != "sent":
            result["notification"] = "state_error"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="QuantCore 盘中风险检测")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--paper-db", type=Path)
    parser.add_argument("--state", type=Path)
    notifications = parser.add_mutually_exclusive_group()
    notifications.add_argument("--notify", action="store_true")
    notifications.add_argument("--no-notify", action="store_false", dest="notify")
    parser.set_defaults(notify=False)
    parser.add_argument("--auto-arm-kill-switch", action="store_true")
    args = parser.parse_args(argv)
    accounts, issues = load_accounts(args.workspace, args.paper_db)
    now = datetime.now(timezone.utc)
    held_assets = {_position_asset(symbol) for account in accounts for symbol in account.positions}
    result = run_once(collect_quotes(now, held_assets=held_assets), accounts, now,
                      workspace=args.workspace, state=args.state or args.workspace / "data/watchdog_state.json",
                      notify=args.notify, auto_arm_kill_switch=args.auto_arm_kill_switch, issues=issues)
    print(json.dumps(result, ensure_ascii=False))
    return 2 if (result["level"] == "DATA_UNAVAILABLE" or result["issues"]
                 or result["notification"] in ("failed", "state_error") or result["kill_switch"] == "failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
