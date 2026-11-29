"""Telegram notifications for paper operations."""

import logging
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import get_ident
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from quantcore.ops.live_runner import load_dotenv_file


PAPER_TIER_LABELS = {
    "tier3a_balanced_ls_swap": "【主策略｜1.2x 多空永续】",
    "tier1_conservative_top4_spot": "【对照｜Top-4 纯现货】",
    "tsmom_multispeed": "【新候选 1A｜多速趋势永续】",
}


def send_telegram_message(text: str, env_path: Path = Path(".env")) -> dict[str, Any]:
    try:
        values = load_dotenv_file(env_path)
    except (OSError, ValueError) as exc:
        return {"sent": False, "error_type": type(exc).__name__}
    token = os.environ.get("TELEGRAM_BOT_TOKEN", values.get("TELEGRAM_BOT_TOKEN", "")).strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", values.get("TELEGRAM_CHAT_ID", "")).strip()
    if not token or not chat_id:
        return {"sent": False, "reason": "not_configured"}

    # HTTPX logs complete URLs and HTTP Core traces may include response details.
    # Mute this synchronous request's library logs without affecting other threads.
    loggers = [logging.getLogger(name) for name in ("httpx", "httpcore.connection", "httpcore.http11")]
    sender_thread = get_ident()

    def suppress_request_logs(record: logging.LogRecord) -> bool:
        return record.thread != sender_thread

    for logger in loggers:
        logger.addFilter(suppress_request_logs)
    try:
        response = httpx.post(
            f"https://api.telegram.org/bot{quote(token, safe=':')}/sendMessage",
            json={"chat_id": chat_id, "text": text},
            timeout=10.0,
            follow_redirects=False,
            trust_env=False,
        )
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError:
            return {"sent": False, "error_type": "InvalidResponse", "status_code": response.status_code}
        if not isinstance(payload, dict) or payload.get("ok") is not True:
            return {"sent": False, "error_type": "TelegramAPIError", "status_code": response.status_code}
    except httpx.HTTPStatusError as exc:
        return {"sent": False, "error_type": type(exc).__name__, "status_code": exc.response.status_code}
    except (httpx.RequestError, httpx.InvalidURL) as exc:
        return {"sent": False, "error_type": type(exc).__name__}
    finally:
        for logger in loggers:
            logger.removeFilter(suppress_request_logs)

    return {"sent": True, "status_code": response.status_code}


def _short_symbol(symbol: str) -> str:
    return symbol.removesuffix("/USDT:USDT").removesuffix("/USDT")


def _format_fills(account: dict[str, Any]) -> str:
    # Walk back from closing quantities to distinguish opening, reducing, and reversing.
    quantities = {position["symbol"]: position["qty"] for position in account.get("positions", ())}
    descriptions = []
    for fill in reversed(account.get("new_fills", ())):
        symbol = fill["symbol"]
        buy = fill["side"].lower() == "buy"
        after = quantities.get(symbol, 0.0)
        before = after - (fill["qty"] if buy else -fill["qty"])
        if math.isclose(before, 0.0, abs_tol=1e-12):
            before = 0.0
        quantities[symbol] = before
        if before == 0:
            action = "开多" if buy else "开空"
        elif (before > 0) == buy:
            action = "加多" if buy else "加空"
        elif math.isclose(after, 0.0, abs_tol=1e-12):
            action = "平空" if buy else "平多"
        elif (after > 0) == buy:
            action = "翻多" if buy else "翻空"
        else:
            action = "减空" if buy else "减多"
        descriptions.append(f"{action} {_short_symbol(symbol)} @{fill['fill_price']:.8g}")
    return "、".join(reversed(descriptions))


def format_paper_alert(summary: dict[str, Any]) -> str:
    if summary.get("error_type"):
        return f"❌ QuantCore 模拟盘更新失败（{summary['error_type']}）"

    timestamp = summary.get("latest_complete_close_utc") or summary.get("last_processed_close_utc")
    utc = datetime.fromisoformat(timestamp).astimezone(timezone.utc) if timestamp else datetime.now(timezone.utc)
    try:
        berlin = utc.astimezone(ZoneInfo("Europe/Berlin"))
    except ZoneInfoNotFoundError:
        time_line = f"{utc:%Y-%m-%d %H:%M} UTC"
    else:
        utc_format = "%H:%M" if berlin.date() == utc.date() else "%Y-%m-%d %H:%M"
        time_line = f"{berlin:%Y-%m-%d %H:%M}（德国） / {utc:{utc_format}} UTC"
    lines = ["📊 QuantCore 4H 模拟盘战报", f"🕒 {time_line}"]

    tiers = summary.get("tiers", {summary.get("tier_id", "Paper"): summary})
    for tier, account in tiers.items():
        lines.extend(["", PAPER_TIER_LABELS.get(tier, tier)])
        if "equity_usd" in account:
            pnl = account["total_pnl_usd"]
            sign = "+" if pnl > 0 else "-" if pnl < 0 else ""
            lines.append(
                f"💰 净值：${account['equity_usd']:,.2f}（累计 {sign}${abs(pnl):,.2f} / "
                f"{account['total_return_pct']:+.2f}%）"
            )
            positions = " · ".join(
                f"{'空' if position['qty'] < 0 else '多'} {_short_symbol(position['symbol'])} "
                f"({position['weight']:.1%})"
                for position in account.get("positions", ())
            )
            lines.append(f"📦 持仓：{positions or '空仓观望（100% 现金）'}")
        else:
            lines.append("等待首根完整 4H K 线")
        fills = _format_fills(account)
        lines.append(f"⚡ 本轮新成交：{fills}" if fills else "⚡ 本轮无新成交")
        if account.get("permanent_halt"):
            lines.append("🛑 硬回撤永久停机")
        elif account.get("halt_triggered") or account.get("halted"):
            lines.append("⚠️ 熔断冷却中")
        elif "drawdown_pct" in account:
            lines.append(f"🛡️ 风控：正常（当前回撤 {account['drawdown_pct']:.2%}）")
        if account.get("blocked_at_utc"):
            symbols = "、".join(_short_symbol(symbol) for symbol in account.get("missing_symbols", ()))
            lines.append(f"⚠️ 缺少 K 线：{symbols}（{account['blocked_at_utc']}）")
    return "\n".join(lines)
