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
from quantcore.strategies.tsmom_cov_rmt import RMT_TIER


PAPER_TIER_LABELS = {
    "tier3a_balanced_ls_swap": "【主策略｜1.2x 多空永续】",
    "tier1_conservative_top4_spot": "【对照｜Top-4 纯现货】",
    "tsmom_multispeed": "【新候选 1A｜多速趋势永续】",
    "tsmom_cov_vol_target": "【旗舰候选 S2-D｜协方差多速趋势】",
    "tsmom_cov_oi_blend": "【新升级 BLEND-85-15｜协方差趋势+OI】",
    RMT_TIER: "【影子对照 P3｜S2-D 随机矩阵去噪】",
}


def send_telegram_message(text: str, env_path: Path | None = Path(".env")) -> dict[str, Any]:
    names = {"TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"}
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if env_path is not None and not (token and chat_id):
        try:
            values = load_dotenv_file(env_path, allowed_keys=names)
        except (OSError, ValueError) as exc:
            return {"sent": False, "error_type": type(exc).__name__}
        token = token or values.get("TELEGRAM_BOT_TOKEN", "").strip()
        chat_id = chat_id or values.get("TELEGRAM_CHAT_ID", "").strip()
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


def _format_utc_time(timestamp: str | None) -> str:
    utc = datetime.fromisoformat(timestamp).astimezone(timezone.utc) if timestamp else datetime.now(timezone.utc)
    try:
        berlin = utc.astimezone(ZoneInfo("Europe/Berlin"))
    except ZoneInfoNotFoundError:
        time_line = f"{utc:%Y-%m-%d %H:%M} UTC"
    else:
        utc_format = "%H:%M" if berlin.date() == utc.date() else "%Y-%m-%d %H:%M"
        time_line = f"{berlin:%Y-%m-%d %H:%M}（德国） / {utc:{utc_format}} UTC"
    return time_line


def format_paper_alert(summary: dict[str, Any]) -> str:
    if summary.get("error_type"):
        return f"❌ QuantCore 模拟盘更新失败（{summary['error_type']}）"

    timestamp = summary.get("latest_complete_close_utc") or summary.get("last_processed_close_utc")
    time_line = _format_utc_time(timestamp)
    lines = ["📊 QuantCore 4H 模拟盘战报", f"🕒 {time_line}"]

    tiers = summary.get("tiers", {summary.get("tier_id", "Paper"): summary})
    for tier, account in tiers.items():
        lines.extend(["", PAPER_TIER_LABELS.get(tier, tier)])
        if account.get("oi_fallback_active"):
            lines.append("⚠️ OI降级为纯S2-D")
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


def format_live_canary_alert(summary: dict[str, Any]) -> str:
    title = "🧪 QuantCore Canary 演练战报" if summary.get("dry_run", True) else "🚀 QuantCore Canary 实盘战报"
    lines = [title, f"🕒 {_format_utc_time(summary.get('timestamp_utc'))}"]
    if summary.get("error_type"):
        lines.append(f"❌ Canary 失败（{summary['error_type']}）")
        return "\n".join(lines)
    if summary.get("oi_fallback_active"):
        lines.append(f"⚠️ OI降级为纯S2-D（{summary['oi_fallback_reason']}）")
    if "equity_usd" in summary:
        lines.append(
            f"💰 净值：${summary['equity_usd']:,.2f} · 累计 {summary['total_return_pct']:+.2f}% "
            f"· 回撤 {summary['drawdown_pct']:.2%}"
        )
    positions = " · ".join(
        f"{'空' if row['qty'] < 0 else '多'} {_short_symbol(row['symbol'])} ({abs(row['qty']):.8g})"
        for row in summary.get("positions", ())
    )
    lines.append(f"📦 持仓：{positions or '空仓'}")
    fills = _format_fills(summary)
    lines.append(f"⚡ 本轮新成交：{fills}" if fills else "⚡ 本轮无新成交")
    reconciliation = summary.get("reconciliation")
    if reconciliation is not None:
        status = "正常" if reconciliation["ok"] else "失败"
        tolerance = reconciliation.get("effective_tolerance_usd")
        if tolerance is not None and reconciliation.get("diff_usd") is not None:
            status += f"（差额 ${reconciliation['diff_usd']:.2f} / 容差 ${tolerance:.2f}）"
        elif reconciliation["ok"]:
            status = "通过"
        lines.append(f"🔎 对账：{status}")
    else:
        lines.append("🔎 对账：无本轮结果")
    gap = summary.get("live_vs_paper_gap")
    if gap is not None:
        shortfall = gap["avg_shortfall_gap_bps"]
        bps = f"{shortfall:+.2f} bps" if shortfall is not None else "滑点差暂无数据"
        lines.append(f"📐 实盘 vs 纸盘：收益 {gap['return_gap_pp']:+.2f} 个百分点 · {bps}")
    else:
        lines.append("📐 实盘 vs 纸盘：暂无同期数据")
    if summary.get("capital_floor_triggered"):
        lines.append("🛑 资金下限触发，已永久停机。"+
                     (" 仍有仓位待平。" if summary.get("flatten_complete") is False else ""))
    if summary.get("capital_cap_active"):
        lines.append(f"⚠️ 资金上限启用，按 {summary.get('sizing_equity_cap_usd', 350):.2f} USD 本金规模限仓")
    if summary.get("permanent_halt"):
        lines.append("🛑 已停机，需人工复核")
    elif summary.get("kill_switch_active") or summary.get("halted"):
        lines.append("⚠️ 熔断已触发")
    if summary.get("flatten_complete") is False:
        lines.append("⚠️ 仍有剩余仓位")
    return "\n".join(lines)
