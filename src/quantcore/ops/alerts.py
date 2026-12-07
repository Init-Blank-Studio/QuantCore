"""Telegram notifications for paper operations."""

import logging
import math
import os
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from threading import get_ident
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from quantcore.ops.live_runner import load_dotenv_file
from quantcore.strategies.tsmom_cov_rmt import RMT_TIER


PAPER_TIER_LABELS = {
    "tsmom_cov_vol_target": "S2-D",
    RMT_TIER: "P3",
    "tsmom_cov_oi_blend": "BLEND",
    "tsmom_multispeed": "1A",
    "tier3a_balanced_ls_swap": "主策略",
    "tier1_conservative_top4_spot": "纯现货",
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


def _format_fills(account: dict[str, Any]) -> list[str]:
    fills = account.get("new_fills", ())
    if "positions" not in account:
        return [
            f"{'买' if fill['side'].lower() == 'buy' else '卖'} "
            f"{_short_symbol(fill['symbol'])} ×{fill['qty']:.8g} @{_fill_price(fill['fill_price'])}"
            for fill in fills
        ]
    # Reconstruct each position immediately before and after the fill.
    quantities = {position["symbol"]: position["qty"] for position in account["positions"]}
    descriptions = []
    for fill in reversed(fills):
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
            action = "反手做多" if buy else "反手做空"
        else:
            action = "减空" if buy else "减多"
        descriptions.append(f"{action} {_short_symbol(symbol)} @{_fill_price(fill['fill_price'])}")
    return descriptions[::-1]


def _fill_price(price: float) -> str:
    whole, _, decimals = format(Decimal(str(price)), "f").partition(".")
    return f"{whole}.{decimals.rstrip('0').ljust(2, '0')}"


def _alert_clock(timestamp: str | None) -> tuple[str, str, str]:
    utc = datetime.fromisoformat(timestamp).astimezone(timezone.utc) if timestamp else datetime.now(timezone.utc)
    try:
        berlin = utc.astimezone(ZoneInfo("Europe/Berlin"))
    except ZoneInfoNotFoundError:
        return f"{utc:%m-%d %H:%M} UTC", f"{utc:%m-%d %H:%M} UTC", f"{utc:%Y-%m-%d %H:%M} UTC"
    utc_format = "%H:%M" if berlin.date() == utc.date() else "%Y-%m-%d %H:%M"
    return (
        f"{berlin:%m-%d %H:%M}（德国）",
        f"{berlin:%m-%d %H:%M}",
        f"{berlin:%Y-%m-%d %H:%M}（德国） / {utc:{utc_format}} UTC",
    )


def _skipped(account: dict[str, Any]) -> bool:
    return account.get("bars_processed") == 0 or bool(account.get("blocked_at_utc"))


def _movement(account: dict[str, Any]) -> str:
    if _skipped(account) or account.get("delta_equity_usd") is None:
        return "⚪"
    usd = account["delta_equity_usd"]
    pct = account.get("delta_return_pct")
    if round(abs(usd), 12) > 0.005 or (pct is not None and round(abs(pct), 12) > 0.0005):
        return "🟢" if usd > 0 else "🔴"
    return "⚪"


def _change(account: dict[str, Any], *, compact: bool = False) -> str:
    if _skipped(account):
        return "未更新"
    usd = account.get("delta_equity_usd")
    if usd is None:
        return "首根"
    pct = account.get("delta_return_pct")
    percent = f"{round(pct, 2) or 0:+.2f}%" if pct is not None else "—"
    dollars = f"{'-' if round(usd, 2) < 0 else '+'}${abs(usd):,.2f}"
    text = percent if compact else f"{dollars}（{percent}）"
    hours = account.get("previous_snapshot_interval_hours")
    if hours is not None and hours != 4:
        text += f" · {hours:g}H"
    return text


def _drawdown_change(account: dict[str, Any]) -> str:
    if _skipped(account):
        return "未更新"
    change = account.get("delta_drawdown_pp")
    if change is None:
        return "首根"
    change = round(change, 12)
    return "持平" if abs(change) < 0.005 else f"{change:+.2f}pp"


def _positions(account: dict[str, Any], *, group: bool) -> str:
    positions = account.get("positions", ())
    if not positions:
        return "空仓"
    if not group:
        return " · ".join(
            f"{'空' if row['qty'] < 0 else '多'} {_short_symbol(row['symbol'])}" for row in positions
        )
    sides = {"多": [], "空": []}
    for row in positions:
        sides["空" if row["qty"] < 0 else "多"].append(_short_symbol(row["symbol"]))
    text = " · ".join(f"{side} {' · '.join(symbols)}" for side, symbols in sides.items() if symbols)
    gross = account.get("gross_exposure")
    return f"{text}（{gross:.0%}）" if gross is not None else text


def _risk_warnings(account: dict[str, Any], *, paper: bool, include_kill: bool = True) -> list[str]:
    warnings = []
    if include_kill and account.get("kill_switch_active"):
        warnings.append("🛑 KILL_SWITCH 已启用")
    if account.get("permanent_halt"):
        warnings.append("🛑 硬回撤永久停机" if paper else "🛑 已永久停机，需人工复核")
    elif account.get("halt_triggered") or account.get("halted"):
        warnings.append("⚠️ 熔断冷却中")
    if account.get("blocked_at_utc"):
        symbols = "、".join(_short_symbol(symbol) for symbol in account.get("missing_symbols", ()))
        warnings.append(f"⚠️ 缺少 K 线：{symbols}（{account['blocked_at_utc']}）")
    if failures := account.get("funding_refresh_failures"):
        symbols = "、".join(_short_symbol(symbol) for symbol in failures)
        warnings.append(f"⚠️ 资金费刷新失败，使用估算：{symbols}")
    return warnings


def _equity_line(account: dict[str, Any]) -> str:
    return f"净值：${account['equity_usd']:,.2f}（累计 {account['total_return_pct']:+.2f}%）"


def _drawdown_line(account: dict[str, Any]) -> str:
    return f"回撤：{account['drawdown_pct']:.2%}（{_drawdown_change(account)}）"


def format_paper_alert(summary: dict[str, Any]) -> str:
    if summary.get("error_type"):
        return f"❌ QuantCore 模拟盘更新失败（{summary['error_type']}）"

    timestamp = (
        summary.get("notification_utc") or summary.get("latest_complete_close_utc")
        or summary.get("last_processed_close_utc")
    )
    time_line, _, _ = _alert_clock(timestamp)
    tiers = summary.get("tiers", {summary.get("tier_id", "Paper"): summary})
    order = [tier for tier in PAPER_TIER_LABELS if tier in tiers]
    order.extend(tier for tier in tiers if tier not in PAPER_TIER_LABELS)
    lines = [f"📊 4H 战报 · {time_line}"]
    if order:
        tier, *others = order
        primary = tiers[tier]
        name = PAPER_TIER_LABELS.get(tier, tier)
        if name == "S2-D":
            name = "👑 S2-D（主力）"
        fallback = " ⚠️OI降级" if primary.get("oi_fallback_active") else ""
        lines.extend(["", f"{_movement(primary)} {name}{fallback}"])
        if "equity_usd" in primary:
            lines.extend([
                f"   {_equity_line(primary)}",
                f"   较上轮：{_change(primary)}",
                f"   {_drawdown_line(primary)}",
                f"   持仓：{_positions(primary, group=True)}",
            ])
        else:
            lines.append("   等待首根 4H")
        if others:
            lines.extend(["", f"── 其余 {len(others)} 路速览（净值｜较4H前｜回撤）"])
        for tier in others:
            account = tiers[tier]
            name = PAPER_TIER_LABELS.get(tier, tier)
            fallback = " ⚠️OI降级" if account.get("oi_fallback_active") else ""
            if "equity_usd" in account:
                equity = account["equity_usd"]
                change = _change(account, compact=True)
                drawdown = account["drawdown_pct"]
                label = name.ljust(7) if name in {"P3", "BLEND", "1A"} else f"{name}  "
                lines.append(f"{_movement(account)} {label}${equity:,.2f} ｜ {change} ｜ DD {drawdown:.2%}{fallback}")
            else:
                lines.append(f"⚪ {name}  等待首根 4H{fallback}")

    fills = []
    warnings = []
    shared_kill = bool(summary.get("kill_switch_active")) and "tiers" in summary
    if shared_kill:
        warnings.append("  • 🛑 KILL_SWITCH 已启用")
    for tier in order:
        account = tiers[tier]
        name = PAPER_TIER_LABELS.get(tier, tier)
        fills.extend(f"  • {name}：{fill}" for fill in _format_fills(account))
        warnings.extend(
            f"  • {name}：{warning}" for warning in _risk_warnings(account, paper=True, include_kill=not shared_kill)
        )
    lines.append("")
    if not fills and not warnings:
        lines.append("⚡ 新成交：无 ｜ 🛡️ 风控：正常")
    else:
        lines.extend(["⚡ 新成交：" if fills else "⚡ 新成交：无", *fills])
        lines.extend(["🛡️ 风控：" if warnings else "🛡️ 风控：正常", *warnings])
    return "\n".join(lines)


def _reconciliation_lines(reconciliation: dict[str, Any] | None, *, show_tolerance: bool) -> list[str]:
    if reconciliation is None:
        return ["🔎 对账：无本轮结果"]
    status = "正常" if reconciliation["ok"] else "失败"
    diff = reconciliation.get("diff_usd")
    tolerance = reconciliation.get("effective_tolerance_usd")
    if diff is not None:
        detail = f"差额 ${diff:.2f}"
        if tolerance is not None and (show_tolerance or not reconciliation["ok"] or round(diff, 2) != 0):
            detail += f" / 容差 ${tolerance:.2f}"
        status += f"（{detail}）"
    lines = [f"🔎 对账：{status}"]
    if mismatches := reconciliation.get("mismatched_positions"):
        symbols = "、".join(_short_symbol(symbol) for symbol in mismatches)
        lines.append(f"⚠️ 仓位不一致：{symbols}")
    return lines


def format_live_canary_alert(summary: dict[str, Any], *, include_report_clock: bool = False) -> str:
    title = "🧪 Canary 演练" if summary.get("dry_run", True) else "📈📈📈 Canary 实盘"
    error = summary.get("error_type")
    if error:
        title = "❌ Canary 演练失败" if summary.get("dry_run", True) else "❌ Canary 实盘失败"
    tier = summary.get("tier_id")
    name = PAPER_TIER_LABELS.get(tier, tier)
    _, time_line, report_clock = _alert_clock(summary.get("notification_utc") or summary.get("timestamp_utc"))
    lines = [" · ".join(part for part in (title, name, time_line) if part)]
    if include_report_clock:
        lines.append(f"🕒 {report_clock}")
    if error:
        lines.append(f"❌ Canary 失败（{error}）")
        hints = {
            "AmbiguousVenueOrder": "⚠️ 下单结果待核验，已阻断后续订单。",
            "PendingVenueOrder": "⚠️ 未确认在途订单，已阻断后续订单。",
            "ReconciliationMismatchError": "🔎 对账：失败。账本与交易所不一致，已阻断后续订单。",
            "CanaryClockError": "⚠️ 交易所时钟校验失败，跳过本轮。",
            "CanaryMarketDataError": "⚠️ 已闭合 4H 行情或资金费缺失或无效，跳过本轮。",
        }
        if hint := hints.get(error):
            lines.append(hint)
    elif "equity_usd" in summary:
        lines.extend([
            f"{_movement(summary)} {_equity_line(summary)}",
            f"   较上轮：{_change(summary)}",
            f"   {_drawdown_line(summary)}",
            f"   持仓：{_positions(summary, group=False)}",
        ])
    if not summary.get("error_type") or "new_fills" in summary:
        fills = _format_fills(summary)
        if len(fills) <= 1:
            lines.append(f"⚡ 新成交：{fills[0] if fills else '无'}")
        else:
            lines.extend(["⚡ 新成交：", *(f"  • {fill}" for fill in fills)])
    if not summary.get("error_type") or summary.get("reconciliation") is not None:
        lines.extend(_reconciliation_lines(summary.get("reconciliation"), show_tolerance=include_report_clock))
    if gap := summary.get("live_vs_paper_gap"):
        shortfall = gap["avg_shortfall_gap_bps"]
        bps = f"{shortfall:+.2f} bps" if shortfall is not None else "滑点差暂无数据"
        lines.append(f"📐 实盘 vs 纸盘：收益 {gap['return_gap_pp']:+.2f} 个百分点 · {bps}")
    if summary.get("oi_fallback_active"):
        lines.append("⚠️ OI降级为纯S2-D")
    if skipped := summary.get("skipped_orders"):
        symbols = "、".join(_short_symbol(symbol) for symbol in dict.fromkeys(skipped))
        lines.append(f"⚠️ 订单拒绝或取消：{len(skipped)} 笔（{symbols}）")
    if summary.get("capital_floor_triggered"):
        lines.append("🛑 资金下限触发，已永久停机。")
    if summary.get("capital_cap_active"):
        lines.append(f"⚠️ 资金上限启用，按 {summary['sizing_equity_cap_usd']:.2f} USD 本金规模限仓")
    if summary.get("recovered_interrupted_batch"):
        lines.append("⚠️ 已恢复中断批次，请复核")
    if summary.get("flatten_complete") is False:
        lines.append("⚠️ 仍有剩余仓位")
    lines.extend(_risk_warnings(summary, paper=False))
    return "\n".join(lines)
