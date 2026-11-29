"""Telegram notifications for paper operations."""

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import get_ident
from typing import Any
from urllib.parse import quote

import httpx

from quantcore.ops.live_runner import load_dotenv_file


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


def format_paper_alert(summary: dict[str, Any]) -> str:
    timestamp = (
        summary.get("latest_complete_close_utc") or summary.get("last_processed_close_utc")
        or datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    lines = [f"QuantCore 4H Paper | {timestamp}"]
    if summary.get("error_type"):
        lines.append(f"Update failed ({summary['error_type']})")
        return "\n".join(lines)

    tiers = summary.get("tiers", {summary.get("tier_id", "Paper"): summary})

    def percent(value: float | None, pattern: str = ".2%") -> str:
        return format(value, pattern) if value is not None else "n/a"

    for tier, account in tiers.items():
        halt = "triggered" if account.get("halt_triggered") else "active" if account.get("halted") else "no"
        lines.append(f"{tier} | Circuit breaker {halt}")
        if "equity_usd" in account:
            lines.append(
                f"Equity {account['equity_usd']:,.2f} USD | "
                f"UTC day {percent(account.get('daily_change_pct'), '+.2%')} | "
                f"Gross {percent(account.get('gross_exposure'))} | "
                f"Net {percent(account.get('net_exposure'))} | "
                f"Drawdown {percent(account.get('drawdown_pct'))}"
            )
        else:
            lines.append("Waiting for the first complete bar")
        if account.get("blocked_at_utc"):
            symbols = ", ".join(account.get("missing_symbols", ()))
            lines.append(f"Missing candles at {account['blocked_at_utc']}: {symbols}")
    return "\n".join(lines)
