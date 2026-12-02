"""Apply BingX server time to the CCXT signer."""

import json
from typing import Any


def bingx_error_summary(exc: Exception) -> dict[str, Any]:
    summary: dict[str, Any] = {"error_type": type(exc).__name__}
    message = str(exc).lstrip()
    _, marker, payload = message.partition("bingx {")
    if marker:
        message = "{" + payload
    if message.startswith("{"):
        try:
            data, _ = json.JSONDecoder().raw_decode(message)
            code = str(data.get("code", ""))
            if code.isascii() and code.isdecimal() and len(code) <= 6:
                summary["bingx_code"] = int(code)
        except (ValueError, RecursionError):
            pass
    return summary


def sync_bingx_time(exchange: Any) -> int:
    offset = exchange.load_time_difference()
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise ValueError("Invalid BingX server time offset")
    # CCXT BingX signs with nonce(), which currently ignores options["timeDifference"].
    # Apply the offset once against the local clock, even if CCXT adds native support.
    exchange.nonce = lambda: exchange.milliseconds() - offset
    return offset
