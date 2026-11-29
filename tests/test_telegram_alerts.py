import json
import logging
from unittest.mock import Mock

import httpx
import pytest
from typer.testing import CliRunner

from quantcore.ops import alerts, cli


TOKEN = "123456:synthetic-telegram-token"


@pytest.fixture
def telegram_config(monkeypatch):
    for name in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(name, raising=False)
    loader = Mock(return_value={"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": "42"})
    monkeypatch.setattr(alerts, "load_dotenv_file", loader)
    return loader


@pytest.mark.parametrize(
    ("status", "payload", "expected"),
    [
        (200, {"ok": True, "result": TOKEN}, {"sent": True, "status_code": 200}),
        (403, {"ok": False, "description": TOKEN},
         {"sent": False, "error_type": "HTTPStatusError", "status_code": 403}),
        (200, {"ok": False, "description": TOKEN},
         {"sent": False, "error_type": "TelegramAPIError", "status_code": 200}),
        (200, None, {"sent": False, "error_type": "InvalidResponse", "status_code": 200}),
        (None, None, {"sent": False, "error_type": "ConnectError"}),
    ],
)
def test_telegram_transport_redacts_token(monkeypatch, telegram_config, caplog, capsys, status, payload, expected):
    def mock_response(request):
        assert request.method == "POST"
        assert request.url.host == "api.telegram.org"
        assert request.url.path == f"/bot{TOKEN}/sendMessage"
        assert json.loads(request.content) == {"chat_id": "42", "text": "synthetic alert"}
        logging.getLogger("httpcore.http11").debug("response details %s", request.url)
        if status is None:
            raise httpx.ConnectError(f"Failed: {request.url}", request=request)
        if payload is None:
            return httpx.Response(status, content=TOKEN)
        return httpx.Response(status, json=payload)

    def post(url, **kwargs):
        with httpx.Client(transport=httpx.MockTransport(mock_response), trust_env=kwargs.pop("trust_env")) as client:
            return client.post(url, **kwargs)

    monkeypatch.setattr(alerts.httpx, "post", post)
    with caplog.at_level(logging.DEBUG):
        result = alerts.send_telegram_message("synthetic alert")
        logging.getLogger("httpx").info("unrelated request log")
    assert result == expected
    assert "unrelated request log" in caplog.text
    output = capsys.readouterr()
    assert TOKEN not in (caplog.text + output.out + output.err + str(result))
    assert "/bot" not in caplog.text


@pytest.mark.parametrize("missing", ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"])
def test_telegram_not_configured(monkeypatch, telegram_config, missing):
    del telegram_config.return_value[missing]
    post = Mock()
    monkeypatch.setattr(alerts.httpx, "post", post)
    assert alerts.send_telegram_message("synthetic alert") == {"sent": False, "reason": "not_configured"}
    post.assert_not_called()


def test_telegram_cli_connectivity_message_is_generic(monkeypatch):
    send = Mock(return_value={"sent": True, "status_code": 200})
    monkeypatch.setattr(cli, "send_telegram_message", send)
    result = CliRunner().invoke(cli.app, ["test-telegram"])
    assert result.exit_code == 0
    send.assert_called_once_with("QuantCore Telegram connectivity test.")


@pytest.mark.parametrize(
    ("flags", "processed", "triggered", "blocked", "sends", "exit_code"),
    [
        (["--notify"], 0, True, False, True, 0),
        (["--notify"], 0, False, False, False, 0),  # Existing halt remains active.
        (["--notify"], 0, False, True, True, 2),
        ([], 1, False, False, False, 0),
        (["--no-notify"], 1, False, False, False, 0),
    ],
)
def test_paper_notification_conditions(monkeypatch, flags, processed, triggered, blocked, sends, exit_code):
    update = {
        "bars_processed": processed, "halt_triggered": triggered, "halted": True,
        "blocked_at_utc": "2026-11-29T04:00:00+00:00" if blocked else None,
        "missing_symbols": ["BTC/USDT"] if blocked else [],
    }
    monkeypatch.setattr(cli, "run_paper_update", Mock(return_value=update))
    send = Mock(return_value={"sent": False, "error_type": "ConnectError"})
    monkeypatch.setattr(cli, "send_telegram_message", send)
    result = CliRunner().invoke(cli.app, ["paper-step", *flags])
    assert result.exit_code == exit_code
    assert send.call_count == int(sends)
    if triggered:
        assert "Circuit breaker triggered" in send.call_args.args[0]
    if blocked:
        assert "Missing candles" in send.call_args.args[0]


def test_paper_failure_alert_sends_only_error_type(monkeypatch):
    monkeypatch.setattr(cli, "run_paper_update", Mock(side_effect=RuntimeError("synthetic sensitive detail")))
    send = Mock(return_value={"sent": True})
    monkeypatch.setattr(cli, "send_telegram_message", send)
    result = CliRunner().invoke(cli.app, ["paper-step", "--notify"])
    assert isinstance(result.exception, RuntimeError)
    send.assert_called_once()
    assert "Update failed (RuntimeError)" in send.call_args.args[0]
    assert "synthetic sensitive detail" not in send.call_args.args[0]
