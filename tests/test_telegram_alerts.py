import json
import logging
from unittest.mock import Mock
from zoneinfo import ZoneInfoNotFoundError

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
    send.assert_called_once_with("✅ QuantCore 告警通道已就绪")


def test_paper_alert_shows_chinese_card_with_positions_and_fills():
    summary = {
        "latest_complete_close_utc": "2026-11-29T08:00:00+00:00",
        "tiers": {
            "tier3a_balanced_ls_swap": {
                "equity_usd": 999.24, "total_pnl_usd": -0.76, "total_return_pct": -0.076,
                "drawdown_pct": 0.00076,
                "positions": [
                    {"symbol": "ETH/USDT:USDT", "weight": -0.1472, "qty": -0.0896},
                    {"symbol": "BTC/USDT", "weight": 0.1, "qty": 0.001},
                ],
                "new_fills": [
                    {"symbol": "ETH/USDT:USDT", "side": "sell", "qty": 0.0896, "fill_price": 1642.4},
                    {"symbol": "BTC/USDT", "side": "buy", "qty": 0.001, "fill_price": 100000.0},
                ],
            },
            "tier1_conservative_top4_spot": {
                "equity_usd": 1000.0, "total_pnl_usd": 0.0, "total_return_pct": 0.0,
                "drawdown_pct": 0.0, "positions": [], "new_fills": [],
            },
        },
    }
    card = alerts.format_paper_alert(summary)
    for line in (
        "📊 QuantCore 4H 模拟盘战报",
        "🕒 2026-11-29 09:00（德国） / 08:00 UTC",
        "【主策略｜1.2x 多空永续】",
        "💰 净值：$999.24（累计 -$0.76 / -0.08%）",
        "📦 持仓：空 ETH (-14.7%) · 多 BTC (10.0%)",
        "⚡ 本轮新成交：开空 ETH @1642.4、开多 BTC @100000",
        "🛡️ 风控：正常（当前回撤 0.08%）",
        "【对照｜Top-4 纯现货】",
        "📦 持仓：空仓观望（100% 现金）",
        "⚡ 本轮无新成交",
    ):
        assert line in card.splitlines()


@pytest.mark.parametrize("flag", ["halt_triggered", "halted"])
def test_paper_alert_halt_states(flag):
    summary = {"tier_id": "custom", flag: True}
    soft = alerts.format_paper_alert(summary)
    assert "custom" in soft.splitlines()
    assert "⚠️ 熔断冷却中" in soft
    hard = alerts.format_paper_alert({**summary, "permanent_halt": True})
    assert "🛑 硬回撤永久停机" in hard
    assert "熔断冷却中" not in hard


def test_paper_alert_falls_back_to_utc_without_tzdata(monkeypatch):
    zone = Mock(side_effect=ZoneInfoNotFoundError("Europe/Berlin"))
    monkeypatch.setattr(alerts, "ZoneInfo", zone)
    card = alerts.format_paper_alert({"last_processed_close_utc": "2026-11-29T08:00:00+00:00"})
    zone.assert_called_once_with("Europe/Berlin")
    assert "🕒 2026-11-29 08:00 UTC" in card.splitlines()
    assert "德国" not in card


def test_paper_alert_distinguishes_closing_from_opening():
    card = alerts.format_paper_alert({
        "positions": [],
        "new_fills": [
            {"symbol": "ETH/USDT:USDT", "side": "sell", "qty": 0.25, "fill_price": 1642.4},
            {"symbol": "ETH/USDT:USDT", "side": "buy", "qty": 0.25, "fill_price": 1600.0},
        ],
    })
    assert "⚡ 本轮新成交：开空 ETH @1642.4、平空 ETH @1600" in card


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
        assert "⚠️ 熔断冷却中" in send.call_args.args[0]
    if blocked:
        assert "⚠️ 缺少 K 线：BTC" in send.call_args.args[0]


def test_paper_failure_alert_sends_only_error_type(monkeypatch):
    monkeypatch.setattr(cli, "run_paper_update", Mock(side_effect=RuntimeError(f"synthetic secret {TOKEN}")))
    send = Mock(return_value={"sent": True})
    monkeypatch.setattr(cli, "send_telegram_message", send)
    result = CliRunner().invoke(cli.app, ["paper-step", "--notify"])
    assert isinstance(result.exception, RuntimeError)
    send.assert_called_once()
    send.assert_called_once_with("❌ QuantCore 模拟盘更新失败（RuntimeError）")
    assert TOKEN not in send.call_args.args[0]
