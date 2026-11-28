"""Exact linear USDT accounting tests for Spot long, Perpetual short, flips, and funding."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderSide


def test_long_and_short_linear_usdt_equity_identity() -> None:
    ledger = PortfolioLedger(initial_cash_usd=1000.0)
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)

    # Short 0.01 BTC at 100,000 (notional $1,000, fee $0.50)
    fill_open = ledger.apply_fill(
        client_order_id="cid_1",
        venue_order_id="v_1",
        timestamp=t0,
        symbol="BTC/USDT:USDT",
        side=OrderSide.SELL,
        qty=0.01,
        decision_price=100_000.0,
        fill_price=100_000.0,
        fee_usd=0.50,
    )
    assert ledger.position_qty("BTC/USDT:USDT") == pytest.approx(-0.01)
    assert ledger.equity({"BTC/USDT:USDT": 100_000.0}) == pytest.approx(999.50)
    assert fill_open.implementation_shortfall_bps == pytest.approx(5.0)

    # Price drops to 90,000 => short profits $100
    assert ledger.equity({"BTC/USDT:USDT": 90_000.0}) == pytest.approx(1099.50)

    # Positive funding rate (+0.01% = 0.0001) => shorts RECEIVE payment
    cf = ledger.apply_funding({"BTC/USDT:USDT": 90_000.0}, {"BTC/USDT:USDT": 0.0001})
    assert cf == pytest.approx(0.09)  # +0.01 * 90000 * 0.0001
    assert ledger.equity({"BTC/USDT:USDT": 90_000.0}) == pytest.approx(1099.59)

    # Cover short at 90,000 (fee $0.45)
    fill_close = ledger.apply_fill(
        client_order_id="cid_2",
        venue_order_id="v_2",
        timestamp=t0,
        symbol="BTC/USDT:USDT",
        side=OrderSide.BUY,
        qty=0.01,
        decision_price=90_000.0,
        fill_price=90_000.0,
        fee_usd=0.45,
    )
    assert ledger.position_qty("BTC/USDT:USDT") == 0.0
    assert fill_close.realized_pnl_usd == pytest.approx(100.0 - 0.45)
    assert ledger.cash_usd == pytest.approx(1099.14)
    assert ledger.equity({}) == pytest.approx(1099.14)


def test_flip_from_long_to_short_updates_avg_entry_and_realized_pnl() -> None:
    ledger = PortfolioLedger(initial_cash_usd=1000.0)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)

    # Buy 2 ETH at 200 (notional $400)
    ledger.apply_fill(
        client_order_id="c1",
        venue_order_id="v1",
        timestamp=t0,
        symbol="ETH/USDT:USDT",
        side=OrderSide.BUY,
        qty=2.0,
        decision_price=200.0,
        fill_price=200.0,
        fee_usd=0.20,
    )
    # Sell 3 ETH at 250 -> closes 2 long (+100 gross) and opens -1 short at avg 250
    fill = ledger.apply_fill(
        client_order_id="c2",
        venue_order_id="v2",
        timestamp=t0,
        symbol="ETH/USDT:USDT",
        side=OrderSide.SELL,
        qty=3.0,
        decision_price=250.0,
        fill_price=250.0,
        fee_usd=0.375,
    )
    assert fill.realized_pnl_usd == pytest.approx(100.0 - 0.375)
    assert ledger.positions["ETH/USDT:USDT"].qty == pytest.approx(-1.0)
    assert ledger.positions["ETH/USDT:USDT"].avg_entry_price == pytest.approx(250.0)
    assert ledger.equity({"ETH/USDT:USDT": 250.0}) == pytest.approx(1000.0 + 100.0 - 0.575)
