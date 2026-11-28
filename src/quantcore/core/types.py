"""Immutable domain models for QuantCore backtest, paper, and live execution."""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"


class OrderStatus(str, Enum):
    PENDING = "pending"
    FILLED = "filled"
    REJECTED = "rejected"
    CANCELED = "canceled"


class ExecutionMode(str, Enum):
    BACKTEST = "backtest"
    PAPER = "paper"
    LIVE = "live"


def make_client_order_id(run_id: str, bar_ts: datetime, symbol: str, side: OrderSide) -> str:
    """Create a deterministic, exchange-safe (<=32 chars) idempotent clientOrderId."""
    raw = f"{run_id}|{int(bar_ts.timestamp())}|{symbol}|{side.value}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]
    return f"qc_{digest}"


class VenueCostConfig(BaseModel):
    maker_fee: float = Field(default=0.0002, ge=0.0, lt=0.05)
    taker_fee: float = Field(default=0.0005, ge=0.0, lt=0.05)
    slippage_bps: float = Field(default=3.0, ge=0.0, lt=500.0)
    cost_multiplier: float = Field(default=1.0, gt=0.0, le=10.0)
    funding_rate_8h_default: float = Field(default=0.0001, ge=-0.01, le=0.01)


class RiskConfig(BaseModel):
    initial_capital_usd: float = Field(default=1000.0, gt=0.0)
    max_single_asset_weight: float = Field(default=0.50, gt=0.0, le=2.0)
    max_gross_exposure: float = Field(default=1.00, gt=0.0, le=3.0)
    max_net_exposure: float = Field(default=1.00, gt=0.0, le=3.0)
    allow_short: bool = False
    min_order_notional_usd: float = Field(default=20.0, ge=0.0)
    rebalance_deadband_weight: float = Field(default=0.04, ge=0.0, le=1.0)
    rebalance_every_n_bars: int = Field(default=1, ge=1)
    max_daily_loss_pct: float = Field(default=0.06, gt=0.0, lt=1.0)
    max_trailing_drawdown_pct: float = Field(default=0.25, gt=0.0, lt=1.0)
    max_hard_drawdown_pct: float = Field(default=0.40, gt=0.0, lt=1.0)
    cooldown_bars_after_halt: int = Field(default=18, ge=0)
    kill_switch_file: str = "KILL_SWITCH"


class OrderIntent(BaseModel):
    client_order_id: str
    timestamp: datetime
    symbol: str
    side: OrderSide
    qty: float = Field(gt=0.0)
    decision_price: float = Field(gt=0.0)
    order_type: OrderType = OrderType.MARKET
    reason: str = "rebalance"


class Fill(BaseModel):
    client_order_id: str
    venue_order_id: str
    timestamp: datetime
    symbol: str
    side: OrderSide
    qty: float = Field(gt=0.0)
    decision_price: float = Field(gt=0.0)
    fill_price: float = Field(gt=0.0)
    fee_usd: float = Field(ge=0.0)
    realized_pnl_usd: float = 0.0
    implementation_shortfall_bps: float = 0.0
    reason: str = "rebalance"


class Position(BaseModel):
    symbol: str
    qty: float = 0.0
    avg_entry_price: float = 0.0


class PortfolioSnapshot(BaseModel):
    timestamp: datetime
    equity_usd: float
    cash_usd: float
    gross_exposure: float
    net_exposure: float
    drawdown_pct: float
    halted: bool
    positions: dict[str, float]
    weights: dict[str, float]
