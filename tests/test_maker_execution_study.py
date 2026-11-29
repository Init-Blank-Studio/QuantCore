"""Independent QC-016 tests. Uses temporary synthetic data and mock public HTTP."""

import httpx
import pandas as pd
import pytest

from quantcore.core.ledger import PortfolioLedger
from quantcore.core.types import OrderIntent, OrderSide, RiskConfig, VenueCostConfig
from quantcore.execution.maker_simulator import L2_BPS, POLICIES, Candle, MakerSimulator, match_order
from quantcore.research import maker_execution_study as study
from quantcore.strategies.base import BaseStrategy

BUY, SELL = OrderSide.BUY, OrderSide.SELL
SYMBOL = "BTC/USDT:USDT"
TOUCH, PASSIVE, HYBRID = POLICIES[1:]
START = pd.Timestamp("2025-05-30", tz="UTC")
RULE = {
    "step_size": 0.01, "min_amt": 0.01, "min_cost_usd": 1.0,
    "eff_min_notional_usd": 1.0, "price_tick": 0.01,
}


@pytest.mark.parametrize("side, equal, crossed", [
    (BUY, Candle(100, 103, 100, 102), Candle(100, 103, 99.99, 102)),
    (SELL, Candle(100, 100, 97, 98), Candle(100, 100.01, 97, 98)),
])
def test_strict_trade_through(side, equal, crossed):
    assert match_order(TOUCH, equal, side).kind == "taker_chase"
    expected = match_order(TOUCH, crossed, side)
    assert (expected.kind, expected.price) == ("maker", 100)


def test_passive_rounds_buy_down_and_sell_up():
    buy = match_order(PASSIVE, Candle(100, 103, 99.89, 102), BUY, tick=0.1)
    sell = match_order(PASSIVE, Candle(100, 100.11, 97, 98), SELL, tick=0.1)
    assert (buy.kind, buy.price) == ("maker", 99.9)
    assert (sell.kind, sell.price) == ("maker", 100.1)


def intent(side, reason="rebalance", qty=0.2):
    return OrderIntent(client_order_id="order", timestamp=START, symbol=SYMBOL, qty=qty,
                       side=side, decision_price=100, reason=reason)


def broker_for(policy, candle):
    broker = MakerSimulator(VenueCostConfig(), policy, {SYMBOL: RULE})
    broker.bars[(START, SYMBOL)] = candle
    return broker


def test_economic_cost_and_no_chase_for_opening_order():
    ledger = PortfolioLedger(300)
    candle = Candle(100, 103, 100, 102)
    broker = broker_for(TOUCH, candle)
    fill = broker.submit_order(intent(BUY), ledger, 100)
    assert fill.fill_price == pytest.approx(102 * (1 + L2_BPS / 10_000))
    assert fill.fee_usd == pytest.approx(0.2 * fill.fill_price * 0.0005)
    assert broker.chase_penalties == pytest.approx([200])
    assert broker.shortfall_usd == pytest.approx(0.2 * (fill.fill_price - 100))
    assert broker.submit_order(intent(BUY), ledger, 100) is None

    hybrid = broker_for(HYBRID, candle)
    assert hybrid.submit_order(intent(BUY), PortfolioLedger(300), 100) is None
    assert hybrid.counts["expired"] == 1


@pytest.mark.parametrize("reason, qty, remaining", [
    ("rebalance", 0.2, 0.0),
    ("rebalance", 0.1, 0.1),
    ("risk_circuit_breaker", 0.2, 0.0),
    ("kill_switch_flatten", 0.2, 0.0),
])
def test_hybrid_chases_risk_and_reducing_orders(reason, qty, remaining):
    ledger = PortfolioLedger(300)
    ledger.apply_fill(client_order_id="seed", venue_order_id="seed", timestamp=START,
                      symbol=SYMBOL, side=BUY, qty=0.2, decision_price=100,
                      fill_price=100, fee_usd=0, reason="seed")
    broker = broker_for(HYBRID, Candle(100, 100, 97, 98))
    fill = broker.submit_order(intent(SELL, reason, qty), ledger, 100)
    assert fill.fill_price == pytest.approx(98 * (1 - L2_BPS / 10_000))
    assert ledger.position_qty(SYMBOL) == pytest.approx(remaining)
    assert broker.counts["taker_chase"] == 1


def test_parquet_filter_and_guard(tmp_path, monkeypatch):
    cutoff = study.IS_HARD_CUTOFF
    frame = pd.DataFrame({
        "timestamp": [cutoff - pd.Timedelta(seconds=1), cutoff, cutoff + pd.Timedelta(seconds=1)],
        "funding_rate": [0.001, 0.002, 0.003],
    })
    path = tmp_path / "fixture.parquet"
    frame.to_parquet(path)
    bounded = study._read_parquet(path, study.IS_WARMUP, cutoff)
    assert bounded["timestamp"].tolist() == frame["timestamp"].iloc[:2].tolist()

    # Simulate a storage layer returning one future row despite the requested filter.
    def fake_load(*args, **kwargs):
        assert args[5] == cutoff
        return {SYMBOL: bounded}, {}

    class Store:
        def funding_path(self, venue, symbol):
            assert (venue, symbol) == (study.PROXY_VENUE, SYMBOL)
            return path

    def contaminated(path_arg, start, end):
        assert path_arg == path
        assert end == cutoff
        return frame

    monkeypatch.setattr(study, "_load_panel", fake_load)
    monkeypatch.setattr(study, "_read_parquet", contaminated)
    with pytest.raises(ValueError, match="outside the requested window"):
        study.load_bingx_inputs(Store(), (SYMBOL,))
    with pytest.raises(ValueError, match="outside the requested window"):
        study.guard_bingx_sample({SYMBOL: frame}, {})


def test_synthetic_replay(tmp_path):
    class FixedTarget(BaseStrategy):
        def compute_targets(self, history, bar_ts):
            return {SYMBOL: 0.3}

    index = pd.date_range(START, periods=9, freq="4h")
    candles = pd.DataFrame({
        "timestamp": index, "open": 100.0, "high": 103.0,
        "low": [100, 100, 99, 99, 99, 99, 99, 99, 99], "close": 102.0, "volume": 100.0,
    })
    spec = {"id": "synthetic", "risk": RiskConfig(), "costs": VenueCostConfig()}
    rows = study.replay({SYMBOL: candles}, {}, spec, {SYMBOL: RULE},
                        START, index[-1], tmp_path, strategy=FixedTarget())
    assert tuple(rows) == POLICIES
    assert rows["taker_l2"]["fills"] == 1
    assert rows[TOUCH]["chases"] == 1
    assert rows[TOUCH]["cagr_pct"] < rows["taker_l2"]["cagr_pct"]
    assert rows[HYBRID]["expired"] == rows[HYBRID]["makers"] == 1
    assert rows[HYBRID]["maker_adverse_next_bar_close_bps"] == pytest.approx(-200)


def test_mock_probe_collects_crosses_and_markout():
    class Clock:
        now = 0

        def sleep(self, seconds):
            self.now += seconds

        def __call__(self):
            return self.now

    clock = Clock()
    calls = []

    def respond(request):
        assert request.method == "GET"
        assert "X-BX-APIKEY" not in request.headers
        path = request.url.path
        calls.append(path)
        now = clock.now
        if path == study.BOOK_TICKER and calls.count(path) == 1:
            return httpx.Response(200, json={"code": 100410, "msg": "rate limited"})
        data = {"symbol": "BTC-USDT", "time": int(now * 1000 + 100_000)}
        if path == study.BOOK_TICKER:
            data.update(bidPrice="99", askPrice="101", closeTime=data["time"])
        else:
            assert path == study.LAST_PRICE
            data["price"] = "99" if now == 3 else "98" if now >= 6 else "100"
        return httpx.Response(200, json={"code": 0, "data": [data]})

    with httpx.Client(base_url=study.BINGX_URL, transport=httpx.MockTransport(respond)) as client:
        result = study.run_probe(client, (SYMBOL,), 60, clock=clock, sleep=clock.sleep)
    assert result["elapsed_seconds"] == 60
    assert result["aggregate"]["3"]["crosses"] == 0
    assert result["aggregate"]["15"]["crosses"] == 1
    assert result["aggregate"]["60"]["observable"] == 2
    assert result["symbols"][SYMBOL]["mean_spread_bps"] == pytest.approx(200)
    assert result["adverse_30s_n"] == 1
    assert result["mean_adverse_30s_bps"] == pytest.approx(-(100 / 99 - 1) * 10_000)


def test_probe_marks_missing_coverage_unknown():
    samples = [{"scheduled_s": 0, "quotes": {}}, {"scheduled_s": 3, "quotes": {}}]
    _, aggregate = study.summarize_probe(samples, (SYMBOL,), 3)
    assert aggregate["3"] == {
        "crosses": 0, "observable": 0, "planned": 2, "cross_pct": None,
        "cross_pct_lower": 0, "cross_pct_upper": 100,
    }
