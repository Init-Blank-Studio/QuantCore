"""Offline regression checks for the QC-037 strategy clock and book construction."""
import numpy as np
import pandas as pd
import pytest

from quantcore.research.wave4_alt_proto_macro import (
    BTC, CANDLE, CUTOFF, ETH, GRID, LAST, ROTATION_OPENS, START, TOP12,
    Targets, VerifiedBroker, combine, guard_bars, macro_models, qualifying, tranche_schedule,
)


def observations(time, symbol, direction):
    return pd.DataFrame({"timestamp": [time], "symbol": [symbol], "direction": [direction]})


def test_candidates_require_significance_gross_and_prior_screen_pass():
    row = {"verdict": "PASS", "gross_edge_bps": 30, "latest_forward_end": LAST,
           "ic": {"t": 1.96}}
    entries = [row, {**row, "gross_edge_bps": 29.99}, {**row, "verdict": "FAIL"},
               {**row, "ic": {"t": 1.95}}, {**row, "latest_forward_end": CUTOFF + CANDLE}]
    assert qualifying({"cutoff_utc": CUTOFF, "trial_records": entries}) == [row]


def test_bar_close_and_settlement_are_guarded_separately():
    guard_bars({BTC: pd.DataFrame({"timestamp": [LAST]})})
    with pytest.raises(ValueError, match="crosses"):
        guard_bars({BTC: pd.DataFrame({"timestamp": [LAST + CANDLE]})})
    guard_bars({BTC: pd.DataFrame({"timestamp": [CUTOFF]})}, funding=True)
    with pytest.raises(ValueError, match="crosses"):
        guard_bars({BTC: pd.DataFrame({"timestamp": [CUTOFF + pd.Timedelta(seconds=1)]})}, funding=True)


def test_strict_next_open_and_exit_retry_on_a_missing_bar():
    decisions = observations(START + CANDLE, BTC, -1)
    entry = START + 2 * CANDLE
    delayed_exit = START + 5 * CANDLE
    available = {BTC: {START + CANDLE, entry, delayed_exit}}
    schedule = tranche_schedule(decisions, (BTC,), available, horizon=8, frequency=4)
    assert schedule == {entry: {BTC: -.15}, delayed_exit: {}}
    strategy = Targets(schedule)
    assert strategy.compute_targets({}, START) == {}
    assert strategy.compute_targets({}, START + CANDLE) == {BTC: -.15}


def test_cutoff_and_equal_weight_leave_one_out():
    decision = observations(LAST - CANDLE, TOP12, 1)
    available = {BTC: {LAST}, ETH: {LAST}}
    assert tranche_schedule(decision, (BTC, ETH), available, 24) == {LAST: {BTC: .15, ETH: .15}}
    assert tranche_schedule(decision, (BTC,), available, 24) == {LAST: {BTC: .30}}
    assert tranche_schedule(decision, (BTC, ETH), {BTC: {LAST}}, 24) == {}
    too_late = observations(LAST, TOP12, 1)
    assert tranche_schedule(too_late, (BTC, ETH), available, 24) == {}


def test_same_account_targets_net_before_broker():
    basis = {START: {BTC: .2, ETH: -.15}, START + 2 * CANDLE: {BTC: .3}}
    sleeve = {START + CANDLE: {BTC: -.2}, START + 3 * CANDLE: {}}
    book = combine(basis, sleeve, .85)
    assert book[START + CANDLE] == pytest.approx({BTC: .14, ETH: -.1275})
    assert book[START + 2 * CANDLE] == pytest.approx({BTC: .225})
    assert book[START + 3 * CANDLE] == pytest.approx({BTC: .255})


def test_future_prices_cannot_change_published_macro_marks():
    symbols = (BTC, ETH, *(f"ALT{i}" for i in range(10)))
    index = np.arange(140, dtype=float)
    prices = {symbol: pd.DataFrame({"timestamp": GRID[:len(index)],
                                    "close": np.exp(index * (0.001 + n * .001))})
              for n, symbol in enumerate(symbols)}
    scale, rotation, _ = macro_models(prices, symbols)
    barrier = GRID[90]
    for price in prices.values():
        price.loc[price["timestamp"] >= barrier, "close"] *= 20
    revised_scale, revised_rotation, _ = macro_models(prices, symbols)
    assert barrier in ROTATION_OPENS
    assert scale[barrier] == revised_scale[barrier]
    assert rotation[barrier] == revised_rotation[barrier]
    assert rotation[barrier][BTC] < 0
    assert sum(rotation[barrier].values()) == pytest.approx(0)


def test_breadth_scale_exists_for_off_calendar_frozen_rebalance():
    symbols = (BTC, ETH, *(f"ALT{i}" for i in range(10)))
    periods = np.arange(90, dtype=float)
    prices = {symbol: pd.DataFrame({"timestamp": GRID[:len(periods)],
                                    "close": 120 + periods * (1 if n < 6 else -1)})
              for n, symbol in enumerate(symbols)}
    scale, _, _ = macro_models(prices, symbols)
    assert scale[GRID[73]] < .80


def test_physical_broker_records_unverified_and_does_not_send(monkeypatch):
    from types import SimpleNamespace
    broker = object.__new__(VerifiedBroker)
    broker.rules = {}
    broker.attempts = []
    assert broker.submit_order(SimpleNamespace(symbol="UNVERIFIED"), None, 2.0) is None
    assert broker.attempts == [{"symbol": "UNVERIFIED", "reason": "unverified_bingx_contract_rules"}]

def test_scheduled_engine_enters_next_open_and_flattens_at_expiry(tmp_path):
    from quantcore.core.types import RiskConfig, VenueCostConfig
    from quantcore.execution.simulated import SimulatedBroker
    from quantcore.research.wave4_alt_proto_macro import ScheduledEngine

    stamps = GRID[:5]
    prices = pd.DataFrame({"timestamp": stamps, "open": 100.0, "high": 100.0,
                           "low": 100.0, "close": 100.0, "volume": 1000.0})
    targets = Targets({stamps[1]: {BTC: .20}, stamps[3]: {}})
    engine = ScheduledEngine(run_id="qc037-test", strategy=targets, workspace_root=tmp_path,
                             risk_config=RiskConfig(min_order_notional_usd=1),
                             broker=SimulatedBroker(VenueCostConfig()), is_swap=True)
    result = engine.run_backtest({BTC: prices}, start_utc=stamps[0].isoformat(),
                                 end_utc=stamps[-1].isoformat(), fresh_opens_only=True)
    assert [fill.timestamp for fill in result.ledger.fills] == [stamps[1], stamps[3]]
    assert result.snapshots.iloc[0]["gross_exposure"] == 0
    assert result.snapshots.iloc[-1]["gross_exposure"] == 0
