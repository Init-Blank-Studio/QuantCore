"""Frozen BLEND-85-15 with an account-wide S2-D failover."""

from hashlib import sha256
from pathlib import Path

import pandas as pd

from quantcore.data.live_oi_feed import BAR, OIBatch, load_outage, market_features, save_outage
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy

BLEND_TIER = "tsmom_cov_oi_blend"
BLEND_START = pd.Timestamp("2026-12-01T00:00:00+00:00")
FROZEN_RESEARCH_SHA256 = "86b6abc172dd78300dca29c022d67b4ac6511cf3fd42ce4989a443255ffc92cb"


def blend_code_fingerprint():
    root = Path(__file__).resolve().parents[1]
    paths = (
        "data/live_oi_feed.py",
        "research/study_s2e_combo.py",
        "research/wave3_oi_basis.py",
        "strategies/_strategy2_weights.py",
        "strategies/tsmom_cov_oi_blend.py",
        "strategies/tsmom_cov_vol_target.py",
        "strategies/tsmom_multispeed.py",
    )
    files = {path: (root / path).read_bytes().replace(b"\r\n", b"\n") for path in paths}
    manifest = "\n".join(f"{path} {sha256(source).hexdigest()}" for path, source in files.items())
    return sha256(manifest.encode("ascii")).hexdigest()


class CovOIBlendStrategy(BaseStrategy):
    name = BLEND_TIER
    rebalance_every_n_bars = 6
    slow_rebalance_bars = 12
    backtest_history_bars = CovVolTargetTSMOMStrategy.backtest_history_bars
    fast_share = 0.85

    def __init__(self):
        self.core = CovVolTargetTSMOMStrategy()
        self.prepare((), OIBatch(error="OI batch has not been loaded"))

    def prepare(self, symbols, batch, *, anchor=BLEND_START, last_failure=None):
        self._symbols = tuple(symbols)
        self._batch = batch
        self._anchor = anchor
        self.last_failure = last_failure
        self._features = {symbol: market_features(frame) for symbol, frame in batch.markets.items()}
        self._slow_targets = {}

    def prepare_forward(self, symbols, batch, data_path, account, *, anchor=BLEND_START):
        try:
            last_failure = load_outage(data_path, account)
            if last_failure is not None and (last_failure.tzinfo is None or pd.isna(last_failure)):
                raise ValueError("Invalid stored outage timestamp")
        except (OSError, KeyError, TypeError, ValueError):
            last_failure = None
            batch = OIBatch(error="OI outage state unavailable")
        self.prepare(symbols, batch, anchor=anchor, last_failure=last_failure)

    def check_forward(self, bar_ts, data_path, account):
        reason = self.fallback_reason(bar_ts)
        if reason and (self.last_failure is None or self.last_failure < bar_ts):
            self.last_failure = bar_ts
            try:
                save_outage(data_path, account, bar_ts)
            except OSError:
                reason += "; OI outage state could not be saved"
        return {"oi_fallback_active": reason is not None, "oi_fallback_reason": reason}

    def _bucket(self, bar_ts):
        span = self.slow_rebalance_bars * BAR
        return self._anchor + ((bar_ts - self._anchor) // span) * span

    def fallback_reason(self, bar_ts):
        if self._batch.error:
            return self._batch.error
        slow_bar = self._bucket(bar_ts)
        if self.last_failure is not None and slow_bar <= self.last_failure <= bar_ts:
            return "OI overlay waiting for the next scheduled refresh after a data gap"
        required = pd.date_range(slow_bar, bar_ts, freq=BAR)
        missing = [symbol for symbol in self._symbols if symbol not in self._features
                   or not self._features[symbol][1].reindex(required, fill_value=False).all()]
        if missing:
            return "Stale or incomplete Binance OI/basis/funding: " + ", ".join(missing)
        return None

    def compute_targets(self, history, bar_ts):
        core = self.core.compute_targets(history, bar_ts)
        if self.fallback_reason(bar_ts):
            if self.last_failure is None or self.last_failure < bar_ts:
                self.last_failure = bar_ts
            return core
        from quantcore.research.study_s2e_combo import net_targets
        from quantcore.research.wave3_oi_basis import DerivativeStrategy, signals

        slow_bar = self._bucket(bar_ts)
        if slow_bar not in self._slow_targets:
            choices = {symbol: signals(self._features[symbol][0].loc[:slow_bar]) for symbol in self._symbols}
            histories = {symbol: self._batch.markets[symbol].loc[:slow_bar] for symbol in self._symbols}
            self._slow_targets[slow_bar] = DerivativeStrategy("S3-B2", choices).compute_targets(histories, slow_bar)
        return net_targets(core, self._slow_targets[slow_bar], self.fast_share)
