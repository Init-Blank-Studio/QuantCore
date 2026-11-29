"""QC-009 Family 1A: fixed multi-speed trend ensemble."""

from quantcore.strategies.trend_vol_target import TrendVolTargetStrategy


class MultiSpeedTSMOMStrategy(TrendVolTargetStrategy):
    backtest_history_bars = 362

    def __init__(self) -> None:
        super().__init__(
            name="tsmom_multispeed", lookbacks=(12, 36, 72, 168, 360), allow_short=True,
        )
