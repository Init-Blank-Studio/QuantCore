"""Base strategy contract guaranteeing strictly causal (<= bar_ts) inputs."""

from __future__ import annotations

from abc import ABC, abstractmethod
import pandas as pd


class BaseStrategy(ABC):
    """All strategies consume ONLY history up to bar_ts and emit target weights."""

    name: str = "base"
    backtest_history_bars: int = 300

    @abstractmethod
    def compute_targets(
        self,
        history: dict[str, pd.DataFrame],
        bar_ts: pd.Timestamp,
    ) -> dict[str, float]:
        """Return target portfolio weight per symbol (signed in [-1, 1] or [0, 1])."""
