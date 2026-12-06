"""Incremental pivots with explicit origin and confirmation timestamps."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime

from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.sentiment import FearGreedReading


@dataclass(frozen=True)
class Pivot:
    price: float
    origin_at: datetime
    known_at: datetime


@dataclass(frozen=True)
class DailyStructure:
    candles: tuple[Candle, ...] = ()
    highs: tuple[Pivot, ...] = ()
    lows: tuple[Pivot, ...] = ()
    sentiment: FearGreedReading | None = None

    @property
    def ready(self) -> bool:
        return len(self.highs) == len(self.lows) == 2

    @property
    def trend(self) -> int:
        if not self.ready:
            return 0
        older_high, newer_high = self.highs
        older_low, newer_low = self.lows
        if newer_high.price > older_high.price and newer_low.price > older_low.price:
            return 1
        if newer_high.price < older_high.price and newer_low.price < older_low.price:
            return -1
        return 0


class ConfirmedSwings:
    def __init__(self, radius: int = 2):
        if radius < 1:
            raise ValueError("Pivot radius must be positive")
        self.radius = radius
        self.window: deque[Candle] = deque(maxlen=2 * radius + 1)
        self.highs: deque[Pivot] = deque(maxlen=2)
        self.lows: deque[Pivot] = deque(maxlen=2)

    def close(self, candle: Candle) -> None:
        self.window.append(candle)
        if len(self.window) != self.window.maxlen:
            return
        center = self.window[self.radius]
        neighbors = [bar for i, bar in enumerate(self.window) if i != self.radius]
        if center.high > max(bar.high for bar in neighbors):
            self.highs.append(Pivot(center.high, center.open_time_utc, candle.close_time_utc))
        if center.low < min(bar.low for bar in neighbors):
            self.lows.append(Pivot(center.low, center.open_time_utc, candle.close_time_utc))

    def daily_snapshot(self, candles: deque[Candle]) -> DailyStructure:
        return DailyStructure(tuple(candles), tuple(self.highs), tuple(self.lows))

    @property
    def trend(self) -> int:
        return DailyStructure(highs=tuple(self.highs), lows=tuple(self.lows)).trend
