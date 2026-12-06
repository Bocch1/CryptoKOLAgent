"""Closed-bar and provenance contracts for causal market analysis."""
from dataclasses import dataclass
from datetime import datetime, timezone

@dataclass(frozen=True)
class Candle:
    open_time_utc: datetime
    close_time_utc: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

    def __post_init__(self) -> None:
        if self.open_time_utc.tzinfo is None or self.close_time_utc.tzinfo is None:
            raise ValueError("Candle timestamps must include a timezone")
        if self.open_time_utc >= self.close_time_utc:
            raise ValueError("Candle close time must follow open time")
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("High price is inconsistent with candle body")
        if self.low > min(self.open, self.close, self.high):
            raise ValueError("Low price is inconsistent with candle body")
        if self.volume < 0:
            raise ValueError("Candle volume cannot be negative")

@dataclass(frozen=True)
class MarketSnapshot:
    instrument_id: str
    asof_utc: datetime
    closed_candles: tuple[Candle, ...]
    source_id: str
    features_version: str

    def __post_init__(self) -> None:
        if self.asof_utc.tzinfo is None:
            raise ValueError("Snapshot as-of time must include a timezone")
        if any(c.close_time_utc > self.asof_utc for c in self.closed_candles):
            raise ValueError("Future candle detected in snapshot")
