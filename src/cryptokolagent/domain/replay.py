"""Contracts shared by causal research policies and simulated execution."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import isfinite

from cryptokolagent.domain.sentiment import FearGreedReading

Evidence = tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Setup:
    key: str
    side: int
    stop: float
    target: float | None
    known_at: datetime
    anchor_at: datetime
    reason: str
    limit: float | None = None
    event_id: str | None = None
    source_level: float | None = None
    single_use: bool = False
    sentiment: FearGreedReading | None = None
    evidence: Evidence = ()
    cash_fraction: float | None = None

    def __post_init__(self) -> None:
        if self.side not in {-1, 1} or not self.key or not self.reason:
            raise ValueError("Invalid replay setup identity")
        if self.single_use and not self.event_id:
            raise ValueError("A single-use setup requires an event ID")
        if self.cash_fraction is not None and (
            not 0 < self.cash_fraction <= 1 or self.side != 1 or self.limit is not None
            or self.target is not None or not self.single_use
        ):
            raise ValueError("Cash accumulation requires a single-use long market entry")
        if self.known_at.tzinfo is None or self.anchor_at.tzinfo is None or self.anchor_at > self.known_at:
            raise ValueError("Invalid replay setup timestamps")
        if self.sentiment is not None and self.sentiment.available_at > self.known_at:
            raise ValueError("Setup uses sentiment before it was available")
        prices = (self.stop, self.target, self.limit, self.source_level)
        if any(not isfinite(price) or price <= 0 for price in prices if price is not None):
            raise ValueError("Replay setup prices must be finite and positive")


@dataclass(frozen=True)
class StopUpdate:
    key: str
    price: float
    known_at: datetime
    anchor_at: datetime
    event_id: str | None = None
    evidence: Evidence = ()

    def __post_init__(self) -> None:
        if not self.key or not isfinite(self.price) or self.price <= 0:
            raise ValueError("Invalid protective stop update")
        if self.known_at.tzinfo is None or self.anchor_at.tzinfo is None or self.anchor_at > self.known_at:
            raise ValueError("Invalid stop update timestamps")


@dataclass(frozen=True)
class Decision:
    setups: tuple[Setup, ...] = ()
    exit_positions: bool = False
    regime_active: bool = False
    exit_reason: str | None = None
    stop_updates: tuple[StopUpdate, ...] = ()
    events: tuple[str, ...] = ()
    exit_event_id: str | None = None
    exit_evidence: Evidence = ()
