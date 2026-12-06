"""Long-only spot continuation after a confirmed corrective wave."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

from cryptokolagent.analysis.market_structure.replay_swings import ConfirmedSwings, DailyStructure, Pivot
from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision, Setup, StopUpdate
from cryptokolagent.domain.sentiment import FearGreedReading

POSITION = "spot_correction"


@dataclass(frozen=True)
class Correction:
    peak: Pivot
    bounce: Pivot
    trough: Pivot
    primary_floor: Pivot
    fear: FearGreedReading | None
    first_low: Pivot
    armed_at: datetime | None = None
    trail: float | None = None

    @property
    def event_id(self) -> str:
        return f"spot-abc:{self.trough.origin_at.isoformat()}"


class DowWaveSpot:
    def __init__(self, *, require_sentiment: bool = True) -> None:
        self.require_sentiment = require_sentiment
        self.swings = ConfirmedSwings()
        self.points: deque[tuple[int, Pivot]] = deque(maxlen=4)
        self.last_fear: FearGreedReading | None = None
        self.active: Correction | None = None

    def _update_pivots(self, candle: Candle) -> bool:
        if self.swings.window and (
            self.swings.window[-1].close_time_utc + timedelta(milliseconds=1) != candle.open_time_utc
        ):
            self.points.clear()
            self.swings.window.clear()
        self.swings.close(candle)
        confirmed = [(sign, pivots[-1]) for sign, pivots in ((1, self.swings.highs), (-1, self.swings.lows))
                     if pivots and pivots[-1].known_at == candle.close_time_utc]
        if len(confirmed) != 1:
            return False
        sign, pivot = confirmed[0]
        if self.points and self.points[-1][0] == sign:
            prior = self.points[-1][1]
            if sign * (pivot.price - prior.price) <= 0:
                return False
            self.points.pop()
        self.points.append((sign, pivot))
        return sign == -1

    def close(self, candle: Candle, daily: DailyStructure) -> Decision:
        reading = daily.sentiment
        if reading is not None and reading.available_at <= candle.close_time_utc and reading.supports_pullback(1):
            self.last_fear = reading
        new_low = self._update_pivots(candle)
        if self.active is not None:
            return self._advance(candle, daily, self.active, new_low)
        if not new_low or daily.trend != 1 or tuple(side for side, _ in self.points) != (1, -1, 1, -1):
            return Decision()
        peak, first_low, bounce, trough = (point for _, point in self.points)
        floor = next((pivot for pivot in reversed(daily.lows) if pivot.known_at < first_low.origin_at), None)
        if (
            floor is None or not peak.price > bounce.price > first_low.price > trough.price > floor.price
            or any(bar.high >= peak.price for bar in self.swings.window if bar.open_time_utc >= trough.origin_at)
        ):
            return Decision()
        fear = self.last_fear
        if fear is not None and fear.available_at < first_low.origin_at:
            fear = None
        if self.require_sentiment and fear is None:
            return Decision(events=("SPOT_CORRECTION_WITHOUT_FEAR",))
        self.active = Correction(peak, bounce, trough, floor, fear, first_low)
        decision = self._advance(candle, daily, self.active, new_low=False)
        return replace(decision, events=("SPOT_ABC_CORRECTION_CONFIRMED", *decision.events))

    def _advance(self, candle: Candle, daily: DailyStructure, wave: Correction, new_low: bool) -> Decision:
        if daily.trend == -1 or candle.close <= wave.primary_floor.price:
            self.active = None
            return Decision(
                exit_reason="SPOT_DOW_TREND_INVALIDATED", exit_event_id=wave.event_id,
                events=("SPOT_DOW_TREND_INVALIDATED",),
                exit_evidence=(("daily_trend", daily.trend), ("daily_support", wave.primary_floor.price),
                               ("confirmation_close", candle.close)),
            )
        if wave.armed_at is None:
            if candle.low < wave.trough.price or candle.high >= wave.peak.price:
                self.active = None
                return Decision(events=("SPOT_WAVE_INVALIDATED",))
            if daily.trend != 1 or candle.close <= wave.bounce.price:
                return Decision(regime_active=True)
            self.active = replace(wave, armed_at=candle.close_time_utc)
            setup = Setup(
                POSITION, 1, wave.trough.price, wave.peak.price, candle.close_time_utc,
                wave.trough.origin_at, "DOW_ABC_WAVE_RECLAIM", event_id=wave.event_id,
                source_level=wave.bounce.price, single_use=True, sentiment=wave.fear,
                evidence=(("daily_support", wave.primary_floor.price), ("daily_trend", daily.trend),
                          ("wave_a_low", wave.first_low.price), ("wave_c_low", wave.trough.price),
                          ("wave_peak", wave.peak.price), ("confirmation_close", candle.close)),
            )
            return Decision((setup,), regime_active=True, events=("SPOT_B_WAVE_RECLAIMED",))
        if candle.low <= (wave.trail or wave.trough.price) or candle.high > wave.peak.price:
            self.active = None
            return Decision()
        if new_low:
            pivot = self.swings.lows[-1]
            if pivot.origin_at > wave.armed_at and max(wave.bounce.price, wave.trail or 0) < pivot.price < wave.peak.price:
                self.active = replace(wave, trail=pivot.price)
                return Decision(
                    regime_active=True,
                    stop_updates=(StopUpdate(
                        POSITION, pivot.price, pivot.known_at, pivot.origin_at, wave.event_id,
                        (("breakout_boundary", wave.bounce.price), ("previous_stop", wave.trail or wave.trough.price),
                         ("direction", 1), ("confirmation_close", candle.close)),
                    ),),
                    events=("SPOT_CONFIRMED_HIGHER_LOW_TRAIL",),
                )
        return Decision(regime_active=True)
