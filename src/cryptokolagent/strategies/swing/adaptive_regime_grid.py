"""Bounded passive ladder enabled only in a confirmed, low-directional regime."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from statistics import median

from cryptokolagent.analysis.market_structure.replay_swings import ConfirmedSwings, DailyStructure, Pivot
from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision, Setup

RANGE_LOOKBACK = 18
MAX_SIDE_RUNGS = 2


@dataclass(frozen=True)
class GridRange:
    lower: Pivot
    upper: Pivot
    spacing: float
    rungs: int

    @property
    def identity(self) -> str:
        return f"grid:{self.lower.origin_at.isoformat()}:{self.upper.origin_at.isoformat()}"

    @property
    def midpoint(self) -> float:
        return (self.lower.price + self.upper.price) / 2


class AdaptiveRegimeGrid:
    def __init__(self, *, require_reclaim: bool = False) -> None:
        self.require_reclaim = require_reclaim
        self.swings = ConfirmedSwings()
        self.recent: deque[Candle] = deque(maxlen=RANGE_LOOKBACK + 1)
        self.active: GridRange | None = None
        self.retired: str | None = None
        self.disabled_sides: set[int] = set()

    def close(self, candle: Candle, daily: DailyStructure) -> Decision:
        self.recent.append(candle)
        self.swings.close(candle)
        range_was_known = self.active is not None
        events = []
        if self.active is not None:
            current = self.active
            for side, breached in ((1, candle.low <= current.lower.price), (-1, candle.high >= current.upper.price)):
                if breached and side not in self.disabled_sides:
                    self.disabled_sides.add(side)
                    events.append("GRID_EDGE_STOPPED")
            if daily.trend or not current.lower.price < candle.close < current.upper.price or len(self.disabled_sides) == 2:
                self.retired = current.identity
                self.active = None
                return Decision(exit_reason="GRID_RANGE_INVALIDATED", events=(*events, "GRID_RANGE_RETIRED"))
        elif daily.ready and daily.trend == 0:
            self.active = self._detect(candle)
            if self.active:
                self.disabled_sides.clear()
                events.append("GRID_RANGE_ACTIVATED")

        if self.active is None:
            return Decision()
        if self.require_reclaim and not range_was_known:
            return Decision(regime_active=True, events=tuple(events))
        return Decision(self._setups(candle, self.active), regime_active=True, events=tuple(events))

    def _detect(self, candle: Candle) -> GridRange | None:
        if len(self.recent) <= RANGE_LOOKBACK or len(self.swings.lows) < 2 or len(self.swings.highs) < 2:
            return None
        old_low, new_low = self.swings.lows
        old_high, new_high = self.swings.highs
        ordered = sorted(((pivot.origin_at, side) for pivot, side in (
            (old_low, -1), (new_low, -1), (old_high, 1), (new_high, 1),
        )))
        if len({origin for origin, _ in ordered}) != 4:
            return None
        if [side for _, side in ordered] not in ([-1, 1, -1, 1], [1, -1, 1, -1]):
            return None
        if candle.close_time_utc - ordered[0][0] > timedelta(days=7):
            return None

        lower = min(self.swings.lows, key=lambda pivot: pivot.price)
        upper = max(self.swings.highs, key=lambda pivot: pivot.price)
        width = upper.price - lower.price
        if width <= 0 or not (lower.price < candle.low <= candle.high < upper.price):
            return None
        drift = max(abs(old_low.price - new_low.price), abs(old_high.price - new_high.price))
        if drift > 0.2 * width:
            return None

        bars = tuple(self.recent)
        transitions = tuple(zip(bars, bars[1:]))
        path = sum(abs(after.close - before.close) for before, after in transitions)
        if path == 0 or abs(bars[-1].close - bars[0].close) > path / 3:
            return None
        typical_range = median(
            max(after.high - after.low, abs(after.high - before.close), abs(after.low - before.close))
            for before, after in transitions
        )
        spacing = max(width / 8, typical_range)
        rungs = min(MAX_SIDE_RUNGS, int((width / 2) / spacing))
        if rungs < 1:
            return None
        candidate = GridRange(lower, upper, spacing, rungs)
        return candidate if candidate.identity != self.retired else None

    def _setups(self, candle: Candle, current: GridRange) -> tuple[Setup, ...]:
        setups = []
        for side, anchor in ((1, current.lower), (-1, current.upper)):
            if side in self.disabled_sides:
                continue
            for rung in range(1, current.rungs + 1):
                entry = anchor.price + side * current.spacing * rung
                distance_to_center = side * (current.midpoint - entry)
                if side * (candle.close - entry) > 0 and distance_to_center > 0:
                    if self.require_reclaim:
                        wick = candle.low if side > 0 else candle.high
                        if side * (wick - entry) >= 0:
                            continue
                        target = current.midpoint
                        reason = "CONFIRMED_RANGE_RUNG_RECLAIM"
                    else:
                        target = entry + side * min(current.spacing, distance_to_center)
                        reason = "CONFIRMED_MEAN_REVERTING_RANGE"
                    setups.append(Setup(
                        f"{side}:{rung}", side, anchor.price, target, candle.close_time_utc, anchor.origin_at,
                        reason, entry, event_id=current.identity, source_level=anchor.price,
                    ))
        return tuple(setups)
