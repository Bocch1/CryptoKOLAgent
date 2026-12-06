"""Daily structure, 4H liquidity sweep, structure shift and passive retest."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime

from cryptokolagent.analysis.market_structure.replay_swings import ConfirmedSwings, DailyStructure, Pivot
from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision, Setup
from cryptokolagent.domain.sentiment import FearGreedReading


@dataclass(frozen=True)
class Sweep:
    side: int
    level: Pivot
    target: Pivot
    shift: float
    stop: float
    origin_at: datetime
    armed_at: datetime | None = None
    sentiment: FearGreedReading | None = None

    @property
    def identity(self) -> str:
        return f"smc:{self.side}:{self.level.origin_at.isoformat()}:{self.origin_at.isoformat()}"


class MultiScaleSmartMoney:
    def __init__(self, *, require_sentiment: bool = False, extend_unreached_target: bool = False) -> None:
        self.require_sentiment = require_sentiment
        self.extend_unreached_target = extend_unreached_target
        self.swings = ConfirmedSwings()
        self.active: Sweep | None = None
        self.last_swept: dict[int, datetime] = {}
        self.unreached_targets: set[Pivot] = set()

    def close(self, candle: Candle, daily: DailyStructure) -> Decision:
        if self.extend_unreached_target:
            self.unreached_targets = {
                pivot for pivots, side, price in (
                    (self.swings.highs, 1, candle.high), (self.swings.lows, -1, candle.low),
                )
                for pivot in pivots if pivot in self.unreached_targets and side * (pivot.price - price) > 0
            }
        if self.active is None:
            decision = self._detect(candle, daily.trend, daily.sentiment)
        else:
            decision = self._advance(candle, daily.trend, self.active)
        self.swings.close(candle)
        if self.extend_unreached_target:
            for pivots in (self.swings.highs, self.swings.lows):
                if pivots and pivots[-1].known_at == candle.close_time_utc:
                    self.unreached_targets.add(pivots[-1])
        return decision

    def _detect(self, candle: Candle, side: int, sentiment: FearGreedReading | None) -> Decision:
        if not side or not self.swings.highs or not self.swings.lows:
            return Decision()
        high, low = self.swings.highs[-1], self.swings.lows[-1]
        swept, objective = (low, high) if side > 0 else (high, low)
        if self.last_swept.get(side) == swept.origin_at:
            return Decision()
        stop, shift = (candle.low, candle.high) if side > 0 else (candle.high, candle.low)
        if not (
            side * (swept.price - stop) > 0
            and side * (candle.close - swept.price) > 0
            and side * (objective.price - shift) > 0
        ):
            return Decision()
        self.last_swept[side] = swept.origin_at
        if self.require_sentiment:
            if sentiment is None or sentiment.available_at > candle.close_time_utc:
                return Decision(events=("SMC_SENTIMENT_UNAVAILABLE",))
            if not sentiment.supports_pullback(side):
                return Decision(events=("SMC_SENTIMENT_CONTEXT_REJECTED",))
        events = ("LIQUIDITY_SWEPT_AND_RECLAIMED",)
        if self.extend_unreached_target:
            opposing = self.swings.highs if side > 0 else self.swings.lows
            if len(opposing) == 2:
                older = opposing[0]
                if older in self.unreached_targets and side * (older.price - objective.price) > 0:
                    objective = older
                    events += ("SMC_UNREACHED_TARGET_SELECTED",)
        self.active = Sweep(side, swept, objective, shift, stop, candle.open_time_utc, sentiment=sentiment)
        return Decision(regime_active=True, events=events)

    def _advance(self, candle: Candle, daily_trend: int, state: Sweep) -> Decision:
        side = state.side
        adverse, favorable = (candle.low, candle.high) if side > 0 else (candle.high, candle.low)
        if (
            daily_trend != side
            or side * (adverse - state.stop) <= 0
            or side * (favorable - state.target.price) >= 0
        ):
            self.active = None
            # Opposite daily structure can close an existing position at the next open.
            # A wick touching the target or stop is handled by simulated execution.
            exit_reason = "SMC_DAILY_BIAS_INVALIDATED" if daily_trend != side else None
            return Decision(exit_reason=exit_reason, events=("SMC_SETUP_RETIRED",), exit_event_id=state.identity,
                            exit_evidence=(("direction", side), ("daily_trend", daily_trend)))

        first_confirmation = state.armed_at is None
        if first_confirmation:
            if side * (candle.close - state.shift) <= 0:
                return Decision(regime_active=True)
            state = replace(state, armed_at=candle.close_time_utc)
            self.active = state

        setup = Setup(
            "reclaim_retest", side, state.stop, state.target.price, state.armed_at, state.origin_at,
            "DAILY_BIAS_SWEEP_SHIFT_RETEST", state.shift, state.identity, state.level.price,
            single_use=True, sentiment=state.sentiment,
            evidence=(("daily_trend", daily_trend), ("sweep_wick", state.stop), ("structure_trigger", state.shift)),
        )
        events = ("STRUCTURE_SHIFT_CONFIRMED",) if first_confirmation else ()
        return Decision((setup,), regime_active=True, events=events)
