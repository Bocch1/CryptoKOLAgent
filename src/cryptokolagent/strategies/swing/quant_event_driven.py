"""Local event-driven candidate based on accepted and failed daily breakouts."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime

from cryptokolagent.analysis.market_structure.replay_swings import ConfirmedSwings, DailyStructure
from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision, Evidence, Setup, StopUpdate

LOOKBACK_DAYS = 20
POSITION = "breakout"


@dataclass(frozen=True)
class Breakout:
    side: int
    lower: float
    upper: float
    started_at: datetime
    lowest: float
    highest: float
    stop_anchor_at: datetime
    trigger_wick: float
    accepted_at: datetime | None = None
    extreme_at: datetime | None = None
    protective_level: float | None = None
    retest_open: bool = False

    @property
    def level(self) -> float:
        return self.upper if self.side > 0 else self.lower

    @property
    def identity(self) -> str:
        return f"qd:{self.side}:{self.started_at.isoformat()}"

    @property
    def range_evidence(self) -> Evidence:
        return (("range_days", LOOKBACK_DAYS), ("range_low", self.lower), ("range_high", self.upper))

    def update_extremes(self, candle: Candle) -> Breakout:
        long = self.side > 0
        new_stop = candle.low < self.lowest if long else candle.high > self.highest
        new_extreme = candle.high > self.highest if long else candle.low < self.lowest
        return replace(
            self, lowest=min(self.lowest, candle.low), highest=max(self.highest, candle.high),
            stop_anchor_at=candle.open_time_utc if new_stop else self.stop_anchor_at,
            extreme_at=candle.open_time_utc if new_extreme else self.extreme_at,
        )


class QuantEventDriven:
    def __init__(
        self, *, passive_retest: bool = False, align_failed_reversal: bool = False,
        confirm_trigger_wick: bool = False,
    ) -> None:
        self.passive_retest = passive_retest
        self.align_failed_reversal = align_failed_reversal
        self.confirm_trigger_wick = confirm_trigger_wick
        self.breakout: Breakout | None = None
        self.previous_close: float | None = None
        self.swings = ConfirmedSwings()

    def close(self, candle: Candle, daily: DailyStructure) -> Decision:
        self.swings.close(candle)
        if self.breakout is None:
            decision = self._watch(candle, daily)
        else:
            decision = self._advance(candle, self.breakout, daily.trend)
        self.previous_close = candle.close
        return decision

    def _watch(self, candle: Candle, daily: DailyStructure) -> Decision:
        # Freeze the reference before the 4H decision bar opened.
        known_days = [bar for bar in daily.candles if bar.close_time_utc < candle.open_time_utc]
        if self.previous_close is None or len(known_days) < LOOKBACK_DAYS:
            return Decision()
        recent = known_days[-LOOKBACK_DAYS:]
        upper = max(bar.high for bar in recent)
        lower = min(bar.low for bar in recent)
        side = 0
        if self.previous_close <= upper < candle.close:
            side = 1
        elif self.previous_close >= lower > candle.close:
            side = -1
        if not side:
            return Decision()
        self.breakout = Breakout(
            side, lower, upper, candle.close_time_utc, candle.low, candle.high,
            candle.open_time_utc, candle.high if side > 0 else candle.low, extreme_at=candle.open_time_utc,
        )
        return Decision(regime_active=True, events=("BREAKOUT_CANDIDATE",))

    def _advance(self, candle: Candle, previous: Breakout, daily_trend: int) -> Decision:
        event = previous.update_extremes(candle)
        outside = event.side * (candle.close - event.level) > 0
        if not outside:
            self.breakout = None
            if event.accepted_at is None:
                return Decision(events=("BREAKOUT_REJECTED",))
            return self._failed(candle, event, daily_trend)
        if event.accepted_at is None:
            if self.confirm_trigger_wick and event.side * (candle.close - event.trigger_wick) <= 0:
                self.breakout = event
                return Decision(regime_active=True, events=("BREAKOUT_AWAITING_TRIGGER_WICK_CLOSE",))
            stop = event.lowest if event.side > 0 else event.highest
            retest_open = self.passive_retest and event.side * (event.level - stop) > 0
            event = replace(
                event, accepted_at=candle.close_time_utc, protective_level=stop, retest_open=retest_open,
            )
            self.breakout = event
            if self.passive_retest:
                return Decision(self._retest(event), regime_active=True, events=("BREAKOUT_ACCEPTED",))
            setup = Setup(
                POSITION, event.side, stop, None, candle.close_time_utc, event.stop_anchor_at,
                "CONFIRMED_DAILY_BREAKOUT", event_id=event.identity, source_level=event.level, single_use=True,
                evidence=(*event.range_evidence, ("confirmation_close", candle.close)),
            )
            return Decision((setup,), regime_active=True, events=("BREAKOUT_ACCEPTED",))

        adverse = candle.low if event.side > 0 else candle.high
        if event.protective_level is not None and event.side * (adverse - event.protective_level) <= 0:
            self.breakout = None
            return Decision(events=("BREAKOUT_CONTINUATION_ENDED",))
        pivots = self.swings.lows if event.side > 0 else self.swings.highs
        if pivots:
            pivot = pivots[-1]
            if (
                pivot.origin_at > event.accepted_at
                and pivot.known_at == candle.close_time_utc
                and event.side * (pivot.price - event.level) > 0
                and (event.protective_level is None or event.side * (pivot.price - event.protective_level) > 0)
            ):
                evidence = (*event.range_evidence, ("breakout_boundary", event.level),
                            ("direction", event.side), ("confirmation_close", candle.close))
                if event.protective_level is not None:
                    evidence += (("previous_stop", event.protective_level),)
                update = StopUpdate(POSITION, pivot.price, pivot.known_at, pivot.origin_at, event.identity, evidence)
                self.breakout = replace(event, protective_level=pivot.price, retest_open=False)
                return Decision(regime_active=True, stop_updates=(update,), events=("BREAKOUT_TRAIL_PROPOSED",))
        self.breakout = event
        return Decision(self._retest(event), regime_active=True)

    @staticmethod
    def _retest(event: Breakout) -> tuple[Setup, ...]:
        if not event.retest_open or event.accepted_at is None or event.protective_level is None:
            return ()
        return (Setup(
            POSITION, event.side, event.protective_level, None, event.accepted_at, event.stop_anchor_at,
            "ACCEPTED_DAILY_BREAKOUT_RETEST", limit=event.level, event_id=event.identity,
            source_level=event.level, single_use=True, evidence=event.range_evidence,
        ),)

    def _failed(self, candle: Candle, event: Breakout, daily_trend: int) -> Decision:
        side = -event.side
        target = event.lower if side < 0 else event.upper
        decisions = ()
        aligned = not self.align_failed_reversal or daily_trend == side
        evidence = (*event.range_evidence, ("confirmation_close", candle.close))
        if aligned and side * (target - candle.close) > 0:
            stop = event.highest if side < 0 else event.lowest
            decisions = (Setup(
                POSITION, side, stop, target, candle.close_time_utc, event.extreme_at or candle.open_time_utc,
                "ACCEPTED_BREAKOUT_FAILURE", event_id=f"{event.identity}:failure", source_level=event.level,
                single_use=True, evidence=(*evidence, ("daily_trend", daily_trend)),
            ),)
        return Decision(
            decisions, exit_reason="BREAKOUT_INVALIDATED",
            events=(("ACCEPTED_BREAKOUT_FAILED",) if aligned else
                    ("ACCEPTED_BREAKOUT_FAILED", "FAILURE_REVERSAL_DAILY_MISMATCH")),
            exit_event_id=event.identity, exit_evidence=(*evidence, ("breakout_boundary", event.level)),
        )
