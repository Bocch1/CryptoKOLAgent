"""Apply closed daily context to swing strategies with an identical decision clock."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from datetime import datetime

from cryptokolagent.analysis.market_structure.replay_swings import ConfirmedSwings, DailyStructure
from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision
from cryptokolagent.domain.sentiment import FearGreedReading
from cryptokolagent.strategies.swing.replay_policy import ResearchPolicy


class PolicyTimeline:
    """Advance one fresh policy from chronological, already validated candles."""

    def __init__(
        self, policy: ResearchPolicy, daily_candles: Iterable[Candle], *,
        sentiment_at: Callable[[datetime], FearGreedReading | None] | None = None,
        reset_daily_swings_on_gap: bool = False,
    ) -> None:
        self.policy = policy
        self._daily_candles = iter(daily_candles)
        self._next_day = next(self._daily_candles, None)
        self._recent_days: deque[Candle] = deque(maxlen=64)
        self._daily_swings = ConfirmedSwings()
        self._daily = DailyStructure()
        self._last_signal: datetime | None = None
        self._sentiment_at = sentiment_at
        self._reset_daily_swings_on_gap = reset_daily_swings_on_gap
        self.context = self._daily

    def close(self, signal: Candle) -> Decision:
        if self._last_signal is not None and signal.open_time_utc <= self._last_signal:
            raise ValueError("Strategy signals must be chronological and non-overlapping")
        updated = False
        while self._next_day is not None and self._next_day.close_time_utc <= signal.close_time_utc:
            closed = self._next_day
            if self._recent_days:
                prior = self._recent_days[-1]
                if closed.open_time_utc <= prior.close_time_utc:
                    raise ValueError("Daily context must be chronological and non-overlapping")
                if self._reset_daily_swings_on_gap and (closed.open_time_utc - prior.open_time_utc).days > 1:
                    self._daily_swings.window.clear()
            self._recent_days.append(closed)
            self._daily_swings.close(closed)
            self._next_day = next(self._daily_candles, None)
            updated = True
        if updated:
            self._daily = self._daily_swings.daily_snapshot(self._recent_days)

        if self._sentiment_at is None:
            self.context = self._daily
        else:
            sentiment = self._sentiment_at(signal.close_time_utc)
            if sentiment is not None and sentiment.available_at > signal.close_time_utc:
                raise ValueError("Sentiment was unavailable at signal close")
            self.context = DailyStructure(self._daily.candles, self._daily.highs, self._daily.lows, sentiment)
        decision = self.policy.close(signal, self.context)
        if any(item.known_at > signal.close_time_utc for item in (*decision.setups, *decision.stop_updates)):
            raise ValueError("Policy produced an intent derived from a future timestamp")
        self._last_signal = signal.close_time_utc
        return decision
