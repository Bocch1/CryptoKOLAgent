from datetime import datetime, timedelta, timezone

import pytest

from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision
from cryptokolagent.domain.sentiment import FearGreedReading
from cryptokolagent.strategies.swing.policy_timeline import PolicyTimeline


START = datetime(2024, 1, 1, tzinfo=timezone.utc)
TICK = timedelta(milliseconds=1)


def _bar(offset, hours):
    opened = START + timedelta(hours=offset)
    return Candle(opened, opened + timedelta(hours=hours) - TICK, 100, 110, 90, 100, 1)


class RecordContext:
    def __init__(self):
        self.contexts = []

    def close(self, candle, daily):
        self.contexts.append(daily)
        return Decision()


def test_policy_timeline_daily_context_becomes_visible_on_equal_close():
    policy = RecordContext()
    day = _bar(0, 24)
    timeline = PolicyTimeline(policy, [day, _bar(24, 24)])
    timeline.close(_bar(16, 4))
    timeline.close(_bar(20, 4))
    assert [ctx.candles for ctx in policy.contexts] == [(), (day,)]
    with pytest.raises(ValueError, match="chronological"):
        timeline.close(_bar(20, 4))


def test_policy_timeline_rejects_future_sentiment_before_policy_is_called():
    policy = RecordContext()
    reading = FearGreedReading(20, "Fear", START, START + timedelta(days=1))
    timeline = PolicyTimeline(policy, (), sentiment_at=lambda at: reading)
    with pytest.raises(ValueError, match="unavailable"):
        timeline.close(_bar(0, 4))
    assert not policy.contexts
