"""Closed-bar input port for independent swing policies."""
from typing import Protocol

from cryptokolagent.analysis.market_structure.replay_swings import DailyStructure
from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision


class ResearchPolicy(Protocol):
    def close(self, candle: Candle, daily: DailyStructure) -> Decision: ...
