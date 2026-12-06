"""Non-executing strategy interface. Only the risk layer can authorize trades."""
from typing import Protocol
from cryptokolagent.domain.market_data import MarketSnapshot
from cryptokolagent.domain.opportunities import Observation, TradePlan

class Strategy(Protocol):
    strategy_id: str

    def evaluate(self, snapshot: MarketSnapshot) -> tuple[Observation | TradePlan, ...]:
        ...
