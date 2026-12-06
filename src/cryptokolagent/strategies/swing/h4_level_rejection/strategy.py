"""Research-only placeholder: Strategy B does not expose order execution."""
from cryptokolagent.domain.enums import OpportunityStatus
from cryptokolagent.domain.market_data import MarketSnapshot
from cryptokolagent.domain.opportunities import Observation

class H4LevelRejectionResearch:
    strategy_id = "h4_level_rejection"

    def evaluate(self, snapshot: MarketSnapshot):
        return (Observation(self.strategy_id, snapshot.instrument_id,
                            snapshot.asof_utc, OpportunityStatus.NO_TRADE,
                            "RESEARCH_NOT_APPROVED"),)
