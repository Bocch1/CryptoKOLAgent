"""Long-only structural expansion policy for offline BTC spot research."""
from dataclasses import replace

from cryptokolagent.analysis.market_structure.replay_swings import DailyStructure
from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision
from cryptokolagent.strategies.swing.quant_event_driven import QuantEventDriven


class SpotStructureBreakout(QuantEventDriven):
    def __init__(self) -> None:
        super().__init__(align_failed_reversal=True, confirm_trigger_wick=True)

    def close(self, candle: Candle, daily: DailyStructure) -> Decision:
        decision = super().close(candle, daily)
        eligible = tuple(setup for setup in decision.setups if setup.side > 0 and daily.trend >= 0)
        if eligible == decision.setups:
            return decision
        return replace(decision, setups=eligible)
