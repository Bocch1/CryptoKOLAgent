"""Frozen strategy policies for replay and market observation."""
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Literal

from cryptokolagent.risk.replay_sizing import RiskLimits
from cryptokolagent.strategies.swing.dow_wave_spot import DowWaveSpot
from cryptokolagent.strategies.swing.multi_scale_smart_money import MultiScaleSmartMoney
from cryptokolagent.strategies.swing.quant_event_driven import QuantEventDriven
from cryptokolagent.strategies.swing.replay_policy import ResearchPolicy


@dataclass(frozen=True)
class ReplayStrategy:
    id: str
    name: str
    version: str
    factory: Callable[[], ResearchPolicy]
    limits: RiskLimits = RiskLimits()
    needs_fear_greed: bool = False
    market_type: Literal["PERPETUAL", "SPOT"] = "PERPETUAL"
    accumulate_spot: bool = False

    def __post_init__(self) -> None:
        if (self.market_type == "SPOT") != self.limits.cash_only:
            raise ValueError("Replay market and account profile do not match")
        if self.accumulate_spot and self.market_type != "SPOT":
            raise ValueError("Accumulation requires a spot account")


STRATEGIES = MappingProxyType({
    strategy.id: strategy for strategy in (
        ReplayStrategy("quant_event_aligned", "Quantitative Event-Driven · Aligned Failure", "local-v1",
                       partial(QuantEventDriven, align_failed_reversal=True)),
        ReplayStrategy("smart_money_sentiment", "Multi-Scale Smart Money · Fear & Greed", "local-v1",
                       partial(MultiScaleSmartMoney, require_sentiment=True), needs_fear_greed=True),
        ReplayStrategy("spot_dow_wave_fear", "Dow Wave · Fear & Greed Spot", "local-v2",
                       DowWaveSpot, RiskLimits(cash_only=True), needs_fear_greed=True, market_type="SPOT",
                       accumulate_spot=True),
    )
})
