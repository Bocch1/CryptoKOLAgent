"""Smart Money continuation toward verified, unreached daily liquidity."""
from dataclasses import replace

from cryptokolagent.analysis.market_structure.replay_swings import DailyStructure, Pivot
from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision
from cryptokolagent.strategies.swing.multi_scale_smart_money import MultiScaleSmartMoney


class SmartMoneyDailyLiquidity(MultiScaleSmartMoney):
    def __init__(self) -> None:
        super().__init__(require_sentiment=True, extend_unreached_target=True)
        self.unreached_daily: set[Pivot] = set()

    def close(self, candle: Candle, daily: DailyStructure) -> Decision:
        self.unreached_daily = {
            pivot
            for pivots, side, price in ((daily.highs, 1, candle.high), (daily.lows, -1, candle.low))
            for pivot in pivots
            if (pivot in self.unreached_daily or pivot.known_at == candle.close_time_utc)
            and side * (pivot.price - price) > 0
        }
        active_before = self.active
        decision = super().close(candle, daily)
        if active_before is not None or self.active is None:
            return decision

        sweep = self.active
        pivots = daily.highs if sweep.side > 0 else daily.lows
        farther_targets = [
            pivot for pivot in pivots
            if pivot in self.unreached_daily and sweep.side * (pivot.price - sweep.target.price) > 0
        ]
        if not farther_targets:
            return decision
        target = min(farther_targets, key=lambda pivot: sweep.side * (pivot.price - sweep.target.price))
        self.active = replace(sweep, target=target)
        return replace(decision, events=(*decision.events, "SMC_UNREACHED_DAILY_TARGET_SELECTED"))
