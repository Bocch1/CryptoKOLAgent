"""Policy definitions used by the earlier offline comparison scripts."""
from functools import partial

from cryptokolagent.risk.replay_sizing import RiskLimits
from cryptokolagent.strategies.replay_registry import ReplayStrategy, STRATEGIES
from cryptokolagent.strategies.swing.adaptive_regime_grid import AdaptiveRegimeGrid
from cryptokolagent.strategies.swing.dow_wave_spot import DowWaveSpot
from cryptokolagent.strategies.swing.multi_scale_smart_money import MultiScaleSmartMoney
from cryptokolagent.strategies.swing.quant_event_driven import QuantEventDriven


HISTORICAL_STRATEGIES = {
    **STRATEGIES,
    **{
        strategy.id: strategy for strategy in (
            ReplayStrategy("quant_event_driven", "Quantitative Event-Driven", "local-v1", QuantEventDriven),
            ReplayStrategy("quant_event_retest", "Quantitative Event-Driven · Retest", "local-v1",
                           partial(QuantEventDriven, passive_retest=True)),
            ReplayStrategy("quant_event_wick_confirmed", "Quantitative Event-Driven Wick Confirmation", "local-v1",
                           partial(QuantEventDriven, align_failed_reversal=True, confirm_trigger_wick=True)),
            ReplayStrategy("smart_money", "Multi-Scale Smart Money", "local-v2", MultiScaleSmartMoney),
            ReplayStrategy("smart_money_context", "Multi-Scale Smart Money · Sentiment Context", "local-v2",
                           MultiScaleSmartMoney, needs_fear_greed=True),
            ReplayStrategy("smart_money_unreached_target", "Multi-Scale Smart Money Unreached Target", "local-v1",
                           partial(MultiScaleSmartMoney, require_sentiment=True, extend_unreached_target=True),
                           needs_fear_greed=True),
            ReplayStrategy("adaptive_grid", "Adaptive Regime Grid", "local-v2", AdaptiveRegimeGrid,
                           RiskLimits(max_positions=2)),
            ReplayStrategy("adaptive_grid_reclaim", "Adaptive Regime Grid · Rung Reclaim", "local-v1",
                           partial(AdaptiveRegimeGrid, require_reclaim=True), RiskLimits(max_positions=2)),
            ReplayStrategy("spot_dow_wave", "Dow Wave · Structure Control", "local-v1",
                           partial(DowWaveSpot, require_sentiment=False),
                           RiskLimits(cash_only=True), market_type="SPOT"),
        )
    },
}
