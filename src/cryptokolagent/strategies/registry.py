"""Strategy discovery never implicitly enables execution or imports research code."""
from dataclasses import dataclass
from cryptokolagent.domain.enums import AssetClass, InstrumentType, TradingStyle, StrategyStatus

@dataclass(frozen=True)
class StrategySpec:
    strategy_id: str
    version: str
    asset_classes: frozenset[AssetClass]
    instrument_types: frozenset[InstrumentType]
    trading_styles: frozenset[TradingStyle]
    required_timeframes: tuple[str, ...]
    status: StrategyStatus

    def supports(self, asset: AssetClass, product: InstrumentType, style: TradingStyle) -> bool:
        return asset in self.asset_classes and product in self.instrument_types and style in self.trading_styles

class StrategyRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, StrategySpec] = {}

    def register(self, spec: StrategySpec) -> None:
        if spec.strategy_id in self._specs:
            raise ValueError(f"Duplicate strategy: {spec.strategy_id}")
        self._specs[spec.strategy_id] = spec

    def get(self, strategy_id: str) -> StrategySpec:
        return self._specs[strategy_id]

    def match(self, asset: AssetClass, product: InstrumentType, style: TradingStyle):
        return tuple(spec for spec in self._specs.values() if spec.supports(asset, product, style))

def builtin_registry() -> StrategyRegistry:
    registry = StrategyRegistry()
    registry.register(StrategySpec("daily_structure_flip", "v35",
        frozenset({AssetClass.CRYPTO}), frozenset({InstrumentType.PERPETUAL_FUTURE}),
        frozenset({TradingStyle.SWING}), ("1d", "1h"), StrategyStatus.FROZEN_PAPER))
    registry.register(StrategySpec("h4_level_rejection", "research",
        frozenset({AssetClass.CRYPTO}), frozenset({InstrumentType.PERPETUAL_FUTURE}),
        frozenset({TradingStyle.SWING}), ("4h", "1h"), StrategyStatus.RESEARCH))
    return registry
