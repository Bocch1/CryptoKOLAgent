"""Exchange-specific financial product identity and trade capability checks."""
from dataclasses import dataclass
from .enums import AssetClass, InstrumentType

_COMPATIBILITY = {
    AssetClass.CRYPTO: {InstrumentType.SPOT, InstrumentType.PERPETUAL_FUTURE,
                        InstrumentType.DATED_FUTURE, InstrumentType.OPTION},
    AssetClass.EQUITY: {InstrumentType.EQUITY_SHARE, InstrumentType.ETF,
                        InstrumentType.OPTION},
    AssetClass.COMMODITY: {InstrumentType.SPOT, InstrumentType.DATED_FUTURE,
                           InstrumentType.OPTION},
    AssetClass.FX: {InstrumentType.SPOT, InstrumentType.DATED_FUTURE,
                    InstrumentType.OPTION},
    AssetClass.INDEX: {InstrumentType.ETF, InstrumentType.DATED_FUTURE,
                       InstrumentType.OPTION},
    AssetClass.RATE: {InstrumentType.DATED_FUTURE, InstrumentType.OPTION},
}

@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    venue: str
    asset_class: AssetClass
    instrument_type: InstrumentType
    quote_currency: str
    contract_multiplier: float = 1.0
    lot_size: float = 0.00000001
    tick_size: float = 0.00000001

    def __post_init__(self) -> None:
        if not self.symbol or not self.venue or not self.quote_currency:
            raise ValueError("Instrument identity fields must not be empty")
        if self.instrument_type not in _COMPATIBILITY[self.asset_class]:
            raise ValueError("Instrument type is incompatible with asset class")
        if min(self.contract_multiplier, self.lot_size, self.tick_size) <= 0:
            raise ValueError("Instrument multiplier, lot size and tick size must be positive")

    @property
    def instrument_id(self) -> str:
        return f"{self.venue}:{self.symbol}:{self.instrument_type.value}"


def translate_legacy_market_type(value: str) -> InstrumentType:
    aliases = {
        "SPOT": InstrumentType.SPOT,
        "PERPETUAL": InstrumentType.PERPETUAL_FUTURE,
        "FUTURES": InstrumentType.PERPETUAL_FUTURE,
        "DATED_FUTURE": InstrumentType.DATED_FUTURE,
        "DELIVERY": InstrumentType.DATED_FUTURE,
        "EQUITY": InstrumentType.EQUITY_SHARE,
        "OPTION": InstrumentType.OPTION,
    }
    try:
        return aliases[value.upper().strip()]
    except KeyError as exc:
        raise ValueError(f"Unknown legacy market type: {value!r}") from exc
