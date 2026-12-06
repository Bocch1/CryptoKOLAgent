"""Independent classifications for assets, products, and trading horizons."""
from enum import Enum

class AssetClass(str, Enum):
    CRYPTO = "crypto"
    EQUITY = "equity"
    COMMODITY = "commodity"
    FX = "fx"
    INDEX = "index"
    RATE = "rate"

class InstrumentType(str, Enum):
    SPOT = "spot"
    EQUITY_SHARE = "equity_share"
    ETF = "etf"
    PERPETUAL_FUTURE = "perpetual_future"
    DATED_FUTURE = "dated_future"
    OPTION = "option"

class TradingStyle(str, Enum):
    SCALPING = "scalping"
    INTRADAY = "intraday"
    SWING = "swing"
    POSITION = "position"

class StrategyStatus(str, Enum):
    RESEARCH = "research"
    SHADOW = "shadow"
    FROZEN_PAPER = "frozen_paper"
    APPROVED = "approved"
    RETIRED = "retired"

class OpportunityStatus(str, Enum):
    NO_TRADE = "no_trade"
    WATCH = "watch"
    READY = "ready"
    INVALIDATED = "invalidated"
