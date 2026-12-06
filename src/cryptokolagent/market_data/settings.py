"""Configuration shared by the standalone and compatibility data runtimes."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MarketDataSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    RAW_DATA_DIR: str = "data/rawdata"
    DATA_CACHE_DIR: str = "data/rawdata"
    CKA_LIVE_CACHE_DIR: str = "var/market_data/live"
    DATA_UPDATE_ENABLED: bool = True
    DATA_UPDATE_LOOKBACK_BARS: int = Field(250, ge=1)
    DATA_UPDATE_BATCH_SIZE: int = Field(1000, ge=1, le=1000)
    DATA_UPDATE_TIMEOUT_SECONDS: int = Field(15, ge=1)
    DATA_MAX_STALE_MULTIPLIER: int = Field(2, ge=1)
    BINANCE_SPOT_BASE_URL: str = "https://api.binance.com"
    BINANCE_FUTURES_BASE_URL: str = "https://fapi.binance.com"
