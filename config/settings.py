"""Project configuration for the unified trading recommendation engine."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from cryptokolagent.market_data.settings import MarketDataSettings


ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"


class Settings(MarketDataSettings):
    """Environment-backed application settings.

    Swing-specific decision ownership is intentionally limited to explicit
    evidence/planner thresholds. No screener/scorer legacy state flags live in
    configuration.
    """

    model_config = SettingsConfigDict(
        env_file=str(ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------
    # Explanation model
    # ------------------------------------------------------------------

    LLM_PROVIDER: str = "deepseek"
    LLM_API_KEY: str = "mock_key"
    LLM_BASE_URL: str = "https://api.deepseek.com"
    LLM_MODEL: str = "deepseek-chat"
    SWING_LLM_EXPLANATION_ENABLED: bool = False

    # ------------------------------------------------------------------
    # Application defaults
    # ------------------------------------------------------------------

    TRADING_MODE: Literal["mock", "testnet", "live"] = "mock"
    DEFAULT_SYMBOL: str = "BTC/USDT"
    DEFAULT_STYLE: Literal["intraday", "swing", "spot"] = "intraday"

    # ------------------------------------------------------------------
    # Risk policy
    # ------------------------------------------------------------------

    RISK_PER_TRADE_PERCENT: float = Field(1.0, ge=0.0, le=100.0)
    MAX_LEVERAGE: int = Field(3, ge=1)
    MAX_MARGIN_FRACTION: float = Field(0.50, gt=0.0, le=1.0)
    MAX_POSITION_NOTIONAL_MULTIPLE: float = Field(3.0, gt=0.0)
    MAX_DAILY_LOSS_PERCENT: float = Field(5.0, ge=0.0, le=100.0)
    MAX_OPEN_RISK_PERCENT: float = Field(5.0, ge=0.0, le=100.0)

    # ------------------------------------------------------------------
    # Unified Swing recommendation thresholds
    # ------------------------------------------------------------------

    # Evidence belongs to the Evidence Scorer. RecommendationEngine compares
    # this value only after a Candidate exists.
    SWING_MIN_EVIDENCE_SCORE: float = Field(0.60, ge=0.0, le=1.0)

    # Net RR belongs to Planner feasibility. It must never be used by the
    # Screener or Evidence Scorer.
    SWING_MIN_NET_RR: float = Field(1.80, ge=0.0)

    SWING_STOP_BUFFER_ATR: float = Field(0.15, ge=0.0)
    SWING_ENTRY_ZONE_ATR: float = Field(0.20, ge=0.0)
    SWING_MAX_TARGETS: int = Field(3, ge=1, le=10)
    SWING_CANDIDATE_MAX_BARS: int = Field(24, ge=1)

    # ------------------------------------------------------------------
    # Market-data cache / incremental refresh
    # ------------------------------------------------------------------

    MARKET_DATA_PROVIDER: Literal["local", "binance"] = "local"
    BINANCE_MARKET_TYPE: Literal["SPOT", "PERPETUAL"] = "SPOT"

    # ------------------------------------------------------------------
    # Runtime
    # ------------------------------------------------------------------

    LIVE_RECOMMENDATION_ENABLED: bool = False
    LIVE_POLL_INTERVAL_SECONDS: int = Field(15, ge=1)
    LIVE_MAX_SYMBOLS_PER_CYCLE: int = Field(50, ge=1)

    # ------------------------------------------------------------------
    # Web
    # ------------------------------------------------------------------

    WEB_HOST: str = "127.0.0.1"
    WEB_PORT: int = Field(8000, ge=1, le=65535)
    WEB_MAX_SYMBOLS_PER_REQUEST: int = Field(1, ge=1)


settings = Settings()


def check_api_key_validity() -> None:
    """Fail explicitly when an LLM explanation is requested without a key."""

    value = str(settings.LLM_API_KEY or "").strip()
    if not value or value in {
        "mock_key",
        "your_deepseek_api_key_here",
    }:
        raise ValueError(
            f"未在 {ENV_PATH} 中检测到有效的 LLM_API_KEY。"
        )


__all__ = [
    "ROOT_DIR",
    "ENV_PATH",
    "Settings",
    "settings",
    "check_api_key_validity",
]
