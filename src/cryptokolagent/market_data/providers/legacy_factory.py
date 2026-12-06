"""Market-data provider factory."""

from __future__ import annotations

from typing import Optional

from config.settings import settings
from cryptokolagent.market_data.incremental_store import MarketDataProvider


def create_market_data_provider(
    market_type: Optional[str] = None,
) -> Optional[MarketDataProvider]:
    provider_name = str(
        getattr(settings, "MARKET_DATA_PROVIDER", "local")
    ).lower().strip()

    if provider_name == "local":
        return None

    if provider_name == "binance":
        from cryptokolagent.market_data.providers.binance_public_legacy import BinancePublicProvider

        selected_market = str(
            market_type
            or getattr(settings, "BINANCE_MARKET_TYPE", "SPOT")
        ).upper().strip()
        if selected_market == "FUTURES":
            selected_market = "PERPETUAL"
        return BinancePublicProvider(selected_market, runtime=settings)

    raise ValueError(f"不支持的 MARKET_DATA_PROVIDER: {provider_name}")


__all__ = ["create_market_data_provider"]
