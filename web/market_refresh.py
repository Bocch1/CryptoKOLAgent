"""Compatibility facade for source-tree dashboard callers."""

from config.settings import settings
from cryptokolagent.application.market_refresh import (
    RefreshRejected, _REFRESH_LOCK, _describe_failure, _nonready_detail, _validate_recent,
    refresh_market_cache as _refresh,
)


def refresh_market_cache(symbol, market_type, strategy_style, *, store=None, provider=None, as_of=None):
    return _refresh(
        symbol, market_type, strategy_style, store=store, provider=provider, as_of=as_of, runtime=settings,
    )


__all__ = ["RefreshRejected", "refresh_market_cache"]
