"""Explicit, local-only public market-data refresh for the read-only dashboard.

This module never generates trading recommendations or orders. It reuses the
canonical incremental cache and the migrated Binance public REST provider.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
from threading import Lock
import re

from cryptokolagent.market_data.settings import MarketDataSettings
from cryptokolagent.market_data.candle_validation import validate_closed_frame as _validate_recent


_REFRESH_LOCK = Lock()
_MARKETS = frozenset({"SPOT", "PERPETUAL"})
_SWING_FRAMES = ("4h", "1d")


class RefreshRejected(RuntimeError):
    """A public data refresh was rejected without modifying trading state."""


def _input_symbol(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Symbol must be a string")
    raw = value.strip().upper()
    if "/" in raw and not re.fullmatch(r"[A-Z0-9]{2,15}/[A-Z0-9]{2,8}", raw):
        raise ValueError("Invalid Binance market symbol")
    symbol = raw.replace("/", "")
    if not re.fullmatch(r"[A-Z0-9]{5,24}", symbol):
        raise ValueError("Invalid Binance market symbol")
    return symbol


def _validate_inputs(symbol: object, market_type: object, strategy_style: object) -> tuple[str, str]:
    pair = _input_symbol(symbol)
    if not isinstance(market_type, str) or market_type not in _MARKETS:
        raise ValueError("Market type must be SPOT or PERPETUAL")
    # The current unified RecommendationEngine intentionally refuses to emit
    # actionable Intraday/Spot recommendations. Do not backfill on their behalf.
    if strategy_style != "SWING":
        raise RefreshRejected("Only SWING is supported by the current recommendation engine")
    return pair, market_type


def _describe_failure(raw: object) -> dict[str, str]:
    """Classify store-captured provider errors without exposing URLs or secrets."""
    message = str(raw or "").strip()
    low = message.lower()
    status = re.search(r"(?:http\s*error|http\s*status|status\s*code)\s*[:=]?\s*(\d{3})", low)
    if status:
        number = int(status.group(1))
        descriptions = {
            400: "Binance rejected the query parameters.",
            401: "The remote endpoint rejected authorization.",
            403: "Binance denied the request. Check regional restrictions or network policy.",
            418: "Binance has temporarily banned the IP after repeated requests.",
            429: "Binance rate limit reached; retry later.",
            451: "The Binance endpoint is unavailable from this network or region.",
            500: "Binance service returned a server error.",
            502: "Binance gateway returned an upstream error.",
            503: "Binance service is temporarily unavailable.",
        }
        return {"code": f"HTTP_{number}", "message": descriptions.get(number, "Binance returned an HTTP error.")}
    api = re.search(r"binance api error\s*(-?\d+)", low)
    if api:
        return {"code": f"BINANCE_API_{api.group(1).replace('-', 'NEG_')}", "message": "Binance rejected the market-data request."}
    if any(fragment in low for fragment in ("getaddrinfo", "name or service not known", "nodename nor servname", "name resolution", "dns", "11001")):
        return {"code": "DNS_FAILURE", "message": "Cannot resolve the Binance endpoint hostname."}
    if any(fragment in low for fragment in ("certificate verify failed", "ssl:", "tls", "ssLError".lower())):
        return {"code": "TLS_FAILURE", "message": "The secure connection to Binance could not be verified."}
    if any(fragment in low for fragment in ("timed out", "timeout", "10060")):
        return {"code": "NETWORK_TIMEOUT", "message": "The request to Binance timed out."}
    if any(fragment in low for fragment in ("connection refused", "connection reset", "network is unreachable", "proxyerror", "tunnel connection failed", "10061")):
        return {"code": "NETWORK_CONNECTION_FAILED", "message": "The network connection to Binance was refused or interrupted."}
    if message:
        return {"code": "PROVIDER_ERROR", "message": "The market-data provider returned an error; inspect server-side logs."}
    return {"code": "UNKNOWN", "message": "No provider failure detail was returned."}


def _nonready_detail(*, integrity: str, stale: bool, error: str, updated: bool) -> dict[str, str]:
    """Give the caller a precise failure class without weakening readiness."""
    if error:
        return _describe_failure(error)
    if integrity != "OK":
        return {"code": integrity, "message": "Cached candle integrity validation failed."}
    if stale and not updated:
        return {"code": "NO_NEW_BARS", "message": "The provider returned no usable newer closed candles; the existing cache is still stale."}
    if stale:
        return {"code": "CACHE_STALE", "message": "The last closed candle remains older than the configured freshness limit."}
    return {"code": "DATA_NOT_READY", "message": "Market data did not pass all readiness checks."}


def refresh_market_cache(
    symbol: object,
    market_type: object,
    strategy_style: object,
    *,
    store=None,
    provider=None,
    as_of: datetime | None = None,
    runtime: MarketDataSettings | None = None,
    cache_dir: Path | None = None,
    seed_dir: Path | None = None,
    timeframes: tuple[str, ...] = _SWING_FRAMES,
) -> dict:
    """Incrementally fetch closed public OHLCV and validate freshness.

    No Binance request occurs unless this function is explicitly called.
    The store is the single authority for cache updates and market namespaces.
    """
    pair, market = _validate_inputs(symbol, market_type, strategy_style)
    if not timeframes or len(set(timeframes)) != len(timeframes) or not set(timeframes) <= {"1h", "4h", "1d"}:
        raise ValueError("Invalid closed-candle timeframes")
    from cryptokolagent.market_data.incremental_store import IncrementalMarketDataStore

    settings = runtime if runtime is not None else MarketDataSettings()
    if not bool(settings.DATA_UPDATE_ENABLED):
        raise RefreshRejected("Market-data updates are disabled in settings")
    if not _REFRESH_LOCK.acquire(blocking=False):
        raise RefreshRejected("A market-data refresh is already running")
    try:
        if store is None:
            target = cache_dir or Path(settings.CKA_LIVE_CACHE_DIR)
            history = seed_dir or Path(settings.DATA_CACHE_DIR)
            configured_replay = Path(os.environ.get("CKA_DATA_DIR", "data/rawdata"))
            if target.resolve() in {configured_replay.resolve(), Path(settings.DATA_CACHE_DIR).resolve()}:
                raise ValueError("Live cache and historical input directories must differ")
            store = IncrementalMarketDataStore(target, runtime=settings, seed_dir=history)
        if provider is None:
            from cryptokolagent.market_data.providers.binance_public_legacy import BinancePublicProvider
            provider = BinancePublicProvider(market_type=market, runtime=settings)
        if str(getattr(provider, "market_type", market)).upper() != market:
            raise RefreshRejected("Provider market type does not match the selected market")

        now = as_of or datetime.now(timezone.utc)
        if now.utcoffset() is None:
            raise ValueError("Market refresh cutoff must include a UTC offset")
        windows: dict[str, dict] = {}
        warnings: list[str] = []
        region_denial = None
        for timeframe in timeframes:
            if region_denial is not None:
                windows[timeframe] = {"status": "NOT_READY", "updated": False, "integrity": "NOT_CHECKED",
                                      "diagnostic": region_denial}
                warnings.append(f"{timeframe}: HTTP_451")
                continue
            try:
                options = dict(provider=provider, market_type=market, as_of=now)
                strict = isinstance(store, IncrementalMarketDataStore)
                if strict:
                    options["validate"] = lambda frame: _validate_recent(
                        frame, timeframe, now, complete=True,
                    )[1]
                result = store.update(pair, timeframe, **options)
                valid_count, integrity = _validate_recent(result.frame, timeframe, now, complete=strict)
                integrity = getattr(result, "integrity", None) or integrity
                window = result.window
                is_stale = bool(window.is_stale)
                error = bool(window.error)
                ok = valid_count > 0 and integrity == "OK" and not is_stale and not error
                detail = _nonready_detail(
                    integrity=integrity,
                    stale=is_stale,
                    error=str(getattr(window, "error", "") or ""),
                    updated=bool(result.updated),
                ) if not ok else None
                windows[timeframe] = {
                    "status": "READY" if ok else "NOT_READY",
                    "updated": bool(result.updated),
                    "bar_count": int(len(result.frame)),
                    "last_closed_bar_time": window.last_closed_bar_time,
                    "source": window.source,
                    "is_stale": is_stale,
                    "integrity": integrity,
                    "diagnostic": detail,
                }
                if not ok:
                    warnings.append(f"{timeframe}: {detail['code']}")
            except Exception as exc:
                # Never promote partial refresh results into an actionable
                # state. Detailed exceptions are not sent to the browser.
                detail = _describe_failure(exc)
                windows[timeframe] = {
                    "status": "ERROR", "updated": False, "integrity": "REFRESH_ERROR",
                    "diagnostic": detail,
                }
                warnings.append(f"{timeframe}: {detail['code']}")
            if detail and detail["code"] == "HTTP_451":
                region_denial = detail

        status = "READY" if all(x["status"] == "READY" for x in windows.values()) else "NOT_READY"
        return {
            "status": status,
            "symbol": store.normalize_symbol(pair),
            "market_type": market,
            "strategy_style": "SWING",
            "source": "BINANCE_PUBLIC_REST",
            "network_requested": True,
            "windows": windows,
            "warnings": warnings,
        }
    finally:
        _REFRESH_LOCK.release()


__all__ = ["RefreshRejected", "refresh_market_cache"]
