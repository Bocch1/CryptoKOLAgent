"""Read-only web dashboard and historical market chart endpoints.

The dashboard never changes recommendation state or trading parameters.
Candles are loaded exclusively from product-specific local OHLCV caches.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import math
import re
from typing import Literal
from starlette.requests import Request


def _utc_timestamp(value):
    """Interpret naive cache timestamps as UTC without local timezone conversion."""
    import pandas as pd

    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError("Invalid cached bar timestamp")
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _read_closed_candles(symbol: str, market_type: str, timeframe: str, limit: int) -> dict:
    """Read and validate cached, already-closed candles without network access."""
    from config.settings import settings
    from cryptokolagent.market_data.incremental_store import IncrementalMarketDataStore

    if not re.fullmatch(r"[A-Za-z0-9_:/-]{4,30}", symbol):
        raise ValueError("Invalid market symbol")
    if market_type not in ("SPOT", "PERPETUAL"):
        raise ValueError("Unsupported market type")
    if timeframe not in ("15m", "1h", "4h", "1d"):
        raise ValueError("Unsupported timeframe")
    if not 20 <= limit <= 500:
        raise ValueError("Requested candle limit is out of bounds")

    store = IncrementalMarketDataStore(
        settings.CKA_LIVE_CACHE_DIR, runtime=settings, seed_dir=settings.DATA_CACHE_DIR,
    )
    # Strict product namespace: do not silently read untyped, Spot, or Kaggle
    # data for a PERPETUAL request (or vice versa).
    file = store.cache_path(symbol, timeframe, market_type)
    if not file.exists() and not file.is_symlink():
        file = Path(settings.DATA_CACHE_DIR) / file.name
    if not file.is_file() or file.is_symlink():
        raise FileNotFoundError("Market-specific local candle cache is unavailable")

    frame = store.load_cached(symbol, timeframe, market_type)
    if frame.empty:
        raise FileNotFoundError("No cached candles were found")
    required = {"open_time", "close_time", "open", "high", "low", "close", "volume"}
    if not required.issubset(frame.columns):
        raise ValueError("Cached candle schema is incomplete")
    from datetime import timedelta
    duration = {"15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}[timeframe]
    now = datetime.now(timezone.utc)
    rows = []
    # Validate the full returned tail, excluding future/unclosed bars. Reusing
    # the canonical store is deliberate: no separate CSV normalization contract.
    for row in frame.tail(max(limit * 2, 500)).itertuples(index=False):
        try:
            open_ts = _utc_timestamp(row.open_time)
            close_ts = _utc_timestamp(row.close_time)
            if close_ts.to_pydatetime() > now or open_ts >= close_ts:
                continue
            values = [float(getattr(row, field)) for field in ("open", "high", "low", "close", "volume")]
            if not all(math.isfinite(v) for v in values):
                continue
            op, hi, lo, cl, vol = values
            if lo <= 0 or vol < 0 or hi < max(op, cl, lo) or lo > min(op, cl, hi):
                continue
            rows.append({"time": int(open_ts.timestamp()), "open": op, "high": hi, "low": lo, "close": cl, "volume": vol, "close_time": close_ts})
        except (TypeError, ValueError, OverflowError):
            continue
    if not rows:
        raise FileNotFoundError("No valid closed candles were found")
    unique = {item["time"]: item for item in rows}
    recent = sorted(unique.values(), key=lambda item: item["time"])[-limit:]
    last_close = recent[-1]["close_time"]
    for item in recent:
        del item["close_time"]
    # Staleness is informational for the chart. It never upgrades or downgrades
    # the recommendation engine's authoritative market-data status.
    age = (now - last_close.to_pydatetime()).total_seconds()
    stale = age > duration * 2
    return {
        "symbol": store.normalize_symbol(symbol),
        "market_type": market_type,
        "timeframe": timeframe,
        "source": "LOCAL_CACHE",
        "last_closed_bar_time": last_close.isoformat(),
        "is_stale": stale,
        "bars": recent,
    }


def create_app():
    """Extend the existing recommendation service with read-only UI routes."""
    try:
        from fastapi import HTTPException, Request
        from fastapi.responses import JSONResponse
        from fastapi.responses import HTMLResponse
    except ImportError as exc:
        raise RuntimeError("The dashboard requires the optional FastAPI dependency") from exc
    from web.api import create_app as create_recommendation_app

    app = create_recommendation_app()
    template = Path(__file__).with_name("dashboard.html")
    if not template.is_file():
        raise FileNotFoundError(f"Missing dashboard template: {template}")

    @app.get("/dashboard", include_in_schema=False, response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        """Serve the local read-only recommendations and chart workspace."""
        try:
            return HTMLResponse(template.read_text(encoding="utf-8"), headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
            })
        except OSError as exc:
            raise HTTPException(status_code=503, detail="Dashboard template unavailable") from exc

    @app.get("/api/v1/market/candles", tags=["market-data"])
    def cached_candles(
        symbol: str,
        market_type: Literal["SPOT", "PERPETUAL"] = "PERPETUAL",
        timeframe: Literal["15m", "1h", "4h", "1d"] = "4h",
        limit: int = 180,
    ) -> dict:
        """Expose only closed local candles, never query Binance or create orders."""
        try:
            result = _read_closed_candles(symbol, market_type, timeframe, limit)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/market/refresh", tags=["market-data"])
    def refresh_candles(payload: dict, request: Request):
        """Explicit, loopback-only update of public closed OHLCV caches."""
        from web.market_refresh import (RefreshRejected, refresh_market_cache)
        from fastapi.responses import JSONResponse
        from urllib.parse import urlsplit

        peer = request.client.host if request.client else ""
        if peer not in {"127.0.0.1", "::1", "testclient"}:
            raise HTTPException(status_code=403, detail="Local dashboard access is required")
        origin = request.headers.get("origin", "")
        if origin and urlsplit(origin).netloc.lower() != request.headers.get("host", "").lower():
            raise HTTPException(status_code=403, detail="Cross-origin market refresh is not allowed")
        try:
            report = refresh_market_cache(
                symbol=payload.get("symbol"),
                market_type=payload.get("market_type"),
                strategy_style=payload.get("strategy_style"),
            )
        except (ValueError, RefreshRejected) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            # Do not expose network URLs, file paths or credentials to the UI.
            raise HTTPException(status_code=503, detail=f"Market refresh failed: {type(exc).__name__}") from exc
        return JSONResponse(report, headers={"Cache-Control": "no-store"})

    from web.analysis_routes import install_analysis_routes
    install_analysis_routes(app)
    from web.extension_routes import install_extension_routes
    install_extension_routes(app)
    return app


__all__ = ["create_app"]
