"""Read-only Binance public OHLCV provider."""

from __future__ import annotations

import json
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from cryptokolagent.market_data.settings import MarketDataSettings


class BinancePublicProvider:
    """Fetch Spot or USDⓈ-M perpetual candles without account permissions."""

    INTERVALS = {
        "15m": "15m",
        "1h": "1h",
        "4h": "4h",
        "1d": "1d",
    }

    def __init__(
        self,
        market_type: str = "SPOT",
        *,
        timeout: int | None = None,
        runtime: MarketDataSettings | None = None,
    ) -> None:
        settings = runtime if runtime is not None else MarketDataSettings()
        market = str(market_type or "SPOT").upper().strip()
        if market == "FUTURES":
            market = "PERPETUAL"
        if market not in {"SPOT", "PERPETUAL"}:
            raise ValueError(
                "BinancePublicProvider 只支持 SPOT 或 PERPETUAL"
            )
        self.market_type = market
        self.timeout = max(
            1,
            int(
                timeout
                or getattr(settings, "DATA_UPDATE_TIMEOUT_SECONDS", 15)
            ),
        )

        if market == "PERPETUAL":
            self.base_url = str(
                getattr(
                    settings,
                    "BINANCE_FUTURES_BASE_URL",
                    "https://fapi.binance.com",
                )
            ).rstrip("/")
            self.endpoint = "/fapi/v1/klines"
        else:
            self.base_url = str(
                getattr(
                    settings,
                    "BINANCE_SPOT_BASE_URL",
                    "https://api.binance.com",
                )
            ).rstrip("/")
            self.endpoint = "/api/v3/klines"

    @staticmethod
    def _symbol(value: str) -> str:
        symbol = str(value or "").upper().strip()
        symbol = (
            symbol.replace("/", "")
            .replace("-", "")
            .replace(":", "")
            .replace("_", "")
        )
        if not symbol:
            raise ValueError("Binance symbol 不能为空")
        return symbol

    @staticmethod
    def _milliseconds(value: pd.Timestamp | None) -> int | None:
        if value is None:
            return None
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        else:
            timestamp = timestamp.tz_convert("UTC")
        return int(timestamp.timestamp() * 1000)

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: pd.Timestamp | None,
        until: pd.Timestamp,
        limit: int,
    ) -> pd.DataFrame:
        interval = self.INTERVALS.get(str(timeframe).lower().strip())
        if interval is None:
            raise ValueError(f"Binance 不支持周期: {timeframe}")

        query: dict[str, object] = {
            "symbol": self._symbol(symbol),
            "interval": interval,
            "limit": min(max(int(limit), 1), 1000),
        }
        start_ms = self._milliseconds(since)
        end_ms = self._milliseconds(pd.Timestamp(until))
        if start_ms is not None:
            query["startTime"] = start_ms
        if end_ms is not None:
            query["endTime"] = end_ms

        request = Request(
            f"{self.base_url}{self.endpoint}?{urlencode(query)}",
            headers={"User-Agent": "trading-recommendation-agent/1.0"},
            method="GET",
        )

        with urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))

        if isinstance(payload, dict):
            raise RuntimeError(
                f"Binance API error {payload.get('code')}: {payload.get('msg', '')}"
            )
        if not isinstance(payload, list):
            raise RuntimeError("Binance K 线响应格式无效")

        rows: list[dict[str, object]] = []
        for item in payload:
            if not isinstance(item, list) or len(item) < 7:
                continue
            rows.append(
                {
                    "open_time": pd.to_datetime(
                        item[0], unit="ms", utc=True
                    ).tz_convert(None),
                    "open": item[1],
                    "high": item[2],
                    "low": item[3],
                    "close": item[4],
                    "volume": item[5],
                    "close_time": pd.to_datetime(
                        item[6], unit="ms", utc=True
                    ).tz_convert(None),
                }
            )

        return pd.DataFrame(rows)


__all__ = ["BinancePublicProvider"]
