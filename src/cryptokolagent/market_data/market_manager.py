"""面向推荐引擎的多周期行情管理器。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd

from agent.schemas import MarketSnapshot
from config.settings import settings
from cryptokolagent.market_data.incremental_store import (
    CacheUpdateResult,
    IncrementalMarketDataStore,
    MarketDataProvider,
)


@dataclass(frozen=True)
class MarketSnapshotResult:
    """统一返回行情 DataFrame 和可序列化元数据。"""

    frames: dict[str, pd.DataFrame]
    snapshot: MarketSnapshot


class MarketDataManager:
    """为单个请求准备多个周期的最新已收盘行情。"""

    def __init__(
        self,
        provider: Optional[MarketDataProvider] = None,
        *,
        cache_dir: Optional[str] = None,
    ) -> None:
        self.provider = provider
        self.store = IncrementalMarketDataStore(
            cache_dir or settings.CKA_LIVE_CACHE_DIR, runtime=settings,
            seed_dir=settings.DATA_CACHE_DIR if cache_dir is None else None,
        )

    @staticmethod
    def _as_of(value: Optional[Any]) -> pd.Timestamp:
        if value is None:
            return pd.Timestamp.now(tz="UTC").tz_convert(None)

        parsed = pd.to_datetime(value, errors="coerce", utc=True)
        if pd.isna(parsed):
            raise ValueError(f"无效的分析截止时间: {value!r}")
        return pd.Timestamp(parsed).tz_convert(None)

    @staticmethod
    def _status(results: dict[str, CacheUpdateResult]) -> str:
        if not results:
            return "UNAVAILABLE"

        if any(result.frame.empty for result in results.values()):
            return "UNAVAILABLE"

        if any(result.window.is_stale for result in results.values()):
            return "STALE"

        if any(result.window.error for result in results.values()):
            return "PARTIAL"

        return "READY"

    def ensure_snapshot(
        self,
        symbol: str,
        timeframes: list[str] | tuple[str, ...],
        *,
        as_of: Optional[Any] = None,
        refresh: bool = True,
        window_bars: int = 120,
        market_type: Optional[str] = None,
        window_bars_by_timeframe: Optional[dict[str, Optional[int]]] = None,
    ) -> MarketSnapshotResult:
        """更新并返回请求所需的多周期快照。

        ``refresh=False`` 时只读取本地缓存；``refresh=True`` 且存在 Provider
        时，才会从各周期最后一根已收盘 K 线之后开始增量更新。
        """

        normalized_symbol = self.store.normalize_symbol(symbol)
        cutoff = self._as_of(as_of)
        limit = max(1, int(window_bars))
        results: dict[str, CacheUpdateResult] = {}

        selected_provider = (
            self.provider
            if (
                refresh
                and bool(
                    getattr(
                        settings,
                        "DATA_UPDATE_ENABLED",
                        True,
                    )
                )
            )
            else None
        )
        effective_market_type = str(
            market_type
            or getattr(selected_provider, "market_type", "")
            or ""
        ).upper().strip() or None
        if effective_market_type == "FUTURES":
            effective_market_type = "PERPETUAL"

        for timeframe in timeframes:
            tf = str(timeframe).lower().strip()
            provider = selected_provider
            results[tf] = self.store.update(
                normalized_symbol,
                tf,
                provider,
                as_of=as_of,
                market_type=effective_market_type,
            )

        frames: dict[str, pd.DataFrame] = {}
        warnings: list[str] = []

        for timeframe, result in results.items():
            frame = result.frame.copy()
            # None explicitly requests the complete closed cache for this timeframe.
            # Other callers continue using the original window_bars default.
            frame_limit = limit
            if window_bars_by_timeframe is not None and timeframe in window_bars_by_timeframe:
                requested = window_bars_by_timeframe[timeframe]
                frame_limit = None if requested is None else max(1, int(requested))
            if not frame.empty and "close_time" in frame.columns:
                frame = frame.loc[frame["close_time"] <= cutoff]
                if frame_limit is not None:
                    frame = frame.tail(frame_limit)
                frame = frame.reset_index(drop=True)

            frames[timeframe] = frame

            if result.window.error:
                warnings.append(
                    f"{timeframe}: {result.window.error}"
                )

            if result.window.is_stale:
                warnings.append(
                    f"{timeframe}: {result.window.stale_reason}"
                )

        snapshot = MarketSnapshot(
            symbol=normalized_symbol,
            as_of=str(cutoff),
            data_status=self._status(results),
            windows={
                timeframe: result.window
                for timeframe, result in results.items()
            },
            warnings=warnings,
        )

        return MarketSnapshotResult(
            frames=frames,
            snapshot=snapshot,
        )

    def ensure_history_range(
        self,
        symbol: str,
        timeframes: list[str] | tuple[str, ...],
        *,
        start: Any,
        end: Any,
        refresh: bool = True,
        market_type: Optional[str] = None,
    ) -> MarketSnapshotResult:
        """Ensure reusable local coverage for an explicit historical interval.

        Missing prefix/suffix data is fetched only when needed. Existing cache
        rows outside the requested interval are preserved. The returned frames
        are clipped to the requested historical range, but persistence is not.
        """

        normalized_symbol = self.store.normalize_symbol(symbol)
        start_ts = self._as_of(start)
        end_ts = self._as_of(end)
        if end_ts < start_ts:
            raise ValueError(
                f"历史区间结束时间必须不早于开始时间: {start_ts} -> {end_ts}"
            )

        selected_provider = (
            self.provider
            if (
                refresh
                and bool(
                    getattr(
                        settings,
                        "DATA_UPDATE_ENABLED",
                        True,
                    )
                )
            )
            else None
        )
        effective_market_type = str(
            market_type
            or getattr(selected_provider, "market_type", "")
            or ""
        ).upper().strip() or None
        if effective_market_type == "FUTURES":
            effective_market_type = "PERPETUAL"

        results: dict[str, CacheUpdateResult] = {}
        frames: dict[str, pd.DataFrame] = {}
        warnings: list[str] = []

        for timeframe in timeframes:
            tf = str(timeframe).lower().strip()
            result = self.store.update(
                normalized_symbol,
                tf,
                selected_provider,
                start_at=start_ts,
                as_of=end_ts,
                market_type=effective_market_type,
            )
            results[tf] = result

            frame = result.frame.copy()
            if not frame.empty and "close_time" in frame.columns:
                frame = frame.loc[
                    (frame["close_time"] >= start_ts)
                    & (frame["close_time"] <= end_ts)
                ].reset_index(drop=True)
            frames[tf] = frame

            if result.window.error:
                warnings.append(f"{tf}: {result.window.error}")
            if result.window.is_stale:
                warnings.append(f"{tf}: {result.window.stale_reason}")

        snapshot = MarketSnapshot(
            symbol=normalized_symbol,
            as_of=str(end_ts),
            data_status=self._status(results),
            windows={
                timeframe: result.window
                for timeframe, result in results.items()
            },
            warnings=warnings,
        )

        return MarketSnapshotResult(
            frames=frames,
            snapshot=snapshot,
        )


__all__ = [
    "MarketSnapshotResult",
    "MarketDataManager",
]
