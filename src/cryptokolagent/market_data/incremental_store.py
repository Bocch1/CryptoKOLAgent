"""多标的行情缓存与增量更新。

这个模块只负责行情的持久化和时间边界，不负责交易信号。

数据流程：

1. 按 ``market_type + symbol + timeframe`` 定位本地 CSV；
2. 读取已有历史，找到最后一根已收盘 K 线；
3. 通过外部 Provider 只请求缺失区间；
4. 合并、去重、校验，并以临时文件原子替换缓存；
5. 返回 DataFrame 和 DataWindow 元数据。

Provider 可以是交易所 REST/WebSocket 适配器，也可以是回测用的假数据源。
策略层不需要知道行情来自哪里。
"""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Optional, Protocol

import numpy as np
import pandas as pd

from cryptokolagent.market_data.candle_validation import validate_closed_frame
from cryptokolagent.market_data.settings import MarketDataSettings
from cryptokolagent.market_data.window import DataWindow


logger = logging.getLogger(__name__)


class _InvalidCandleBatch(ValueError):
    pass


class MarketDataProvider(Protocol):
    """外部行情 Provider 的最小接口。

    ``since`` 和 ``until`` 使用 UTC-naive Timestamp，Provider 返回的数据
    必须至少包含 datetime/open/high/low/close/volume 列。
    """

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: Optional[pd.Timestamp],
        until: pd.Timestamp,
        limit: int,
    ) -> pd.DataFrame:
        ...


@dataclass(frozen=True)
class CacheUpdateResult:
    """一次缓存更新的结果。"""

    frame: pd.DataFrame
    window: DataWindow
    updated: bool = False
    integrity: str | None = None


class IncrementalMarketDataStore:
    """按标的和周期维护可复用的本地行情缓存。"""

    MARKET_NAMESPACE_TOKENS = {
        "spot",
        "perpetual",
        "futures",
        "option",
        "cfd",
    }

    TF_DURATION = {
        "15m": pd.Timedelta(minutes=15),
        "1h": pd.Timedelta(hours=1),
        "4h": pd.Timedelta(hours=4),
        "1d": pd.Timedelta(days=1),
    }

    TIME_COLUMNS = (
        "open_time",
        "datetime",
        "date",
        "time",
    )

    REQUIRED_COLUMNS = (
        "datetime",
        "open",
        "high",
        "low",
        "close",
        "volume",
    )

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        runtime: MarketDataSettings | None = None,
        seed_dir: str | Path | None = None,
    ) -> None:
        self.runtime = runtime if runtime is not None else MarketDataSettings()
        self.cache_dir = Path(cache_dir or self.runtime.DATA_CACHE_DIR)
        self.seed_dir = Path(seed_dir) if seed_dir is not None else None
        if self.seed_dir is not None and self.cache_dir.resolve() == self.seed_dir.resolve():
            raise ValueError("Live cache and historical input directories must differ")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 标的、时间和文件路径
    # ------------------------------------------------------------------

    @staticmethod
    def normalize_symbol(value: Any) -> str:
        symbol = str(value or "").strip().upper()

        if not symbol:
            raise ValueError("symbol 不能为空")

        symbol = (
            symbol.replace("-", "/")
            .replace(":", "/")
            .replace("_", "/")
        )

        if "/" not in symbol:
            for quote in ("USDT", "USDC", "BUSD", "USD"):
                if symbol.endswith(quote) and len(symbol) > len(quote):
                    symbol = f"{symbol[:-len(quote)]}/{quote}"
                    break

        parts = [
            part.strip()
            for part in symbol.split("/")
            if part.strip()
        ]

        if len(parts) == 1:
            return parts[0]

        if len(parts) == 2:
            return f"{parts[0]}/{parts[1]}"

        raise ValueError(f"无法规范化交易标的: {value!r}")

    @classmethod
    def _timeframe(cls, value: str) -> str:
        timeframe = str(value or "").lower().strip()
        if timeframe not in cls.TF_DURATION:
            raise ValueError(
                f"不支持的周期: {value!r}。支持 15m、1h、4h、1d"
            )
        return timeframe

    @staticmethod
    def _timestamp(value: Any) -> pd.Timestamp:
        parsed = pd.to_datetime(value, errors="coerce", utc=True)
        if pd.isna(parsed):
            raise ValueError(f"无效时间: {value!r}")
        return pd.Timestamp(parsed).tz_convert(None)

    @staticmethod
    def _safe_file_part(value: str) -> str:
        return re.sub(r"[^A-Z0-9]+", "_", value.upper()).strip("_")

    @staticmethod
    def _market_type(value: Any) -> Optional[str]:
        normalized = str(value or "").upper().strip()
        if not normalized:
            return None
        if normalized == "FUTURES":
            return "PERPETUAL"
        return normalized

    def cache_path(
        self,
        symbol: str,
        timeframe: str,
        market_type: Optional[str] = None,
    ) -> Path:
        normalized = self.normalize_symbol(symbol)
        tf = self._timeframe(timeframe)
        file_part = self._safe_file_part(normalized.replace("/", "_"))
        market_part = self._safe_file_part(
            self._market_type(market_type) or ""
        )
        suffix = (
            f"_{market_part}"
            if market_part
            else ""
        )
        return self.cache_dir / f"{file_part}{suffix}_{tf}.csv"

    def metadata_path(
        self,
        symbol: str,
        timeframe: str,
        market_type: Optional[str] = None,
    ) -> Path:
        path = self.cache_path(
            symbol,
            timeframe,
            market_type,
        )
        return path.with_suffix(".meta.json")

    def _locate_existing_path(
        self,
        symbol: str,
        timeframe: str,
        market_type: Optional[str] = None,
    ) -> Optional[Path]:
        """兼容旧的带日期文件名，并优先使用新的规范缓存文件。"""

        paths = self._locate_existing_paths(
            symbol,
            timeframe,
            market_type,
        )
        if not paths:
            return None
        if len(paths) > 1:
            raise ValueError(
                "同一标的和周期存在多个旧缓存文件，请合并后保留一个: "
                f"{[path.name for path in paths]}"
            )
        return paths[0]

    def _locate_existing_paths(
        self,
        symbol: str,
        timeframe: str,
        market_type: Optional[str] = None,
        *,
        directory: Path | None = None,
    ) -> list[Path]:
        """返回可合并的缓存文件，规范文件始终优先。"""

        canonical = self.cache_path(
            symbol,
            timeframe,
            market_type,
        )
        if directory is not None:
            canonical = directory / canonical.name
        if canonical.exists():
            return [canonical]

        # v23.36: PERPETUAL must not silently load untyped Kaggle/spot CSVs.
        # The authoritative namespace cache must be installed first using
        # scripts/migrate_binance_um_klines_v23_36.py.
        if self._market_type(market_type) == "PERPETUAL":
            return []

        # 旧版本没有市场类型后缀。只要没有对应 namespace，就回退到
        # 旧缓存，保证用户已有的 2021-2025 数据不会因为新增产品维度
        # 而突然不可见；一旦通过 Provider 更新，会写入带 market_type
        # 的新文件。旧文件本身无法证明它属于哪一种产品，调用方应在
        # 迁移完成后保留各产品自己的 namespace 文件。
        legacy_canonical = self.cache_path(
            symbol,
            timeframe,
            None,
        )
        if directory is not None:
            legacy_canonical = directory / legacy_canonical.name
        if legacy_canonical.exists():
            return [legacy_canonical]

        normalized = self.normalize_symbol(symbol)
        tf = self._timeframe(timeframe)
        parts = normalized.split("/")
        compact = "".join(parts).lower()
        pair = "_".join(parts).lower()
        base = parts[0].lower()

        candidates = []
        for path in sorted((directory or self.cache_dir).glob("*.csv")):
            stem = path.stem.lower()
            has_timeframe = bool(
                re.search(
                    rf"_{re.escape(tf)}(?:_|$)",
                    stem,
                )
            )
            if (
                stem.startswith(f"{compact}_{tf}")
                or stem.startswith(f"{pair}_{tf}")
                or stem.startswith(f"{base}_{tf}")
                or (
                    stem.startswith(f"{pair}_")
                    and has_timeframe
                )
                or (
                    tf == "15m"
                    and stem.startswith(f"{base}_15min")
                )
            ):
                candidates.append(path)

        if not candidates:
            return []

        normalized_market = self._market_type(market_type)
        namespaced: dict[str, list[Path]] = {}
        generic: list[Path] = []
        for path in candidates:
            stem = path.stem.lower()
            token = next(
                (
                    value
                    for value in self.MARKET_NAMESPACE_TOKENS
                    if f"_{value}_" in stem
                ),
                None,
            )
            if token is None:
                generic.append(path)
            else:
                namespaced.setdefault(token, []).append(path)

        if normalized_market:
            market_tokens = {normalized_market.lower()}
            if normalized_market == "PERPETUAL":
                market_tokens.add("futures")
            selected = [
                path
                for token in market_tokens
                for path in namespaced.get(token, [])
            ]
            if selected:
                candidates = selected
            else:
                # 请求产品没有自己的命名空间时，只能回退到旧的
                # 无产品后缀缓存，不能误读另一个产品的数据。
                candidates = generic
        elif len(namespaced) > 1:
            raise ValueError(
                "同一标的和周期存在多个产品缓存，请显式指定 market_type: "
                f"{sorted(namespaced)}"
            )
        elif namespaced:
            candidates = next(iter(namespaced.values()))

        return candidates

    # ------------------------------------------------------------------
    # CSV 清洗和合并
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_column_name(column: object) -> str:
        return (
            str(column)
            .strip()
            .strip("*")
            .lower()
            .replace(" ", "_")
            .strip("*")
        )

    @staticmethod
    def _parse_datetime_series(series: pd.Series) -> pd.Series:
        if series.empty:
            return pd.to_datetime(series, errors="coerce")

        numeric = pd.to_numeric(series, errors="coerce")
        non_null_count = int(series.notna().sum())
        numeric_count = int(numeric.notna().sum())

        if non_null_count > 0 and numeric_count == non_null_count:
            magnitude = float(
                np.nanmedian(np.abs(numeric.to_numpy(dtype=float)))
            )

            if magnitude >= 1e17:
                unit = "ns"
            elif magnitude >= 1e14:
                unit = "us"
            elif magnitude >= 1e11:
                unit = "ms"
            else:
                unit = "s"

            parsed = pd.to_datetime(
                numeric,
                unit=unit,
                errors="coerce",
                utc=True,
            )
        else:
            try:
                parsed = pd.to_datetime(
                    series,
                    errors="coerce",
                    utc=True,
                    format="mixed",
                )
            except (TypeError, ValueError):
                # 兼容旧版 Pandas，它们还不接受 format="mixed"。
                parsed = pd.to_datetime(
                    series,
                    errors="coerce",
                    utc=True,
                )

        return parsed.dt.tz_convert(None)

    @classmethod
    def _normalize_frame(
        cls,
        frame: Optional[pd.DataFrame],
        timeframe: str,
        *,
        strict: bool = False,
    ) -> pd.DataFrame:
        tf = cls._timeframe(timeframe)

        if frame is None or frame.empty:
            return pd.DataFrame(
                columns=[
                    "datetime",
                    "open_time",
                    "close_time",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                ]
            )

        data = frame.copy()
        data = data.rename(
            columns={
                column: cls._clean_column_name(column)
                for column in data.columns
            }
        )

        if "taker_buy_base_asset_volume" in data.columns:
            data = data.rename(
                columns={
                    "taker_buy_base_asset_volume": "taker_buy_vol"
                }
            )

        time_column = next(
            (
                column
                for column in cls.TIME_COLUMNS
                if column in data.columns
            ),
            None,
        )

        if time_column is None:
            if strict:
                raise _InvalidCandleBatch("INVALID_SCHEMA")
            raise ValueError("行情数据缺少 datetime/open_time 时间列")

        data["datetime"] = cls._parse_datetime_series(
            data[time_column]
        )
        if strict:
            if data["datetime"].isna().any():
                raise _InvalidCandleBatch("INVALID_TIMESTAMPS")
            if data["datetime"].duplicated().any():
                raise _InvalidCandleBatch("DUPLICATE_BARS")
        data["open_time"] = data["datetime"]

        inferred_close = (
            data["datetime"]
            + cls.TF_DURATION[tf]
            - pd.Timedelta(milliseconds=1)
        )

        if "close_time" in data.columns:
            parsed_close = cls._parse_datetime_series(
                data["close_time"]
            )
            invalid_close = parsed_close.isna() | (
                parsed_close <= data["datetime"]
            )
            if strict and invalid_close.any():
                raise _InvalidCandleBatch("UNFINISHED_OR_INVALID_BARS")
            data["close_time"] = parsed_close.where(
                ~invalid_close,
                inferred_close,
            )
        else:
            data["close_time"] = inferred_close

        for column in ("open", "high", "low", "close", "volume"):
            if column not in data.columns:
                if strict:
                    raise _InvalidCandleBatch("INVALID_SCHEMA")
                raise ValueError(
                    f"行情数据缺少关键字段: {column}"
                )
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce",
            )
        if strict and not np.isfinite(data[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)).all():
            raise _InvalidCandleBatch("INVALID_OHLCV")

        data = data.dropna(
            subset=[
                "datetime",
                "close_time",
                "open",
                "high",
                "low",
                "close",
                "volume",
            ]
        ).copy()

        if data.empty:
            return data

        invalid_ohlc = (
            (data["high"] < data["low"])
            | (data["high"] < data[["open", "close"]].max(axis=1))
            | (data["low"] > data[["open", "close"]].min(axis=1))
            | (data["low"] <= 0)
        )

        if invalid_ohlc.any():
            if strict:
                raise _InvalidCandleBatch("INVALID_OHLCV")
            raise ValueError(
                f"行情数据包含 {int(invalid_ohlc.sum())} 根无效 OHLC K 线"
            )

        data = (
            data.sort_values("datetime", kind="stable")
            .drop_duplicates(subset=["datetime"], keep="last")
            .reset_index(drop=True)
        )

        if (data["close_time"] <= data["datetime"]).any():
            raise ValueError("行情数据存在 close_time <= datetime")

        return data

    @classmethod
    def _merge_frames(
        cls,
        frames: list[pd.DataFrame],
        timeframe: str,
        cutoff: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        normalized = [
            cls._normalize_frame(frame, timeframe)
            for frame in frames
            if frame is not None and not frame.empty
        ]

        if not normalized:
            return cls._normalize_frame(None, timeframe)

        merged = pd.concat(normalized, ignore_index=True, sort=False)
        merged = cls._normalize_frame(merged, timeframe)

        # cutoff 只用于构造某次请求可见的数据窗口。持久缓存本身不能因为
        # 历史回测的 as_of 较早而被截断；调用方需要保留完整缓存时传 None。
        if cutoff is None:
            return merged.reset_index(drop=True)

        return merged.loc[
            merged["close_time"] <= cutoff
        ].reset_index(drop=True)

    # ------------------------------------------------------------------
    # 缓存读写
    # ------------------------------------------------------------------

    def load_cached(
        self,
        symbol: str,
        timeframe: str,
        market_type: Optional[str] = None,
        *,
        legacy_seed: bool = False,
    ) -> pd.DataFrame:
        paths = self._locate_existing_paths(
            symbol,
            timeframe,
            market_type,
        )

        if not paths and self.seed_dir is not None:
            seed = self.seed_dir / self.cache_path(symbol, timeframe, market_type).name
            if seed.is_file():
                paths = [seed]
            elif legacy_seed:
                paths = self._locate_existing_paths(symbol, timeframe, market_type, directory=self.seed_dir)
        if not paths:
            return self._normalize_frame(None, timeframe)

        frames = [
            pd.read_csv(path)
            for path in paths
            if path.exists()
        ]
        if not frames:
            return self._normalize_frame(None, timeframe)

        return self._normalize_frame(
            pd.concat(frames, ignore_index=True, sort=False),
            timeframe,
        )

    @staticmethod
    def _replace_file(path: Path, write: Callable[[Path], Any]) -> None:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
        try:
            write(temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def _write_cache(
        self,
        symbol: str,
        timeframe: str,
        frame: pd.DataFrame,
        market_type: Optional[str] = None,
    ) -> None:
        path = self.cache_path(
            symbol,
            timeframe,
            market_type,
        )
        self._replace_file(path, lambda temporary: frame.to_csv(temporary, index=False))

    def _write_metadata(
        self,
        symbol: str,
        timeframe: str,
        window: DataWindow,
        market_type: Optional[str] = None,
    ) -> None:
        path = self.metadata_path(
            symbol,
            timeframe,
            market_type,
        )
        content = json.dumps(window.model_dump(), ensure_ascii=False, indent=2)
        self._replace_file(path, lambda temporary: temporary.write_text(content, encoding="utf-8"))

    @staticmethod
    def _window(
        symbol: str,
        timeframe: str,
        frame: pd.DataFrame,
        *,
        market_type: Optional[str] = None,
        source: str,
        updated_at: pd.Timestamp,
        is_stale: bool = False,
        stale_reason: str = "",
        error: str = "",
    ) -> DataWindow:
        first_time = None
        last_close = None

        if not frame.empty:
            first_time = str(frame.iloc[0]["datetime"])
            last_close = str(frame.iloc[-1]["close_time"])

        return DataWindow(
            symbol=symbol,
            timeframe=timeframe,
            market_type=market_type,
            first_bar_time=first_time,
            last_closed_bar_time=last_close,
            updated_at=str(updated_at),
            bar_count=int(len(frame)),
            source=source,
            is_stale=is_stale,
            stale_reason=stale_reason,
            error=error,
        )

    def _mark_freshness(
        self,
        window: DataWindow,
        timeframe: str,
        cutoff: pd.Timestamp,
        *,
        check_freshness: bool,
    ) -> DataWindow:
        if not check_freshness or not window.last_closed_bar_time:
            return window

        try:
            last_close = IncrementalMarketDataStore._timestamp(
                window.last_closed_bar_time
            )
            age = cutoff - last_close
            multiplier = max(
                1,
                int(
                    getattr(
                        self.runtime,
                        "DATA_MAX_STALE_MULTIPLIER",
                        2,
                    )
                ),
            )
            limit = IncrementalMarketDataStore.TF_DURATION[
                timeframe
            ] * multiplier
        except Exception:
            return window

        if age <= limit:
            return window

        return window.model_copy(
            update={
                "is_stale": True,
                "stale_reason": (
                    f"最后收盘数据已落后 {age}，超过 {limit}"
                ),
            }
        )

    # ------------------------------------------------------------------
    # 增量更新
    # ------------------------------------------------------------------

    def update(
        self,
        symbol: str,
        timeframe: str,
        provider: MarketDataProvider | None = None,
        *,
        as_of: Any = None,
        start_at: Any = None,
        initial_bars: int | None = None,
        batch_size: int | None = None,
        market_type: str | None = None,
        validate: Callable[[pd.DataFrame], str] | None = None,
    ) -> CacheUpdateResult:
        """Update a cache under a process-wide filesystem-backed writer lock."""
        provider_market = self._market_type(getattr(provider, "market_type", None))
        requested_market = self._market_type(market_type)
        if provider_market and requested_market and provider_market != requested_market:
            raise ValueError("Provider market type does not match the cache namespace")
        options = dict(as_of=as_of, start_at=start_at, initial_bars=initial_bars,
                       batch_size=batch_size, market_type=market_type, validate=validate)
        if provider is None:
            return self._update(symbol, timeframe, provider, **options)
        with closing(sqlite3.connect(self.cache_dir / ".writer.sqlite3", timeout=6)) as lock:
            try:
                lock.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                    raise
                options["market_type"] = requested_market or provider_market
                cached = self._update(symbol, timeframe, None, **options)
                window = cached.window.model_copy(update={"is_stale": True, "stale_reason": "CACHE_BUSY"})
                return CacheUpdateResult(cached.frame, window, integrity="CACHE_BUSY")
            return self._update(symbol, timeframe, provider, **options)

    def _update(
        self,
        symbol: str,
        timeframe: str,
        provider: Optional[MarketDataProvider] = None,
        *,
        as_of: Optional[Any] = None,
        start_at: Optional[Any] = None,
        initial_bars: Optional[int] = None,
        batch_size: Optional[int] = None,
        market_type: Optional[str] = None,
        validate: Callable[[pd.DataFrame], str] | None = None,
    ) -> CacheUpdateResult:
        """Return data visible at ``as_of`` while maintaining a non-destructive cache.

        ``start_at`` is an optional historical coverage boundary. When supplied, a
        provider backfills missing data before the first cached candle as well as
        appending data after the last cached candle. Historical requests never
        truncate newer rows that already exist in the persistent cache.
        """

        normalized_symbol = self.normalize_symbol(symbol)
        tf = self._timeframe(timeframe)
        check_freshness = as_of is None
        cutoff = self._timestamp(as_of) if as_of is not None else pd.Timestamp.now(
            tz=timezone.utc
        ).tz_convert(None)
        requested_start = (
            self._timestamp(start_at)
            if start_at is not None
            else None
        )
        if requested_start is not None and requested_start > cutoff:
            raise ValueError(
                f"start_at 必须不晚于 as_of: {requested_start} > {cutoff}"
            )

        effective_market_type = self._market_type(
            market_type
            or getattr(provider, "market_type", "")
        )

        existing = self.load_cached(
            normalized_symbol,
            tf,
            effective_market_type,
            legacy_seed=provider is None,
        )
        if provider is not None and validate is None and self.seed_dir is not None:
            def validate(frame: pd.DataFrame) -> str:
                return validate_closed_frame(
                    frame, tf, cutoff.tz_localize("UTC"), complete=True, require_latest=False,
                )[1]

        source = "LOCAL_CACHE"
        now = pd.Timestamp.now(tz=timezone.utc).tz_convert(None)

        def visible(frame: pd.DataFrame) -> pd.DataFrame:
            return self._merge_frames([frame], tf, cutoff)

        if provider is None:
            current = visible(existing)
            window = self._window(
                normalized_symbol,
                tf,
                current,
                market_type=effective_market_type,
                source=source,
                updated_at=now,
                is_stale=False,
            )
            window = self._mark_freshness(
                window,
                tf,
                cutoff,
                check_freshness=check_freshness,
            )
            return CacheUpdateResult(current, window, updated=False)

        batch = max(
            1,
            int(
                batch_size
                or self.runtime.DATA_UPDATE_BATCH_SIZE
            ),
        )

        bars = max(1, int(initial_bars or self.runtime.DATA_UPDATE_LOOKBACK_BARS))

        segments: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        if existing.empty:
            since = requested_start or (
                cutoff - self.TF_DURATION[tf] * bars
            )
            if since <= cutoff:
                segments.append((since, cutoff))
        else:
            first_open = self._timestamp(existing.iloc[0]["datetime"])
            last_close = self._timestamp(existing.iloc[-1]["close_time"])

            if requested_start is not None and requested_start < first_open:
                prefix_until = min(
                    cutoff,
                    first_open - pd.Timedelta(milliseconds=1),
                )
                if requested_start <= prefix_until:
                    segments.append((requested_start, prefix_until))

            if validate is not None:
                duration = self.TF_DURATION[tf]
                opens = existing["datetime"]
                for index in opens.index[opens.diff() > duration]:
                    start = opens.iloc[index - 1] + duration
                    end = min(cutoff, opens.iloc[index] - pd.Timedelta(milliseconds=1))
                    if start + duration - pd.Timedelta(milliseconds=1) <= end:
                        segments.append((start, end))

            suffix_since = last_close + pd.Timedelta(milliseconds=1)
            next_close = (
                suffix_since
                + self.TF_DURATION[tf]
                - pd.Timedelta(milliseconds=1)
            )
            if next_close <= cutoff:
                segments.append((suffix_since, cutoff))

        fetched_frames: list[pd.DataFrame] = []
        cache_path = self.cache_path(normalized_symbol, tf, effective_market_type)

        try:
            for segment_start, segment_end in segments:
                cursor = segment_start

                # Provider can return one batch at a time. Continue until this
                # missing prefix/suffix segment has been fully covered.
                for _ in range(10000):
                    chunk = provider.fetch_ohlcv(
                        normalized_symbol,
                        tf,
                        cursor,
                        segment_end,
                        batch,
                    )

                    if chunk is None or chunk.empty:
                        break

                    normalized_chunk = self._normalize_frame(
                        chunk,
                        tf,
                        strict=validate is not None,
                    )
                    normalized_chunk = normalized_chunk.loc[
                        normalized_chunk["close_time"] <= segment_end
                    ].reset_index(drop=True)

                    if validate is not None:
                        normalized_chunk = normalized_chunk.loc[normalized_chunk["datetime"] >= cursor]
                    if normalized_chunk.empty:
                        break

                    fetched_frames.append(normalized_chunk)

                    latest_open = self._timestamp(
                        normalized_chunk.iloc[-1]["datetime"]
                    )
                    next_cursor = latest_open + self.TF_DURATION[tf]

                    if next_cursor <= cursor:
                        break

                    cursor = next_cursor

                    if latest_open + self.TF_DURATION[tf] > segment_end:
                        break

                    if len(normalized_chunk) < batch:
                        break

            # Preserve every row already present in the cache. The historical
            # request cutoff only affects the returned view, never persistence.
            merged_cache = self._merge_frames(
                [existing, *fetched_frames],
                tf,
                None,
            )

            current = visible(merged_cache)
            seed_to_publish = self.seed_dir is not None and not cache_path.exists() and not current.empty
            if validate is not None and (fetched_frames or seed_to_publish):
                integrity = validate(current)
                if integrity != "OK":
                    saved = visible(existing)
                    window = self._window(
                        normalized_symbol, tf, saved, market_type=effective_market_type,
                        source="LOCAL_CACHE", updated_at=now,
                        is_stale=True, stale_reason=integrity,
                    )
                    return CacheUpdateResult(saved, window, integrity=integrity)

            if not merged_cache.empty and (fetched_frames or seed_to_publish):
                self._write_cache(
                    normalized_symbol,
                    tf,
                    merged_cache,
                    effective_market_type,
                )

            source = (
                provider.__class__.__name__
                if fetched_frames
                else "LOCAL_CACHE"
            )
            window = self._window(
                normalized_symbol,
                tf,
                current,
                market_type=effective_market_type,
                source=source,
                updated_at=now,
            )
            window = self._mark_freshness(
                window,
                tf,
                cutoff,
                check_freshness=check_freshness,
            )

            # Metadata describes the persistent cache rather than a historical
            # request slice, otherwise a 2023 backtest could make a 2026 cache
            # appear to end in 2023.
            if not merged_cache.empty:
                cache_window = self._window(
                    normalized_symbol,
                    tf,
                    merged_cache,
                    market_type=effective_market_type,
                    source=source,
                    updated_at=now,
                )
                try:
                    self._write_metadata(normalized_symbol, tf, cache_window, effective_market_type)
                except OSError:
                    logger.warning("Could not save derived market cache metadata for %s %s",
                                   normalized_symbol, tf, exc_info=True)

            return CacheUpdateResult(
                current,
                window,
                updated=bool(fetched_frames),
            )

        except Exception as exc:
            reason = str(exc)
            integrity = reason if isinstance(exc, _InvalidCandleBatch) else None
            current = visible(existing)
            window = self._window(
                normalized_symbol,
                tf,
                current,
                market_type=effective_market_type,
                source=source,
                updated_at=now,
                is_stale=True,
                stale_reason="增量更新失败，沿用本地缓存",
                error="" if integrity else reason,
            )
            window = self._mark_freshness(
                window,
                tf,
                cutoff,
                check_freshness=check_freshness,
            )

            return CacheUpdateResult(
                current,
                window,
                updated=False,
                integrity=integrity,
            )


    def update_many(
        self,
        symbol: str,
        timeframes: list[str] | tuple[str, ...],
        provider: Optional[MarketDataProvider] = None,
        *,
        as_of: Optional[Any] = None,
        market_type: Optional[str] = None,
    ) -> dict[str, CacheUpdateResult]:
        """更新一个标的所需的多个周期。"""

        return {
            self._timeframe(timeframe): self.update(
                symbol,
                timeframe,
                provider,
                as_of=as_of,
                market_type=market_type,
            )
            for timeframe in timeframes
        }


__all__ = [
    "MarketDataProvider",
    "CacheUpdateResult",
    "IncrementalMarketDataStore",
]
