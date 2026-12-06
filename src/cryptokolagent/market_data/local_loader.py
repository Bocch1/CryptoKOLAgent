"""Local historical OHLCV loader with strict close-time causality."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from config.settings import settings


class LocalDataLoader:
    """Load, normalize and causally slice cached historical candles."""

    TF_PATTERNS = {
        "15m": (r".*15min.*\.csv$", r".*15m.*\.csv$"),
        "1h": (r".*1h.*\.csv$",),
        "4h": (r".*4h.*\.csv$",),
        "1d": (r".*1d.*\.csv$",),
    }

    TF_DURATION = {
        "15m": pd.Timedelta(minutes=15),
        "1h": pd.Timedelta(hours=1),
        "4h": pd.Timedelta(hours=4),
        "1d": pd.Timedelta(days=1),
    }

    MARKET_TOKENS = {
        "SPOT": {"spot"},
        "PERPETUAL": {"perpetual", "futures"},
        "OPTION": {"option"},
        "CFD": {"cfd"},
    }

    def __init__(
        self,
        raw_dir: Optional[str] = None,
        symbol: Optional[str] = None,
        market_type: Optional[str] = None,
    ) -> None:
        configured_dir = getattr(
            settings,
            "DATA_CACHE_DIR",
            getattr(settings, "RAW_DATA_DIR", "data/rawdata"),
        )
        self.raw_dir = Path(raw_dir or configured_dir)
        self.symbol = self._normalize_symbol(symbol) if symbol else ""
        self.market_type = self._normalize_market_type(market_type)
        self._cache: Dict[str, pd.DataFrame] = {}

    @staticmethod
    def _normalize_symbol(value: object) -> str:
        symbol = str(value or "").upper().strip()
        symbol = (
            symbol.replace("-", "/")
            .replace(":", "/")
            .replace("_", "/")
        )
        if not symbol:
            return ""
        if "/" not in symbol:
            for quote in ("USDT", "USDC", "BUSD", "USD"):
                if symbol.endswith(quote) and len(symbol) > len(quote):
                    symbol = f"{symbol[:-len(quote)]}/{quote}"
                    break
        parts = [part for part in symbol.split("/") if part]
        if len(parts) == 2:
            return f"{parts[0]}/{parts[1]}"
        if len(parts) == 1:
            return parts[0]
        raise ValueError(f"无法规范化 symbol: {value!r}")

    @staticmethod
    def _normalize_market_type(value: object) -> Optional[str]:
        market = str(value or "").upper().strip()
        if not market:
            return None
        if market == "FUTURES":
            market = "PERPETUAL"
        if market not in {"SPOT", "PERPETUAL", "OPTION", "CFD"}:
            raise ValueError(f"不支持的 market_type: {value!r}")
        return market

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
        non_null = int(series.notna().sum())
        numeric_count = int(numeric.notna().sum())

        if non_null > 0 and numeric_count == non_null:
            magnitude = float(np.nanmedian(np.abs(numeric.to_numpy(dtype=float))))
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
                parsed = pd.to_datetime(
                    series,
                    errors="coerce",
                    utc=True,
                )

        return parsed.dt.tz_convert(None)

    @staticmethod
    def _timestamp(value: object) -> pd.Timestamp:
        parsed = pd.to_datetime(value, errors="coerce", utc=True)
        if pd.isna(parsed):
            raise ValueError(f"无效时间: {value!r}")
        return pd.Timestamp(parsed).tz_convert(None)

    def _candidate_files(self, timeframe: str) -> list[Path]:
        patterns = self.TF_PATTERNS.get(timeframe)
        if not patterns:
            raise ValueError(f"不支持的周期: {timeframe}")

        matches = [
            path
            for path in sorted(self.raw_dir.glob("*.csv"))
            if any(
                re.match(pattern, path.name, re.IGNORECASE)
                for pattern in patterns
            )
        ]

        if not self.symbol:
            return matches

        parts = re.split(r"[/_:\-]+", self.symbol.lower())
        if len(parts) == 1:
            compact_value = parts[0]
            for quote in ("usdt", "usdc", "busd", "usd"):
                if compact_value.endswith(quote) and len(compact_value) > len(quote):
                    parts = [compact_value[:-len(quote)], quote]
                    break

        compact = "".join(parts)
        pair = "_".join(parts)
        base = parts[0]

        symbol_matches = []
        for path in matches:
            stem = path.stem.lower()
            if (
                stem.startswith(compact + "_")
                or stem.startswith(pair + "_")
                or stem.startswith(base + "_" + timeframe)
                or (
                    timeframe == "15m"
                    and stem.startswith(base + "_15min")
                )
            ):
                symbol_matches.append(path)

        matches = symbol_matches

        if self.market_type and matches:
            tokens = self.MARKET_TOKENS[self.market_type]
            namespaced = [
                path
                for path in matches
                if any(f"_{token}_" in path.stem.lower() for token in tokens)
            ]
            if namespaced:
                matches = namespaced
            else:
                # Never fall through to a different product namespace.
                other_namespaced = [
                    path
                    for path in matches
                    if any(
                        f"_{token}_" in path.stem.lower()
                        for group in self.MARKET_TOKENS.values()
                        for token in group
                    )
                ]
                if other_namespaced:
                    generic = [path for path in matches if path not in other_namespaced]
                    matches = generic

        canonical_stems = {
            f"{pair}_{timeframe}",
            f"{compact}_{timeframe}",
        }
        if self.market_type:
            for token in self.MARKET_TOKENS[self.market_type]:
                canonical_stems.add(f"{pair}_{token}_{timeframe}")
                canonical_stems.add(f"{compact}_{token}_{timeframe}")

        canonical = [
            path for path in matches if path.stem.lower() in canonical_stems
        ]
        if canonical:
            matches = canonical

        return matches

    def _find_file(self, timeframe: str) -> Path:
        matches = self._candidate_files(timeframe)
        if not matches:
            raise FileNotFoundError(
                f"未在 {self.raw_dir} 找到 "
                f"{self.symbol or '未指定标的'} 的 {timeframe} CSV"
            )
        if len(matches) > 1:
            raise ValueError(
                f"{timeframe} 行情文件不唯一: {[p.name for p in matches]}"
            )
        return matches[0]

    def load_timeframe(self, timeframe: str) -> pd.DataFrame:
        tf = str(timeframe).lower().strip()
        if tf not in self.TF_DURATION:
            raise ValueError(f"不支持的周期: {timeframe}")

        if tf in self._cache:
            return self._cache[tf].copy()

        path = self._find_file(tf)
        frame = pd.read_csv(path)
        frame = frame.rename(
            columns={
                column: self._clean_column_name(column)
                for column in frame.columns
            }
        )

        time_column = next(
            (
                column
                for column in ("open_time", "datetime", "date", "time")
                if column in frame.columns
            ),
            None,
        )
        if time_column is None:
            raise ValueError(
                f"CSV {path.name} 缺少时间列"
            )

        frame["datetime"] = self._parse_datetime_series(frame[time_column])
        frame["open_time"] = frame["datetime"]

        inferred_close = (
            frame["datetime"]
            + self.TF_DURATION[tf]
            - pd.Timedelta(milliseconds=1)
        )
        if "close_time" in frame.columns:
            parsed_close = self._parse_datetime_series(frame["close_time"])
            invalid = parsed_close.isna() | (parsed_close <= frame["datetime"])
            frame["close_time"] = parsed_close.where(~invalid, inferred_close)
        else:
            frame["close_time"] = inferred_close

        frame = frame.rename(
            columns={
                "taker_buy_base_asset_volume": "taker_buy_vol",
                "number_of_trades": "trades",
            }
        )

        required = ["open", "high", "low", "close", "volume"]
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(
                f"CSV {path.name} 缺少字段: {missing}"
            )

        numeric = required + [
            column
            for column in ("taker_buy_vol", "trades")
            if column in frame.columns
        ]
        for column in numeric:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

        frame = frame.dropna(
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

        if frame.empty:
            raise ValueError(f"CSV {path.name} 清洗后无有效 K 线")

        invalid_ohlc = (
            (frame["high"] < frame["low"])
            | (frame["high"] < frame[["open", "close"]].max(axis=1))
            | (frame["low"] > frame[["open", "close"]].min(axis=1))
            | (frame[["open", "high", "low", "close"]].min(axis=1) <= 0)
            | (frame["volume"] < 0)
        )
        if invalid_ohlc.any():
            raise ValueError(
                f"CSV {path.name} 含 {int(invalid_ohlc.sum())} 根无效 OHLC K 线"
            )

        if "taker_buy_vol" in frame.columns:
            frame["taker_ratio"] = (
                frame["taker_buy_vol"] / (frame["volume"] + 1e-12)
            ).clip(0.0, 1.0)
        else:
            frame["taker_ratio"] = 0.5

        frame = (
            frame.sort_values("datetime")
            .drop_duplicates(subset=["datetime"], keep="last")
            .reset_index(drop=True)
        )

        if (frame["close_time"] <= frame["datetime"]).any():
            raise ValueError(f"CSV {path.name} 存在 close_time <= open_time")

        self._cache[tf] = frame.copy()
        return frame.copy()

    def get_snapshot(
        self,
        end_time: object,
        window_bars: int = 120,
        timeframes: Optional[Sequence[str]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """Return only candles whose real close_time is <= end_time."""

        cutoff = self._timestamp(end_time)
        try:
            limit = int(window_bars)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("window_bars 必须为正整数") from exc
        if limit <= 0:
            raise ValueError("window_bars 必须为正整数")

        if isinstance(timeframes, str):
            requested = (timeframes,)
        else:
            requested = tuple(timeframes or ("15m", "1h", "4h", "1d"))

        snapshots: Dict[str, pd.DataFrame] = {}
        for raw_tf in requested:
            tf = str(raw_tf).lower().strip()
            if tf not in self.TF_DURATION:
                raise ValueError(f"不支持的 snapshot 周期: {tf}")
            frame = self.load_timeframe(tf)
            sliced = frame.loc[frame["close_time"] <= cutoff].tail(limit)
            if sliced.empty:
                raise ValueError(
                    f"在 {cutoff} 之前无已收盘的 {tf} 数据"
                )
            snapshots[tf] = sliced.copy().reset_index(drop=True)

        return snapshots


__all__ = ["LocalDataLoader"]
