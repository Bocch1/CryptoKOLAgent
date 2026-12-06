"""Causal OHLCV history used by reusable market-structure models.

The store only remembers closed candles already supplied by the data layer.
Backtests usually advance one candle at a time, so updates are append-only on
the common path rather than concat/sort/drop_duplicates of the whole sliding
window at every decision timestamp.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd


def _time_column(frame: pd.DataFrame) -> Optional[str]:
    for name in ("close_time", "datetime", "timestamp"):
        if name in frame.columns:
            return name
    return None


@dataclass
class CausalOHLCVHistory:
    """In-memory, de-duplicated candle memory keyed by timeframe.

    Performance contract
    --------------------
    Historical backtests repeatedly pass a sliding window that differs by only
    one newly closed candle.  Re-sorting and de-duplicating all remembered bars
    on every call is quadratic duplicate work.  The common path therefore:

    1. normalizes the incoming window once;
    2. ignores it when no candle is newer than the remembered tail;
    3. appends only rows newer than the tail when time is monotonic.

    Closed-candle history is treated as immutable.  If a caller deliberately
    supplies an out-of-order correction, ``replace`` can still be achieved by
    clearing/rebuilding the store; live closed bars should not mutate in place.
    """

    max_bars_by_timeframe: Dict[str, int] = field(
        default_factory=lambda: {"4H": 6000, "1D": 2000, "1W": 600}
    )

    def __post_init__(self) -> None:
        self._frames: Dict[str, pd.DataFrame] = {}
        self._last_time: Dict[str, pd.Timestamp] = {}

    @staticmethod
    def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
        if frame is None or frame.empty:
            return pd.DataFrame()
        result = frame.copy()
        time_col = _time_column(result)
        if time_col is None:
            return pd.DataFrame()
        result["_structure_time"] = pd.to_datetime(
            result[time_col], errors="coerce", utc=True
        ).dt.tz_convert(None)
        result = result.dropna(subset=["_structure_time"])
        if result.empty:
            return result
        # Loader snapshots are normally monotonic already.  Only pay for a sort
        # when that contract is violated.
        times = result["_structure_time"]
        if not times.is_monotonic_increasing:
            result = result.sort_values("_structure_time")
        result = result.drop_duplicates(subset=["_structure_time"], keep="last")
        return result.reset_index(drop=True)

    def clear(self) -> None:
        self._frames.clear()
        self._last_time.clear()

    def update(self, timeframe: str, frame: pd.DataFrame) -> None:
        key = str(timeframe or "").upper()
        if not key or frame is None or frame.empty:
            return

        existing = self._frames.get(key)
        if existing is None or existing.empty:
            incoming = self._normalize(frame)
            if incoming.empty:
                return
            merged = incoming
        else:
            time_col = _time_column(frame)
            if time_col is None:
                return
            last = self._last_time.get(key)
            if last is None:
                last = pd.Timestamp(existing["_structure_time"].iloc[-1])

            raw_times = frame[time_col]
            if pd.api.types.is_datetime64_any_dtype(raw_times.dtype):
                times = raw_times
                if getattr(times.dt, "tz", None) is not None:
                    times = times.dt.tz_convert("UTC").dt.tz_localize(None)
            else:
                times = pd.to_datetime(raw_times, errors="coerce", utc=True).dt.tz_convert(None)

            # Fast rejection before allocating/copying the sliding window.
            incoming_last = times.iloc[-1]
            if pd.isna(incoming_last) or pd.Timestamp(incoming_last) <= last:
                return
            mask = times > last
            if not bool(mask.any()):
                return
            new_rows = frame.loc[mask].copy()
            new_times = times.loc[mask]
            new_rows["_structure_time"] = new_times.to_numpy(copy=False)
            if not new_rows["_structure_time"].is_monotonic_increasing:
                new_rows = new_rows.sort_values("_structure_time")
            new_rows = new_rows.drop_duplicates(subset=["_structure_time"], keep="last")
            merged = pd.concat([existing, new_rows], ignore_index=True, copy=False)

        max_bars = int(self.max_bars_by_timeframe.get(key, 5000))
        if max_bars > 0 and len(merged) > max_bars:
            merged = merged.iloc[-max_bars:].reset_index(drop=True)
        else:
            merged = merged.reset_index(drop=True)
        self._frames[key] = merged
        self._last_time[key] = pd.Timestamp(merged["_structure_time"].iloc[-1])

    def snapshot(
        self,
        timeframe: str,
        *,
        as_of: object | None = None,
        max_bars: int | None = None,
        copy_result: bool = True,
    ) -> pd.DataFrame:
        key = str(timeframe or "").upper()
        frame = self._frames.get(key)
        if frame is None or frame.empty:
            return pd.DataFrame()

        end = len(frame)
        if as_of is not None:
            cutoff = pd.Timestamp(as_of)
            if cutoff.tzinfo is not None:
                cutoff = cutoff.tz_convert("UTC").tz_localize(None)
            times = frame["_structure_time"].to_numpy(dtype="datetime64[ns]", copy=False)
            end = int(np.searchsorted(times, np.datetime64(cutoff), side="right"))

        start = 0
        if max_bars is not None and int(max_bars) > 0:
            start = max(0, end - int(max_bars))

        result = frame.iloc[start:end]
        if copy_result:
            return (
                result.drop(columns=["_structure_time"], errors="ignore")
                .reset_index(drop=True)
                .copy()
            )
        # Internal market-structure callers are read-only and can reuse this
        # slice without allocating another full history frame.
        return result

    def bars(self, timeframe: str) -> int:
        frame = self._frames.get(str(timeframe or "").upper())
        return 0 if frame is None else int(len(frame))


__all__ = ["CausalOHLCVHistory"]
