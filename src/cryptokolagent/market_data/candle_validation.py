"""Validate a closed-candle series before publishing it."""
from datetime import datetime

import numpy as np
import pandas as pd

from cryptokolagent.market_data.replay_source import DURATIONS, EPOCH, TICK, latest_closed_at


def validate_closed_frame(
    frame: pd.DataFrame, timeframe: str, now: datetime, *,
    complete: bool = False, require_latest: bool = True,
) -> tuple[int, str]:
    """Check the returned closed-candle tail for gaps and invalid boundaries."""
    if frame is None or frame.empty:
        return 0, "EMPTY"
    if not {"datetime", "close_time", "open", "high", "low", "close", "volume"}.issubset(frame.columns):
        return 0, "INVALID_SCHEMA"
    recent = frame if complete else frame.tail(250)
    open_times = pd.to_datetime(recent["datetime"], utc=True, errors="coerce")
    close_times = pd.to_datetime(recent["close_time"], utc=True, errors="coerce")
    if open_times.isna().any() or close_times.isna().any():
        return 0, "INVALID_TIMESTAMPS"
    expected = pd.Timedelta(DURATIONS[timeframe])
    if bool(open_times.duplicated().any()):
        return 0, "DUPLICATE_BARS"
    if len(open_times) > 1 and not (open_times.diff().iloc[1:] == expected).all():
        return 0, "CANDLE_GAPS"
    if not ((close_times > open_times) & (close_times <= pd.Timestamp(now))).all():
        return 0, "UNFINISHED_OR_INVALID_BARS"
    if not (((open_times - pd.Timestamp(EPOCH)) % expected == pd.Timedelta(0))
            & (close_times == open_times + expected - pd.Timedelta(TICK))).all():
        return 0, "INVALID_CANDLE_BOUNDARIES"
    if require_latest and close_times.iloc[-1] != latest_closed_at(now, timeframe):
        return 0, "LATEST_CLOSED_BAR_MISSING"
    values = recent[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce")
    if not values.notna().all().all() or not np.isfinite(values.to_numpy(dtype=float)).all():
        return 0, "INVALID_OHLCV"
    if not ((values["low"] > 0) & (values["high"] >= values[["open", "close", "low"]].max(axis=1))
            & (values["low"] <= values[["open", "close", "high"]].min(axis=1))
            & (values["volume"] >= 0)).all():
        return 0, "INVALID_OHLCV"
    return len(recent), "OK"
