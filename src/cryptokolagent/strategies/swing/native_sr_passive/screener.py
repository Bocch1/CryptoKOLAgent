"""Zone-only Screener for the Swing/NATIVE_1D_SR_PASSIVE_LIMIT method.

Does not score, choose a trend, invent S/R or manufacture BOS events.
LuxAlgo streams and their CREATE/FLIP/REMOVE semantics remain untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import pandas as pd
from cryptokolagent.analysis.market_structure.daily_candidate import NativeDailyZoneTape


@dataclass(frozen=True)
class NativeZoneSnapshot:
    as_of: str
    close: float
    daily_atr: float
    zones: tuple[dict[str, Any], ...]


class NativeSwingZoneScreener:
    def __init__(self) -> None:
        self.tape = NativeDailyZoneTape()
        self.latest: NativeZoneSnapshot | None = None

    def append_closed_daily(self, daily: pd.DataFrame, *, as_of: Any) -> NativeZoneSnapshot:
        # The tape itself checks chronological order and future bar boundaries.
        self.tape.append(daily, through=as_of)
        if self.tape.last_close is None:
            raise ValueError('NATIVE_1D_NO_CLOSED_HISTORY')
        # A short sliding snapshot can contain no newly closed daily candle.
        cutoff = pd.Timestamp(as_of)
        cutoff = cutoff.tz_localize('UTC') if cutoff.tzinfo is None else cutoff.tz_convert('UTC')
        closed = daily.loc[pd.to_datetime(daily['close_time'], utc=True) <= cutoff]
        if closed.empty:
            if self.latest is None:
                raise ValueError('NATIVE_1D_NO_CLOSED_BAR_AT_DECISION')
            return self.latest
        price = float(closed.iloc[-1]['close'])
        atr = self.tape.atr(as_of)
        snapshot = NativeZoneSnapshot(cutoff.isoformat(), price, float(atr or 0.0),
                                       tuple(dict(z) for z in self.tape.active(as_of)))
        self.latest = snapshot
        return snapshot
