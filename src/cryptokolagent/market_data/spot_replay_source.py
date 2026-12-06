"""Offline BTCUSDT spot candles and complete UTC aggregates."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from hashlib import sha256
from io import StringIO
from itertools import groupby
from math import fsum, isfinite
from pathlib import Path

from cryptokolagent.domain.market_data import Candle
from cryptokolagent.market_data.replay_source import CandleSeries, EPOCH, _utc, file_revision

SPOT_FILENAME = "btc_1h_data_2018_to_2025.csv"
SPOT_INTRAHOUR_FILENAME = "btc_15m_data_2018_to_2025.csv"
SPOT_INTRAHOUR_TIMEFRAME = "15m_or_1h"
HOUR = timedelta(hours=1)
QUARTER_HOUR = timedelta(minutes=15)
TICK = timedelta(milliseconds=1)


@dataclass(frozen=True)
class SpotReplayData:
    hourly: CandleSeries
    h4: CandleSeries
    daily: CandleSeries
    missing_hours: int
    shortened_hours: int

    def provenance(self) -> dict:
        return {
            "kind": "LOCAL_SPOT_CSV",
            "filename": SPOT_FILENAME,
            "missing_hourly_slots": self.missing_hours,
            "shortened_hourly_bars": self.shortened_hours,
            "signal_aggregation": "COMPLETE_UTC_BUCKETS_ONLY",
        }


def _aggregate(hourly: CandleSeries, timeframe: str, interval: timedelta) -> CandleSeries:
    def bucket(bar: Candle):
        return bar.open_time_utc - (bar.open_time_utc - EPOCH) % interval

    expected_hours = interval // HOUR
    candles = []
    for start, items in groupby(hourly.candles, key=bucket):
        group = tuple(items)
        if len(group) != expected_hours or group[-1].close_time_utc != start + interval - TICK:
            continue
        if any(bar.close_time_utc != bar.open_time_utc + HOUR - TICK for bar in group):
            continue
        candles.append(Candle(
            start, group[-1].close_time_utc, group[0].open,
            max(bar.high for bar in group), min(bar.low for bar in group),
            group[-1].close, fsum(bar.volume for bar in group),
        ))
    if not candles:
        raise ValueError(f"Spot source has no complete {timeframe} bars")
    return CandleSeries(timeframe, hourly.sha256, tuple(candles))


def _load_spot_candles(path: Path, timeframe: str, interval: timedelta) -> tuple[CandleSeries, int, int]:
    content = path.read_bytes()
    rows = csv.DictReader(StringIO(content.decode("utf-8-sig"), newline=""))
    fields = ("Open", "High", "Low", "Close", "Volume")
    if not {"Open time", "Close time", *fields}.issubset(rows.fieldnames or ()):
        raise ValueError(f"{path.name}: missing Binance spot columns")
    candles: list[Candle] = []
    missing = shortened = 0
    for line, row in enumerate(rows, 2):
        try:
            opened, closed = _utc(row["Open time"]), _utc(row["Close time"])
            values = tuple(float(row[field]) for field in fields)
            if (opened - EPOCH) % interval or not opened < closed <= opened + interval - TICK:
                raise ValueError(f"misaligned spot {timeframe} candle")
            if candles:
                elapsed = opened - candles[-1].open_time_utc
                if elapsed < interval:
                    raise ValueError(f"duplicated or out-of-order spot {timeframe} candle")
                missing += elapsed // interval - 1
            if not all(isfinite(value) for value in values) or min(values[:4]) <= 0:
                raise ValueError("invalid spot candle values")
            candles.append(Candle(opened, closed, *values))
            shortened += closed != opened + interval - TICK
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path.name} line {line}: {error}") from error
    if not candles:
        raise ValueError(f"{path.name}: empty spot source")
    return CandleSeries(timeframe, sha256(content).hexdigest(), tuple(candles)), missing, shortened


def load_spot_replay(data_dir: Path) -> SpotReplayData:
    path = (data_dir / SPOT_FILENAME).resolve()
    return _read_spot_replay(path, file_revision(path))


@lru_cache(maxsize=3)
def _read_spot_replay(path: Path, _revision: tuple[int, ...]) -> SpotReplayData:
    hourly, missing, shortened = _load_spot_candles(path, "1h", HOUR)
    return SpotReplayData(
        hourly, _aggregate(hourly, "4h", 4 * HOUR), _aggregate(hourly, "1d", 24 * HOUR),
        missing, shortened,
    )


def load_spot_intrahour_audit(data_dir: Path, hourly: CandleSeries) -> tuple[CandleSeries, dict]:
    """Refine only hours whose complete quarters reconcile to the recorded OHLC."""
    if hourly.timeframe != "1h":
        raise ValueError("The spot intrahour audit requires an hourly reference")
    quarters, _, _ = _load_spot_candles(data_dir / SPOT_INTRAHOUR_FILENAME, "15m", QUARTER_HOUR)
    by_open = {
        bar.open_time_utc: bar for bar in quarters.candles
        if bar.close_time_utc == bar.open_time_utc + QUARTER_HOUR - TICK
    }
    refined = []
    replaced = 0
    for hour in hourly.candles:
        group = tuple(
            by_open[at] for offset in range(4)
            if (at := hour.open_time_utc + offset * QUARTER_HOUR) in by_open
        )
        if len(group) == 4 and group[-1].close_time_utc == hour.close_time_utc:
            prices = (group[0].open, max(bar.high for bar in group), min(bar.low for bar in group), group[-1].close)
            if prices == (hour.open, hour.high, hour.low, hour.close):
                refined.extend(group)
                replaced += 1
                continue
        refined.append(hour)
    if not replaced:
        raise ValueError("No spot hours reconciled to the quarter-hour source")
    fingerprint = sha256(f"{hourly.sha256}:{quarters.sha256}".encode("ascii")).hexdigest()
    return CandleSeries(SPOT_INTRAHOUR_TIMEFRAME, fingerprint, tuple(refined)), {
        "quarter_hour_input": quarters.provenance(),
        "hourly_input": hourly.provenance(),
        "verified_refined_hours": replaced,
        "hourly_fallback_hours": len(hourly.candles) - replaced,
    }
