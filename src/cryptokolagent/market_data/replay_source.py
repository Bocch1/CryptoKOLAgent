"""Verified, closed BTCUSDT candles for replay and shadow observation."""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from hashlib import sha256
from io import StringIO
from math import isfinite
from pathlib import Path

from cryptokolagent.domain.market_data import Candle

DURATIONS = {
    "15m": timedelta(minutes=15), "1h": timedelta(hours=1), "4h": timedelta(hours=4), "1d": timedelta(days=1),
}
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
TICK = timedelta(milliseconds=1)
DATASET_MANIFEST = "replay-dataset.json"
DEMO_SCHEMA = "cka.synthetic-demo.v1"


@dataclass(frozen=True)
class CandleSeries:
    timeframe: str
    sha256: str
    candles: tuple[Candle, ...]

    def provenance(self) -> dict:
        return {
            "timeframe": self.timeframe,
            "sha256": self.sha256,
            "bar_count": len(self.candles),
            "first_open_utc": self.candles[0].open_time_utc.isoformat(),
            "last_close_utc": self.candles[-1].close_time_utc.isoformat(),
        }


def dataset_identity(directory: Path, *series: CandleSeries) -> dict:
    marker = directory / DATASET_MANIFEST
    if not marker.is_file():
        return {"kind": "LOCAL_CSV"}
    info = json.loads(marker.read_text(encoding="utf-8"))
    if not isinstance(info, dict) or info.get("schema") != DEMO_SCHEMA or type(info.get("seed")) is not int:
        raise ValueError("Invalid replay dataset manifest")
    if info.get("sha256") != {item.timeframe: item.sha256 for item in series}:
        raise ValueError("Demo data digest mismatch")
    return {"kind": "SYNTHETIC_DEMO", "seed": info["seed"]}


def _utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def latest_closed_at(as_of: datetime, timeframe: str) -> datetime:
    """Return the UTC close at or before the cutoff for a Binance-style candle."""
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("Candle cutoff must include a timezone")
    as_of = as_of.astimezone(timezone.utc)
    return as_of - (as_of - EPOCH + TICK) % DURATIONS[timeframe]


def load_replay_series(
    data_dir: Path, timeframe: str, *, market_type: str = "PERPETUAL", symbol: str = "BTCUSDT",
    allow_gaps: bool = False,
) -> CandleSeries:
    if market_type not in {"PERPETUAL", "SPOT"}:
        raise ValueError("Unsupported candle market")
    if re.fullmatch(r"[A-Z0-9]{2,12}USDT", symbol) is None:
        raise ValueError("Unsupported USDT candle symbol")
    path = (data_dir / f"{symbol[:-4]}_USDT_{market_type}_{timeframe}.csv").resolve()
    return _read_replay_series(path, timeframe, allow_gaps, file_revision(path))


def file_revision(path: Path) -> tuple[int, int, int, int]:
    """Distinguish edits and atomic replacements of a named candle file."""
    info = path.stat()
    return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=32)
def _read_replay_series(path: Path, timeframe: str, allow_gaps: bool, _revision: tuple[int, ...]) -> CandleSeries:
    duration = DURATIONS[timeframe]
    # Hash the exact bytes parsed, including original precision and row order.
    content = path.read_bytes()
    reader = csv.DictReader(StringIO(content.decode("utf-8-sig"), newline=""))
    fields = ("open", "high", "low", "close", "volume")
    required = {"open_time", "close_time", *fields}
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError(f"{path.name}: missing required columns")

    candles: list[Candle] = []
    for line, record in enumerate(reader, 2):
        try:
            opened = _utc(record["open_time"])
            closed = _utc(record["close_time"])
            values = tuple(float(record[field]) for field in fields)
            if (opened - EPOCH) % duration or closed != opened + duration - TICK:
                raise ValueError("misaligned candle timestamps")
            if candles:
                elapsed = opened - candles[-1].open_time_utc
                if elapsed < duration or (elapsed != duration and not allow_gaps):
                    raise ValueError("missing, duplicated or out-of-order candle")
            if not all(isfinite(value) for value in values) or min(values[:4]) <= 0:
                raise ValueError("non-finite or non-positive candle prices or non-finite volume")
            candles.append(Candle(opened, closed, *values))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path.name} line {line}: {error}") from error
    if not candles:
        raise ValueError(f"{path.name}: empty replay source")
    return CandleSeries(timeframe, sha256(content).hexdigest(), tuple(candles))
