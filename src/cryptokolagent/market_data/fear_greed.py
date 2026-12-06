"""Load and refresh Alternative.me snapshots with conservative daily availability."""
from __future__ import annotations

import json
import os
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.request import urlopen

from cryptokolagent.domain.sentiment import FearGreedReading

FILENAME = "BTC_FEAR_GREED.json"
SOURCE_URL = "https://alternative.me/crypto/fear-and-greed-index/"
API_URL = "https://api.alternative.me/fng/?limit=0"
CLASSES = {"Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"}
_REFRESH_LOCK = Lock()
_MAX_PAYLOAD_BYTES = 2_000_000


@dataclass(frozen=True)
class FearGreedSeries:
    readings: tuple[FearGreedReading, ...]
    available_times: tuple[datetime, ...]
    sha256: str
    timestamp_precision: str = "UNIX_SECONDS"

    def latest(self, as_of: datetime) -> FearGreedReading | None:
        return next((reading for reading in reversed(self.readings) if reading.observed_at <= as_of), None)

    def at(self, decision_at: datetime) -> FearGreedReading | None:
        index = bisect_right(self.available_times, decision_at) - 1
        if index < 0:
            return None
        reading = self.readings[index]
        if decision_at - reading.available_at >= timedelta(days=1):
            return None
        return reading

    def provenance(self) -> dict:
        return {
            "source": "Alternative.me",
            "source_url": SOURCE_URL,
            "sha256": self.sha256,
            "observation_count": len(self.readings),
            "first_observed_at": self.readings[0].observed_at.isoformat(),
            "last_observed_at": self.readings[-1].observed_at.isoformat(),
            "timestamp_precision": self.timestamp_precision,
            "availability_rule": "NEXT_UTC_DAY_NO_CARRY_THROUGH_GAPS",
        }


def load_fear_greed(data_dir: Path) -> FearGreedSeries:
    return _parse_snapshot((data_dir / FILENAME).read_bytes())


def load_live_fear_greed(cache_dir: Path, historical_dir: Path) -> FearGreedSeries:
    try:
        return load_fear_greed(cache_dir)
    except (OSError, ValueError) as live_error:
        try:
            return load_fear_greed(historical_dir)
        except FileNotFoundError:
            raise live_error from None


def refresh_live_fear_greed(
    cache_dir: Path, historical_dir: Path, decision_at: datetime, *, timeout: int, as_of: datetime | None = None,
) -> None:
    """Refresh the publication snapshot while preserving the strategy's availability rule."""
    def ready(series: FearGreedSeries) -> bool:
        if as_of is None:
            return series.at(decision_at) is not None
        latest = series.readings[-1].observed_at
        return latest <= as_of and latest.date() == as_of.date()

    with _REFRESH_LOCK:
        try:
            if ready(load_live_fear_greed(cache_dir, historical_dir)):
                return
        except (OSError, ValueError):
            pass
        if cache_dir.resolve() == historical_dir.resolve():
            raise ValueError("Live and historical sentiment directories must differ")
        try:
            with urlopen(API_URL, timeout=timeout) as response:
                content = response.read(_MAX_PAYLOAD_BYTES + 1)
        except HTTPException as error:
            raise OSError("Incomplete sentiment response") from error
        if len(content) > _MAX_PAYLOAD_BYTES or not ready(_parse_snapshot(content)):
            raise ValueError("Sentiment source lacks a usable current snapshot")

        cache_dir.mkdir(parents=True, exist_ok=True)
        handle = NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False)
        temporary = Path(handle.name)
        try:
            with handle:
                handle.write(content)
            os.replace(temporary, cache_dir / FILENAME)
        finally:
            temporary.unlink(missing_ok=True)


def _parse_snapshot(content: bytes) -> FearGreedSeries:
    payload = json.loads(content.decode("utf-8-sig"))
    if not isinstance(payload, dict) or payload.get("name") != "Fear and Greed Index":
        raise ValueError("Expected the Alternative.me Fear and Greed Index JSON")
    metadata = payload.get("metadata")
    rows = payload.get("data")
    if not isinstance(metadata, dict) or metadata.get("error") or not isinstance(rows, list) or not rows:
        raise ValueError("Fear & Greed payload contains no valid observation list")

    readings = []
    observed_dates = set()
    for number, row in enumerate(rows, 1):
        try:
            raw_score = row["value"]
            raw_timestamp = row["timestamp"]
            if type(raw_score) not in (int, str) or type(raw_timestamp) not in (int, str):
                raise ValueError("Invalid score or timestamp type")
            score = int(raw_score)
            classification = row["value_classification"]
            observed_at = datetime.fromtimestamp(int(raw_timestamp), tz=timezone.utc)
            observed_date = observed_at.date()
            if not 0 <= score <= 100 or classification not in CLASSES or observed_date in observed_dates:
                raise ValueError("Invalid score, classification or duplicate UTC date")
            available_at = datetime.combine(observed_date + timedelta(days=1), time.min, timezone.utc)
        except (TypeError, KeyError, ValueError, OverflowError, OSError) as error:
            raise ValueError(f"Invalid Fear & Greed record {number}: {error}") from error
        observed_dates.add(observed_date)
        readings.append(FearGreedReading(score, classification, observed_at, available_at))
    readings.sort(key=lambda reading: reading.available_at)
    precision = "UTC_DATE" if metadata.get("timestamp_precision") == "UTC_DATE" else "UNIX_SECONDS"
    return FearGreedSeries(
        tuple(readings), tuple(reading.available_at for reading in readings), sha256(content).hexdigest(), precision,
    )
