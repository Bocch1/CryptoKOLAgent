"""Create labeled synthetic candles for a portable offline smoke demonstration."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random

from cryptokolagent.domain.market_data import Candle
from cryptokolagent.market_data.replay_source import DATASET_MANIFEST, DEMO_SCHEMA, DURATIONS, load_replay_series

SEED = 20261204
START = datetime(2020, 1, 1, tzinfo=timezone.utc)
DEMO_DAYS = 560


def _demo_candles() -> tuple[list[Candle], list[Candle]]:
    random = Random(SEED)
    four_hour: list[Candle] = []
    daily: list[Candle] = []
    price = 38_000
    for day_index in range(DEMO_DAYS):
        day_start = START + timedelta(days=day_index)
        bars = []
        phase = (day_index // 17) % 6
        drift = (0, 40, -32, 0, -40, 32)[phase]
        for slot in range(6):
            opened = day_start + slot * DURATIONS["4h"]
            close = max(20_000, min(72_000, price + drift + random.randrange(-380, 381)))
            high = max(price, close) + random.randrange(30, 260)
            low = min(price, close) - random.randrange(30, 260)
            bars.append(Candle(
                opened, opened + DURATIONS["4h"] - timedelta(milliseconds=1),
                price, high, low, close, random.randrange(700, 2100),
            ))
            price = close
        four_hour.extend(bars)
        daily.append(Candle(
            day_start, bars[-1].close_time_utc, bars[0].open, max(bar.high for bar in bars),
            min(bar.low for bar in bars), bars[-1].close, sum(bar.volume for bar in bars),
        ))
    return four_hour, daily


def write_demo_data(directory: Path) -> None:
    """Write only to a new directory and identify the dataset before placing candles."""
    directory.mkdir(parents=True, exist_ok=False)
    marker = directory / DATASET_MANIFEST
    marker.write_text(json.dumps({"schema": DEMO_SCHEMA, "seed": SEED, "sha256": {}}, indent=2), encoding="utf-8")
    four_hour, daily = _demo_candles()
    digests = {}
    for timeframe, candles in (("4h", four_hour), ("1d", daily)):
        with (directory / f"BTC_USDT_PERPETUAL_{timeframe}.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(("open_time", "close_time", "open", "high", "low", "close", "volume"))
            writer.writerows(
                (bar.open_time_utc.isoformat(), bar.close_time_utc.isoformat(),
                 bar.open, bar.high, bar.low, bar.close, bar.volume)
                for bar in candles
            )
        digests[timeframe] = load_replay_series(directory, timeframe).sha256
    marker.write_text(json.dumps({"schema": DEMO_SCHEMA, "seed": SEED, "sha256": digests}, indent=2), encoding="utf-8")
