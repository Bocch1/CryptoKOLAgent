"""Reconstruct the immutable Strategy A v35 inputs from pinned Binance archives."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from cryptokolagent.market_data.providers.binance_vision_archive import BinanceVisionArchiveProvider


MANIFEST = Path(__file__).with_name("frozen_strategy_inputs.json")
FROZEN_SUBDIR = "strategy-a-v35"
FROZEN_FILENAMES = ("BTC_USDT_PERPETUAL_1d.csv", "BTC_USDT_PERPETUAL_1h.csv")
FIELDS = ("datetime", "open_time", "close_time", "open", "high", "low", "close", "volume", "taker_buy_vol")
START = datetime(2020, 1, 1, tzinfo=timezone.utc)
END = datetime(2025, 5, 1, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)


def frozen_input_paths(directory: Path) -> tuple[Path, Path]:
    manifest = json.loads(MANIFEST.read_bytes())
    paths = (directory / FROZEN_FILENAMES[0], directory / FROZEN_FILENAMES[1])
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError("Frozen Strategy A inputs are missing. Run cka-research prepare-frozen.")
        if sha256(path.read_bytes()).hexdigest() != manifest["csv_sha256"][path.name]:
            raise ValueError(f"Frozen Strategy A input checksum mismatch: {path.name}")
    return paths


def _archive_rows(provider: BinanceVisionArchiveProvider, month: str, digest: str) -> list[list[str]]:
    blob = provider.verified_monthly_archive("BTCUSDT", "1h", month)
    if sha256(blob).hexdigest() != digest:
        raise ValueError(f"Official archive differs from the frozen snapshot: {month}")
    with ZipFile(BytesIO(blob)) as archive:
        with archive.open(f"BTCUSDT-1h-{month}.csv") as source:
            rows = csv.reader(TextIOWrapper(source, encoding="utf-8-sig", newline=""))
            first = next(rows)
            return list(rows) if first[0].lower() in {"open_time", "opentime"} else [first, *rows]


def _write_frozen_csvs(directory: Path, chunks) -> None:
    cursor = START
    day = []
    with (directory / FROZEN_FILENAMES[0]).open("w", newline="", encoding="utf-8") as daily_file, (
        directory / FROZEN_FILENAMES[1]
    ).open("w", newline="", encoding="utf-8") as hourly_file:
        daily, hourly = csv.writer(daily_file), csv.writer(hourly_file)
        daily.writerow(FIELDS)
        hourly.writerow(FIELDS)
        for rows in chunks:
            for row in rows:
                opening_ms = int(cursor.timestamp()) * 1000
                if int(row[0]) != opening_ms or int(row[6]) != opening_ms + 3_599_999:
                    raise ValueError(f"Frozen hourly candle is missing or misaligned at {cursor.isoformat()}")
                opening = cursor.strftime("%Y-%m-%d %H:%M:%S")
                closing = cursor.strftime("%Y-%m-%d %H:59:59.999")
                values = tuple(Decimal(row[index]) for index in (1, 2, 3, 4, 5, 9))
                hourly.writerow((opening, opening, closing, *map(_number, values)))
                day.append(values)
                if cursor.hour == 23:
                    date = cursor.strftime("%Y-%m-%d")
                    totals = (day[0][0], max(bar[1] for bar in day), min(bar[2] for bar in day), day[-1][3],
                              sum(bar[4] for bar in day), sum(bar[5] for bar in day))
                    daily.writerow((date, date, closing, *map(_number, totals)))
                    day.clear()
                cursor += HOUR
    if cursor != END:
        raise ValueError(f"Frozen hourly history ended at {cursor.isoformat()} instead of {END.isoformat()}")


def _number(value: Decimal) -> str:
    return format(value.normalize(), "f")


def prepare_frozen_inputs(data_dir: Path) -> Path:
    """Publish both CSVs together, only after each matches the original byte digest."""
    target = data_dir / FROZEN_SUBDIR
    if target.exists():
        frozen_input_paths(target)
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    archives = json.loads(MANIFEST.read_bytes())["archives"]
    with TemporaryDirectory(dir=data_dir) as temporary:
        stage = Path(temporary) / FROZEN_SUBDIR
        stage.mkdir()
        provider = BinanceVisionArchiveProvider(cache_dir=Path(temporary) / "archives")
        with ThreadPoolExecutor(max_workers=6) as pool:
            chunks = pool.map(lambda item: _archive_rows(provider, *item), sorted(archives.items()))
            _write_frozen_csvs(stage, chunks)
        frozen_input_paths(stage)
        try:
            stage.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            frozen_input_paths(target)
    return target
