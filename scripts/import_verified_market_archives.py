"""Import locally supplied, checksum-verified official OHLCV archives.

This tool is offline. It does not fetch URLs, place orders, or generate signals.
Archives must retain the official market-specific Binance Vision directory layout.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ("open_time", "open", "high", "low", "close", "volume", "close_time")
PERIODS = {"15m": pd.Timedelta(minutes=15), "1h": pd.Timedelta(hours=1),
           "4h": pd.Timedelta(hours=4), "1d": pd.Timedelta(days=1)}
MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
MAX_CSV_BYTES = 256 * 1024 * 1024


class ImportRejected(ValueError):
    """The input did not meet the immutable data contract."""


def _epoch(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if values.isna().any():
        raise ImportRejected("Archive contains invalid timestamps")
    magnitude = float(values.abs().median())
    unit = "us" if magnitude >= 1e14 else "ms" if magnitude >= 1e11 else "s"
    result = pd.to_datetime(values, unit=unit, utc=True, errors="coerce")
    if result.isna().any():
        raise ImportRejected("Archive contains unparseable timestamps")
    return result.dt.tz_localize(None)


def _verify(path: Path) -> bytes:
    if path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ImportRejected(f"Archive exceeds the allowed size: {path.name}")
    check = Path(str(path) + ".CHECKSUM")
    if not check.is_file():
        raise ImportRejected(f"Missing CHECKSUM file: {path.name}")
    match = re.search(r"\b[a-fA-F0-9]{64}\b", check.read_text(encoding="utf-8-sig"))
    if not match:
        raise ImportRejected(f"Invalid CHECKSUM file: {path.name}")
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest().lower() != match.group(0).lower():
        raise ImportRejected(f"SHA256 mismatch: {path.name}")
    if not zipfile.is_zipfile(io.BytesIO(blob)):
        raise ImportRejected(f"Invalid ZIP file: {path.name}")
    return blob


def _decode(
    path: Path, timeframe: str, calendar_kind: str, period_key: str, now: pd.Timestamp,
    *, allow_incomplete: bool = False,
) -> pd.DataFrame:
    """Decode a verified archive. Audit callers can retain nonstandard closes for exclusion."""
    blob = _verify(path)
    with zipfile.ZipFile(io.BytesIO(blob)) as packed:
        csv_members = [x for x in packed.infolist() if x.filename.lower().endswith(".csv") and not x.is_dir()]
        if len(csv_members) != 1 or csv_members[0].file_size > MAX_CSV_BYTES:
            raise ImportRejected(f"Expected one reasonably sized CSV: {path.name}")
        with packed.open(csv_members[0]) as inp:
            table = pd.read_csv(inp, header=None, low_memory=False)
    if table.empty:
        raise ImportRejected(f"Empty archive: {path.name}")
    if str(table.iat[0, 0]).strip().lower() in {"open_time", "opentime"}:
        table = table.iloc[1:].reset_index(drop=True)
    if table.shape[1] < 7 or table.empty:
        raise ImportRejected(f"Wrong CSV schema: {path.name}")
    frame = pd.DataFrame({"open_time": _epoch(table.iloc[:, 0]),
                          "close_time": _epoch(table.iloc[:, 6])})
    for i, field in enumerate(COLUMNS[1:6], 1):
        frame[field] = pd.to_numeric(table.iloc[:, i], errors="coerce")
    if frame.isna().any().any():
        raise ImportRejected(f"Missing or nonnumeric OHLCV: {path.name}")
    numeric = frame[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ImportRejected(f"Non-finite price or volume: {path.name}")
    valid = ((frame["low"] > 0) & (frame["volume"] >= 0)
             & (frame["high"] >= frame[["open", "low", "close"]].max(axis=1))
             & (frame["low"] <= frame[["open", "high", "close"]].min(axis=1)))
    if not valid.all() or frame.open_time.duplicated().any():
        raise ImportRejected(f"Invalid or duplicate price bars: {path.name}")
    duration = PERIODS[timeframe]
    expected_close = frame.open_time + duration - pd.Timedelta(milliseconds=1)
    tolerance = pd.Timedelta(milliseconds=1)
    if not allow_incomplete and ((frame.close_time - expected_close).abs() > tolerance).any():
        raise ImportRejected(f"Invalid close time alignment: {path.name}")
    if timeframe == "1d":
        if not (frame.open_time.dt.hour.eq(0) & frame.open_time.dt.minute.eq(0)).all():
            raise ImportRejected(f"Incorrect UTC daily open: {path.name}")
    else:
        interval_minutes = int(duration.total_seconds() // 60)
        minutes = frame.open_time.dt.hour * 60 + frame.open_time.dt.minute
        if not ((minutes % interval_minutes == 0) & frame.open_time.dt.second.eq(0)).all():
            raise ImportRejected(f"Incorrect open time alignment: {path.name}")
    period = frame.open_time.dt.strftime("%Y-%m" if calendar_kind == "monthly" else "%Y-%m-%d")
    if not period.eq(period_key).all():
        raise ImportRejected(f"Archive rows do not match the directory period: {path.name}")
    if (frame.close_time > now).any():
        raise ImportRejected(f"Unclosed candle detected: {path.name}")
    frame = frame.sort_values("open_time").reset_index(drop=True)
    if not allow_incomplete and len(frame) > 1 and not frame.open_time.diff().iloc[1:].eq(duration).all():
        raise ImportRejected(f"Gap inside archive: {path.name}")
    return frame


def discover(
    root: Path, symbol: str, market_type: str, timeframe: str, now: pd.Timestamp,
    *, allow_incomplete: bool = False,
) -> tuple[pd.DataFrame, list[dict]]:
    category = Path("data/futures/um") if market_type == "PERPETUAL" else Path("data/spot")
    chunks = []
    provenance = []
    for calendar_kind in ("monthly", "daily"):
        folder = root / category / calendar_kind / "klines" / symbol / timeframe
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob(f"{symbol}-{timeframe}-*.zip")):
            date_token = path.stem[len(f"{symbol}-{timeframe}-"):]
            regex = r"20\d{2}-(?:0[1-9]|1[0-2])" if calendar_kind == "monthly" else r"20\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"
            if not re.fullmatch(regex, date_token):
                raise ImportRejected(f"Unexpected archive name: {path.name}")
            chunk = _decode(path, timeframe, calendar_kind, date_token, now, allow_incomplete=allow_incomplete)
            chunks.append(chunk)
            provenance.append({"relative_path":path.relative_to(root).as_posix(), "sha256":hashlib.sha256(path.read_bytes()).hexdigest(), "bars":len(chunk)})
    if not chunks:
        raise ImportRejected(f"No verified {market_type} {symbol} {timeframe} archives found")
    return pd.concat(chunks, ignore_index=True), provenance


def _nonconflicting(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["datetime"] = pd.to_datetime(frame["open_time"])
    frame["close_time"] = pd.to_datetime(frame["close_time"])
    for _, group in frame.groupby("datetime", sort=False):
        if len(group) < 2:
            continue
        first = group.iloc[0]
        for _, cand in group.iloc[1:].iterrows():
            if not np.allclose(first[["open","high","low","close","volume"]].to_numpy(dtype=float),
                               cand[["open","high","low","close","volume"]].to_numpy(dtype=float), rtol=1e-10, atol=1e-8):
                raise ImportRejected(f"Conflicting overlapping candles in {label}")
            if abs(pd.Timestamp(cand.close_time) - pd.Timestamp(first.close_time)) > pd.Timedelta(milliseconds=1):
                raise ImportRejected(f"Conflicting candle end time in {label}")
    return frame.drop_duplicates("datetime", keep="last").sort_values("datetime").reset_index(drop=True)


def build_import(store, incoming: pd.DataFrame, symbol: str, timeframe: str, market_type: str) -> tuple[pd.DataFrame, int, int]:
    source = _nonconflicting(incoming, "archives")
    old = store.load_cached(symbol, timeframe, market_type)
    normalized = store._normalize_frame(source, timeframe)
    # Existing stored rows take precedence; archives cannot change historical candles.
    if not old.empty:
        join = old.merge(normalized, on="datetime", suffixes=("_old", "_new"))
        for field in ("open", "high", "low", "close", "volume"):
            if not np.allclose(join[f"{field}_old"].to_numpy(dtype=float), join[f"{field}_new"].to_numpy(dtype=float), rtol=1e-10, atol=1e-8):
                raise ImportRejected(f"Archive disagrees with cached {field}; no data was written")
        last_old = pd.Timestamp(old.iloc[-1]["datetime"])
        added = normalized.loc[normalized.datetime > last_old].copy()
        if not added.empty and pd.Timestamp(added.iloc[0].datetime) != last_old + PERIODS[timeframe]:
            raise ImportRejected(f"Gap after the cached {timeframe} tail; missing archive files")
        # Allow already present history plus strictly newer rows, not arbitrary earlier periods.
        if pd.Timestamp(normalized.iloc[0].datetime) < pd.Timestamp(old.iloc[0].datetime):
            raise ImportRejected("Backfilling older prefix is not permitted in this tail-only importer")
        if not added.empty and len(added) > 1 and not added.datetime.diff().iloc[1:].eq(PERIODS[timeframe]).all():
            raise ImportRejected(f"Gap in appended {timeframe} candles")
        result = store._merge_frames([old, added], timeframe, None)
        return result, len(old), len(added)
    if len(normalized) > 1 and not normalized.datetime.diff().iloc[1:].eq(PERIODS[timeframe]).all():
        raise ImportRejected("Missing historical archive periods")
    return normalized, 0, len(normalized)


def _atomic_restore(path: Path, original: bytes | None):
    tmp = Path(str(path) + ".archive_restore_tmp")
    if original is None:
        path.unlink(missing_ok=True)
    else:
        tmp.write_bytes(original)
        os.replace(tmp, path)


def execute(root: Path, archives: Path, symbol: str, market_type: str, timeframes: list[str], *, commit: bool, store=None):
    root = root.resolve()
    if not (root / "src/cryptokolagent/market_data/incremental_store.py").is_file():
        raise ImportRejected("Canonical market-data store missing in project root")
    if symbol != symbol.upper() or not re.fullmatch(r"[A-Z0-9]{5,24}", symbol):
        raise ImportRejected("Invalid symbol; use a compact uppercase market symbol")
    if market_type not in {"PERPETUAL", "SPOT"} or any(tf not in PERIODS for tf in timeframes):
        raise ImportRejected("Unsupported market type or timeframe")
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "src"))
    if store is None:
        from cryptokolagent.market_data.incremental_store import IncrementalMarketDataStore
        from config.settings import settings
        configured = Path(getattr(settings, "DATA_CACHE_DIR", "data/rawdata"))
        if not configured.is_absolute():
            configured = root / configured
        store = IncrementalMarketDataStore(cache_dir=str(configured.resolve()))
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    pending = []
    for timeframe in timeframes:
        incoming, provenance = discover(archives.resolve(), symbol, market_type, timeframe, now)
        merged, before, added = build_import(store, incoming, symbol, timeframe, market_type)
        pending.append((timeframe, merged, before, added, provenance))
    result = {"status": "VERIFIED_ARCHIVES_DRY_RUN" if not commit else "VERIFIED_ARCHIVES_IMPORTED", "market_type": market_type,
              "symbol": symbol, "network_requested": False, "is_real_time": False, "windows": {}}
    for timeframe, frame, before, added, provenance in pending:
        result["windows"][timeframe] = {"before": before, "new_bars": added, "after": len(frame),
             "last_closed_bar_time": str(frame.iloc[-1].close_time), "archives": provenance}
    if not commit:
        return result
    # Capture every target before writing, then restore all targets if any write fails.
    snapshots = {}
    for timeframe, *_ in pending:
        for path in (store.cache_path(symbol, timeframe, market_type), store.metadata_path(symbol, timeframe, market_type)):
            snapshots[path] = path.read_bytes() if path.is_file() else None
    try:
        for timeframe, frame, _before, added, _sources in pending:
            if added == 0:
                continue
            store._write_cache(symbol, timeframe, frame, market_type)
            updated_at = pd.Timestamp.now(tz="UTC").tz_localize(None)
            window = store._window(store.normalize_symbol(symbol), timeframe, frame, market_type=market_type,
                                   source="VERIFIED_LOCAL_ARCHIVES", updated_at=updated_at)
            store._write_metadata(symbol, timeframe, window, market_type)
    except Exception:
        for path, old_data in snapshots.items():
            _atomic_restore(path, old_data)
        raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--market-type", choices=["SPOT", "PERPETUAL"], default="PERPETUAL")
    parser.add_argument("--timeframes", nargs="+", choices=list(PERIODS), default=["4h", "1d"])
    parser.add_argument("--commit", action="store_true", help="Write verified candles to canonical cache")
    args = parser.parse_args()
    try:
        result = execute(args.project_root, args.archive_root, args.symbol, args.market_type, args.timeframes, commit=args.commit)
        print(json.dumps(result, ensure_ascii=True, indent=2))
    except Exception as exc:
        print(json.dumps({"status":"IMPORT_REJECTED", "error":str(exc), "cache_modified":False}, ensure_ascii=True))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
