"""Binance public historical archive OHLCV reader (USD-M perpetual / spot).

Reads official *monthly* klines ZIPs and their SHA256 CHECKSUMs from
https://data.binance.vision/.  Archives are cached locally so later backtests
reuse them.  This module does not access account or trading APIs.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd


class BinanceVisionArchiveProvider:
    INTERVALS = {"15m", "1h", "4h", "1d"}
    BASE_URL = "https://data.binance.vision"
    COLUMNS = (
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trade_count", "taker_buy_base", "taker_buy_quote", "ignore",
    )

    def __init__(self, market_type="PERPETUAL", *, cache_dir=None, timeout=30):
        self.market_type = str(market_type).upper().strip()
        if self.market_type not in ("PERPETUAL", "SPOT"):
            raise ValueError("archive source supports PERPETUAL or SPOT only")
        self.cache_dir = Path(
            cache_dir or os.getenv("BINANCE_VISION_ARCHIVE_DIR")
            or "cache/binance_vision_archives"
        )
        self.timeout = max(1, int(timeout))
        self._month_cache = {}

    @staticmethod
    def _utc_naive(value):
        ts = pd.Timestamp(value)
        return ts.tz_localize("UTC").tz_convert(None) if ts.tzinfo is None else ts.tz_convert("UTC").tz_localize(None)

    @staticmethod
    def _symbol(symbol):
        compact = str(symbol).upper().replace("/", "").replace("-", "")
        if not re.fullmatch(r"[A-Z0-9]{4,24}", compact):
            raise ValueError(f"invalid archive symbol: {symbol!r}")
        return compact

    def _relative_path(self, symbol, timeframe, month):
        category = "futures/um" if self.market_type == "PERPETUAL" else "spot"
        filename = f"{symbol}-{timeframe}-{month}.zip"
        return f"data/{category}/monthly/klines/{symbol}/{timeframe}/{filename}"

    def _fetch_file(self, url):
        request = Request(url, headers={"User-Agent": "CryptoKOLAgent-public-history/1.0"})
        with urlopen(request, timeout=self.timeout) as response:
            return response.read()

    def _verified_archive(self, relative_path):
        archive = self.cache_dir / relative_path
        checksum_file = Path(str(archive) + ".CHECKSUM")
        archive.parent.mkdir(parents=True, exist_ok=True)
        url = self.BASE_URL + "/" + relative_path
        if not archive.is_file():
            try:
                blob = self._fetch_file(url)
            except Exception as exc:
                raise RuntimeError(f"historical archive unavailable: {url}: {exc}") from exc
            if not zipfile.is_zipfile(io.BytesIO(blob)):
                raise ValueError(f"downloaded archive is not a ZIP: {url}")
            checksum_blob = self._fetch_file(url + ".CHECKSUM")
            checksum = checksum_blob.decode("utf-8", errors="replace")
            expected_match = re.search(r"\b[a-fA-F0-9]{64}\b", checksum)
            if expected_match is None:
                raise ValueError(f"invalid archive checksum: {url}.CHECKSUM")
            if hashlib.sha256(blob).hexdigest().lower() != expected_match.group(0).lower():
                raise ValueError(f"archive checksum mismatch: {url}")
            temp = archive.with_suffix(".zip.part")
            temp.write_bytes(blob)
            temp.replace(archive)
            checksum_file.write_bytes(checksum_blob)
        if not checksum_file.is_file():
            try:
                checksum_file.write_bytes(self._fetch_file(url + ".CHECKSUM"))
            except Exception as exc:
                raise RuntimeError(
                    f"missing verification checksum: {checksum_file}: {exc}"
                ) from exc
        match = re.search(r"\b[a-fA-F0-9]{64}\b", checksum_file.read_text(encoding="utf-8"))
        if match is None:
            raise ValueError(f"invalid CHECKSUM file: {checksum_file}")
        blob = archive.read_bytes()
        if hashlib.sha256(blob).hexdigest().lower() != match.group(0).lower():
            raise ValueError(f"archive checksum mismatch: {archive}")
        return blob

    @staticmethod
    def _decode_epoch(values):
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.isna().any():
            raise ValueError("archive contains nonnumeric timestamps")
        median = numeric.abs().median()
        unit = "us" if median >= 1e14 else "ms" if median >= 1e11 else "s"
        result = pd.to_datetime(numeric, unit=unit, utc=True, errors="coerce")
        if result.isna().any():
            raise ValueError("archive contains unparseable timestamps")
        return result.dt.tz_convert(None)

    def _load_month(self, symbol, timeframe, month):
        key = (symbol, timeframe, month)
        if key in self._month_cache:
            return self._month_cache[key]
        rel = self._relative_path(symbol, timeframe, month)
        blob = self._verified_archive(rel)
        with zipfile.ZipFile(io.BytesIO(blob)) as packed:
            names = [n for n in packed.namelist() if n.lower().endswith(".csv")]
            if len(names) != 1:
                raise ValueError(f"expected exactly one CSV in {rel}; found {names}")
            with packed.open(names[0]) as content:
                table = pd.read_csv(content, header=None, low_memory=False)
        if table.empty:
            raise ValueError(f"empty archive: {rel}")
        # Futures archive files may start with a header row; spot files may not.
        if str(table.iat[0, 0]).strip().lower() in {"open_time", "opentime"}:
            table = table.iloc[1:].reset_index(drop=True)
        if table.shape[1] < 7:
            raise ValueError(f"archive CSV has fewer than 7 columns: {rel}")
        table = table.iloc[:, :min(12, table.shape[1])]
        table.columns = list(self.COLUMNS[:table.shape[1]])
        result = pd.DataFrame({
            "open_time": self._decode_epoch(table["open_time"]),
            "close_time": self._decode_epoch(table["close_time"]),
        })
        for field in ("open", "high", "low", "close", "volume"):
            result[field] = pd.to_numeric(table[field], errors="raise")
        if result.isna().any().any():
            raise ValueError(f"archive contains missing OHLCV: {rel}")
        bad = (
            (result.high < result.low) |
            (result.high < result[["open", "close"]].max(axis=1)) |
            (result.low > result[["open", "close"]].min(axis=1)) |
            (result.low <= 0) |
            (result.volume < 0) |
            (result.close_time <= result.open_time)
        )
        if bad.any() or result.open_time.duplicated().any():
            raise ValueError(f"invalid or duplicate candles in {rel}")
        result = result.sort_values("open_time").reset_index(drop=True)
        self._month_cache[key] = result
        return result

    def verified_monthly_archive(self, symbol, timeframe, month):
        """Return the original verified ZIP, including fields outside OHLCV."""
        if timeframe not in self.INTERVALS or not re.fullmatch(r"20\d{2}-(?:0[1-9]|1[0-2])", month):
            raise ValueError("Invalid monthly archive interval or month")
        return self._verified_archive(self._relative_path(self._symbol(symbol), timeframe, month))

    def fetch_ohlcv(self, symbol, timeframe, since, until, limit):
        timeframe = str(timeframe).lower().strip()
        if timeframe not in self.INTERVALS:
            raise ValueError(f"unsupported archive timeframe: {timeframe}")
        if since is None:
            raise ValueError("archive history requests require an explicit since")
        symbol = self._symbol(symbol)
        start = self._utc_naive(since)
        end = self._utc_naive(until)
        if start > end:
            return pd.DataFrame()
        months = pd.period_range(start=start, end=end, freq="M")
        result = []
        count = 0
        size = max(1, int(limit))
        for month in months:
            frame = self._load_month(symbol, timeframe, str(month))
            selected = frame.loc[
                (frame["open_time"] >= start) & (frame["close_time"] <= end)
            ].head(size - count)
            if not selected.empty:
                result.append(selected)
                count += len(selected)
            if count >= size:
                break
        if not result:
            return pd.DataFrame()
        return pd.concat(result, ignore_index=True)


__all__ = ["BinanceVisionArchiveProvider"]
