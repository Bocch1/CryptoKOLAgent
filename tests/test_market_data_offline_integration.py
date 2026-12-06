"""Offline market-data contract tests for the preserved Binance providers.

The tests never connect to Binance and do not change trading strategies.
"""
from __future__ import annotations

import hashlib
import io
import json
import socket
import tempfile
import unittest
import zipfile
from unittest import mock

import pandas as pd

from cryptokolagent.market_data.providers.binance_public_legacy import BinancePublicProvider
from cryptokolagent.market_data.providers.binance_vision_archive import BinanceVisionArchiveProvider


TIMES = (1705276800000, 1705280400000)
CLOSE_TIMES = (1705280399999, 1705283999999)
CANDLES = [
    (TIMES[0], '41000.5', '41100', '40950', '41025.25', '2.25', CLOSE_TIMES[0]),
    (TIMES[1], '41025.25', '41200', '41000', '41120', '3', CLOSE_TIMES[1]),
]


def assert_frame(test, frame):
    test.assertIsInstance(frame, pd.DataFrame)
    test.assertEqual(len(frame), 2)
    required = ('open_time', 'close_time', 'open', 'high', 'low', 'close', 'volume')
    test.assertTrue(set(required).issubset(frame.columns))
    test.assertTrue(frame.open_time.is_monotonic_increasing)
    test.assertFalse(frame.open_time.duplicated().any())
    for name in ('open_time', 'close_time'):
        test.assertTrue(pd.api.types.is_datetime64_any_dtype(frame[name]), name)
        test.assertIsNone(frame[name].dt.tz)
    numeric = frame[['open', 'high', 'low', 'close', 'volume']].apply(pd.to_numeric, errors='raise')
    test.assertTrue((numeric.high >= numeric[['open', 'close', 'low']].max(axis=1)).all())
    test.assertTrue((numeric.low <= numeric[['open', 'close', 'high']].min(axis=1)).all())
    test.assertTrue((numeric.volume >= 0).all())
    test.assertEqual(pd.Timestamp(frame.iloc[0].open_time), pd.Timestamp('2024-01-15 00:00:00'))
    test.assertAlmostEqual(float(numeric.iloc[1]['close']), 41120.0)
    return frame[['open_time', 'close_time']].copy(), numeric.reset_index(drop=True)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc, tb):
        return False
    def read(self):
        return self.payload


def fixture_zip():
    result = io.BytesIO()
    with zipfile.ZipFile(result, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        rows = []
        for candle in CANDLES:
            rows.append(','.join(str(v) for v in (*candle, '0', '0', '0', '0', '0')))
        z.writestr('BTCUSDT-1h-2024-01.csv', '\n'.join(rows) + '\n')
    return result.getvalue()


class BinanceOfflineContractTests(unittest.TestCase):
    def test_rest_and_monthly_archive_same_market_bars(self):
        requests = []
        payload = json.dumps([
            [c[0], c[1], c[2], c[3], c[4], c[5], c[6], '0', 0, '0', '0', '0']
            for c in CANDLES
        ]).encode()
        def fake_open(request, timeout=None):
            requests.append(request.full_url)
            return FakeResponse(payload)
        provider = BinancePublicProvider(market_type='PERPETUAL', timeout=3)
        with mock.patch.dict(provider.fetch_ohlcv.__func__.__globals__, {'urlopen': fake_open}):
            rest = provider.fetch_ohlcv('BTCUSDT', '1h', pd.Timestamp('2024-01-15'),
                                        pd.Timestamp('2024-01-15 02:00'), limit=10)
        self.assertEqual(len(requests), 1)
        self.assertIn('/fapi/v1/klines?', requests[0])
        rest_time, rest_values = assert_frame(self, rest)

        blob = fixture_zip()
        checksum = hashlib.sha256(blob).hexdigest().encode() + b'  BTCUSDT-1h-2024-01.zip\n'
        with tempfile.TemporaryDirectory(prefix='cka_offline_archive_') as folder:
            archive = BinanceVisionArchiveProvider(market_type='PERPETUAL', cache_dir=folder)
            calls = []
            def fake_fetch(url):
                calls.append(url)
                return checksum if url.endswith('.CHECKSUM') else blob
            with mock.patch.object(archive, '_fetch_file', side_effect=fake_fetch):
                archived = archive.fetch_ohlcv('BTCUSDT', '1h',
                        pd.Timestamp('2024-01-15'), pd.Timestamp('2024-01-15 02:00'), 10)
            archive_time, archive_values = assert_frame(self, archived)
            self.assertEqual(len(calls), 2)
            self.assertTrue(any('data/futures/um/monthly/klines/' in x for x in calls))
        pd.testing.assert_frame_equal(rest_time.reset_index(drop=True), archive_time.reset_index(drop=True))
        pd.testing.assert_frame_equal(rest_values, archive_values, check_dtype=False, rtol=0, atol=0)

    def test_spot_endpoints_and_archive_prefix(self):
        rows = [[*c, '0', 0, '0', '0', '0'] for c in CANDLES]
        seen = []
        def fake_open(request, timeout=None):
            seen.append(request.full_url)
            return FakeResponse(json.dumps(rows).encode())
        provider = BinancePublicProvider(market_type='SPOT', timeout=3)
        with mock.patch.dict(provider.fetch_ohlcv.__func__.__globals__, {'urlopen': fake_open}):
            frame = provider.fetch_ohlcv('BTC/USDT', '1h', pd.Timestamp('2024-01-15'),
                                        pd.Timestamp('2024-01-15 02:00'), 10)
        assert_frame(self, frame)
        self.assertIn('/api/v3/klines?', seen[0])
        with tempfile.TemporaryDirectory(prefix='cka_spot_archive_') as folder:
            archive = BinanceVisionArchiveProvider(market_type='SPOT', cache_dir=folder)
            self.assertTrue(archive._relative_path('BTCUSDT', '1h', '2024-01').startswith(
                'data/spot/monthly/klines/'))

    def test_archive_cache_reuses_verified_file(self):
        blob = fixture_zip()
        checksum = hashlib.sha256(blob).hexdigest().encode() + b'  fixture.zip\n'
        with tempfile.TemporaryDirectory(prefix='cka_archive_cache_') as folder:
            archive = BinanceVisionArchiveProvider(market_type='PERPETUAL', cache_dir=folder)
            downloads = []
            def fake_fetch(url):
                downloads.append(url)
                return checksum if url.endswith('.CHECKSUM') else blob
            with mock.patch.object(archive, '_fetch_file', side_effect=fake_fetch):
                a = archive.fetch_ohlcv('BTCUSDT', '1h', pd.Timestamp('2024-01-15'),
                                        pd.Timestamp('2024-01-15 02:00'), 10)
                b = archive.fetch_ohlcv('BTCUSDT', '1h', pd.Timestamp('2024-01-15'),
                                        pd.Timestamp('2024-01-15 02:00'), 10)
                self.assertEqual(len(downloads), 2)
            pd.testing.assert_frame_equal(a, b)

    def test_archive_checksum_rejected(self):
        data = fixture_zip()
        with tempfile.TemporaryDirectory(prefix='cka_corrupt_archive_') as folder:
            archive = BinanceVisionArchiveProvider(market_type='PERPETUAL', cache_dir=folder)
            def fake_fetch(url):
                return b'0' * 64 if url.endswith('.CHECKSUM') else data
            with mock.patch.object(archive, '_fetch_file', side_effect=fake_fetch):
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    archive.fetch_ohlcv('BTCUSDT', '1h', pd.Timestamp('2024-01-15'),
                                        pd.Timestamp('2024-01-15 02:00'), 10)

    def test_provider_module_routes_resolve(self):
        from cryptokolagent.market_data.providers import binance as public_facade
        from cryptokolagent.market_data.providers import binance_data_vision as vision_facade
        self.assertIs(getattr(public_facade, 'BinancePublicProvider'), BinancePublicProvider)
        self.assertIs(getattr(vision_facade, 'BinanceVisionArchiveProvider'), BinanceVisionArchiveProvider)


if __name__ == '__main__':
    unittest.main()
