"""Managed runtime prewarm must not change historical screening input defaults."""
from __future__ import annotations

import pandas as pd

from agent.schemas import DataWindow, MarketSnapshot, RecommendationRequest
from cryptokolagent.application.recommendation_service import RecommendationEngine
from cryptokolagent.market_data.market_manager import MarketDataManager, MarketSnapshotResult
from cryptokolagent.market_data.incremental_store import CacheUpdateResult


def _candles(timeframe: str, periods: int) -> pd.DataFrame:
    frequency = '1D' if timeframe == '1d' else '4h'
    delta = pd.Timedelta(days=1) if timeframe == '1d' else pd.Timedelta(hours=4)
    dates = pd.date_range('2020-01-01', periods=periods, freq=frequency)
    return pd.DataFrame({'datetime': dates, 'close_time': dates + delta - pd.Timedelta(milliseconds=1),
                         'open': 100., 'high': 101., 'low': 99., 'close': 100., 'volume': 10.})


class _FakeStore:
    def __init__(self, daily: pd.DataFrame, h4: pd.DataFrame):
        self.daily, self.h4 = daily, h4
        self.calls = []

    @staticmethod
    def normalize_symbol(symbol):
        return 'BTC/USDT'

    def update(self, symbol, timeframe, provider, *, as_of, market_type):
        self.calls.append((symbol, timeframe, market_type, provider))
        frame = self.daily if timeframe == '1d' else self.h4
        window = DataWindow(symbol=symbol, timeframe=timeframe, market_type=market_type,
                            first_bar_time=str(frame['datetime'].iloc[0]),
                            last_closed_bar_time=str(frame['close_time'].iloc[-1]),
                            updated_at='2026-10-20 00:00:00', bar_count=len(frame),
                            source='TEST_CACHE', is_stale=False, stale_reason='', error='')
        return CacheUpdateResult(frame=frame, window=window, updated=False)


def test_per_timeframe_window_preserves_existing_default():
    manager = MarketDataManager.__new__(MarketDataManager)
    manager.provider = None
    manager.store = _FakeStore(_candles('1d', 2500), _candles('4h', 800))
    cutoff = '2026-10-20T12:00:00'
    normal = manager.ensure_snapshot('BTCUSDT', ['4h', '1d'], refresh=False, as_of=cutoff, market_type='PERPETUAL')
    custom = manager.ensure_snapshot('BTCUSDT', ['4h', '1d'], refresh=False, as_of=cutoff,
                                     market_type='PERPETUAL', window_bars_by_timeframe={'4h':120, '1d':None})
    assert len(normal.frames['1d']) == 120
    assert len(normal.frames['4h']) == 120
    assert len(custom.frames['1d']) == 2484  # Only closed bars visible at cutoff.
    assert len(custom.frames['4h']) == 120
    assert custom.frames['1d']['close_time'].max() <= pd.Timestamp(cutoff)
    assert all(call[2] == 'PERPETUAL' and call[3] is None for call in manager.store.calls)


class _StubManager:
    provider = None
    def __init__(self):
        self.window_options = None

    def ensure_snapshot(self, symbol, timeframes, *, as_of, refresh, market_type, window_bars_by_timeframe=None):
        self.window_options = window_bars_by_timeframe
        return MarketSnapshotResult(frames={'1d': _candles('1d', 120), '4h': _candles('4h', 120)},
                                    snapshot=MarketSnapshot(symbol='BTC/USDT', as_of='2026-10-20',
                                                            data_status='READY', windows={}, warnings=[]))


class _StubScreener:
    native_1d_zone_mode = 'NATIVE_1D'
    last_candidates = []
    last_diagnostics = {}

    def screen_candidates(self, frames, *, symbol, market_type):
        self.last_diagnostics = {'native_1d_data_error': 'NATIVE_1D_BTC_2020_PREWARM_REQUIRED'}
        return []


def test_managed_swing_requests_native_daily_history_and_exposes_error():
    manager = _StubManager()
    engine = RecommendationEngine(data_manager=manager, swing_screener=_StubScreener())
    engine.brain = None
    output = engine.recommend(RecommendationRequest(symbol='BTCUSDT', strategy_style='SWING',
                                                    market_type='PERPETUAL', refresh_data=False,
                                                    account_equity=10000))
    assert manager.window_options == {'1d': None, '4h': 120}
    assert output.state == 'NO_TRADE'
    assert 'DATA_PREWARM_REQUIRED' in output.reason_codes
    assert 'NO_ACTIVE_CANDIDATE' not in output.reason_codes


def test_prepared_frames_entrypoint_does_not_request_data():
    class _FailingManager:
        def ensure_snapshot(self, *args, **kwargs):
            raise AssertionError('Prepared-frame path must not read from a data manager')

    engine = RecommendationEngine(data_manager=_FailingManager(), swing_screener=_StubScreener())
    engine.brain = None
    result = engine.recommend_from_frames(RecommendationRequest(symbol='BTCUSDT',strategy_style='SWING',
                                                               market_type='PERPETUAL',refresh_data=False,
                                                               account_equity=10000),
                                         {'1d': _candles('1d', 120), '4h': _candles('4h', 120)})
    assert 'DATA_PREWARM_REQUIRED' in result.reason_codes
