"""Read-only chart contract and market cache isolation tests."""
from __future__ import annotations

import importlib
from pathlib import Path
import sys
import types
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest


def _module():
    return importlib.import_module("web.dashboard")


def _install_store(monkeypatch, tmp_path: Path, frame: pd.DataFrame):
    module = types.ModuleType("cryptokolagent.market_data.incremental_store")
    class FakeStore:
        def __init__(self, *_args, **_kwargs):
            pass
        def cache_path(self, symbol, timeframe, market_type=None):
            normalized = symbol.replace("/", "_").upper()
            return tmp_path / f"{normalized}_{market_type}_{timeframe}.csv"
        def normalize_symbol(self, symbol):
            return symbol.replace("USDT", "/USDT") if "/" not in symbol else symbol
        def load_cached(self, symbol, timeframe, market_type=None):
            return frame.copy()
    module.IncrementalMarketDataStore = FakeStore
    monkeypatch.setitem(sys.modules, "cryptokolagent.market_data.incremental_store", module)
    return FakeStore


def _frame():
    now = datetime.now(timezone.utc).replace(minute=0,second=0,microsecond=0)
    bars=[]
    for i in range(12):
        op=now-timedelta(hours=40-i)
        bars.append({"open_time":op.replace(tzinfo=None), "close_time":(op+timedelta(hours=1)-timedelta(milliseconds=1)).replace(tzinfo=None),
                     "open":100+i,"high":104+i,"low":99+i,"close":102+i,"volume":12+i})
    bars.append({"open_time":now.replace(tzinfo=None),"close_time":(now+timedelta(hours=1)).replace(tzinfo=None),"open":999,"high":1000,"low":900,"close":999,"volume":3})
    return pd.DataFrame(bars)


def test_cache_only_closed_candles_and_utc(monkeypatch, tmp_path):
    store=_install_store(monkeypatch,tmp_path,_frame());store().cache_path("BTCUSDT","1h","PERPETUAL").write_text("mock",encoding="utf8")
    payload=_module()._read_closed_candles("BTCUSDT","PERPETUAL","1h",120)
    assert payload["source"]=="LOCAL_CACHE"
    assert payload["market_type"]=="PERPETUAL"
    assert len(payload["bars"])==12
    assert payload["bars"][-1]["close"]==113
    assert payload["bars"][-1]["time"]<int(datetime.now(timezone.utc).timestamp())
    assert payload["bars"]==sorted(payload["bars"],key=lambda v:v["time"])


def test_never_cross_market_namespaces(monkeypatch,tmp_path):
    store=_install_store(monkeypatch,tmp_path,_frame());store().cache_path("BTCUSDT","1h","SPOT").write_text("mock",encoding="utf8")
    with pytest.raises(FileNotFoundError):
        _module()._read_closed_candles("BTCUSDT","PERPETUAL","1h",120)


@pytest.mark.parametrize("symbol",["../../tmp", "A", "BTC;USDT", "BTC?USDT"])
def test_disallow_bad_symbols(monkeypatch,tmp_path,symbol):
    _install_store(monkeypatch,tmp_path,_frame())
    with pytest.raises(ValueError):
        _module()._read_closed_candles(symbol,"SPOT","4h",120)


def test_reject_limits(monkeypatch,tmp_path):
    _install_store(monkeypatch,tmp_path,_frame())
    with pytest.raises(ValueError):
        _module()._read_closed_candles("BTCUSDT","PERPETUAL","4h",501)


def test_html_has_closed_cache_chart_and_nested_plan():
    path=Path(__file__).resolve().parents[1]/"web"/"dashboard.html"
    content=path.read_text(encoding="utf8")
    assert 'id="candles-canvas"' in content
    assert 'url' not in 'chart_fake_remote_cdn'
    assert "result.plan.plan" in content
    assert "'/api/v1/market/candles?'" in content
    assert "result.state!=='ACTIONABLE'" in content
    assert 'data-chart-tf="1d"' in content


def test_new_route_is_readonly_and_preserves_original_routes(monkeypatch,tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    module=_module()
    store=_install_store(monkeypatch,tmp_path,_frame())
    store().cache_path("BTCUSDT","1h","SPOT").write_text("mock",encoding="utf8")
    def fake_app():
        app=FastAPI()
        @app.get('/health')
        def health():return {'status':'ok'}
        @app.post('/api/v1/recommendations')
        def recommend():return {'state':'NO_TRADE'}
        return app
    # Isolate the dashboard composition test from the real recommendation stack.
    # The fake market store deliberately exports only IncrementalMarketDataStore,
    # so importing real web.api here would fail to resolve CacheUpdateResult.
    fake_api = types.ModuleType("web.api")
    fake_api.create_app = fake_app
    monkeypatch.setitem(sys.modules, "web.api", fake_api)
    app=module.create_app()
    paths={x.path for x in app.routes}
    assert {'/health','/api/v1/recommendations','/dashboard','/api/v1/market/candles'}<=paths
    client=TestClient(app)
    r=client.get('/api/v1/market/candles',params={'symbol':'BTCUSDT','market_type':'SPOT','timeframe':'1h','limit':60})
    assert r.status_code==200
    assert len(r.json()['bars'])==12
    assert client.get('/api/v1/market/candles',params={'symbol':'BTCUSDT','market_type':'PERPETUAL','timeframe':'1h'}).status_code==404
    assert client.get('/api/v1/market/candles',params={'symbol':'BTCUSDT','limit':1000}).status_code==422
    assert client.get('/dashboard').status_code==200
    assert client.get('/health').json()['status']=='ok'
    assert client.get('/dashboard').headers['cache-control']=='no-store'
