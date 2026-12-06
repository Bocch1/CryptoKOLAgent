"""Offline contracts for the explicit Binance market-data refresh bridge."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import importlib
import sys
import types

import pandas as pd
import pytest
from cryptokolagent.market_data.replay_source import latest_closed_at


FIXED_NOW = datetime(2024, 1, 25, 15, tzinfo=timezone.utc)


def bridge():
    return importlib.import_module("web.market_refresh")


def frame(tf, count=160, gap=False, stale=False):
    delta = timedelta(hours=4) if tf == "4h" else timedelta(days=1)
    end = latest_closed_at(FIXED_NOW, tf) + timedelta(milliseconds=1)
    if stale:
        end -= timedelta(days=20)
    first = end - delta * count
    records = []
    for i in range(count):
        dt = first + i * delta
        if gap and i == count - 5:
            dt += delta
        records.append({"datetime":dt.replace(tzinfo=None), "open_time":dt.replace(tzinfo=None),
                        "close_time": (dt + delta-timedelta(milliseconds=1)).replace(tzinfo=None),
                        "open": 100+i, "high": 104+i, "low": 99+i,"close": 102+i,"volume": 7+i})
    # Gap case has a duplicate with a missing aligned bar after sorting.
    if gap:
        for r in records[count-4:]:
            r["datetime"] += delta
            r["open_time"] += delta
            r["close_time"] += delta
    return pd.DataFrame(records)


class Store:
    def __init__(self, *, stale=False, gap=False, fail_at=None, invalid=False):
        self.calls=[]
        self.stale=stale
        self.gap=gap
        self.fail_at=fail_at
        self.invalid=invalid
    def normalize_symbol(self, symbol):
        return symbol.replace("USDT", "/USDT")
    def update(self, symbol, tf, provider, market_type, *, as_of):
        self.calls.append((symbol,tf,market_type,provider.market_type))
        if tf==self.fail_at:
            raise TimeoutError("offline simulated network timeout")
        f=frame(tf,stale=self.stale,gap=self.gap)
        if self.invalid: f.loc[len(f)-1,"high"]=1
        return SimpleNamespace(frame=f, updated=True, window=SimpleNamespace(
            is_stale=self.stale,error="",last_closed_bar_time=str(f.iloc[-1]["close_time"]),source="BinancePublicProvider"))


class Provider:
    def __init__(self, market):self.market_type=market


def test_explicit_refresh_with_both_complete_windows():
    store=Store()
    result=bridge().refresh_market_cache(
        "BTCUSDT","PERPETUAL","SWING",store=store,provider=Provider("PERPETUAL"),as_of=FIXED_NOW,
    )
    assert result["status"]=="READY"
    assert result["network_requested"] is True
    assert [c[1] for c in store.calls]==["4h","1d"]
    assert all(c[2]=="PERPETUAL" and c[3]=="PERPETUAL" for c in store.calls)


@pytest.mark.parametrize("symbol",["../USDT", "BTC;USDT", "B", "BTC USDT", "", None])
def test_reject_untrusted_symbols(symbol):
    with pytest.raises(ValueError):bridge().refresh_market_cache(symbol,"SPOT","SWING",store=Store(),provider=Provider("SPOT"))


def test_reject_unmigrated_recommendation_style():
    with pytest.raises(bridge().RefreshRejected,match="Only SWING"):
        bridge().refresh_market_cache("BTCUSDT","SPOT","INTRADAY",store=Store(),provider=Provider("SPOT"))


def test_market_namespace_mismatch_fails_closed():
    with pytest.raises(bridge().RefreshRejected,match="does not match"):
        bridge().refresh_market_cache("BTCUSDT","PERPETUAL","SWING",store=Store(),provider=Provider("SPOT"))


@pytest.mark.parametrize("options",[{"stale":True},{"gap":True},{"invalid":True},{"fail_at":"1d"}])
def test_partial_stale_incomplete_or_network_failure_never_ready(options):
    result=bridge().refresh_market_cache(
        "BTCUSDT","SPOT","SWING",store=Store(**options),provider=Provider("SPOT"),as_of=FIXED_NOW,
    )
    assert result["status"]=="NOT_READY"
    assert result["warnings"]


def test_no_network_on_disabled_update(monkeypatch):
    from config.settings import settings
    monkeypatch.setattr(settings,"DATA_UPDATE_ENABLED",False)
    with pytest.raises(bridge().RefreshRejected,match="disabled"):
        bridge().refresh_market_cache("BTCUSDT","SPOT","SWING",store=Store(),provider=Provider("SPOT"))


def test_refresh_rejects_misaligned_or_missing_latest_closed_bar():
    candles = frame("4h", count=3)
    assert bridge()._validate_recent(candles.iloc[:-1], "4h", FIXED_NOW) == (0, "LATEST_CLOSED_BAR_MISSING")
    shifted = candles.copy()
    shifted[["datetime", "close_time"]] -= pd.Timedelta(minutes=15)
    assert bridge()._validate_recent(shifted, "4h", FIXED_NOW) == (0, "INVALID_CANDLE_BOUNDARIES")


def test_single_inflight_refresh_does_not_overlap():
    lock=bridge()._REFRESH_LOCK
    assert lock.acquire(False)
    try:
        with pytest.raises(bridge().RefreshRejected,match="already running"):
            bridge().refresh_market_cache("BTCUSDT","SPOT","SWING",store=Store(),provider=Provider("SPOT"))
    finally:lock.release()


def test_frontend_refresh_then_cached_recommendation_only():
    html=(Path(__file__).parents[1]/"web/dashboard.html").read_text(encoding="utf8")
    assert "'/api/v1/market/refresh'" in html
    assert "request.refresh_data=false" in html
    assert "const response=await fetch('/api/v1/recommendations'" in html
    assert html.index("'/api/v1/market/refresh'")<html.index("'/api/v1/recommendations'")
    assert "report.status!=='READY'" in html


def test_composed_app_route_local_only(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    fake = types.ModuleType("web.api")
    def fake_app():
        app=FastAPI()
        @app.get("/health")
        def health():return {"status":"ok"}
        @app.post("/api/v1/recommendations")
        def recommendation():return {"state":"NO_TRADE"}
        return app
    fake.create_app=fake_app
    monkeypatch.setitem(sys.modules,"web.api",fake)
    fake_refresh=types.ModuleType("web.market_refresh")
    fake_refresh.RefreshRejected=bridge().RefreshRejected
    fake_refresh.refresh_market_cache=lambda **kw:{"status":"READY","symbol":kw["symbol"]}
    monkeypatch.setitem(sys.modules,"web.market_refresh",fake_refresh)
    dashboard=importlib.import_module("web.dashboard")
    client=TestClient(dashboard.create_app())
    assert client.post("/api/v1/market/refresh",json={"symbol":"BTCUSDT","market_type":"PERPETUAL","strategy_style":"SWING"}).status_code==200
    assert client.post("/api/v1/market/refresh",json={"symbol":"BTCUSDT","market_type":"PERPETUAL","strategy_style":"SWING"},headers={"origin":"https://invalid.example"}).status_code==403
    assert client.get("/health").status_code==200
    assert client.get("/dashboard").status_code==200
    assert {"/api/v1/market/candles","/api/v1/recommendations"}.issubset({r.path for r in client.app.routes})


def test_canonical_store_appends_without_replacing_existing_bars(tmp_path):
    """Exercise the real migrated incremental-store implementation offline."""
    from cryptokolagent.market_data.incremental_store import IncrementalMarketDataStore

    store=IncrementalMarketDataStore(cache_dir=str(tmp_path))
    now=pd.Timestamp.now(tz="UTC").tz_convert(None)

    class PublicFixture:
        market_type="PERPETUAL"
        calls=[]
        def fetch_ohlcv(self,symbol,timeframe,since,until,limit):
            self.calls.append((symbol,timeframe,since,until))
            interval=pd.Timedelta(hours=4) if timeframe=="4h" else pd.Timedelta(days=1)
            t=pd.Timestamp(since).floor(timeframe)
            rows=[]
            while t+interval-pd.Timedelta(milliseconds=1)<=until and len(rows)<1000:
                rows.append({"open_time":t,"close_time":t+interval-pd.Timedelta(milliseconds=1),
                             "open":100.0,"high":103.0,"low":99.0,"close":101.0,"volume":10.0})
                t+=interval
            return pd.DataFrame(rows)

    for timeframe in ("4h","1d"):
        delta=pd.Timedelta(hours=4) if timeframe=="4h" else pd.Timedelta(days=1)
        t=(now-pd.Timedelta(days=40)).floor(timeframe)
        historical=[{"open_time":t+delta*i,"close_time":t+delta*i+delta-pd.Timedelta(milliseconds=1),
                     "open":100.0,"high":103.0,"low":99.0,"close":101.0,"volume":10.0} for i in range(6)]
        store._write_cache("BTCUSDT",timeframe,store._normalize_frame(pd.DataFrame(historical),timeframe),"PERPETUAL")
    original=store.load_cached("BTCUSDT","4h","PERPETUAL").iloc[0]["datetime"]
    fixture=PublicFixture()
    report=bridge().refresh_market_cache("BTCUSDT","PERPETUAL","SWING",store=store,provider=fixture)
    assert report["status"]=="READY",report
    assert len(fixture.calls)==2
    assert store.load_cached("BTCUSDT","4h","PERPETUAL").iloc[0]["datetime"]==original
    assert len(store.load_cached("BTCUSDT","4h","PERPETUAL"))>6
    assert len(store.load_cached("BTCUSDT","1d","PERPETUAL"))>6
    assert not store.cache_path("BTCUSDT","4h","SPOT").is_file()


@pytest.mark.parametrize("market,endpoint",[("PERPETUAL","/fapi/v1/klines"),("SPOT","/api/v3/klines")])
def test_migrated_binance_public_rest_provider_offline(monkeypatch,market,endpoint):
    """Verify real provider request routing and OHLCV decoding without network."""
    import json
    provider_module=importlib.import_module("cryptokolagent.market_data.providers.binance_public_legacy")
    requests=[]
    class Response:
        def __enter__(self):return self
        def __exit__(self,*_):return False
        def read(self):
            return json.dumps([[1705276800000,"41000.5","41100","40950","41025.25","2.25",1705280399999]]).encode("utf8")
    def fake_open(request,timeout):
        requests.append((request.full_url,timeout))
        return Response()
    monkeypatch.setattr(provider_module,"urlopen",fake_open)
    provider=provider_module.BinancePublicProvider(market_type=market)
    frame=provider.fetch_ohlcv("BTC/USDT","1h",pd.Timestamp("2024-01-15 00:00:00"),pd.Timestamp("2024-01-15 02:00:00"),10)
    assert len(requests)==1 and endpoint in requests[0][0]
    assert "symbol=BTCUSDT" in requests[0][0]
    assert frame.iloc[0]["open"]=="41000.5"
    assert str(frame.iloc[0]["open_time"])=="2024-01-15 00:00:00"
