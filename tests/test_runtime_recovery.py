"""Regression coverage for the cache and queue failures found in the audit."""

from datetime import datetime, timedelta, timezone
from threading import Event

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from config.settings import settings as legacy_settings
from cryptokolagent.application.market_refresh import refresh_market_cache
from cryptokolagent.infrastructure import research_jobs
from cryptokolagent.infrastructure.research_jobs import ResearchJobs
from cryptokolagent.interfaces.cli import research
from cryptokolagent.interfaces.research_web.app import create_app
from cryptokolagent.market_data.incremental_store import IncrementalMarketDataStore
from cryptokolagent.market_data.market_manager import MarketDataManager
from cryptokolagent.market_data.replay_source import load_replay_series
from cryptokolagent.market_data.settings import MarketDataSettings
from web.dashboard import _read_closed_candles


DAY = datetime(2024, 1, 2, tzinfo=timezone.utc)
TICK = timedelta(milliseconds=1)
SYMBOL = "BTCUSDT"
MARKET = "PERPETUAL"


def candle(hour, width):
    opened = DAY + timedelta(hours=hour)
    return {"open_time": opened.isoformat(),
            "close_time": (opened + timedelta(hours=width) - TICK).isoformat(),
            "open": 100, "high": 110, "low": 90, "close": 100, "volume": 10}


class Provider:
    market_type = MARKET

    def __init__(self, opens):
        self.opens = opens
        self.requests = []

    def fetch_ohlcv(self, symbol, timeframe, since, until, limit):
        self.requests.append((timeframe, since, until))
        assert timeframe == "4h"
        return pd.DataFrame([
            candle(hour, 4) for hour in self.opens
            if since <= (pd.Timestamp(DAY) + pd.Timedelta(hours=hour)).tz_localize(None) <= until
        ])


@pytest.mark.parametrize("existing_gap", [False, True])
def test_refresh_preserves_cache_on_gap_and_repairs_on_retry(tmp_path, monkeypatch, existing_gap):
    history = tmp_path / "history"
    history.mkdir()
    live = tmp_path / "live"
    settings = MarketDataSettings(DATA_CACHE_DIR=str(history), CKA_LIVE_CACHE_DIR=str(live))
    store = IncrementalMarketDataStore(live, seed_dir=history, runtime=settings)
    path_4h = store.cache_path(SYMBOL, "4h", MARKET)
    original = [candle(0, 4)]
    pd.DataFrame(original).to_csv(history / path_4h.name, index=False)
    daily = store.cache_path(SYMBOL, "1d", MARKET)
    pd.DataFrame([candle(-24, 24)]).to_csv(history / daily.name, index=False)
    baseline = (history / path_4h.name).read_bytes()
    if existing_gap:
        pd.DataFrame([*original, candle(8, 4), candle(12, 4)]).to_csv(path_4h, index=False)

    def refresh(provider):
        return refresh_market_cache(SYMBOL, MARKET, "SWING", runtime=settings, provider=provider,
                                    as_of=DAY + timedelta(hours=16))

    old_cache = path_4h.read_bytes() if existing_gap else None
    first = refresh(Provider((8, 12)))
    assert first["status"] == "NOT_READY"
    assert first["windows"]["4h"]["integrity"] == "CANDLE_GAPS"
    assert not first["windows"]["4h"]["updated"]
    assert (path_4h.read_bytes() if path_4h.exists() else None) == old_cache
    assert first["windows"]["1d"]["status"] == "READY" and daily.is_file()

    healthy = Provider((4, 8, 12))
    second = refresh(healthy)
    assert second["status"] == "READY" and second["windows"]["4h"]["updated"]
    assert len(load_replay_series(live, "4h").candles) == 4
    assert (history / path_4h.name).read_bytes() == baseline
    monkeypatch.setattr(legacy_settings, "DATA_CACHE_DIR", str(history))
    monkeypatch.setattr(legacy_settings, "CKA_LIVE_CACHE_DIR", str(live))
    cutoff = DAY + timedelta(hours=16)
    cached = MarketDataManager().ensure_snapshot(SYMBOL, ("4h",), as_of=cutoff, refresh=False, market_type=MARKET)
    assert cached.snapshot.windows["4h"].bar_count == 4
    assert len(_read_closed_candles(SYMBOL, MARKET, "4h", 20)["bars"]) == 4
    if existing_gap:
        assert healthy.requests == [("4h", pd.Timestamp("2024-01-02 04:00"),
                                      pd.Timestamp("2024-01-02 07:59:59.999"))]


@pytest.mark.parametrize("pin_at_submission", [False, True])
def test_replay_retry_uses_pinned_input_after_source_changes(tmp_path, monkeypatch, pin_at_submission):
    monkeypatch.delenv("CKA_DATA_DIR", raising=False)
    inputs = tmp_path / "history"
    inputs.mkdir()
    source = inputs / "BTC_USDT_PERPETUAL_4h.csv"
    source.write_text("original", encoding="utf-8")
    jobs = ResearchJobs(tmp_path / "queue.sqlite3")
    jobs.initialize()
    now = [1_000.0]
    monkeypatch.setattr(research_jobs.time, "time", lambda: now[0])
    client = TestClient(create_app(jobs.path, data_dir=inputs if pin_at_submission else None))
    response = client.post("/api/v1/research/replays", json={"strategy": "quant_event_aligned"})
    assert response.status_code == 202
    job = response.json()["id"]

    if pin_at_submission:
        source.write_text("changed before claim", encoding="utf-8")

    def interrupted(_strategy, _scenario, snapshot, _scratch):
        assert (snapshot / source.name).read_text(encoding="utf-8") == "original"
        raise SystemExit(1)

    monkeypatch.setattr(research, "execute_replay", interrupted)
    with pytest.raises(SystemExit):
        research.work_one(jobs, inputs)

    source.write_text("changed before retry", encoding="utf-8")
    now[0] += research_jobs.LEASE_SECONDS + 1
    monkeypatch.setattr(research, "execute_replay", lambda _strategy, _scenario, snapshot, _scratch:
                        {"input": (snapshot / source.name).read_text(encoding="utf-8")})
    assert research.work_one(ResearchJobs(jobs.path), inputs)
    saved = jobs.get(job)
    assert saved["result"] == {"input": "original"} and saved["attempts"] == 2


def test_long_replay_renews_lease_and_heartbeat(tmp_path, monkeypatch):
    jobs = ResearchJobs(tmp_path / "queue.sqlite3")
    jobs.initialize()
    start = 1_000.0
    now = [start]
    monkeypatch.setattr(research_jobs, "LEASE_SECONDS", 3)
    monkeypatch.setattr(research_jobs.time, "time", lambda: now[0])
    renewed = Event()
    renew = jobs.renew

    def record_renewal(claim):
        result = renew(claim)
        if result:
            renewed.set()
        return result

    def long_replay(*_args):
        now[0] = start + 2
        assert renewed.wait(5)
        now[0] = start + 4
        assert jobs.worker_seen_recently()
        assert ResearchJobs(jobs.path).claim() is None
        return {"ok": True}

    monkeypatch.setattr(jobs, "renew", record_renewal)
    monkeypatch.setattr(research, "execute_replay", long_replay)
    job = jobs.enqueue("structural_reversal", "base", None)
    assert research.work_one(jobs, tmp_path)
    assert jobs.get(job)["result"] == {"ok": True}
    assert jobs.get(job)["attempts"] == 1
