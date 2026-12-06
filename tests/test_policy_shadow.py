import csv
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from io import BytesIO
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from cryptokolagent.application.live_observation import inspect_frozen_cache

from cryptokolagent.application.policy_shadow import inspect_cached_policy, inspect_market_cache, inspect_policy_snapshot
from cryptokolagent.application.research_replay import PolicyInputs
from cryptokolagent.backtesting.policy_replay import run_policy_replay
from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.sentiment import FearGreedReading
from cryptokolagent.interfaces.research_web import routes
from cryptokolagent.interfaces.research_web.app import create_app
from cryptokolagent.market_data import fear_greed
from cryptokolagent.market_data.incremental_store import IncrementalMarketDataStore
from cryptokolagent.market_data.providers import binance_public_legacy
from cryptokolagent.market_data.replay_source import CandleSeries
from cryptokolagent.strategies.replay_registry import STRATEGIES
from cryptokolagent.application.research_service import research_paths
from cryptokolagent.market_data.frozen_strategy_inputs import FROZEN_SUBDIR, frozen_input_paths
from web.market_refresh import refresh_market_cache


START = datetime(2024, 1, 1, tzinfo=timezone.utc)
TICK = timedelta(milliseconds=1)


def _bar(hour, width, opened, high, low, closed):
    start = START + timedelta(hours=hour)
    return Candle(start, start + timedelta(hours=width) - TICK, opened, high, low, closed, 1)


def _inputs():
    daily = tuple(_bar(-24 * index, 24, 100, 110, 90, 100) for index in range(20, 0, -1))
    h4 = (
        _bar(0, 4, 100, 105, 94, 100),
        _bar(4, 4, 105, 114, 103, 112),
        _bar(8, 4, 112, 118, 109, 115),
        _bar(12, 4, 115, 120, 101, 108),
    )
    return PolicyInputs(CandleSeries("4h", "test", h4), CandleSeries("1d", "test", daily), {}, None, None)


def test_shadow_replay_parity_and_unclosed_candle_exclusion():
    strategy = STRATEGIES["quant_event_aligned"]
    inputs = _inputs()
    confirmation = inputs.signals.candles[2]
    before = inspect_policy_snapshot(strategy, inputs, confirmation.close_time_utc - TICK)
    current = inspect_policy_snapshot(strategy, inputs, confirmation.close_time_utc)
    assert not before.blockers and not before.decision.setups
    assert not current.blockers and len(current.decision.setups) == 1
    setup = current.decision.setups[0]
    replay = run_policy_replay(strategy, inputs.signals, inputs.daily, {}, "base", trade_from=START)
    trade, = replay["trades"]
    assert (trade["event_id"], trade["known_at"], trade["stop_anchor"], trade["side"]) == (
        setup.event_id, setup.known_at.isoformat(), setup.stop, "LONG",
    )
    assert trade["entered_at"] == (confirmation.close_time_utc + TICK).isoformat()


def test_shadow_blocks_when_either_required_timeframe_is_behind():
    strategy = STRATEGIES["quant_event_aligned"]
    inputs = _inputs()
    cutoff = inputs.signals.candles[2].close_time_utc
    missing_daily = replace(inputs, daily=replace(inputs.daily, candles=inputs.daily.candles[:-1]))
    no_daily = inspect_policy_snapshot(strategy, missing_daily, cutoff)
    assert no_daily.blockers == ("CANDLE_NOT_CURRENT_1D",) and no_daily.decision is None
    missing_signal = replace(inputs, signals=replace(inputs.signals, candles=inputs.signals.candles[:2]))
    no_signal = inspect_policy_snapshot(strategy, missing_signal, cutoff)
    assert no_signal.blockers == ("CANDLE_NOT_CURRENT_4H",) and no_signal.decision is None


def test_cached_opinion_uses_latest_joint_candle_and_eligible_sentiment():
    strategy = STRATEGIES["spot_dow_wave_fear"]
    inputs = _inputs()
    signals = replace(inputs.signals, candles=(*inputs.signals.candles, _bar(24, 4, 112, 120, 100, 108)))
    prior = FearGreedReading(22, "Extreme Fear", START - timedelta(days=1), START)
    later = FearGreedReading(80, "Extreme Greed", START + timedelta(days=1), START + timedelta(days=2))
    sentiment = fear_greed.FearGreedSeries((prior, later), (prior.available_at, later.available_at), "test")
    cutoff = START + timedelta(days=2, hours=1)
    with_daily = replace(inputs.daily, candles=(*inputs.daily.candles, _bar(0, 24, 100, 120, 90, 108)))
    for daily in (inputs.daily, with_daily):
        cached = inspect_policy_snapshot(
            strategy, replace(inputs, signals=signals, daily=daily, sentiment=sentiment), cutoff, allow_cached=True,
        )
        assert cached.observed_closes["4h"] == signals.candles[-1].close_time_utc
        assert cached.decision_at == inputs.signals.candles[-1].close_time_utc
        assert cached.decision_sentiment == prior
        assert not cached.blockers and cached.decision is not None


@pytest.mark.parametrize(("market", "strategy_id", "endpoint"), (
    ("PERPETUAL", "quant_event_aligned", "/fapi/v1/klines"),
    ("SPOT", "spot_dow_wave_fear", "/api/v3/klines"),
))
def test_binance_refresh_to_shadow_uses_same_cutoff_and_excludes_open_bars(
    tmp_path, monkeypatch, market, strategy_id, endpoint,
):
    inputs = _inputs()
    signals, daily = inputs.signals.candles, inputs.daily.candles
    cutoff = START + timedelta(hours=14)
    warmup = tuple(_bar(hour, 4, 100, 110, 90, 100) for hour in range(-480, 0, 4))
    store = IncrementalMarketDataStore(cache_dir=str(tmp_path))
    for frame, candles in (("4h", (*warmup, *signals[:2])), ("1d", daily[:-1])):
        path = store.cache_path("BTCUSDT", frame, market)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("open_time", "close_time", "open", "high", "low", "close", "volume"))
            writer.writerows(
                (bar.open_time_utc.isoformat(), bar.close_time_utc.isoformat(), bar.open, bar.high,
                 bar.low, bar.close, bar.volume)
                for bar in candles
            )

    api_bars = {"4h": signals[2:], "1d": (*daily[-1:], _bar(0, 24, 100, 120, 90, 108))}
    seen = {}

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return self.payload

    def urlopen(request, timeout):
        parsed = urlsplit(request.full_url)
        assert parsed.path == endpoint
        query = parse_qs(parsed.query)
        frame = query["interval"][0]
        seen[frame] = int(query["endTime"][0])
        return Response(json.dumps([
            [int(bar.open_time_utc.timestamp() * 1_000), str(bar.open), str(bar.high), str(bar.low),
             str(bar.close), str(bar.volume), int(bar.close_time_utc.timestamp() * 1_000)]
            for bar in api_bars[frame]
        ]).encode("utf-8"))

    monkeypatch.setattr(binance_public_legacy, "urlopen", urlopen)
    report = refresh_market_cache(
        "BTCUSDT", market, "SWING", store=store,
        provider=binance_public_legacy.BinancePublicProvider(market), as_of=cutoff,
    )
    assert report["status"] == "READY", report
    assert seen == {"4h": int(cutoff.timestamp() * 1_000), "1d": int(cutoff.timestamp() * 1_000)}
    history = tmp_path / "history"
    history.mkdir()
    readings = [
        {"value": "18", "value_classification": "Extreme Fear",
         "timestamp": str(int((START + timedelta(days=day)).timestamp()))}
        for day in (-1, 0)
    ]
    (history / fear_greed.FILENAME).write_text(json.dumps({
        "name": "Fear and Greed Index", "data": readings, "metadata": {"error": None},
    }), encoding="utf-8")
    observation = inspect_market_cache(STRATEGIES[strategy_id], tmp_path, history, cutoff)
    assert not observation.blockers
    assert observation.observed_closes == {"4h": signals[2].close_time_utc, "1d": daily[-1].close_time_utc}
    assert observation.visible_bar_counts == {"4h": len(warmup) + 3, "1d": len(daily)}
    if market == "PERPETUAL":
        assert observation == inspect_cached_policy(strategy_id, tmp_path, cutoff)
        setup, = observation.decision.setups
        assert setup.known_at == signals[2].close_time_utc and setup.stop == 103
    else:
        assert not observation.decision.setups

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cutoff

    monkeypatch.setattr(routes, "datetime", Clock)
    monkeypatch.setenv("CKA_LIVE_CACHE_DIR", str(tmp_path))
    path = f"/api/v1/research/observations/{strategy_id}"
    with TestClient(create_app(tmp_path / "queue.sqlite3", data_dir=history)) as client:
        assert 'id="observation-form"' in client.get("/research").text
        assert client.post(path + "/refresh", headers={"Origin": "https://example.net"}).status_code == 403
        result = client.post(path + "/refresh").json()
        assert result["mode"] == "SHADOW" and result["market_type"] == market
        assert result["status"] == observation.status and result["refresh"]["status"] == "READY"
        assert result["data_status"] == "CURRENT"
        if market == "PERPETUAL":
            assert result["decision"]["setups"][0]["known_at"] == setup.known_at.isoformat()
        else:
            assert result["decision"]["setups"] == []
        assert result["observed_closes"]["1d"] == daily[-1].close_time_utc.isoformat()
        cached = client.get(path + "?chart=true")
        assert cached.headers["cache-control"] == "no-store"
        assert cached.json()["refresh"] is None
        assert cached.json()["decision"] == result["decision"]
        assert cached.json()["chart_source"] == "LIVE_CACHE"
        assert len(cached.json()["chart"]["4h"]) == 120
        assert cached.json()["chart"]["4h"][-1]["close_time_utc"] == signals[2].close_time_utc.isoformat()
        if market == "SPOT":
            (history / fear_greed.FILENAME).unlink()
            missing_sentiment = client.get(path + "?chart=true").json()
            assert missing_sentiment["blockers"] == ["SENTIMENT_NOT_AVAILABLE"]
            assert missing_sentiment["chart_source"] == "LIVE_CACHE"
            (history / fear_greed.FILENAME).write_text(json.dumps({
                "name": "Fear and Greed Index", "data": readings, "metadata": {"error": None},
            }), encoding="utf-8")
        cutoff += timedelta(hours=4)
        stale = client.get(path).json()
        assert stale["data_status"] == "CACHED"
        assert stale["decision_at"] == signals[2].close_time_utc.isoformat()
        assert stale["decision"] == result["decision"]
        monkeypatch.setattr(routes, "refresh_market_cache", lambda *_args, **_kwargs: {
            "status": "NOT_READY", "windows": {"4h": {"diagnostic": {"code": "HTTP_451"}}},
        })
        fallback = client.post(path + "/refresh").json()
        assert fallback["data_status"] == "CACHED"
        assert fallback["decision"] == stale["decision"]
        assert fallback["refresh"]["windows"]["4h"]["diagnostic"]["code"] == "HTTP_451"


def test_observation_reports_missing_inputs_and_failed_refresh(tmp_path, monkeypatch):
    cache = tmp_path / "market-cache"
    monkeypatch.setenv("CKA_LIVE_CACHE_DIR", str(cache))
    cutoff = START + timedelta(hours=5)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cutoff

    monkeypatch.setattr(routes, "datetime", Clock)
    seed = {"name": "Fear and Greed Index", "metadata": {"error": None}, "data": [
        {"value": "22", "value_classification": "Extreme Fear",
         "timestamp": str(int((START - timedelta(days=1)).timestamp()))},
    ]}
    published = {"value": "50", "value_classification": "Neutral", "timestamp": str(int(START.timestamp()))}
    response = {**seed, "data": [published, *seed["data"]]}
    (tmp_path / fear_greed.FILENAME).write_text(json.dumps(seed), encoding="utf-8")
    requests = []

    def fetch(url, timeout):
        requests.append(url)
        return BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(fear_greed, "urlopen", fetch)
    monkeypatch.setattr(routes, "refresh_market_cache", lambda *_args, **_kwargs: {
        "status": "NOT_READY", "windows": {"4h": {"diagnostic": {"code": "HTTP_451"}}},
    })
    prefix = "/api/v1/research/observations/"
    path = prefix + "quant_event_aligned"
    with TestClient(create_app(tmp_path / "queue.sqlite3", data_dir=tmp_path)) as client:
        frozen = client.get(prefix + "structural_reversal").json()
        assert frozen["status"] == "BLOCKED" and set(frozen["expected_closes"]) == {"1h", "1d"}
        assert frozen["blockers"] == ["OBSERVATION_INPUTS_MISSING"]
        assert client.get(prefix + "adaptive_grid").status_code == 404
        missing = client.get(path).json()
        assert missing["status"] == "BLOCKED" and missing["decision"] is None
        assert missing["blockers"] == ["OBSERVATION_INPUTS_MISSING"]
        failed = client.post(path + "/refresh").json()
        assert failed["status"] == "BLOCKED" and failed["decision"] is None
        assert failed["blockers"] == ["OBSERVATION_INPUTS_MISSING"]
        assert failed["refresh"]["windows"]["4h"]["diagnostic"]["code"] == "HTTP_451"
        assert failed["sentiment"]["latest"]["score"] == 50
        assert failed["sentiment"]["eligible"]["score"] == 22
        assert requests == [fear_greed.API_URL]
        assert (cache / fear_greed.FILENAME).is_file()
        sentiment_url = "/api/v1/research/sentiment"
        assert client.get(sentiment_url).json()["status"] == "CURRENT"
        assert client.post(sentiment_url + "/refresh").json()["status"] == "CURRENT"
        assert requests == [fear_greed.API_URL]


def test_live_sentiment_refresh_preserves_history_and_rejects_future_values(tmp_path, monkeypatch):
    history = tmp_path / "history"
    history.mkdir()
    cache = tmp_path / "live"

    def snapshot(*days):
        return json.dumps({
            "name": "Fear and Greed Index", "metadata": {"error": None},
            "data": [{"value": "18", "value_classification": "Extreme Fear",
                      "timestamp": str(int((START + timedelta(days=day)).timestamp()))} for day in days],
        }).encode()

    seed = snapshot(-2)
    (history / fear_greed.FILENAME).write_bytes(seed)
    requests = []

    def fetch(url, timeout):
        requests.append((url, timeout))
        return BytesIO(snapshot(-2, -1))

    monkeypatch.setattr(fear_greed, "urlopen", fetch)
    fear_greed.refresh_live_fear_greed(cache, history, START, timeout=1)
    assert fear_greed.load_live_fear_greed(cache, history).at(START).score == 18
    fear_greed.refresh_live_fear_greed(cache, history, START, timeout=1)
    assert requests == [(fear_greed.API_URL, 1)]

    monkeypatch.setattr(fear_greed, "urlopen", lambda *_args, **_kwargs: BytesIO(snapshot(1)))
    with pytest.raises(ValueError, match="usable current snapshot"):
        fear_greed.refresh_live_fear_greed(cache, history, START + timedelta(days=1), timeout=1)
    assert (cache / fear_greed.FILENAME).read_bytes() == snapshot(-2, -1)
    assert (history / fear_greed.FILENAME).read_bytes() == seed


def test_frozen_observation_reproduces_original_paper_setup(tmp_path):
    baseline = research_paths()[0] / FROZEN_SUBDIR
    try:
        frozen_input_paths(baseline)
    except FileNotFoundError:
        pytest.skip("Run cka-research prepare-frozen to install the historical inputs")
    cutoff = datetime.fromisoformat("2021-04-23T23:59:59.999+00:00")
    result = inspect_frozen_cache(baseline, tmp_path, cutoff, chart_limit=120)
    assert result.status == "POLICY_EVENT"
    assert len(result.chart["1h"]) == 120
    assert result.chart["1h"][-1].close_time_utc == cutoff
    order, = result.paper_orders
    assert (order["status"], order["side"], order["entry"], order["active_stop"]) == (
        "PENDING", "SHORT", 51325.21, 53796.76,
    )
