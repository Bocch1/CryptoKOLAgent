from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
import pytest

from cryptokolagent.application import market_workspace
from cryptokolagent.application.policy_shadow import ShadowObservation
from cryptokolagent.application.research_service import FROZEN_STRATEGY
from cryptokolagent.domain.replay import Decision, Setup
from cryptokolagent.interfaces.research_web import routes
from cryptokolagent.interfaces.research_web.app import create_app
from cryptokolagent.locale import explanation_language_instruction


@pytest.mark.parametrize(("language", "heading", "prompt_language"), (
    ("zh-CN", "\u4ea4\u6613\u5de5\u4f5c\u53f0", "Simplified Chinese"),
    ("en", "Trading desk", "English"),
))
def test_workspace_language_is_selected_at_startup(tmp_path, monkeypatch, language, heading, prompt_language):
    monkeypatch.setenv("CKA_LANGUAGE", language)
    with TestClient(create_app(tmp_path / "workspace.sqlite3", data_dir=tmp_path)) as client:
        response = client.get("/research")
    assert response.headers["content-language"] == language
    assert f'<html lang="{language}"' in response.text
    assert heading in response.text and "[[" not in response.text
    assert prompt_language in explanation_language_instruction()


def test_market_workspace_aggregates_public_actions_and_keeps_chart_independent(tmp_path, monkeypatch):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    day = timedelta(days=1)
    tick = timedelta(milliseconds=1)
    saved = tmp_path / "saved-market"
    saved.mkdir()
    for market in ("PERPETUAL", "SPOT"):
        for frame, interval in (("4h", timedelta(hours=4)), ("1d", day)):
            (saved / f"BTC_USDT_{market}_{frame}.csv").write_text(
                "open_time,close_time,open,high,low,close,volume\n"
                f"{start.isoformat()},{(start + interval - tick).isoformat()},100,102,98,101,20\n",
                encoding="utf-8",
            )

    calls = []

    def inspect(strategy_id, _cache_dir, _data_dir, _scratch_dir, now, **_kwargs):
        calls.append(strategy_id)
        frozen = strategy_id == FROZEN_STRATEGY
        cutoff = start - day if frozen else start + timedelta(hours=4) - tick
        sides = (1, -1) if strategy_id == "quant_event_aligned" else () if frozen else (1,)
        decision = Decision(setups=tuple(
            Setup("internal", side, 95, 105, cutoff, cutoff, "INTERNAL_RULE", limit=100) for side in sides
        ))
        paper = ({
            "status": "PENDING", "expiry_at": (start - tick).isoformat(),
            "algorithm": "internal",
        },) if frozen else ()
        observation = ShadowObservation(
            strategy_id, "internal", now, {"1h" if frozen else "4h": cutoff}, {}, {}, (), decision,
            paper_orders=paper, decision_at=cutoff,
        )
        return observation, "HISTORICAL_CACHE" if frozen else "SAVED_CACHE"

    monkeypatch.setattr(market_workspace, "inspect_available_market", inspect)
    monkeypatch.setattr(routes, "inspect_available_market", inspect)
    monkeypatch.setenv("CKA_LIVE_CACHE_DIR", str(tmp_path / "live"))
    refreshed = []

    def no_market_data(_symbol, market, _style, *, timeframes, **_kwargs):
        refreshed.append((market, timeframes))
        return {"status": "NOT_READY", "windows": {}}

    def no_sentiment(*_args, **_kwargs):
        raise OSError("provider offline")

    monkeypatch.setattr(routes, "refresh_market_cache", no_market_data)
    monkeypatch.setattr(routes, "refresh_live_fear_greed", no_sentiment)
    with TestClient(create_app(tmp_path / "replays.sqlite3", data_dir=tmp_path)) as client:
        chart = client.get("/api/v1/research/workspace/chart").json()
        assert chart["markets"]["SPOT"]["frames"]["1d"]["observed_close"] == (start + day - tick).isoformat()
        assert "recommendation_results" not in chart and not calls
        response = client.get("/api/v1/research/workspace")
        assert response.status_code == 200
        result = response.json()
        assert result["evaluated"] == 4
        assert [(row["market_type"], row["action"]) for row in result["recommendations"]] == [
            ("PERPETUAL", "LONG"), ("PERPETUAL", "SHORT"), ("PERPETUAL", "LONG"), ("SPOT", "BUY"),
        ]
        plans = result["recommendation_results"]
        assert len(plans) == 3
        assert [step["action"] for step in plans[0]["steps"]] == ["LONG", "SHORT"]
        assert plans[-1]["steps"][0]["triggered_at"] == (start + timedelta(hours=4) - tick).isoformat()
        assert "internal" not in response.text.lower()
        assert FROZEN_STRATEGY not in response.text
        assert result["markets"]["SPOT"]["frames"]["1d"]["observed_close"] == (start + day - tick).isoformat()
        frozen = client.get(f"/api/v1/research/observations/{FROZEN_STRATEGY}?chart=true").json()
        assert frozen["decision_at"] == (start - day).isoformat()
        assert frozen["chart_closes"]["4h"] == (start + timedelta(hours=4) - tick).isoformat()
        assert client.post(
            "/api/v1/research/workspace/refresh", headers={"Origin": "https://example.net"},
        ).status_code == 403
        synced = client.post("/api/v1/research/workspace/refresh").json()
        assert refreshed == [("PERPETUAL", ("4h", "1d", "1h")), ("SPOT", ("4h", "1d"))]
        assert synced["recommendations"] == result["recommendations"]
        assert synced["sentiment"]["diagnostic"] == "SENTIMENT_REFRESH_NOT_READY"


def test_market_workspace_reads_each_pairs_own_candles_and_limits_strategy_scope(tmp_path, monkeypatch):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    cache = tmp_path / "live"
    cache.mkdir()
    monkeypatch.setenv("CKA_LIVE_CACHE_DIR", str(cache))

    for asset, price in (("BTC", 90000), ("ETH", 3100)):
        for frame, interval, count in (("4h", timedelta(hours=4), 132), ("1d", timedelta(days=1), 22)):
            rows = ["open_time,close_time,open,high,low,close,volume"]
            for index in range(count):
                opened = start + index * interval
                closed = opened + interval - timedelta(milliseconds=1)
                rows.append(f"{opened.isoformat()},{closed.isoformat()},{price},{price+1},{price-1},{price},20")
            (cache / f"{asset}_USDT_PERPETUAL_{frame}.csv").write_text("\n".join(rows), encoding="utf-8")

    refreshes = []

    def offline(symbol, market, *_args, **_kwargs):
        refreshes.append((symbol, market))
        return {"status": "NOT_READY", "windows": {}}

    monkeypatch.setattr(routes, "refresh_market_cache", offline)
    monkeypatch.setenv("DATA_UPDATE_ENABLED", "false")
    with TestClient(create_app(tmp_path / "replays.sqlite3", data_dir=tmp_path)) as client:
        eth = client.get("/api/v1/research/workspace?symbol=ETHUSDT").json()
        assert eth["symbol"] == "ETHUSDT" and eth["evaluation_count"] == 3
        assert eth["evaluated"] == 1
        assert eth["markets"]["PERPETUAL"]["frames"]["4h"]["candles"][-1]["close"] == 3100
        assert eth["markets"]["SPOT"]["frames"]["4h"]["candles"] == []
        sol = client.post("/api/v1/research/workspace/refresh?symbol=SOLUSDT").json()
        assert refreshes == [("SOLUSDT", "PERPETUAL"), ("SOLUSDT", "SPOT")]
        assert sol["symbol"] == "SOLUSDT" and sol["evaluated"] == 0
        assert sol["markets"]["PERPETUAL"]["frames"]["4h"]["candles"] == []
        saved = tmp_path / "saved-market"
        saved.mkdir()
        for frame, gap_row in (("4h", 109), ("1d", 19)):
            rows = (cache / f"ETH_USDT_PERPETUAL_{frame}.csv").read_text(encoding="utf-8").splitlines()
            (saved / f"SOL_USDT_PERPETUAL_{frame}.csv").write_text(
                "\n".join(rows[:gap_row] + rows[gap_row + 1:]), encoding="utf-8",
            )
        gapped = client.get("/api/v1/research/workspace?symbol=SOLUSDT").json()
        assert gapped["markets"]["PERPETUAL"]["frames"]["4h"]["source"] == "SAVED_CACHE"
        assert gapped["evaluated"] == 0
        assert client.get("/api/v1/research/workspace?symbol=DOGEUSDT").status_code == 422
