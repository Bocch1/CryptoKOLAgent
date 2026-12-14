"""Integration test: requires a full CryptoKOLAgent checkout, no real LLM calls."""
from datetime import datetime, timezone
from types import SimpleNamespace

from fastapi.testclient import TestClient

from cryptokolagent.application.workspace_ai import WorkspaceAI, WorkspaceAISettings
from cryptokolagent.interfaces.research_web import routes
from cryptokolagent.interfaces.research_web.app import create_app


def test_workspace_api_calls_ai_once_and_keeps_original_plan(tmp_path, monkeypatch):
    stamp = datetime(2026, 12, 4, tzinfo=timezone.utc)
    calls = []
    plan = {"market_type": "PERPETUAL", "action": "LONG", "evaluated_at": stamp,
            "data_status": "CACHED", "steps": [{"market_type": "PERPETUAL", "action": "LONG",
            "evaluated_at": stamp, "data_status": "CACHED", "entry": 100, "stop": 95,
            "targets": [110], "reason_code": "RANGE_BREAKOUT"}]}
    observation = SimpleNamespace(status="POLICY_EVENT", decision_at=stamp, expected_closes={"4h":stamp},
                                  blockers=(), chart=None)

    def recommendations(*args, audit_rows=None, **kwargs):
        calls.append("strategies")
        if audit_rows is not None:
            audit_rows.append((observation, "SAVED_CACHE", "PERPETUAL", plan))
        return [plan], 1

    class Provider:
        model_name = "integration-test"
        def complete_json(self, packet, **kwargs):
            calls.append("llm")
            review = {"schema_version":"ai-review-v1", "packet_id":packet.packet_id,
                      "assessment":"MIXED", "supporting_fact_ids":["P1.step1"],
                      "contradicting_fact_ids":[], "missing_fact_ids":[], "narrative":"Cached input."}
            return {"summary":review,"plans":[dict(review,plan_id="P1")]}

    monkeypatch.setenv("CKA_AI_ANALYST_ENABLED", "true")
    monkeypatch.setenv("CKA_LIVE_CACHE_DIR", str(tmp_path / "live"))
    monkeypatch.setattr(routes, "workspace_recommendations", recommendations)
    monkeypatch.setattr(routes, "workspace_ai", WorkspaceAI(provider=Provider(),
        settings=WorkspaceAISettings(CKA_AI_ANALYST_ENABLED=True, LLM_API_KEY="test-only", _env_file=None)))
    with TestClient(create_app(tmp_path / "replays.sqlite3", data_dir=tmp_path)) as client:
        chart = client.get("/api/v1/research/workspace/chart")
        assert chart.status_code == 200 and "ai_review" not in chart.json() and calls == []
        response = client.get("/api/v1/research/workspace")
        assert response.status_code == 200
        data = response.json()
        assert data["ai_review"]["status"] == "VALID"
        assert data["recommendation_results"][0]["steps"][0]["entry"] == 100
        assert data["recommendations"][0]["stop"] == 95
        assert calls == ["strategies", "llm"]
        assert client.get("/api/v1/research/workspace").json()["ai_review"]["status"] == "VALID"
        assert calls == ["strategies", "llm", "strategies"]
