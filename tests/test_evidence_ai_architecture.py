"""Isolated evidence/AI architecture regression tests (no network calls)."""
from __future__ import annotations

from copy import deepcopy
import json
import os
import pytest

from cryptokolagent.agent.context_builder import build_analysis_packet
from cryptokolagent.agent.review_validator import InvalidAIReview, validate_review
from cryptokolagent.application.analysis_service import AnalysisService


SAMPLE = {
    "request": {"symbol": "BTC/USDT", "strategy_style": "SWING", "market_type": "PERPETUAL", "refresh_data": False, "account_equity": 10000},
    "state": "WATCH", "action": "LONG", "reason_codes": ["WAITING_SR_HOLD_AFTER_CONFIRMATION"],
    "generated_at": "2026-10-20T23:59:59Z", "explanation": "Original output",
    "market_snapshot": {"as_of": "2026-10-20T23:59:59Z", "data_status": "READY", "windows": {
        "4h": {"bar_count": 14910, "market_type": "PERPETUAL", "last_closed_bar_time": "2026-10-20T23:59:59Z", "is_stale": False, "source": "LOCAL_CACHE"}}},
    "candidate": {"candidate_id": "known-candidate", "direction": "LONG", "stage": "DEVELOPING",
        "playbook": "SR_INTERACTION", "anchor_level": 81739.95, "invalidation_level": 80651.2,
        "strategy_version": "swing-v23", "evidence": {"total_score": .35, "confidence": 1.0,
            "components": {"location": 0.0, "confirmation": 1.0}, "evidence": ["SR_ZONE_WEAK"]},
        "events": [{"event_id": "evt-1", "event_type": "MSS", "level": 82268.7, "direction": "LONG",
            "occurred_at": "2026-10-19T03:59:59Z", "details": {
              "structure_zone_facts": {"location_qualified": True,
                "native_1d_zone": {"zone_id": "known-zone", "role": "SUPPORT", "low": 80651.2, "high": 82828.7, "source_tf": "1D"},
                "sr_target_zones": [{"zone_id": "resistance", "side": "RESISTANCE", "zone_low": 86355.0, "zone_high": 88033.3, "center": 87194.15}]},
              "setup_facts": {"entry_zone_class": ""}}}]},
    "plan": None,
}


class Result:
    def __init__(self, payload): self.payload=payload
    def model_dump(self, mode="json"): return deepcopy(self.payload)


class FakeEngine:
    def __init__(self): self.calls=0
    def recommend(self, request):
        self.calls+=1
        return Result(SAMPLE)


class FakeAI:
    model_name="unit-test-model"
    def review(self, packet):
        return {"schema_version": "ai-review-v1", "packet_id": packet.packet_id,
                "assessment": "UNRESOLVED", "supporting_fact_ids": ["zone:entry"],
                "contradicting_fact_ids": [], "missing_fact_ids": ["reason:0"],
                "narrative": "Evidence is insufficient for a conclusion."}


def test_packet_contains_source_provenance_and_unrated_not_weak():
    packet=build_analysis_packet(Result(SAMPLE))
    facts={f.fact_id: f for f in packet.facts}
    assert facts["zone:entry"].value["grade"]=="UNRATED"
    assert facts["zone:entry"].value["location_qualified"] is True
    assert "SR_ZONE_GRADE_UNAVAILABLE" in packet.unknowns
    assert "SR_ZONE_WEAK" in facts["evidence:legacy"].value["tags"]
    assert facts["zone:opposing:0"].kind=="ZONE"
    assert "plan:authoritative" not in facts
    assert packet.recommendation_state=="WATCH"
    assert build_analysis_packet(Result(SAMPLE)).snapshot_hash==packet.snapshot_hash


def test_packet_fingerprint_changes_with_market_facts():
    a=build_analysis_packet(Result(SAMPLE))
    other=deepcopy(SAMPLE)
    other["market_snapshot"]["windows"]["4h"]["bar_count"]+=1
    b=build_analysis_packet(Result(other))
    assert a.snapshot_hash!=b.snapshot_hash


def test_disabled_ai_never_called_and_recommendation_unchanged():
    engine=FakeEngine()
    service=AnalysisService(engine, ai_provider=FakeAI(), allow_shadow=False)
    response=service.analyze({"symbol":"BTCUSDT"}, ai_mode="SHADOW")
    assert engine.calls==1
    assert response.ai_review.status=="DISABLED"
    assert response.recommendation==SAMPLE
    assert response.authority=="RECOMMENDATION_ENGINE"


def test_valid_shadow_review_cannot_mutate_authoritative_result():
    engine=FakeEngine()
    service=AnalysisService(engine, ai_provider=FakeAI(), allow_shadow=True)
    response=service.analyze({"symbol":"BTCUSDT"}, ai_mode="SHADOW")
    assert response.ai_review.status=="VALID"
    assert response.recommendation==SAMPLE
    assert response.ai_review.result.supporting_fact_ids==["zone:entry"]
    assert engine.calls==1


def test_ai_hallucinated_reference_is_rejected_and_result_preserved():
    class BadAI(FakeAI):
        def review(self, packet):
            item=super().review(packet)
            item["supporting_fact_ids"]=["imaginary-structure"]
            return item
    response=AnalysisService(FakeEngine(), ai_provider=BadAI(), allow_shadow=True).analyze({}, ai_mode="SHADOW")
    assert response.ai_review.status=="INVALID"
    assert response.ai_review.error_code=="AI_REVIEW_UNKNOWN_FACT_REFERENCE"
    assert response.recommendation==SAMPLE


def test_ai_cannot_supply_trading_fields_even_in_valid_json():
    class BadAI(FakeAI):
        def review(self, packet):
            item=super().review(packet)
            item["entry_target"]=12345
            return item
    response=AnalysisService(FakeEngine(), ai_provider=BadAI(), allow_shadow=True).analyze({}, ai_mode="SHADOW")
    assert response.ai_review.status=="INVALID"
    assert response.recommendation["state"]=="WATCH"


def test_errors_do_not_change_recommendation():
    class BrokenAI(FakeAI):
        def review(self, packet): raise TimeoutError("Provider timed out")
    response=AnalysisService(FakeEngine(), ai_provider=BrokenAI(), allow_shadow=True).analyze({}, ai_mode="SHADOW")
    assert response.ai_review.status=="ERROR"
    assert response.ai_review.error_code=="TimeoutError"
    assert response.recommendation==SAMPLE


def test_api_route_uses_existing_engine_once_and_rejects_invalid_mode():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from web.analysis_routes import install_analysis_routes
    api=FastAPI()
    engine=FakeEngine()
    api.state.recommendation_engine=engine
    install_analysis_routes(api)
    assert all(isinstance(getattr(route, "path", None), str) for route in api.routes)
    assert sum(getattr(route, "path", None) == "/api/v1/analysis" for route in api.routes) == 1
    client=TestClient(api)
    req={"request": {"symbol": "BTCUSDT", "strategy_style": "SWING", "market_type": "PERPETUAL", "account_equity": 10000, "refresh_data": False}, "ai_mode": "OFF"}
    response=client.post("/api/v1/analysis", json=req)
    assert response.status_code==200, response.text
    data=response.json()
    assert engine.calls==1
    assert data["authority"]=="RECOMMENDATION_ENGINE"
    assert data["ai_review"]["status"]=="DISABLED"
    assert client.post("/api/v1/analysis",json={**req,"ai_mode":"UNSAFE"}).status_code==422
    assert engine.calls==1


def test_html_shows_read_only_evidence_and_opt_in_shadow():
    from pathlib import Path
    text=(Path(__file__).resolve().parents[1]/"web"/"dashboard.html").read_text(encoding="utf8")
    assert 'id="analysis-bridge"' in text
    assert "'/api/v1/analysis'" in text
    assert 'aiMode' in text
    assert "'en-US'" in text and "'zh-CN'" in text and "'ja-JP'" in text
    assert 'textContent=JSON.stringify(f.value,null,2)' in text


def test_direct_route_registration_preserves_dashboard_route_iteration():
    from fastapi import FastAPI
    from fastapi.routing import APIRoute
    from web.analysis_routes import install_analysis_routes
    app = FastAPI()
    app.state.recommendation_engine = FakeEngine()
    original = {route.path for route in app.routes}
    install_analysis_routes(app)
    paths = {route.path for route in app.routes}
    assert original <= paths
    assert "/api/v1/analysis" in paths
    assert len([route for route in app.routes if route.path == "/api/v1/analysis"]) == 1
    assert any(isinstance(route, APIRoute) and route.path == "/api/v1/analysis" for route in app.routes)
    assert "/api/v1/analysis" in app.openapi()["paths"]


def test_analysis_route_does_not_use_include_router():
    # Regress Windows FastAPI installations that expose an _IncludedRouter
    # sentinel without a .path attribute in app.routes.
    from fastapi import FastAPI
    from web.analysis_routes import install_analysis_routes
    app = FastAPI()
    app.state.recommendation_engine = FakeEngine()
    def forbidden_include_router(*args, **kwargs):
        raise AssertionError("Do not mutate app.routes with an included router")
    app.include_router = forbidden_include_router
    install_analysis_routes(app)
    assert "/api/v1/analysis" in {route.path for route in app.routes}
