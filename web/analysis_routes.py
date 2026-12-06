"""Optional read-only analysis API composition, leaving legacy routes unchanged."""
from __future__ import annotations

from pydantic import BaseModel
from starlette.requests import Request
from agent.schemas import RecommendationRequest


class AnalysisRequest(BaseModel):
    request: RecommendationRequest
    ai_mode: str = "OFF"


def install_analysis_routes(app):
    from fastapi import HTTPException
    from urllib.parse import urlsplit
    from fastapi.responses import JSONResponse
    from cryptokolagent.application.analysis_service import AnalysisService

    def analyze(payload: AnalysisRequest, http_request: Request):
        if payload.ai_mode not in {"OFF", "SHADOW"}:
            raise HTTPException(status_code=422, detail="Unsupported AI mode")
        if payload.ai_mode == "SHADOW":
            # Explicit opt-in to paid/model calls is permitted only from the
            # local first-party app, not from an unauthenticated remote origin.
            peer = http_request.client.host if http_request.client else ""
            if peer not in {"127.0.0.1", "::1", "testclient"}:
                raise HTTPException(status_code=403, detail="Local AI analysis access is required")
            origin = http_request.headers.get("origin", "")
            if origin and urlsplit(origin).netloc.lower() != http_request.headers.get("host", "").lower():
                raise HTTPException(status_code=403, detail="Cross-origin AI analysis is not allowed")
        service = AnalysisService(app.state.recommendation_engine)
        outcome = service.analyze(payload.request, ai_mode=payload.ai_mode)
        return JSONResponse(outcome.model_dump(mode="json"), headers={"Cache-Control": "no-store"})

    # Register the APIRoute directly. Some supported FastAPI setups retain
    # an _IncludedRouter sentinel in app.routes after include_router(), while
    # existing Dashboard consumers enumerate routes with route.path.
    # add_api_route avoids that sentinel and preserves OpenAPI and validation.
    app.add_api_route("/api/v1/analysis", analyze, methods=["POST"], tags=["analysis"])
    return app
