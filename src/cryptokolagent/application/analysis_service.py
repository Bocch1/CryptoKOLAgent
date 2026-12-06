"""Connect the existing recommendation authority to evidence and shadow AI.

Exactly one RecommendationEngine.recommend() call is made per analysis request.
No shadow review may modify the result or affect a trade decision.
"""
from __future__ import annotations

import os
from typing import Any

from cryptokolagent.agent.context_builder import build_analysis_packet
from cryptokolagent.analysis.evidence_v2 import build_evidence_v2
from cryptokolagent.agent.contracts import AnalysisResponse, ReviewEnvelope
from cryptokolagent.agent.review_validator import InvalidAIReview, validate_review


class AnalysisService:
    def __init__(self, recommendation_engine: Any, *, ai_provider=None, allow_shadow: bool | None = None):
        self.engine = recommendation_engine
        self.ai_provider = ai_provider
        self.allow_shadow = (os.getenv("CKA_AI_ANALYST_ENABLED", "false").lower() in {"1", "true", "yes"}
                             if allow_shadow is None else bool(allow_shadow))

    def analyze(self, request: Any, *, ai_mode: str = "OFF") -> AnalysisResponse:
        if ai_mode not in {"OFF", "SHADOW"}:
            raise ValueError("Unsupported AI mode")
        # Must run through the one already-validated strategy authority.
        result = self.engine.recommend(request)
        original = result.model_dump(mode="json")
        packet = build_analysis_packet(result)
        quality = build_evidence_v2(packet)
        envelope = ReviewEnvelope(mode=ai_mode, status="DISABLED")
        if ai_mode == "SHADOW":
            if not self.allow_shadow:
                envelope.error_code = "AI_SHADOW_NOT_ENABLED"
            else:
                try:
                    provider = self.ai_provider
                    if provider is None:
                        from cryptokolagent.agent.providers import OpenAICompatibleShadowProvider
                        provider = OpenAICompatibleShadowProvider()
                    envelope.model = str(getattr(provider, "model_name", "user-configured"))
                    review_data = provider.review(packet)
                    envelope.result = validate_review(packet, review_data)
                    envelope.status = "VALID"
                except InvalidAIReview as exc:
                    envelope.status = "INVALID"
                    envelope.error_code = str(exc)
                except (ImportError, ValueError) as exc:
                    envelope.status = "UNAVAILABLE"
                    envelope.error_code = type(exc).__name__
                except Exception as exc:
                    envelope.status = "ERROR"
                    envelope.error_code = type(exc).__name__
        # Preserve byte-equivalent normalized source regardless of AI status.
        return AnalysisResponse(recommendation=original, packet=packet, evidence_v2=quality, ai_review=envelope)
