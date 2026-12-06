"""Validate shadow reviews against an immutable, source-backed packet."""
from __future__ import annotations

from typing import Any
from .contracts import AIReview, AnalysisPacket


class InvalidAIReview(ValueError):
    """Raised when a review violates the fact reference contract."""


def validate_review(packet: AnalysisPacket, payload: Any) -> AIReview:
    try:
        review = AIReview.model_validate(payload)
    except Exception as exc:
        raise InvalidAIReview("AI_REVIEW_SCHEMA_INVALID") from exc
    if review.packet_id != packet.packet_id:
        raise InvalidAIReview("AI_REVIEW_PACKET_MISMATCH")
    refs = {fact.fact_id for fact in packet.facts}
    for ids in (review.supporting_fact_ids, review.contradicting_fact_ids, review.missing_fact_ids):
        if len(ids) != len(set(ids)) or not set(ids).issubset(refs):
            raise InvalidAIReview("AI_REVIEW_UNKNOWN_FACT_REFERENCE")
    if set(review.supporting_fact_ids) & set(review.contradicting_fact_ids):
        raise InvalidAIReview("AI_REVIEW_CONTRADICTORY_FACT_ASSIGNMENT")
    # Unknown semantics are represented by packet.unknowns; AI must not invent
    # new market data, numerical prices, probabilities, or executable orders.
    return review
