"""Read-only evidence and AI shadow-review contracts.

These contracts deliberately do not expose any mutable trade-decision fields.
"""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidenceFact(StrictModel):
    fact_id: str = Field(min_length=1, max_length=180)
    kind: Literal["MARKET", "ZONE", "EVENT", "CANDIDATE", "EVIDENCE", "PLAN", "BLOCKER"]
    label: str = Field(min_length=1, max_length=100)
    value: dict = Field(default_factory=dict)
    provenance: str = Field(min_length=1, max_length=220)


class AnalysisPacket(StrictModel):
    schema_version: Literal["analysis-packet-v1"] = "analysis-packet-v1"
    packet_id: str
    symbol: str
    market_type: str
    strategy_style: str
    as_of: str
    recommendation_state: str
    recommendation_action: str
    candidate_id: str | None = None
    strategy_version: str | None = None
    recommendation_reason_codes: list[str] = Field(default_factory=list)
    facts: list[EvidenceFact] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    snapshot_hash: str


class AIReview(StrictModel):
    schema_version: Literal["ai-review-v1"] = "ai-review-v1"
    packet_id: str
    assessment: Literal["CONSISTENT", "MIXED", "UNRESOLVED"]
    supporting_fact_ids: list[str] = Field(default_factory=list, max_length=20)
    contradicting_fact_ids: list[str] = Field(default_factory=list, max_length=20)
    missing_fact_ids: list[str] = Field(default_factory=list, max_length=20)
    narrative: str = Field(max_length=1400)


class ReviewEnvelope(StrictModel):
    mode: Literal["OFF", "SHADOW"]
    status: Literal["DISABLED", "UNAVAILABLE", "VALID", "INVALID", "ERROR"]
    model: str | None = None
    prompt_version: str = "ai-analyst-shadow-v1"
    result: AIReview | None = None
    error_code: str | None = None


class EvidenceV2Feature(StrictModel):
    name: str
    status: Literal["OBSERVED", "UNKNOWN", "NOT_APPLICABLE"]
    value: float | str | bool | None = None
    fact_ids: list[str] = Field(default_factory=list)
    note: str = ""


class EvidenceV2Relation(StrictModel):
    relation: Literal["SEMANTIC_MISMATCH", "CONTEXTUAL_OPPOSITION", "SAME_ZONE"]
    left_fact_id: str
    right_fact_id: str
    note: str


class EvidenceV2Report(StrictModel):
    schema_version: Literal["evidence-v2-research-1"] = "evidence-v2-research-1"
    source_packet_id: str
    source_snapshot_hash: str
    zone_id: str | None = None
    features: list[EvidenceV2Feature] = Field(default_factory=list)
    relations: list[EvidenceV2Relation] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    decision_effect: Literal["NONE"] = "NONE"
    score_generated: Literal[False] = False
    empirical_probability_generated: Literal[False] = False


class AnalysisResponse(StrictModel):
    schema_version: Literal["analysis-response-v1"] = "analysis-response-v1"
    recommendation: dict
    packet: AnalysisPacket
    evidence_v2: EvidenceV2Report | None = None
    ai_review: ReviewEnvelope
    authority: Literal["RECOMMENDATION_ENGINE"] = "RECOMMENDATION_ENGINE"
