"""Convert one finalized RecommendationResult into sourced evidence facts.

This module never runs a screener, computes levels, or scores evidence.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from .contracts import AnalysisPacket, EvidenceFact


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str, allow_nan=False)


def _trim(value: Any, *, max_items: int = 24) -> Any:
    if isinstance(value, dict):
        return {str(k): _trim(v, max_items=max_items) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_trim(x, max_items=max_items) for x in value[:max_items]]
    return value


def build_analysis_packet(recommendation: Any) -> AnalysisPacket:
    """Extract existing facts without inferring missing grades or price levels."""
    result = _plain(recommendation)
    request = result.get("request") or {}
    snapshot = result.get("market_snapshot") or {}
    candidate = result.get("candidate") or {}
    plan = result.get("plan") or {}
    facts: list[EvidenceFact] = []
    unknowns: list[str] = []

    def add(kind: str, fact_id: str, label: str, value: dict, provenance: str) -> None:
        if any(f.fact_id == fact_id for f in facts):
            return
        facts.append(EvidenceFact(fact_id=fact_id, kind=kind, label=label, value=_trim(value), provenance=provenance))

    for timeframe, window in sorted((snapshot.get("windows") or {}).items()):
        add("MARKET", f"market:{timeframe}", f"{timeframe} cache status", {
            "data_status": snapshot.get("data_status"),
            "timeframe": timeframe,
            "market_type": window.get("market_type"),
            "bar_count": window.get("bar_count"),
            "last_closed_bar_time": window.get("last_closed_bar_time"),
            "is_stale": window.get("is_stale"),
            "source": window.get("source"),
        }, f"market_snapshot.windows.{timeframe}")

    if candidate:
        add("CANDIDATE", "candidate:lifecycle", "Candidate lifecycle", {
            "candidate_id": candidate.get("candidate_id"),
            "direction": candidate.get("direction"),
            "stage": candidate.get("stage"),
            "playbook": candidate.get("playbook"),
            "reason_codes": candidate.get("reason_codes") or [],
            "anchor_level": candidate.get("anchor_level"),
            "invalidation_level": candidate.get("invalidation_level"),
            "updated_at": candidate.get("updated_at"),
        }, "candidate")
        evidence = candidate.get("evidence") or {}
        components = evidence.get("components") or {}
        tags = evidence.get("evidence") or []
        add("EVIDENCE", "evidence:legacy", "Legacy scorer output (not a success probability)", {
            "legacy_total_score": evidence.get("total_score"),
            "data_readiness_confidence": evidence.get("confidence"),
            "components": components,
            "tags": tags,
        }, "candidate.evidence")
        events = candidate.get("events") or []
        primary_zone = None
        targets: list[dict] = []
        for idx, event in enumerate(events[-16:]):
            details = event.get("details") or {}
            event_key = event.get("event_id") or str(idx)
            event_id = "event:" + hashlib.sha256(str(event_key).encode()).hexdigest()[:16]
            add("EVENT", event_id, str(event.get("event_type") or "Structure event"), {
                "event_id": event_key,
                "event_type": event.get("event_type"),
                "direction": event.get("direction"),
                "occurred_at": event.get("occurred_at"),
                "level": event.get("level"),
                "details": {k: details[k] for k in ("interaction_type", "reference_level", "defended_level") if k in details},
            }, f"candidate.events[{max(0, len(events)-16)+idx}]")
            structure = details.get("structure_zone_facts") or {}
            if structure.get("native_1d_zone") and primary_zone is None:
                primary_zone = structure.get("native_1d_zone")
                targets = structure.get("sr_target_zones") or []
                location_qualified = structure.get("location_qualified")
                setup = details.get("setup_facts") or {}
                zone_grade = setup.get("entry_zone_class")
                add("ZONE", "zone:entry", "Native structure zone", {
                    "zone_id": primary_zone.get("zone_id"),
                    "role": primary_zone.get("role"),
                    "zone_type": primary_zone.get("zone_type"),
                    "low": primary_zone.get("low"),
                    "high": primary_zone.get("high"),
                    "core_low": primary_zone.get("core_low"),
                    "core_high": primary_zone.get("core_high"),
                    "source_tf": primary_zone.get("source_tf"),
                    "confirmed_at": primary_zone.get("confirmed_at"),
                    "location_qualified": location_qualified,
                    "grade": zone_grade if zone_grade else "UNRATED",
                }, f"candidate.events[{max(0, len(events)-16)+idx}].details.structure_zone_facts")
                if not zone_grade:
                    unknowns.append("SR_ZONE_GRADE_UNAVAILABLE")
        for ix, zone in enumerate(targets[:8]):
            add("ZONE", f"zone:opposing:{ix}", "Opposing structure zone (not a TP order)", {
                "zone_id": zone.get("zone_id"),
                "side": zone.get("side"),
                "low": zone.get("zone_low"),
                "high": zone.get("zone_high"),
                "center": zone.get("center"),
                "grade": zone.get("grade"),
                "timeframes": zone.get("timeframes"),
            }, "candidate.events[].details.structure_zone_facts.sr_target_zones")
        if not primary_zone:
            unknowns.append("NATIVE_SR_ZONE_NOT_EXPOSED")
    else:
        unknowns.append("NO_CANDIDATE")

    if plan:
        execution = plan.get("plan") or {}
        add("PLAN", "plan:authoritative", "Authoritative engine trade plan", {
            "entry_zone": execution.get("entry_zone"),
            "entry_target": execution.get("entry_target"),
            "stop_loss": execution.get("stop_loss"),
            "take_profit_targets": execution.get("take_profit_targets"),
            "risk_reward_ratio": execution.get("risk_reward_ratio"),
            "order_type": execution.get("order_type"),
        }, "plan.plan")
    else:
        unknowns.append("NO_EXECUTABLE_TRADE_PLAN")

    for i, reason in enumerate(result.get("reason_codes") or []):
        add("BLOCKER", f"reason:{i}", "Recommendation reason code", {"code": reason}, f"reason_codes[{i}]")

    # Packet identity binds source facts, decision state, and data timestamp.
    raw = {
        "symbol": request.get("symbol"), "market_type": request.get("market_type"),
        "style": request.get("strategy_style"), "as_of": snapshot.get("as_of") or result.get("generated_at"),
        "state": result.get("state"), "action": result.get("action"),
        "candidate_id": candidate.get("candidate_id"),
        "strategy_version": candidate.get("strategy_version"),
        "reasons": result.get("reason_codes") or [],
        "facts": [f.model_dump(mode="json") for f in facts],
        "unknowns": sorted(set(unknowns)),
    }
    digest = hashlib.sha256(_canonical(raw).encode("utf-8")).hexdigest()
    return AnalysisPacket(
        packet_id="pkt:" + digest[:24], snapshot_hash=digest,
        symbol=str(request.get("symbol") or ""),
        market_type=str(request.get("market_type") or ""),
        strategy_style=str(request.get("strategy_style") or ""),
        as_of=str(raw["as_of"] or ""),
        recommendation_state=str(result.get("state") or ""),
        recommendation_action=str(result.get("action") or ""),
        candidate_id=candidate.get("candidate_id"),
        strategy_version=candidate.get("strategy_version"),
        recommendation_reason_codes=list(result.get("reason_codes") or []),
        facts=facts, unknowns=sorted(set(unknowns)),
    )
