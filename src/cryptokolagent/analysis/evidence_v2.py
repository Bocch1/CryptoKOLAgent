"""Decision-time-only research evidence derived from an immutable AnalysisPacket.

This module cannot alter trades, infer unseen history, or assign a quality score.
"""
from __future__ import annotations

import math
from typing import Any

from cryptokolagent.agent.contracts import (
    AnalysisPacket, EvidenceV2Feature, EvidenceV2Relation, EvidenceV2Report,
)


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def build_evidence_v2(packet: AnalysisPacket) -> EvidenceV2Report:
    """Project only facts available in the source packet at decision time."""
    facts = {item.fact_id: item for item in packet.facts}
    report = EvidenceV2Report(source_packet_id=packet.packet_id,
                              source_snapshot_hash=packet.snapshot_hash)

    def feature(name: str, value: Any = None, *, ids: list[str] | None = None,
                note: str = "", applicable: bool = True) -> None:
        status = ("NOT_APPLICABLE" if not applicable else
                  "UNKNOWN" if value is None else "OBSERVED")
        report.features.append(EvidenceV2Feature(name=name, status=status,
                                                 value=value, fact_ids=ids or [], note=note))
        if status == "UNKNOWN":
            report.unknowns.append(name.upper())

    entry = facts.get("zone:entry")
    if entry is None:
        feature("zone_grade", note="No entry zone was exposed in the source packet.")
        feature("zone_width_pct", note="Zone boundaries unavailable.")
        feature("location_qualified", note="Source fact unavailable.")
    else:
        zone = entry.value
        report.zone_id = str(zone.get("zone_id")) if zone.get("zone_id") is not None else None
        grade = zone.get("grade")
        grade = str(grade).strip().upper() if grade is not None else ""
        feature("zone_grade", None if grade in {"", "MISSING", "UNRATED", "UNKNOWN"} else grade,
                ids=[entry.fact_id], note="Source classification only; no empirical calibration.")
        qualification = zone.get("location_qualified")
        feature("location_qualified", qualification if isinstance(qualification, bool) else None,
                ids=[entry.fact_id], note="Location eligibility is not a measure of success probability.")
        low, high = _number(zone.get("low")), _number(zone.get("high"))
        if low is not None and high is not None and low > 0 and high > low:
            width_pct = round(200 * (high - low) / (high + low), 8)
            feature("zone_width_pct", width_pct, ids=[entry.fact_id],
                    note="Descriptive full zone width / midpoint * 100, not calibrated quality.")
        else:
            feature("zone_width_pct", ids=[entry.fact_id], note="Valid positive zone bounds are unavailable.")

        old = facts.get("evidence:legacy")
        if old and grade in {"", "MISSING", "UNRATED", "UNKNOWN"}:
            tags = old.value.get("tags") or []
            if isinstance(tags, list) and "SR_ZONE_WEAK" in tags:
                report.relations.append(EvidenceV2Relation(
                    relation="SEMANTIC_MISMATCH", left_fact_id=entry.fact_id,
                    right_fact_id=old.fact_id,
                    note="Missing zone grade was labelled weak by the legacy scorer; not evidence of empirical weakness."))

    opposites = sorted((fact for fact in packet.facts
                        if fact.kind == "ZONE" and fact.fact_id.startswith("zone:opposing:")),
                       key=lambda fact: fact.fact_id)
    if entry is None:
        feature("nearest_opposing_zone_clearance_pct", note="Entry zone unavailable.")
    else:
        lo, hi = _number(entry.value.get("low")), _number(entry.value.get("high"))
        mid = (lo + hi) / 2 if lo is not None and hi is not None and lo > 0 and hi > lo else None
        direction = str(packet.recommendation_action).upper()
        eligible = []
        for other in opposites:
            low, high = _number(other.value.get("low")), _number(other.value.get("high"))
            if other.value.get("zone_id") and other.value.get("zone_id") == report.zone_id:
                report.relations.append(EvidenceV2Relation(
                    relation="SAME_ZONE", left_fact_id=entry.fact_id,
                    right_fact_id=other.fact_id,
                    note="The same underlying zone is reused; these are not independent sources."))
            side = str(other.value.get("side") or "").upper()
            if mid is None or low is None or high is None or high <= low:
                continue
            if direction == "LONG" and side in {"RESISTANCE", "SUPPLY"}:
                gap = low - hi
            elif direction == "SHORT" and side in {"SUPPORT", "DEMAND"}:
                gap = lo - high
            else:
                continue
            eligible.append((gap / mid * 100, other))
            report.relations.append(EvidenceV2Relation(
                relation="CONTEXTUAL_OPPOSITION", left_fact_id=entry.fact_id,
                right_fact_id=other.fact_id,
                note="Opposing structure is a potential obstacle, not an executable TP or measured win probability."))
        if eligible:
            clearance, nearest = min(eligible, key=lambda pair: pair[0])
            feature("nearest_opposing_zone_clearance_pct", round(clearance, 8),
                    ids=[entry.fact_id, nearest.fact_id],
                    note="Signed gap from entry-zone edge to nearest opposing-zone edge / entry midpoint * 100. Negative means overlap.")
        else:
            feature("nearest_opposing_zone_clearance_pct", ids=[entry.fact_id],
                    note="No opposing zone with compatible side and valid bounds was supplied.")

    # These are intentionally unknown: source packet does not contain the
    # required pre-decision time series, zone history, or calibrated labels.
    feature("atr_normalized_zone_width", note="Decision-time ATR series is not supplied.")
    feature("historical_reactions", note="Pre-decision reaction history is not supplied.")
    feature("independent_source_count", note="Distinct provenance is not a proof of independent evidence.")
    feature("empirical_win_probability", note="No calibrated, out-of-sample outcome model exists.")
    report.unknowns = sorted(set(report.unknowns))
    return report
