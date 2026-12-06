# engine/scorers/swing.py

"""Compatibility evidence adapter for Swing v23.9 history-first S/R model.

This scorer deliberately does not turn technical indicators into a synthetic
probability.  The dedicated S/R engine produces auditable structural facts;
this adapter only marks whether the deterministic backtest contract has enough
location/confirmation information to continue.

`EvidenceSnapshot.confidence` is therefore DATA COMPLETENESS / CONTRACT
READINESS, not win probability.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Mapping, Optional

from agent.schemas import EvidenceSnapshot, SwingCandidate


SCORER_VERSION = "swing-evidence-2026-10-v23.9-history-first-sr"

WEIGHTS: Dict[str, float] = {
    "structure": 0.0,
    "location": 0.65,
    "confirmation": 0.35,
}
PASSIVE_WEIGHTS: Dict[str, float] = {
    "structure": 0.0,
    "location": 1.0,
    "confirmation": 0.0,
}
MOMENTUM_WEIGHTS: Dict[str, float] = {
    "structure": 0.0,
    "location": 0.0,
    "confirmation": 0.0,
}


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _clamp(value: Any, lower: float = 0.0, upper: float = 1.0) -> float:
    number = _finite(value, lower)
    return min(max(number, lower), upper)


def _mapping(value: Any) -> Dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            raw = dump()
            return dict(raw) if isinstance(raw, Mapping) else {}
        except Exception:
            return {}
    return {}


def _dedupe(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value or "").strip().upper()
        if text and text not in result:
            result.append(text)
    return result


def _base_event(candidate: SwingCandidate):
    return candidate.events[0] if candidate.events else None


def _event(candidate: SwingCandidate, event_type: str):
    wanted = str(event_type).upper()
    matches = [event for event in candidate.events if str(event.event_type).upper() == wanted]
    return matches[-1] if matches else None


def _structure_zone_facts(candidate: SwingCandidate, features: Mapping[str, Any]) -> Dict[str, Any]:
    direct = _mapping(features.get("structure_zone_facts"))
    if direct:
        return direct
    base = _base_event(candidate)
    details = _mapping(getattr(base, "details", {})) if base is not None else {}
    return _mapping(details.get("structure_zone_facts"))


def _structure_score(candidate: SwingCandidate) -> tuple[float, list[str]]:
    if _base_event(candidate) is None:
        return 0.0, ["TRIGGER_EVENT_MISSING"]
    return 1.0, ["TRIGGER_EVENT_CONTEXT_ONLY_NO_PREDICTIVE_WEIGHT"]


def _location_score(candidate: SwingCandidate, features: Mapping[str, Any]) -> tuple[float, list[str]]:
    zone = _structure_zone_facts(candidate, features)
    if not zone:
        return 0.0, ["SR_EVIDENCE_MAP_MISSING"]
    if not bool(zone.get("location_qualified")):
        return 0.0, ["SR_LOCATION_NOT_QUALIFIED"]
    grade = str(zone.get("entry_zone_class") or "").upper()
    if grade not in {"NORMAL", "STRONG", "PRIMARY"}:
        return 0.0, ["SR_ZONE_WEAK"]
    kind = str(zone.get("entry_zone_kind") or "UNKNOWN").upper()
    historical = bool(zone.get("entry_zone_historical_validated"))
    return 1.0, [
        f"SR_ZONE_{grade}",
        f"SR_KIND_{kind}",
        "SR_HISTORICALLY_VALIDATED" if historical else "SR_CONFIRMATION_ONLY_STRUCTURE",
        "SR_EVIDENCE_MAP_READY",
        "SR_GRADE_IS_STRUCTURAL_PRIORITY_NOT_WIN_PROBABILITY",
    ]


def _confirmation_score(candidate: SwingCandidate) -> tuple[float, list[str]]:
    reasons = {str(reason).upper() for reason in candidate.reason_codes}
    if "PRICE_ACTION_CONFIRMED" in reasons or _event(candidate, "RECLAIM") is not None:
        return 1.0, ["CLOSED_BAR_SR_RETEST_RECLAIM_CONFIRMED"]
    if _event(candidate, "RETEST") is not None:
        return 0.0, ["SR_RETEST_SEEN_AWAITING_RECLAIM"]
    if "CONFIRMED_RETEST_ARMED" in reasons:
        return 0.0, ["CONFIRMED_RETEST_ARMED_AT_MAJOR_SR_ZONE"]
    if "PASSIVE_LIMIT_READY" in reasons:
        return 0.0, ["PASSIVE_LIMIT_GEOMETRY_READY"]
    return 0.0, ["CONFIRMATION_NOT_AVAILABLE"]


class SwingEvidenceScorer:
    WEIGHTS = WEIGHTS

    def score(
        self,
        candidate: SwingCandidate,
        *,
        features: Optional[Mapping[str, Any]] = None,
        scored_at: Optional[str] = None,
    ) -> EvidenceSnapshot:
        facts: Mapping[str, Any] = features if isinstance(features, Mapping) else {}
        structure, structure_e = _structure_score(candidate)
        location, location_e = _location_score(candidate, facts)
        confirmation, confirmation_e = _confirmation_score(candidate)
        components = {
            "structure": round(structure, 6),
            "location": round(location, 6),
            "confirmation": round(confirmation, 6),
        }
        reasons = {str(reason).upper() for reason in candidate.reason_codes}
        if "CONFIRMED_RETEST_ARMED" in reasons:
            weights = PASSIVE_WEIGHTS
            profile = "CONFIRMED_RETEST_LIMIT"
        elif "PASSIVE_LIMIT_READY" in reasons:
            weights = PASSIVE_WEIGHTS
            profile = "PASSIVE_LIMIT"
        else:
            weights = WEIGHTS
            profile = "CONFIRMATION"
        total = _clamp(sum(components.get(name, 0.0) * weight for name, weight in weights.items()))
        zone = _structure_zone_facts(candidate, facts)
        readiness = 1.0 if zone and bool(zone.get("location_qualified")) else 0.0
        return EvidenceSnapshot(
            total_score=round(total, 6),
            confidence=round(readiness, 6),
            components=components,
            evidence=_dedupe([
                f"EVIDENCE_PROFILE_{profile}",
                "CONFIDENCE_MEANS_DATA_READINESS_NOT_WIN_PROBABILITY",
                *structure_e,
                *location_e,
                *confirmation_e,
            ]),
            warnings=[],
            scored_at=str(
                scored_at
                or getattr(candidate, "updated_at", "")
                or getattr(candidate, "data_as_of", "")
                or "UNKNOWN"
            ),
            scorer_version=SCORER_VERSION,
        )


__all__ = [
    "SCORER_VERSION",
    "WEIGHTS",
    "PASSIVE_WEIGHTS",
    "MOMENTUM_WEIGHTS",
    "SwingEvidenceScorer",
]
