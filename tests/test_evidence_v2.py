"""Evidence v2 has no ability to grade or influence execution."""
from __future__ import annotations
from copy import deepcopy
import csv
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from cryptokolagent.agent.context_builder import build_analysis_packet
from cryptokolagent.analysis.evidence_v2 import build_evidence_v2
from cryptokolagent.application.analysis_service import AnalysisService
from cryptokolagent.agent.contracts import AnalysisResponse


SAMPLE = {
  "request": {"symbol": "BTC/USDT", "strategy_style": "SWING", "market_type": "PERPETUAL"},
  "generated_at": "2026-10-20T23:59:59Z", "state": "WATCH", "action": "LONG", "reason_codes": [],
  "market_snapshot": {"as_of": "2026-10-20T23:59:59Z", "windows": {}},
  "candidate": {"candidate_id": "test", "stage": "DEVELOPING", "direction": "LONG",
      "evidence": {"components": {"location": 0.0}, "evidence": ["SR_ZONE_WEAK"], "total_score": 0.35},
      "events": [{"event_id": "confirmed1", "event_type": "SR_TOUCH", "direction": "LONG",
      "details": {"setup_facts": {"entry_zone_class": ""}, "structure_zone_facts": {
      "location_qualified": True,
      "native_1d_zone": {"zone_id": "one-zone", "role": "SUPPORT", "low": 80.0, "high": 100.0, "source_tf": "1D"},
      "sr_target_zones": [{"zone_id": "resistance", "side": "RESISTANCE", "zone_low": 110.0, "zone_high": 130.0}]}}}]},
  "plan": None,
}

class Result:
    def __init__(self, value): self.value=value
    def model_dump(self, mode="json"): return deepcopy(self.value)

class Engine:
    def __init__(self): self.n=0
    def recommend(self, request): self.n+=1;return Result(SAMPLE)


def report(value=SAMPLE):
    return build_evidence_v2(build_analysis_packet(Result(value)))


def test_missing_grade_distinct_from_weakness_and_relation_is_sourced():
    result=report()
    d={f.name:f for f in result.features}
    assert d["zone_grade"].status=="UNKNOWN"
    assert d["location_qualified"].value is True
    assert any(r.relation=="SEMANTIC_MISMATCH" and
               r.left_fact_id=="zone:entry" and r.right_fact_id=="evidence:legacy" for r in result.relations)
    assert result.score_generated is False and result.empirical_probability_generated is False
    assert result.decision_effect=="NONE"


def test_width_and_opposition_are_descriptive_exact_geometry():
    f={x.name:x for x in report().features}
    assert abs(f["zone_width_pct"].value-22.22222222)<1e-7
    assert abs(f["nearest_opposing_zone_clearance_pct"].value-11.11111111)<1e-7
    assert f["nearest_opposing_zone_clearance_pct"].fact_ids==["zone:entry","zone:opposing:0"]


def test_unknown_history_never_derived_from_outcomes_or_legacy_scores():
    d={f.name:f for f in report().features}
    for name in ("atr_normalized_zone_width", "historical_reactions", "independent_source_count", "empirical_win_probability"):
        assert d[name].status=="UNKNOWN" and d[name].value is None


def test_missing_and_invalid_boundaries_fail_closed():
    v=deepcopy(SAMPLE); v["candidate"]["events"][0]["details"]["structure_zone_facts"]["native_1d_zone"]["high"]="NaN"
    f={x.name:x for x in report(v).features}
    assert f["zone_width_pct"].status=="UNKNOWN"
    assert f["nearest_opposing_zone_clearance_pct"].status=="UNKNOWN"


def test_unknown_direction_does_not_fabricate_opposition():
    v=deepcopy(SAMPLE);v["action"]="WAIT"
    f={x.name:x for x in report(v).features}
    assert f["nearest_opposing_zone_clearance_pct"].status=="UNKNOWN"


def test_same_zone_explicitly_marks_nonindependence():
    v=deepcopy(SAMPLE);v["candidate"]["events"][0]["details"]["structure_zone_facts"]["sr_target_zones"][0]["zone_id"]="one-zone"
    assert "SAME_ZONE" in [r.relation for r in report(v).relations]


def test_no_candidate_still_generates_safe_unrated_report():
    v=deepcopy(SAMPLE);v["candidate"]=None
    r=report(v)
    assert r.zone_id is None
    assert r.decision_effect=="NONE"
    assert all(f.status=="UNKNOWN" for f in r.features if f.name=="zone_grade")


def test_service_keeps_authoritative_result_byte_identical():
    engine=Engine();response=AnalysisService(engine, allow_shadow=False).analyze({},ai_mode="OFF")
    assert engine.n==1
    assert response.recommendation==SAMPLE
    assert response.ai_review.status=="DISABLED"
    assert response.evidence_v2.source_packet_id==response.packet.packet_id
    assert response.evidence_v2.source_snapshot_hash==response.packet.snapshot_hash
    assert response.model_dump(mode="json")["evidence_v2"]["decision_effect"]=="NONE"


def test_repeated_packet_is_deterministic():
    a=report().model_dump(mode="json")
    assert a==report().model_dump(mode="json")


def test_api_response_schema_additive_not_replacing_v1():
    from cryptokolagent.agent.contracts import AnalysisResponse
    engine=Engine()
    response=AnalysisService(engine).analyze({},ai_mode="OFF")
    parsed=AnalysisResponse.model_validate(response.model_dump(mode="json"))
    assert parsed.schema_version=="analysis-response-v1"
    assert parsed.packet.schema_version=="analysis-packet-v1"


def _audit_module():
    path=Path(__file__).resolve().parents[1]/"scripts"/"audit_evidence_v2_zones.py"
    spec=spec_from_file_location("audit_evidence_v2_zones_test",path)
    module=module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_zone_clustering_does_not_count_3_candidates_as_3_zones(tmp_path):
    path=tmp_path/"sample.csv"
    with path.open("w",encoding="utf8",newline="") as h:
        writer=csv.DictWriter(h,fieldnames=["candidate_id","zone_id","direction","decision_utc","outcome"])
        writer.writeheader()
        for cid,zid,outcome in [("a","z1","TOUCHED_WITHOUT_INVALIDATION"),("b","z1","TOUCHED_THEN_INVALIDATED"),("c","z2","NO_TOUCH_IN_HORIZON")]:
            writer.writerow({"candidate_id":cid,"zone_id":zid,"direction":"LONG","decision_utc":"2024-01-01","outcome":outcome})
    data=_audit_module().summarize_csv(path)
    assert data["candidate_records"]==3
    assert data["unique_zone_ids"]==2
    assert data["candidates_in_repeated_zone_groups"]==2
    assert data["candidate_touched_hold_fraction"]==.5
    assert data["equal_zone_touched_hold_fraction"]==.5
    assert data["claims"]["trading_win_rate"] is False


def test_duplicate_candidate_is_rejected(tmp_path):
    path=tmp_path/"duplicate.csv"
    path.write_text("candidate_id,zone_id,direction,decision_utc,outcome\na,z,LONG,2024,NO_TOUCH_IN_HORIZON\na,z,LONG,2025,CENSORED\n",encoding="utf8")
    import pytest
    with pytest.raises(ValueError,match="Duplicate"):
        _audit_module().summarize_csv(path)
