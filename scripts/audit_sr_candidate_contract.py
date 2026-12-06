"""Inspect candidate S/R score provenance without changing strategy decisions.

Input is a saved JSON response from POST /api/v1/recommendations.
The report distinguishes absent grading metadata from an empirically weak zone.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def analyze(response: dict) -> dict:
    if not isinstance(response, dict):
        raise ValueError('Expected a JSON object')
    candidate = response.get('candidate')
    if not isinstance(candidate, dict):
        return {'status': 'NO_ACTIVE_CANDIDATE', 'state': response.get('state'), 'has_candidate': False}
    events = candidate.get('events') if isinstance(candidate.get('events'), list) else []
    structures = [e['details']['structure_zone_facts'] for e in events if isinstance(e, dict)
                  and isinstance(e.get('details'), dict)
                  and isinstance(e['details'].get('structure_zone_facts'), dict)]
    zone = next((z for z in structures if isinstance(z.get('zone_low'), (int, float))
                 and isinstance(z.get('zone_high'), (int, float))), {})
    evidence = candidate.get('evidence') if isinstance(candidate.get('evidence'), dict) else {}
    reasons = list(dict.fromkeys((response.get('reason_codes') or []) + (candidate.get('reason_codes') or [])))
    grade = str(zone.get('entry_zone_class') or '').strip().upper()
    tags = evidence.get('evidence') if isinstance(evidence.get('evidence'), list) else []
    scorer_weak = 'SR_ZONE_WEAK' in tags
    grade_status = ('MISSING' if not grade else 'GRADED')
    if scorer_weak and not grade:
        grade_interpretation = 'UNRATED_LABELED_WEAK_BY_LEGACY_SCORER'
    elif scorer_weak:
        grade_interpretation = 'SCORER_CLASSIFIED_WEAK_UNVALIDATED'
    else:
        grade_interpretation = 'NO_WEAK_TAG'
    return {
        'status': 'CANDIDATE_REVIEW', 'state': response.get('state'),
        'action': response.get('action'), 'candidate_id': candidate.get('candidate_id'),
        'stage': candidate.get('stage'), 'direction': candidate.get('direction'),
        'reason_codes': reasons, 'zone_id': zone.get('entry_zone_id'),
        'zone_low': zone.get('zone_low'), 'zone_high': zone.get('zone_high'),
        'location_qualified': zone.get('location_qualified'),
        'zone_grade': grade or None, 'zone_grade_status': grade_status,
        'scorer_tag_sr_zone_weak': scorer_weak,
        'zone_grade_interpretation': grade_interpretation,
        'scorer_location_component': (evidence.get('components') or {}).get('location'),
        'scorer_total_score': evidence.get('total_score'),
        'confidence_semantics': 'DATA_READINESS_NOT_WIN_PROBABILITY',
        'no_strategy_decision_modified': True,
    }


def main() -> int:
    p = argparse.ArgumentParser(description='Read-only S/R candidate semantics audit')
    p.add_argument('--input', type=Path, required=True, help='Saved recommendation JSON')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    report = analyze(json.loads(a.input.read_text(encoding='utf-8-sig')))
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if a.output:
        a.output.write_text(payload+'\n', encoding='utf-8')
    print(payload)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
