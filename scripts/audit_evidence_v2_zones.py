"""Read-only zone-cluster diagnostic for existing candidate-first-seen CSV files.

The observed future outcome is used only in this OFFLINE audit; never as a
live decision-time feature. No threshold fitting or trading simulation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

TOUCHED = {"TOUCHED_WITHOUT_INVALIDATION", "TOUCHED_THEN_INVALIDATED"}
ALL = TOUCHED | {"INVALIDATED_BEFORE_OR_AT_TOUCH", "NO_TOUCH_IN_HORIZON", "CENSORED"}


def summarize_csv(path: Path) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError("Empty CSV input")
    if not {"candidate_id", "zone_id", "direction", "decision_utc", "outcome"}.issubset(rows[0]):
        raise ValueError("Not a supported candidate-first-seen CSV")
    by_candidate = set()
    clusters = defaultdict(list)
    unknown_zones = 0
    for row in rows:
        cid = (row.get("candidate_id") or "").strip()
        zid = (row.get("zone_id") or "").strip()
        side = (row.get("direction") or "").strip().upper()
        status = (row.get("outcome") or "").strip().upper()
        if not cid or cid in by_candidate:
            raise ValueError("Duplicate or empty candidate_id; audit input is not first-seen unique")
        by_candidate.add(cid)
        if status not in ALL:
            raise ValueError("Unknown observational outcome: " + status)
        if side not in {"LONG", "SHORT"}:
            raise ValueError("Missing or invalid candidate direction")
        if not (row.get("decision_utc") or "").strip():
            raise ValueError("Missing decision timestamp")
        # Do not merge unrelated candidates merely because their zone_id is missing.
        if not zid:
            unknown_zones += 1
            zid = "__UNKNOWN_ZONE_CANDIDATE__" + cid
        key = zid
        clusters[key].append(row)
    obs = [row for row in rows if row["outcome"] != "CENSORED"]
    touched = [row for row in obs if row["outcome"] in TOUCHED]
    candidate_hold = sum(row["outcome"] == "TOUCHED_WITHOUT_INVALIDATION" for row in touched)
    cluster_fractions = []
    touched_zone_count = 0
    for items in clusters.values():
        group = [r for r in items if r["outcome"] in TOUCHED]
        if group:
            touched_zone_count += 1
            cluster_fractions.append(sum(r["outcome"] == "TOUCHED_WITHOUT_INVALIDATION" for r in group)/len(group))
    duplicated = sum(len(items) for items in clusters.values() if len(items) > 1)
    outcome_count = Counter(row["outcome"] for row in rows)
    paired_sides = sum(len({r["direction"].upper() for r in items}) > 1 for items in clusters.values())
    return {
        "schema": "evidence-v2-zone-cluster-audit-v1",
        "input_type": "FIRST_SEEN_OBSERVATIONAL_CSV",
        "candidate_records": len(rows),
        "unique_zone_ids": len(clusters) - unknown_zones,
        "missing_zone_id_candidates": unknown_zones,
        "unique_zone_groups_including_unknowns": len(clusters),
        "candidates_in_repeated_zone_groups": duplicated,
        "multi_direction_zone_groups": paired_sides,
        "fully_observed_candidates": len(obs),
        "censored_candidates": len(rows)-len(obs),
        "zone_groups_with_touches": touched_zone_count,
        "outcomes": dict(sorted(outcome_count.items())),
        "candidate_touched_hold_fraction": (candidate_hold/len(touched) if touched else None),
        "equal_zone_touched_hold_fraction": (sum(cluster_fractions)/len(cluster_fractions) if cluster_fractions else None),
        "claims": {"trading_win_rate": False, "independent_trials": False,
                   "risk_adjusted_return": False, "real_time_feature": False},
        "caveats": [
            "The source uses sampled first-observed candidates, not exhaustive zone births.",
            "Repeated candidates and zones have time-dependent outcomes; equal-zone aggregation is descriptive.",
            "A zone ID may persist through multiple regimes, and opposite directions may share the ID.",
            "The observation horizon is finite and is not a TP/SL execution simulator.",
            "Forward outcomes are audit labels and must never enter a decision-time AnalysisPacket.",
            "No sample split, predictive calibration, optimization or OOS trading validation is performed."],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only zone-cluster Evidence v2 research audit")
    parser.add_argument("--input-csv", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()
    try:
        summary = summarize_csv(args.input_csv)
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    except (OSError, ValueError, csv.Error) as exc:
        print(json.dumps({"status": "FAILED", "reason": type(exc).__name__, "detail": str(exc)[:250]}), file=sys.stderr)
        return 1
    print(json.dumps({"status": "COMPLETE", "output": str(args.output_json),
                      "candidates": summary["candidate_records"],
                      "zone_groups": summary["unique_zone_groups_including_unknowns"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
