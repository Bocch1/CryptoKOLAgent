# Evidence v2 research foundation

## Scope

This addition is **observational, read-only and additive**. The frozen Strategy A,
Strategy B, SwingCandidate, legacy fixed scorer, Planner, trading thresholds and
`RecommendationEngine` are not modified.

The existing `/api/v1/analysis` response retains its v1 fields and adds an
`evidence_v2` research projection. The original RecommendationResult remains
the only authoritative recommendation; AI Shadow still receives v1 packet
facts, not future outcome labels. The Dashboard labels v2 as research-only.

## Decision-time evidence

`EvidenceV2Report` binds to `AnalysisPacket.packet_id` and `snapshot_hash`.
Features are explicitly `OBSERVED`, `UNKNOWN`, or `NOT_APPLICABLE`. Numeric
features use sourced entry/opposition zone geometry only:

- `zone_grade` distinguishes UNRATED from empirically WEAK (unknown is not weak).
- `zone_width_pct` = (zone_high - zone_low) / midpoint * 100.
- `nearest_opposing_zone_clearance_pct` is **signed** and normalized to entry
  zone midpoint. Negative denotes overlapping structure, not necessarily a loss.
- `location_qualified` is a structural location flag, not a confidence number.
- `SEMANTIC_MISMATCH` flags a legacy `SR_ZONE_WEAK` alongside a missing grade.
- `CONTEXTUAL_OPPOSITION` links a sourced opposing zone; `SAME_ZONE` flags shared
  zone IDs rather than counting them as independent evidence.

**UNKNOWN by contract:** ATR-normalized zone width, independently verified
historical reaction count, independent source count and empirical trade success
probability. These require additional decision-time source fields, immutable
historical candles and statistically defensible calibration.

Nothing here generates quality scores, trading probabilities, or new orders.

## Offline audit only

Run on the previously generated `candidate_first_seen.csv` file:

```powershell
python scripts\audit_evidence_v2_zones.py --input-csv "$HOME\Downloads\CryptoKOLAgent_SR_Grade_Audit_2022_2025\candidate_first_seen.csv" --output-json "$HOME\Downloads\CryptoKOLAgent_Evidence_V2_Zone_Audit.json"
```

This audit groups first-seen records by **zone ID** and reports candidate-level
and equal-zone touched-hold fractions. These are **neither trading win rates
nor independent samples**. Observation outcomes are used in this offline
report ONLY, never projected into a live `AnalysisPacket`.

## Next phase (not implemented here)

Add causal zone-history facts to the analysis builder, calculated only from bars
closed no later than the recommendation timestamp, with traceable source
provenance. Validate zone-level and time-split stability, trading execution,
TP/SL and net-R against a frozen baseline before considering any scoring or
AI impact. Historical BTC 2022–2025 has been repeatedly inspected and cannot
be treated as untouched out-of-sample data.
