# Versioned Research Runtime (SPI 1.1)

Status: additive architecture interface; trusted local research plugins only.

## Motivation

SPI 1.1 defines `VersionedStrategyPort.evaluate(context, invocation)` but the
pre-existing `ResearchHost` calls the SPI 1.0 single-argument signature.
`VersionedResearchHost` implements the invocation-aware boundary without
changing the legacy host, frozen Strategy A, live recommendations or trading rules.

## Workflow

1. The caller creates a verified `StrategyContext` using only completed bars,
   with an explicit event-time `asof_utc`.
2. The caller constructs a `SnapshotIdentity` (venue, instrument, timestamp,
   data/feature versions and content hash) and a matching `StrategyInvocation`.
3. `research_readiness()` checks manifest version, ID/version equality,
   instrument, data time, required timeframes, minimum history and allowlist.
   It does not import plugin code.
4. For an explicitly enabled and allowed locally trusted plugin, the host loads
   its factory and invokes `evaluate(context)` for SPI 1.0, or
   `evaluate(context, invocation)` for SPI 1.1. It never retries a failed method
   with a different signature.
5. The host validates types, evidence references, bounded output count and
   plan expiry. It returns `ResearchObservation` with an `AuditRecord` that
   identifies the run and data snapshot. Callers may persist the audit record.

Research observations are never actionable orders. `PAPER` and `LIVE` invocation
modes are explicitly rejected by this host. Independently privileged production
routing/risk/execution adapters will be separate implementations if introduced.

## Intentional limitations

- The host is **not a security sandbox**. The factory and evaluator run in the
  same Python process, and are not resource-bounded; only audited, locally
  trusted code should ever be explicitly enabled. A separate process/container
  executor is a future adapter behind the already-defined isolation port.
- `SnapshotIdentity.snapshot_sha256` and the venue are supplied by the calling
  adapter. A legacy `StrategyContext` has no venue or content digest; this host
  verifies matching symbol/product/asset/time, but cannot independently prove
  venue or recalculate the market-data snapshot hash.
- The audit record is returned rather than silently written to a database.
- Plugin output does not change `RecommendationEngine`, Strategy A/B, the
  Evidence v2 score, or the AI Shadow permission boundary.
- Research status does not promote an extension to live authorization.

## Public additions

- `VersionedResearchHost`
- `ResearchObservation`
- `ResearchReadiness`
- `research_readiness`
- `MAX_PROPOSALS_PER_EVALUATION`

All existing SPI 1.0 and SPI 1.1 exported contracts remain available. This is
an additive runtime connection within **SPI 1.1**, not a new SPI version.
