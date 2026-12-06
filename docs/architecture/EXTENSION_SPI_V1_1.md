# CryptoKOLAgent Extension SPI v1.1: stable contracts, deferred implementations

This is an **additive interface-only release**, compatible with existing SPI v1.0 strategy plugins. It does **not** install a new trader strategy, market connector, execution gateway, AI model, score or production risk policy. It does not change the frozen Strategy A or the current RecommendationEngine.

## Ownership boundaries

1. **Market/Instrument:** `InstrumentIdentity` identifies *venue, symbol, asset class, instrument type, quote and settlement currency*. `SnapshotIdentity` binds those facts to a closed-candle `asof_utc`, SHA256 snapshot, and data/feature versions. Strategies cannot treat BTC spot and BTC perpetual as one instrument.
2. **Data requirements:** manifest `minimum_closed_bars` is optional. Alongside `required_timeframes`, the research host checks historical window length before lazy-importing a strategy. This is a data-readiness check, not a quality score or a trading gate.
3. **Strategies:** the existing v1.0 `evaluate(StrategyContext)` remains valid. New adapters may optionally use `VersionedStrategyPort.evaluate(context, invocation)`, which includes strategy instance, run ID, data snapshot and RESEARCH/SHADOW/PAPER/LIVE labels. These labels alone **never authorize orders**.
4. **Evidence:** historical and derived evidence must have provenance, decision-time availability, and grouping when different claims come from the same structure. Missing metrics stay unknown. No new score or probability is defined here.
5. **Risk and execution:** `PortfolioSnapshot` is read-only; `RiskReviewRequest` accepts only a fully specified READY proposal and a not-future portfolio snapshot. Passing this DTO is **not permission to trade**. Only a privileged application service may hand independently authorized orders to a future execution gateway. New plugins never receive broker credentials.
6. **AI:** retains the existing bounded Evidence AI Shadow Review contract. Model availability, provenance and independent versioning remain adapter concerns, not strategy permissions.
7. **Audit/state:** `AuditRecord` binds a run, strategy and snapshot. `StrategyStatePort` is scoped to `strategy_instance_id`, preventing unintended shared state. Future implementations must maintain backtest/paper/live ledgers independently and avoid look-ahead.
8. **Execution isolation:** the existing synchronous `ResearchHost` is for trusted local Python only; it is **not a sandbox**. `IsolatedResearchExecutorPort` defines a boundary for a future bounded worker, but no such worker is launched by this release.

## Compatibility policy

- Manifest discovery stays metadata-only and never imports Python.
- V1.0 manifests remain valid, their behavior unchanged; optional `minimum_closed_bars` defaults to empty.
- SPI 1.1 allows optional bounded minimum history requirements; `1.2+` executable manifests are rejected by version negotiation until implemented, while listing remains possible.
- All shared DTOs are immutable dataclasses; source IDs and UTC decision cutoffs are mandatory. Unknown feature requirements should fail closed in individual adapters.
- Manifest `APPROVED` is only a lifecycle descriptor, not portfolio risk authorization. A `READY` proposal is not an `ACTIONABLE` recommendation.
- The existing `/api/v1/recommendations`, `/api/v1/analysis` and read-only `/api/v1/extensions` continue unchanged.

## Deferred work (intentionally not implemented)

- Additional KOL/trader strategies, their parameters and historical learnings.
- Other broker/data source implementations, non-crypto instrument calendars and contract specification catalogs.
- Alternative feature algorithms and quality/confidence calibration.
- Portfolio risk reservations, order lifecycles, broker adapter, paper/live execution, isolated plugin runner, database schema and storage APIs.
- AI model-specific prompt tuning and promotion of validated AI reviews to decision authority.

Add these as separate versioned adapters using the current ports when needed. Do not add empty business services or alter the central recommendation pipeline to accommodate speculation.
