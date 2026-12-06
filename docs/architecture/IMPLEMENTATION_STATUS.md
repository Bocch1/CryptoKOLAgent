# Migration Status and Ownership

## Implemented in the canonical package

| Area | Status | Current implementation |
|---|---|---|
| `domain/` | Native contracts | Instrument, candle, snapshot, observation, trade-plan types |
| `strategies/registry.py` | Native metadata | Two declared strategies, no automatic execution |
| `strategies/swing/daily_structure_flip/` | Frozen runtime migrated | Byte-identical v35 algorithm, source data and independent tests |
| `strategies/swing/h4_level_rejection/` | Research registration only | Returns NO_TRADE until validated |
| `market_data/` | Lazy compatibility bridges | Existing `data.*` remains authoritative |
| `analysis/` | Lazy compatibility bridges | Existing `market_structure.*` and indicators remain authoritative |
| `risk/`, `portfolio/` | Lazy compatibility bridges | Existing risk and allocation remain authoritative |
| `application/`, `infrastructure/` | Lazy compatibility bridges | Existing engine and config remain authoritative |
| `strategies/intraday/` | Legacy adapter | Existing Intraday code remains active and unchanged |
| `strategies/compatibility/legacy_spot.py` | Legacy adapter | Existing Spot screener remains active and unchanged |
| `interfaces/api/` | Legacy adapter | Existing `web/api.py` routes remain active and unchanged |
| `backtesting/`, `execution/`, `agent/` | Package directories | Await tested semantic extraction |

## Required before retiring old source

- Snapshot and compare Intraday and Spot recommendations and order behavior.
- Preserve existing CLI and Web API contracts and configuration keys.
- Establish a checked baseline for the live application's dynamic imports.
- Compare frozen Strategy A order-by-order, not merely aggregate R.
- Prove identical timing and available-bar semantics before replacing legacy data and market-structure implementations.
- Confirm exchange-specific spot/futures risk rules and persistent state recovery.

No old Python source is deleted by this migration. This is a guarded compatibility rollout, not a claim that the legacy runtime has been entirely rewritten.
