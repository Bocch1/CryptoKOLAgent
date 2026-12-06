# BTC perpetual and spot research architecture

The research platform runs as a modular monolith. The FastAPI and worker processes share the same application package and use SQLite to exchange replay jobs. Each run has an independent paper account and an independent instance of its strategy.

```mermaid
flowchart TD
    UI["Dashboard and CLI"] --> API["Application service"]
    API --> QUEUE["SQLite jobs"]
    QUEUE --> WORKER["Replay worker"]
    WORKER --> REPLAY["Closed-bar replay"]
    REPLAY --> DATA["Validated local candles"]
    REPLAY --> POLICY["Strategy policy"]
    REPLAY --> PAPER["Paper execution"]
    PAPER --> RISK["Independent risk sizing"]
    REPLAY --> REPORT["Trade and evidence reports"]
    REPORT --> QUEUE
```

## Module ownership

| Module | Responsibility |
| --- | --- |
| `domain/replay.py` | Immutable setup, stop-update and decision contracts |
| `analysis/market_structure/replay_swings.py` | Confirmed pivots and immutable daily observations |
| `strategies/swing/` | Closed-bar state machine for each strategy |
| `strategies/swing/policy_timeline.py` | Shared decision clock for replay and as-of observations |
| `strategies/replay_registry.py` | Factories, public strategy IDs, versions and risk profiles |
| `market_data/replay_source.py` | Perpetual source identity, timestamp geometry, continuity and file digests |
| `market_data/spot_replay_source.py` | Spot hourly source, gap diagnostics and complete UTC aggregation |
| `market_data/fear_greed.py` | Local daily sentiment and point-in-time availability |
| `backtesting/policy_replay.py` | Event clock, daily joins, metrics and the final research report |
| `risk/replay_sizing.py` | Per-entry risk budget, shared concurrent reserve and gross entry notional cap |
| `execution/paper_replay.py` | Opening gaps, protective orders, conservative intrabar fills and costs |
| `execution/spot_accumulation.py` | Cash-funded spot purchases, inventory and closing equity |
| `application/research_service.py` | Catalog, replay dispatch and the frozen Strategy A adapter |
| `application/policy_shadow.py` | Read-only cache freshness and as-of decision inspection |
| `infrastructure/research_jobs.py` | Durable jobs, runtime version pinning, claim leases and recovery |
| `interfaces/` and `agent/replay_evidence.py` | CLI, HTTP, dashboard and hash-bound evidence projection |

A replay policy depends on the closed-bar contract and market-structure observations. Its output describes a setup or protection update. The executor applies the risk profile and records fills. A new policy implements `close(candle, daily) -> Decision` and registers a stable ID, version, market, risk profile and fresh-instance factory. The CLI, HTTP routes, queue, dashboard and report format are shared.

The existing recommendation engine and extension SPI have separate entry points. Structural Reversal uses its original 1D and 1H inputs through a dedicated adapter. `cka-research prepare-frozen` reconstructs those inputs from pinned Binance archives and verifies the original CSV hashes. The strategy uses the local copy for offline replay.

## Event and execution ordering

Each execution bar with eligible orders processes decisions from an earlier close. For perpetual positions, existing opening stops and targets resolve before scheduled structural exits and stop updates. New entries use equity and reserves observable at the opening. The engine checks intrabar stops before resting targets, requires a strict breach for a passive fill, and skips ambiguous two-sided entry when the open gives no ordering information. New intrabar entries receive protection on the fill bar. Their targets become eligible on a later bar.

At a 4H signal close, the runner applies daily candles whose close is at or before that close and calls the strategy with that snapshot. Spot signal candles require all hourly intervals in their UTC bucket. The spot loader counts missing and shortened hours and preserves the observed hourly execution feed. A daily Fear & Greed observation becomes eligible at midnight on the following UTC day and expires after one day. Confirmed pivots carry both their wick origin and their later confirmation time. A setup binds the originating event to its stop and next-bar eligibility. Closed reports record the initial risk, opening timestamp, initial and last protective stop, execution reason, fees, and modeled funding.

The perpetual replay caps planned stop-based risk and gross entry notional through its risk profile. Adverse opening gaps and modeled funding can increase losses beyond the initial reserve. OHLCV breach fills model no exchange queue ranking, venue rounding or liquidations.

Dow Wave is a gross spot accumulation replay. It spends 10% of remaining cash per distinct setup at the next observed open with volume. An open at or below the C-wave low cancels that purchase. Previous purchases stay invested, and the portfolio is marked at each execution close. The comparison invests all initial cash at the first tradable open in the same window and holds until the final close.

## Strategy state machines

| Strategy | Activation and entry | Protection and exit |
| --- | --- | --- |
| Quantitative Event-Driven `quant_event_aligned` | A 4H close crosses the high or low of the previous 20 closed daily bars. A second 4H close accepts the break. A failed break opens an opposite-side setup only when confirmed daily structure supports that side. | Initial breakout protection uses the confirmation sequence wick. Later confirmed favorable pivots can tighten protection. A failed breakout closes the original trade. Its separate reversal uses the episode extreme and the opposite side of the daily range. |
| Multi-Scale Smart Money `smart_money_sentiment` | Confirmed daily bias and a 4H sweep and reclaim of a confirmed pivot. The sweep requires Fear or Extreme Fear for longs, or Greed or Extreme Greed for shorts. A later structure shift arms one passive retest. | The sweep wick defines invalidation. A previously confirmed opposite pivot supplies the objective. Daily bias loss retires the setup and may exit its matching position. |
| Dow Wave `spot_dow_wave_fear` | Higher confirmed highs and lows on daily bars. An alternating 4H swing sequence forms a lower B rebound and lower C trough above the prior daily structural low. Fear must become available during the correction. A close above B arms one spot purchase. | The C wick invalidates the pending purchase. A bearish daily reversal retires an unconfirmed setup. Repeated confirmed setups add to spot inventory and existing holdings remain invested. |

Dow Wave uses a price-based Dow trend definition and a mechanical subset of Elliott's corrective wave structure. The three policies in the table and the embedded Structural Reversal runtime form the released lineup.

## Versioning and reproducibility

API submissions pin the strategy version and replay-engine version. Completed SQLite reports remain readable after an upgrade. A pending job requiring an unavailable version fails explicitly with `STRATEGY_VERSION_UNAVAILABLE`. New runs record input hashes, cost scenario, rule versions and diagnostic event counts. Retries verify and reuse the saved inputs.

Perpetual annual simple returns use initial capital as the denominator. Spot period returns use the equity at the start of each period. Partial calendar years are marked. Reports show drawdown from execution-bar closing marks. Perpetual replays also report 4H closing drawdown. Their Sharpe and Sortino ratios use daily closing equity, zero risk-free rate and 365 periods per year. Profit factor aggregates realized dollar wins and losses after modeled costs. Reports include breakdowns by setup and a later historical cohort based on entries from 2024 onward. Synthetic demo inputs carry a separate source marker.

## Readiness checks

The full-history audit reports closed-trade statistics for perpetual strategies and account-level results for spot accumulation, with the actual data cutoff for every strategy. It verifies the historical prefix before using saved perpetual updates and records the spot intervals available for execution.

The replay runner and shadow inspection share one policy timeline. The research dashboard, observation API and `observe` CLI read the refreshed spot or perpetual 4H and daily CSVs. Both timeframes must reach the latest closed candle at the requested timestamp. The output includes visible bar counts, data blockers and policy events. An exit or protection event describes the policy's structure episode. The legacy recommendation dashboard uses its own recommendation engine.

An explicit refresh from the research dashboard requests Binance candles. For policies that require sentiment, it retrieves an Alternative.me snapshot when the latest closed 4H candle has no eligible reading. The snapshot is validated before an atomic publication in the live cache. The observer uses the live snapshot when present and falls back to the historical snapshot from the replay input directory when the live file is absent. The next-UTC-day availability rule applies to both. Historical replay continues to use its original input snapshots.

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD"
$cacheDir = Read-Host 'Market-cache directory'
python -m cryptokolagent.interfaces.cli.research observe quant_event_aligned spot_dow_wave_fear --cache-dir $cacheDir
```

Use `--as-of` with an ISO timestamp and UTC offset to reproduce an earlier inspection from the stored snapshot. Spot observation starts from the 4H history present in the selected cache. Historical spot trade replays use the hourly execution source and its complete UTC aggregates.

Replay jobs store the resolved strategy and engine version plus an internal input snapshot identifier. Configured API submissions capture the files immediately. Jobs without a saved input identifier capture them at first claim and verify the same files on retries. Lease renewal and heartbeat continue during execution. Replay storage and the live-cache directory are separate; live refresh validates closed candles before publishing each timeframe. Shadow observations require both timeframes to be current at one cutoff.
