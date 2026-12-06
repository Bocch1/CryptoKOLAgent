# CryptoKOLAgent Evidence + AI Architecture Bridge

Status: **read-only integration / AI shadow**. This release is intentionally **not** an algorithm or confidence-model release.

## Responsibility boundaries

1. Market Data (existing) maintains market-specific closed OHLCV caches.
2. S/R Analysis, Swing Screener and Evidence Scorer (existing) compute market structure, candidate and legacy scores.
3. Planner and RecommendationEngine (existing) construct plans and exclusively decide `NO_TRADE`, `WATCH`, `ACTIONABLE`, `action`, execution parameters and risk controls.
4. `agent.context_builder` consumes a **finalized** `RecommendationResult` and creates a source-referenced `AnalysisPacket`. It does not read/fetch candles or run indicators.
5. `agent.providers.OpenAICompatibleShadowProvider` optionally asks the user's own LLM to interpret the packet.
6. `agent.review_validator` validates schema, packet binding and fact references; it cannot prove the semantic correctness of free-form AI prose.
7. `application.analysis_service` composes the three outputs without mutating the RecommendationResult.
8. `web.analysis_routes` exposes a separate opt-in `POST /api/v1/analysis` contract. Existing `POST /api/v1/recommendations` and its schema stay unchanged.
9. Dashboard can display evidence or request a shadow analysis. A later confidence redesign may consume the fact schema after separate historical testing; it **does not** consume AI scores in this release.

## Configuration and API

Defaults: `CKA_AI_ANALYST_ENABLED=false`. Requests with `ai_mode=OFF` make no **additional shadow-analysis** model calls; the original recommendation explanation setting remains independent. A `SHADOW` request with AI disabled returns a `DISABLED` review and still returns the actual recommendation plus facts.

To enable voluntary model calls in your **own permitted environment**, set `CKA_AI_ANALYST_ENABLED=true` and configure existing `.env` variables `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`. The AI endpoint is restricted to same-origin loopback clients when `SHADOW` is requested to reduce accidental remote model billing. No VPN, proxy, network access, hosted server or key is provided by the project. Existing Swing `SWING_LLM_EXPLANATION_ENABLED` remains independent.

```json
{
  "request": {
    "symbol": "BTCUSDT",
    "strategy_style": "SWING",
    "market_type": "PERPETUAL",
    "refresh_data": false,
    "account_equity": 10000
  },
  "ai_mode": "OFF"
}
```

```powershell
$body=@{request=@{symbol="BTCUSDT";strategy_style="SWING";market_type="PERPETUAL";refresh_data=$false;account_equity=10000};ai_mode="OFF"} | ConvertTo-Json -Depth 5; Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/analysis" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 180 | ConvertTo-Json -Depth 14
```

**Response**: `recommendation` is the unmodified engine object; `packet` has tagged facts, unknowns, and a SHA-256 snapshot fingerprint; `ai_review` has an explicit review status and only accepted fact IDs, or a safe failure code. The AI field cannot upgrade `WATCH` to `ACTIONABLE`.

## Limitations and next steps

- The first packet is built from a **selected RecommendationResult**, not an exhaustive market-wide independent S/R map. No candidate means no candidate-based zones. A future read-only structure projection can expose additional source facts without modifying trading decisions.
- No confidence reweighting, probability estimation, entry/stop/target changes, planner rework, strategy dispatch changes, or live order execution is included.
- `SR_ZONE_WEAK` remains a legacy scorer tag; the packet separately marks missing source grade as `UNRATED`. It is not retrospectively graded as weak or strong.
- AI prose is not fact-checked beyond structurally validated references; UI must label it as an unverified review. Hallucination risk remains.
- Different as-of times or market updates can change results; the Dashboard rejects a visibly mismatched recommendation/candidate/closed-bar snapshot before displaying supplemental facts.
- Shadow is not a performance claim. Before allowing AI to influence any trade decision, define zone-grouped, time-purged historical comparisons against the deterministic baseline.
- API calls create a fresh engine result. Do not issue a second order because a user requested evidence; this endpoint is **read-only**.
- No changes are made to Strategy A v35, Strategy B, or existing unified Swing scoring thresholds.
