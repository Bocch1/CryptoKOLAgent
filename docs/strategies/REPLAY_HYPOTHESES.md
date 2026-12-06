# Mechanism-led replay hypotheses

The existing local strategies are the controls. These variants are registered with separate IDs and share the same cost models, account limits, candle clock and paper execution rules.

| Variant | Hypothesis | Rule fixed before comparison |
| --- | --- | --- |
| `quant_event_retest` | An accepted breakout can offer a better fill when the broken daily level is revisited. | Rest a limit at the original broken level during the accepted episode. Invalidate at the original protective wick or at the end of the episode. Remove the resting entry when a confirmed pivot establishes extension beyond the broken level. Keep the existing failed-breakout rule. |
| `smart_money_sentiment` | Market fear during an uptrend sweep, or greed during a downtrend sweep, can give context for a structure-confirmed pullback. | At the sweep close, require the previously published Alternative.me Fear or Extreme Fear band for longs and Greed or Extreme Greed for shorts. Retain the original retest, stop and target mechanics. |
| `adaptive_grid_reclaim` | A recovered penetration of a rung offers evidence of price rejection within a confirmed range. The midpoint is the range equilibrium. | In an already active range, require a closed wick breach and reclaim of an existing rung, then rest a limit on that rung for the following bar. Use the range midpoint as the target and preserve the wick boundary as the stop. |

## Comparison protocol

- Use the fixed 2021–2023 and 2024-onward historical windows for Quant and Grid. Each window begins with the same virtual capital and uses earlier candles for warmup. The later window has been inspected in previous project work.
- Compare Smart Money over the common date coverage of market data and sentiment. The `smart_money_context` control adds evidence to each trade while retaining the original entry, stop and target rules. The covered sample and independent event counts qualify the interpretation. Report control outcomes by sentiment at the 4H sweep.
- Compare the base and doubled-cost scenarios without changing parameters between runs. Report completed trades, distinct events, realized profit factor and net R, marked total return and 4H marked drawdown.
- Preserve baseline scope. The variants operate on closed 4H decisions, confirmed structure and local BTCUSDT perpetual history. Funding remains a modeled adverse cost.

Run `python scripts/evaluate_replay_hypotheses.py --out var/reports/replay-hypotheses.json` with `src` on the Python module path. The output includes the exact window boundaries and input fingerprints.

## Sentiment availability

Place the Alternative.me BTC Fear & Greed JSON response in `data/rawdata/BTC_FEAR_GREED.json`. A reading dated day D becomes eligible at the start of day D+1 in UTC. A missing provider day remains unavailable. Each sentiment-conditioned trade records the selected score, provider classification and effective time. The report records the source, digest, timestamp precision and coverage. Source and endpoint documentation are published by [Alternative.me](https://alternative.me/crypto/fear-and-greed-index/#api).
