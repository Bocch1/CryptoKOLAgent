# Strategy A v35 - frozen reference specification

## Status

This is a research-only/paper-trading strategy for BTCUSDT USD-M perpetual futures. It is not a live exchange execution module. The 2021 through April 2025 historical results were used during the research process, and must not be presented as independent out-of-sample evidence.

## Strategy architecture

- Independent daily support/resistance role reversal: PURE and LOOKBACK candidate families.
- LOOKBACK uses a volume-participation check: completed signal-day volume must meet or exceed the average of the preceding five completed daily candles.
- PURE retains its v34 behavior.
- The daily signal is eligible only after the candle has closed.
- A shared paper-execution simulation uses actual historical hourly candles with portfolio-level order handling, partial exits and transaction costs.
- Each trade uses a fixed USD 100 initial risk budget. Returns expressed in R are the net realized P&L divided by that initial risk per trade.

## Frozen benchmark

- Completed trades: 17
- Wins: 14
- Win rate: 82.35% (14/17)
- Aggregate net result: +21.338228492361026 R
- Initial simulated equity: USD 10,000
- Final simulated equity: about USD 12,133.82

## Run

```powershell
cka-research prepare-frozen
cka-research run structural_reversal --out var/reports/strategy_a_v35.json
```

## Compatibility

This frozen subtree is installed under `strategies/frozen_a_v35` in the existing repository. It is intentionally not imported into the existing main recommendation engine. The legacy Intraday, Spot, Swing and Web workflows remain in place. The standalone registry is scoped to the v34/v35 A strategies only; the trading/replay code retains its original hashes.

## Licensing

Some market-structure implementations are derived from LuxAlgo material distributed under CC BY-NC-SA 4.0. Confirm commercial-use rights before production deployment.
