# Strategy A (frozen v35)

Research-only BTCUSDT PERPETUAL 1D PURE/LOOKBACK FLIP, 1H paper execution.
Only strategy A sources are bundled. No live exchange orders.
Core strategy/replay/source stream files have the same bytes as the frozen v35 archive; the standalone registry was trimmed to v34/v35 to remove unrelated dependencies.
Run `cka-research prepare-frozen` from the project root after installing the research dependencies. Run `cka-research run structural_reversal --out var/reports/daily_structure_flip.json` from the same directory.

To run the standalone tests from this runtime directory, set `CKA_DATA_DIR` to the absolute project data directory containing `strategy-a-v35`, then run `python -m unittest tests.test_structure_flip_core tests.test_structure_flip -v`.
Historical research, not proven out-of-sample. LuxAlgo-derived noncommercial CC BY-NC-SA 4.0 source streams; do not use commercially without checking rights.
