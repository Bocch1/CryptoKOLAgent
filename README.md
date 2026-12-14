# CryptoKOLAgent

**A local crypto research dashboard for closed-candle market observation and reproducible BTC paper backtests.**

Follow BTCUSDT, ETHUSDT, and SOLUSDT across spot and perpetual markets. Inspect trade plans with the evidence available at each candle close, then replay the four frozen BTCUSDT strategies and export the execution ledgers.

[Windows setup](#install-and-run-on-windows) · [Demo data](#try-the-installed-project-with-demo-data) · [Docker setup](#deploy-on-one-private-host) · [Backtest results](#historical-backtest-results) · [Verification](#verification) · [Architecture](docs/architecture/RESEARCH_PLATFORM.md)

> **Research and education only.** Trade plans are informational. Market data can be delayed or incomplete, and backtests use simulated fills, fees, and funding. Real execution and results can differ.

## What you can do

- **Observe markets.** Switch between trading pairs and markets, inspect historical candles, and refresh live data. The dashboard displays data timestamps and can fall back to cached candles when a refresh fails.
- **Inspect trade plans.** Review proposed entries, invalidation levels, and the strategy evidence behind a signal. The workspace displays plans only for strategies that qualify at the selected cutoff.
- **Replay BTC strategies.** Run cost-aware paper backtests, compare profit factor and drawdown, and download the trade-by-trade JSON ledger.
- **Run locally.** The Windows launcher starts the dashboard, FastAPI service, and replay worker in English or Simplified Chinese. The research workspace does not place exchange orders.

## Strategy coverage

| Strategy | Market | Mechanism | Status |
| --- | --- | --- | --- |
| Structural Reversal | Perpetual | Strategy A v35 with daily zones and hourly execution | Frozen paper strategy |
| Quantitative Event-Driven | Perpetual | 20-day range breakout, structural trailing and daily-aligned failed-breakout reversals | Frozen paper strategy |
| Multi-Scale Smart Money | Perpetual | Daily bias, 4H sweep in matching Fear & Greed conditions, then structure shift and passive retest | Frozen paper strategy |
| Dow Wave | Spot | Accumulate BTC on confirmed 4H B-leg reclaims after fearful pullbacks in a daily uptrend | Frozen long-only paper strategy |

See the [research architecture and strategy contracts](docs/architecture/RESEARCH_PLATFORM.md).

## Historical backtest results

BTCUSDT data covers 2020-01-01 through the latest saved candle for each market. Dates below are UTC and include the full end day. Each strategy starts with a separate simulated account. Structural Reversal uses 2020 as warm-up before enabling entries on 2021-01-01.

### Perpetual strategies

| Strategy | Start (UTC) | End (UTC) | Closed trades | Win rate | Net R | Max drawdown | Profit factor |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Structural Reversal v35 | 2021-01-01 | 2026-12-04 | 26 | 73.08% | +23.11 R | 2.04% | 4.24 |
| Quantitative Event-Driven | 2020-01-01 | 2026-12-04 | 171 | 34.50% | +96.59 R | 17.56% | 1.87 |
| Multi-Scale Smart Money | 2020-01-01 | 2026-12-04 | 34 | 52.94% | +2.21 R | 11.31% | 1.25 |

Profit factor divides positive closed-trade P&L by the absolute value of negative closed-trade P&L. Net R sums results in units of initial trade risk. Max drawdown measures peak-to-trough marked equity at execution-bar closes. The perpetual results use their existing base execution assumptions. Smart Money's PF of 1.25 was below the 1.50 review threshold.

### Dow Wave spot accumulation

| Strategy | Start (UTC) | End (UTC) | Purchases | BTC held at end | Gross account return | Max drawdown | Buy-and-hold return |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dow Wave | 2020-01-01 | 2026-12-05 | 11 | 0.382003 | +95.94% | 62.49% | +498.71% |

Dow Wave starts with 10,000 USDT in cash. After each distinct confirmed 4H reclaim, it spends 10% of remaining cash at the next observed open with volume, provided the open is above the C-wave low. Purchased BTC stays invested through the final close. Ending equity includes unspent cash. The spot figures use gross returns before execution costs. The benchmark invests all starting cash at the first tradable open in the same window and holds it through the final close.

The extended spot dataset joins the historical hourly and quarter-hour candles to checksum-verified Binance Data Vision archives. The replay uses reconciled 15-minute execution and recorded hourly candles as fallback. Spot signals use complete 4H and daily UTC buckets. The Alternative.me snapshot runs through 2026-12-06 UTC with next-day availability.

## Install and run on Windows

Use Python 3.14 with the pinned research environment.

```powershell
git clone https://github.com/Bocch1/CryptoKOLAgent.git
cd CryptoKOLAgent
python -m pip install -r deploy/research.requirements.txt
python -m pip install --no-deps .
./scripts/build_launcher.ps1
./CryptoKOLAgent.exe
```

Choose Simplified Chinese or English in the launcher. It starts the local API and worker, then opens the workspace. The selection also applies to the existing AI explanation prompts. Close the launcher to stop its services. Set `CKA_PYTHON` to a Python executable if the launcher needs a specific environment.

The market workspace supports BTCUSDT, ETHUSDT, and SOLUSDT. Pair changes use independent spot and perpetual candles and rerun the applicable strategies. ETHUSDT and SOLUSDT are research observations. The frozen hourly strategy and historical replay remain BTCUSDT-specific. Sentiment-based policies use the shared BTC Fear & Greed Index. Each trade plan shows the evidence actually used at its decision cutoff.

For terminal startup, keep a worker running in one terminal and launch the API in another. The language defaults to Simplified Chinese. The example starts the API in English.

```powershell
./scripts/run_research.ps1 -Role Worker
./scripts/run_research.ps1 -Role Api -Language en
```

Open [the research dashboard](http://127.0.0.1:8769/research). It shows annual returns, drawdown and recent trades or spot purchases. Each completed replay has a downloadable JSON execution ledger. The legacy recommendations dashboard has its own [startup instructions](docs/operations/READ_ONLY_DASHBOARD.md).

## Try the installed project with demo data

The installable package includes the API, dashboard assets, worker, research strategies and frozen Strategy A runtime. The commands below work from a separate directory after installation. The generated dataset is synthetic. It is identified in the report, evidence endpoint and dashboard.

```powershell
cka-research demo-data --out demo-data
cka-research --data-dir demo-data run quant_event_aligned --out demo-result.json
```

For the browser demo, run the worker and API in two terminals in the same directory. A separate database keeps demo replays together.

```powershell
cka-research --data-dir demo-data --database demo-replays.sqlite3 worker
cka-research --data-dir demo-data --database demo-replays.sqlite3 api
```

Open [Backtests](http://127.0.0.1:8769/research#replay), run the base-cost batch, and open a completed result from **Recent replays**. The demo dataset supports the 4H Quant futures backtest. Structural Reversal and the other strategies need the historical inputs described below.

## Replay and inspect

Prepare the frozen Structural Reversal inputs once after installation.

```powershell
cka-research --data-dir data/rawdata prepare-frozen
```

The command downloads the 64 monthly BTCUSDT USD-M futures archives from January 2020 through April 2025 from Binance Data Vision using the machine's network connection. It verifies the upstream checksums and the archive hashes pinned in the project, then reconstructs the original 1H and 1D CSVs under `data/rawdata/strategy-a-v35`. It publishes them only if both match the frozen CSV hashes. A prepared baseline works offline. Use the same data directory for the API and worker, including when mounting it with Docker Compose.

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD"
python -m cryptokolagent.interfaces.cli.research run quant_event_aligned --scenario base --out var/reports/quant_event_aligned.json
python -m cryptokolagent.interfaces.cli.research run smart_money_sentiment --scenario base --out var/reports/smart_money_sentiment.json
python -m cryptokolagent.interfaces.cli.research run spot_dow_wave_fear --scenario base --out var/reports/spot_dow_wave_accumulation.json
python -m cryptokolagent.interfaces.cli.research run structural_reversal --out var/reports/structural_reversal.json
```

Quant and Smart Money use the 4H and daily `BTC_USDT_PERPETUAL_*.csv` files in `data/rawdata`. Dow Wave uses the separate `btc_1h_data_2018_to_2025.csv` spot cache for hourly execution and derives complete 4H and daily UTC candles for signals. Smart Money and Dow Wave read `BTC_FEAR_GREED.json`, applying each reading from the following UTC day. Strategy A uses the hash-verified frozen inputs and its 1% per-order and 3% aggregate risk settings. Each active replay records SHA-256 digests of the inputs it used.

Quant, Smart Money and Dow Wave schedule decisions after closed 4H candles and use daily observations only after the daily close. Quant and Smart Money size perpetual entries against stop distance and keep gross entry notional at or below equity. Gaps can push realized losses beyond planned risk. The cash-funded Dow Wave replay adds a spot purchase after each eligible signal and marks the combined inventory through the end of the window.

The perpetual reports count trade metrics by completed exits. Dow Wave reports purchase count and marked account return. Perpetual yearly simple returns use initial capital. Spot period returns use the opening equity of each period. Quant, Smart Money and Dow Wave can trade from the first supported execution bar on or after 2020-01-01 UTC. Strategy A uses the dates configured by its embedded runtime.

Run the profit-factor audit against local replay inputs. Set `--updated-cache-dir` to the saved cache containing extended perpetual 4H and daily files. The audit checks both files against the historical prefix.

```powershell
python scripts/evaluate_strategy_acceptance.py --updated-cache-dir data/rawdata/saved-market --out var/reports/frozen-strategy-profit-factor.json
```

The audit records each strategy's execution cutoff. For spot, it uses reconciled 15-minute candles where available and the recorded 1H candle for other hours. The audit command uses the pinned Strategy A baseline for regression checks. The published full-history result runs the same frozen Strategy A runtime against the extended 1H and 1D futures series after validating their candle-for-candle match to the pinned baseline. Dow Wave's published cutoff requires the extended 1H and 15-minute spot inputs.

## Verification

From the repository root, install the runtime and test dependencies, then run the regression suite.

```powershell
python -m pip install -r deploy/research.requirements.txt
python -m pip install pytest httpx
$env:PYTHONPATH = "$PWD\src;$PWD"
python -m pytest -q -rs
```

The clean release checkout passed 319 tests. Four fixture-based tests were skipped because they require optional historical inputs. Separately, all six current strategy and scenario combinations passed with local historical inputs. The verification command checks that each completed execution report matches its published evidence digest.

## API and worker

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | API process liveness |
| `GET /api/v1/research/ready` | Recent worker heartbeat |
| `GET /api/v1/research/strategies` | Catalog with algorithm versions and availability |
| `GET /api/v1/research/workspace/chart` | Cached chart data for the selected pair |
| `GET /api/v1/research/workspace` | Market charts and all available recommendations |
| `POST /api/v1/research/workspace/refresh` | Refresh both markets and recalculate recommendations |
| `GET /api/v1/research/observations/{strategy_id}` | Read the latest closed-bar policy event from the live cache |
| `POST /api/v1/research/observations/{strategy_id}/refresh` | Refresh public market data and inspect the policy at the same UTC cutoff |
| `GET /api/v1/research/sentiment` | Read the latest published index and the index eligible at the latest 4H close |
| `POST /api/v1/research/sentiment/refresh` | Update the Alternative.me snapshot independently |
| `GET /api/v1/research/replays` | Recent jobs with a bounded result count |
| `POST /api/v1/research/replays` | Queue a replay with an optional `Idempotency-Key` |
| `GET /api/v1/research/replays/{id}` | Find job status and the persisted result |
| `GET /api/v1/research/replays/{id}/evidence` | Read bounded, report-hash-bound facts for an analysis agent |

The API and worker share a SQLite WAL database under `var/research`. The worker claims version-pinned jobs transactionally and renews its lease and heartbeat while a replay runs. Expired leases permit up to three attempts. Lease tokens prevent a replaced worker from saving a result. The API captures the replay inputs at submission when `--data-dir` or `CKA_DATA_DIR` is configured. Jobs without a submission snapshot capture inputs on their first worker claim. Retries verify and reuse the captured files under the database's `replay-inputs` directory. Back up that directory together with the replay database.

## Refresh and observe market data

The [live workspace](http://127.0.0.1:8769/research#live) displays cached charts first, then evaluates closed-bar signals for the selected pair. Futures and Spot switch the chart independently of the recommendations. **Refresh market** requests 4H and 1D candles for both markets, as well as BTCUSDT perpetual 1H candles for the frozen hourly strategy. It also checks the Fear & Greed feed. **Auto refresh** repeats this check every minute while the workspace is visible. Existing data remains visible during the refresh.

If an input is delayed, the chart and each recommendation show their own data timestamps. Signals use the latest available price close with matching daily context and eligible sentiment. A Fear & Greed reading first becomes eligible on the next UTC day. The sentiment endpoint also supports an independent refresh.

With a saved Binance snapshot, put its validated market-specific CSVs in the `saved-market` subdirectory of `CKA_DATA_DIR`. The workspace can read those files alongside its live cache and historical data. Docker mounts that directory together with the historical data.

The installed CLI can refresh public, closed Binance candles and run the same shadow observation used in the source tree. The live files use `CKA_LIVE_CACHE_DIR`, defaulting to `var/market_data/live`. A refresh reads matching historical files as seed data and publishes validated candles to the live directory. Existing `observe --cache-dir` invocations can inspect any explicit cache.

```powershell
cka-research refresh BTCUSDT --market-type PERPETUAL
cka-research refresh BTCUSDT --market-type SPOT
cka-research observe quant_event_aligned spot_dow_wave_fear
```

A refresh exits with status 1 if either required timeframe is unavailable or invalid. The JSON response identifies the affected timeframe. A retry requests previously missing candles and checks the full resulting series before publication.

## Build from source

Run `python -m build` from the project directory with the Python `build` package installed. The source archive includes the legacy repository entry points and local launch scripts. The wheel contains the installable research application. Your root `.env`, raw-data cache and run databases are excluded. The frozen runtime retains its license information and checksum manifest. Prepare its market data separately.

## Deploy on one private host

Create `data/rawdata` or set `CKA_DATA_DIR` to an existing local data directory before starting Docker Compose. Docker Compose builds a non-root image and starts the API and worker on the same host. The service port is published on loopback and the host market-data directory is mounted read-only. The `replay_state` volume persists jobs across container replacements. Keep this volume on a local filesystem for SQLite WAL.

```powershell
docker compose config
docker compose up --build -d --wait
docker compose ps
Invoke-RestMethod http://127.0.0.1:8769/api/v1/research/ready
docker compose logs --tail 100 worker
```

If the Docker Hub token request fails while resolving `python:3.14-slim`, you can select the Docker Official Image published on Amazon ECR Public for the current PowerShell session.

```powershell
$env:CKA_PYTHON_BASE_IMAGE = 'public.ecr.aws/docker/library/python:3.14-slim'
docker compose up --build -d --wait
```

Verify replay submission, idempotency, worker execution and the evidence digest over the published loopback port.

```powershell
$result = python ./scripts/verify_research_deployment.py --port 8769 | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Research deployment check failed' }
$result
docker compose restart api worker
python ./scripts/verify_research_deployment.py --port 8769 --job-id $result.job_id --report-sha256 $result.report_sha256
```

Run the complete catalog check to verify the four released strategies across their supported cost scenarios.

```powershell
python ./scripts/verify_research_deployment.py --port 8769 --timeout 80 --all-strategies
```

The state volume also holds the live cache and replay input snapshots. Run the live commands inside the running worker service.

```powershell
docker compose exec worker python -m cryptokolagent.interfaces.cli.research refresh BTCUSDT --market-type PERPETUAL
docker compose exec worker python -m cryptokolagent.interfaces.cli.research observe quant_event_aligned
```

Override the host port with `CKA_RESEARCH_PORT` and the historical market-data directory with `CKA_DATA_DIR`. Keep the same Compose project name when replacing the services. Use SQLite's backup API for an online database backup and retain the referenced `replay-inputs` directory. For placement on a remote private server, use an SSH tunnel or an authenticated HTTPS proxy and review source and market-data redistribution rights.

## Third-party code and market data

The project is published for research and review. Licensing is scoped to the applicable component. The repository currently has no project-wide software license.

- **LuxAlgo.** The market-structure ports adapt © LuxAlgo's [Order Blocks & Breaker Blocks](https://www.tradingview.com/script/piIbWMpY-Order-Blocks-Breaker-Blocks-LuxAlgo/) and [Pure Price Action Order & Breaker Blocks](https://www.tradingview.com/script/5PB593yX-Pure-Price-Action-Order-Breaker-Blocks-LuxAlgo/) Pine indicators into Python. The ports omit display-only behavior and add event handling for closed-candle research. The LuxAlgo-derived portions, including the copies in the frozen Strategy A runtime and the reference ports under `tests/references`, are subject to [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [frozen runtime notes](src/cryptokolagent/strategies/swing/daily_structure_flip/runtime/README.md).
- **Binance.** The workspace uses public Binance candles. The frozen Strategy A data setup downloads and verifies the historical BTCUSDT perpetual baseline. Official historical archives are available through [Binance Data Vision](https://data.binance.vision/) and its [download documentation](https://github.com/binance/binance-public-data). Exchange data remains subject to the applicable provider terms.
- **Alternative.me.** The workspace credits [Alternative.me's Crypto Fear & Greed Index](https://alternative.me/crypto/fear-and-greed-index/#api) next to the sentiment display. The project reads the BTC index as a shared market sentiment indicator.

The synthetic demo data is generated locally. Other historical replays use the inputs described under [Replay and inspect](#replay-and-inspect).

## Optional workspace AI review

With `CKA_AI_ANALYST_ENABLED=true` and the existing `LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL` settings, the live workspace sends one bounded evidence packet per distinct set of active plans to the configured OpenAI-compatible provider. It reviews independent plans and their contextual indicators; it cannot change orders or backtest results. Chart-only requests and scans with no plans make no model call. Model output uses validated fact IDs; prose is an interpretation, not verified truth. Model failure leaves all original plans available. Evidence and plan data are transmitted to the configured provider only when enabled.

For Docker, set these variables in the local `.env` (do not commit keys) and rebuild the API image. For the installed Windows package, install the research dependencies again. AI reviews use a bounded process-local cache; successful reviews expire after one hour, failures after one minute.
