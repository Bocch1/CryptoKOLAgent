# Read-only recommendation dashboard

## Purpose

`web/dashboard.py` exposes an optional web interface at `/dashboard`. It extends the
existing FastAPI application created by `web.api.create_app()`. It does not implement
independent trading decisions, risk calculations, orders, or broker connectivity.

## Start

Run from the repository root after installing dependencies:

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD"
python -m uvicorn "web.dashboard:create_app" --factory --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/dashboard`. The existing `/health`, `/docs`, and
`POST /api/v1/recommendations` routes are preserved.

The Web interface supports Chinese and English. Only the UI is translated;
strategy reason codes, numerical prices, targets and risk decisions are not altered.

## Operational boundaries

- Read-only recommendations. No order entry, broker credentials, or live execution.
- The `refresh_data` toggle is disabled by default. Enable it only when access to
  public market-data sources is intended.
- Signal freshness depends on the underlying RecommendationEngine. The UI never
  upgrades stale, `WATCH`, or `NO_TRADE` results to an actionable signal.
- Data provider fixture tests are **not** evidence of live connectivity or of
  all-cases provider equivalence.
- Do not expose this research interface to the public Internet without separately
  designing authentication, rate limiting, access controls, and deployment security.
- Strategy A is frozen. Strategy B remains research/shadow until independently validated.
