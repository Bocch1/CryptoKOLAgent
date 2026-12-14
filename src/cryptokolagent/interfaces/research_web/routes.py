"""Local strategy dashboard, replay jobs and closed-candle observations."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Annotated, Literal, get_args
from urllib.parse import urlsplit

from fastapi import Header, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import FileResponse

from cryptokolagent.agent.replay_evidence import build_replay_evidence
from cryptokolagent.application.workspace_ai import WorkspaceAISettings, workspace_ai
from cryptokolagent.application.decision_digest import legacy_actions
from cryptokolagent.application.live_observation import inspect_available_market, sentiment_status
from cryptokolagent.application.market_refresh import RefreshRejected, refresh_market_cache
from cryptokolagent.application.market_workspace import (
    CHART_TIMEFRAMES, MARKETS, WorkspaceSymbol, market_chart, workspace_recommendations, workspace_strategies,
)
from cryptokolagent.application.research_service import (
    FROZEN_STRATEGY, REPLAY_STRATEGY_IDS, replay_input_filenames, replay_runtime_key, research_paths,
    strategy_catalog, supports_replay,
)
from cryptokolagent.infrastructure.replay_inputs import capture_inputs
from cryptokolagent.infrastructure.research_jobs import IdempotencyConflict, QueueFull, ResearchJobs
from cryptokolagent.locale import app_language
from cryptokolagent.market_data.fear_greed import refresh_live_fear_greed
from cryptokolagent.market_data.frozen_strategy_inputs import FROZEN_FILENAMES, FROZEN_SUBDIR
from cryptokolagent.market_data.replay_source import latest_closed_at
from cryptokolagent.market_data.settings import MarketDataSettings
from cryptokolagent.strategies.replay_registry import STRATEGIES

TEMPLATE = Path(__file__).with_name("research.html")
TRANSLATED_TEXT = re.compile(r"\[\[([^\[\]|]+)\|([^\[\]|]+)\]\]")
NO_STORE = {"Cache-Control": "no-store"}
CHART_LIMIT = 120


class ReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategy: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")
    scenario: Literal["base", "stress"] = "base"


def require_same_origin(request: Request, detail: str) -> None:
    origin = request.headers.get("origin")
    if origin and (urlsplit(origin).scheme, urlsplit(origin).netloc) != (
        request.url.scheme, request.headers.get("host", ""),
    ):
        raise HTTPException(403, detail)


def install_research_routes(app, jobs: ResearchJobs | None = None, *, data_dir: Path | None = None) -> None:
    if jobs is None:
        _, database = research_paths()
        jobs = ResearchJobs(database)
        jobs.initialize()

    language = app_language()
    market_buttons = "".join(
        f'<button type="button" data-symbol="{pair}" aria-pressed="{str(index == 0).lower()}">{pair[:-4]}</button>'
        for index, pair in enumerate(get_args(WorkspaceSymbol))
    )

    @app.get("/research", include_in_schema=False)
    def research_dashboard():
        template = TEMPLATE.read_text(encoding="utf-8").replace("{{language}}", language)
        template = template.replace("{{symbols}}", market_buttons)
        page = TRANSLATED_TEXT.sub(lambda match: match[2 if language == "en" else 1], template)
        return HTMLResponse(page, headers={
            "Cache-Control": "no-store",
            "Content-Language": language,
            "Content-Security-Policy": "default-src 'none'; style-src 'self'; script-src 'self'; "
                                       "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'",
            "X-Content-Type-Options": "nosniff",
        })

    @app.get("/research/app.js", include_in_schema=False)
    def research_script():
        return FileResponse(TEMPLATE.with_name("research.js"), media_type="text/javascript")

    @app.get("/research/style.css", include_in_schema=False)
    def research_style():
        return FileResponse(TEMPLATE.with_name("research.css"), media_type="text/css")

    @app.get("/api/v1/research/strategies", tags=["research"])
    def get_strategies():
        return {"strategies": strategy_catalog()}

    inputs_dir = data_dir if data_dir is not None else research_paths()[0]

    def read_sentiment(settings: MarketDataSettings, now: datetime, *, refresh: bool) -> dict:
        cache_dir = Path(settings.CKA_LIVE_CACHE_DIR)
        diagnostic = None
        if refresh and settings.DATA_UPDATE_ENABLED:
            try:
                refresh_live_fear_greed(
                    cache_dir, inputs_dir, latest_closed_at(now, "4h"),
                    timeout=settings.DATA_UPDATE_TIMEOUT_SECONDS, as_of=now,
                )
            except (OSError, ValueError):
                diagnostic = "SENTIMENT_REFRESH_NOT_READY"
        elif refresh:
            diagnostic = "UPDATE_DISABLED"
        return {**sentiment_status(cache_dir, inputs_dir, now), "diagnostic": diagnostic}

    @app.get("/api/v1/research/sentiment", tags=["research"])
    def get_sentiment():
        return JSONResponse(jsonable_encoder(read_sentiment(MarketDataSettings(), datetime.now(timezone.utc),
                                                           refresh=False)), headers=NO_STORE)

    @app.post("/api/v1/research/sentiment/refresh", tags=["research"])
    def refresh_sentiment(request: Request):
        require_same_origin(request, "Cross-origin sentiment refresh requests are disabled")
        return JSONResponse(jsonable_encoder(read_sentiment(MarketDataSettings(), datetime.now(timezone.utc),
                                                           refresh=True)), headers=NO_STORE)

    def refresh_candles(
        market: str, frames: tuple[str, ...], settings: MarketDataSettings, now: datetime,
        *, symbol: WorkspaceSymbol = "BTCUSDT",
    ) -> dict:
        seed_dir = inputs_dir
        if symbol == "BTCUSDT" and market == "PERPETUAL" and "1h" in frames:
            saved = inputs_dir / "saved-market"
            if all((saved / f"BTC_USDT_PERPETUAL_{frame}.csv").is_file() for frame in frames):
                seed_dir = saved
            elif not (inputs_dir / "BTC_USDT_PERPETUAL_1h.csv").is_file():
                baseline = inputs_dir / FROZEN_SUBDIR
                if all((baseline / name).is_file() for name in FROZEN_FILENAMES):
                    seed_dir = baseline
        try:
            return refresh_market_cache(
                symbol, market, "SWING", runtime=settings,
                cache_dir=Path(settings.CKA_LIVE_CACHE_DIR), seed_dir=seed_dir, as_of=now, timeframes=frames,
            )
        except RefreshRejected as exc:
            return {"status": "NOT_READY", "windows": {}, "diagnostic": {
                "code": "MARKET_REFRESH_REJECTED", "message": str(exc),
            }}
        except (OSError, ValueError):
            return {"status": "NOT_READY", "windows": {}, "diagnostic": {
                "code": "MARKET_REFRESH_FAILED", "message": "Market cache could not be refreshed.",
            }}

    def trading_workspace(symbol: WorkspaceSymbol, *, refresh: bool, chart_only: bool = False) -> JSONResponse:
        now = datetime.now(timezone.utc)
        settings = MarketDataSettings()
        cache_dir = Path(settings.CKA_LIVE_CACHE_DIR)
        updates = {}
        if refresh:
            with ThreadPoolExecutor(max_workers=1) as pool:
                sentiment_task = pool.submit(read_sentiment, settings, now, refresh=True)
                for market in MARKETS:
                    frames = (*CHART_TIMEFRAMES, "1h") if symbol == "BTCUSDT" and market == "PERPETUAL" else CHART_TIMEFRAMES
                    updates[market] = refresh_candles(market, frames, settings, now, symbol=symbol)
                sentiment = sentiment_task.result()
        else:
            sentiment = read_sentiment(settings, now, refresh=False)
        charts = {
            market: market_chart(market, cache_dir, inputs_dir, now, limit=CHART_LIMIT, symbol=symbol) for market in MARKETS
        }
        if chart_only:
            return JSONResponse(jsonable_encoder({
                "as_of": now, "symbol": symbol, "markets": charts, "sentiment": sentiment,
            }), headers=NO_STORE)
        try:
            ai_enabled = WorkspaceAISettings().CKA_AI_ANALYST_ENABLED
        except Exception:
            ai_enabled = False
        audit_rows = [] if ai_enabled else None
        recommendation_results, evaluated = workspace_recommendations(
            cache_dir, inputs_dir, jobs.path.parent, now, updates, grouped=True, symbol=symbol,
            audit_rows=audit_rows,
        )
        ai_review = workspace_ai.review(symbol, recommendation_results, audit_rows or [])
        return JSONResponse(jsonable_encoder({
            "as_of": now, "symbol": symbol, "markets": charts, "recommendations": legacy_actions(recommendation_results),
            "recommendation_results": recommendation_results,
            "ai_review": ai_review,
            "evaluated": evaluated, "evaluation_count": len(workspace_strategies(symbol)),
            "refresh": updates, "sentiment": sentiment,
        }), headers=NO_STORE)

    @app.get("/api/v1/research/workspace", tags=["research"])
    def get_workspace(symbol: WorkspaceSymbol = "BTCUSDT"):
        return trading_workspace(symbol, refresh=False)

    @app.get("/api/v1/research/workspace/chart", tags=["research"])
    def get_workspace_chart(symbol: WorkspaceSymbol = "BTCUSDT"):
        return trading_workspace(symbol, refresh=False, chart_only=True)

    @app.post("/api/v1/research/workspace/refresh", tags=["research"])
    def refresh_workspace(request: Request, symbol: WorkspaceSymbol = "BTCUSDT"):
        require_same_origin(request, "Cross-origin market refresh requests are disabled")
        return trading_workspace(symbol, refresh=True)

    def observe_strategy(strategy_id: str, *, refresh: bool, chart: bool) -> JSONResponse:
        strategy = STRATEGIES.get(strategy_id)
        frozen = strategy_id == FROZEN_STRATEGY
        if strategy is None and not frozen:
            raise HTTPException(404, "Strategy has no closed-candle observation")
        market = "PERPETUAL" if frozen else strategy.market_type
        frames = ("1h", "1d") if frozen else ("4h", "1d")
        limit = CHART_LIMIT if chart and not frozen else 0
        now = datetime.now(timezone.utc)
        settings = MarketDataSettings()
        cache_dir = Path(settings.CKA_LIVE_CACHE_DIR)
        sentiment = read_sentiment(settings, now, refresh=refresh)

        refresh_report = refresh_candles(market, frames, settings, now) if refresh else None

        observation, source = inspect_available_market(
            strategy_id, cache_dir, inputs_dir, jobs.path.parent, now, chart_limit=limit,
        )
        sync_failed = refresh_report is not None and refresh_report["status"] != "READY"
        cutoff = observation.decision_at
        data_status = "UNAVAILABLE"
        if cutoff is not None:
            current = source == "LIVE_CACHE" and cutoff == observation.expected_closes[frames[0]] and not sync_failed
            data_status = "CURRENT" if current else "CACHED"

        payload = {
            "mode": "SHADOW", "market_type": market, "status": observation.status,
            **asdict(observation), "refresh": refresh_report, "sentiment": sentiment,
            "data_status": data_status, "decision_source": source if cutoff is not None else None,
            "chart_source": source if observation.chart else None,
        }
        if frozen and chart:
            chart_frames = market_chart(market, cache_dir, inputs_dir, now, limit=CHART_LIMIT)["frames"]
            payload.update(
                chart={frame: data["candles"] for frame, data in chart_frames.items()},
                chart_source=chart_frames["4h"]["source"] or chart_frames["1d"]["source"],
                chart_closes={frame: data["observed_close"] for frame, data in chart_frames.items()},
            )
        return JSONResponse(jsonable_encoder(payload), headers=NO_STORE)

    @app.get("/api/v1/research/observations/{strategy_id}", tags=["research"])
    def get_observation(strategy_id: str, chart: bool = False):
        return observe_strategy(strategy_id, refresh=False, chart=chart)

    @app.post("/api/v1/research/observations/{strategy_id}/refresh", tags=["research"])
    def refresh_observation(strategy_id: str, request: Request, chart: bool = False):
        require_same_origin(request, "Cross-origin market refresh requests are disabled")
        return observe_strategy(strategy_id, refresh=True, chart=chart)

    @app.get("/api/v1/research/ready", tags=["research"], responses={503: {"description": "Worker offline"}})
    def readiness():
        online = jobs.worker_seen_recently()
        return JSONResponse({"worker_online": online}, status_code=200 if online else 503)

    @app.get("/api/v1/research/replays", tags=["research"])
    def recent_replays(limit: Annotated[int, Query(ge=1, le=50)] = 15):
        return JSONResponse({"replays": jobs.recent(limit, strategy_ids=REPLAY_STRATEGY_IDS)},
                            headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/research/replays", status_code=202, tags=["research"])
    def submit(
        body: ReplayRequest,
        request: Request,
        idempotency_key: Annotated[str | None, Header(min_length=1, max_length=96)] = None,
    ):
        require_same_origin(request, "Cross-origin replay requests are disabled")
        if not supports_replay(body.strategy, body.scenario):
            raise HTTPException(422, "Strategy or cost scenario unavailable")
        filenames = replay_input_filenames(body.strategy)

        def pin_inputs() -> str:
            return capture_inputs(jobs.path.parent / "replay-inputs", data_dir, filenames)

        try:
            job_id = jobs.enqueue(
                body.strategy, body.scenario, idempotency_key, runtime_key=replay_runtime_key(body.strategy),
                capture_inputs=pin_inputs if data_dir is not None and filenames else None,
            )
        except IdempotencyConflict:
            raise HTTPException(409, "Idempotency key already used for another replay") from None
        except QueueFull:
            raise HTTPException(429, "Replay queue is full") from None
        except (OSError, ValueError):
            raise HTTPException(503, "Replay inputs could not be captured") from None
        return JSONResponse({"id": job_id}, status_code=202, headers={
            "Location": f"/api/v1/research/replays/{job_id}", "Cache-Control": "no-store",
        })

    @app.get("/api/v1/research/replays/{job_id}", tags=["research"])
    def get_replay(job_id: str):
        row = jobs.get(job_id)
        if row is None:
            raise HTTPException(404, "Replay not found")
        return JSONResponse(row, headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/research/replays/{job_id}/evidence", tags=["research"],
             operation_id="inspect_replay_evidence")
    def get_evidence(job_id: str):
        row = jobs.get(job_id)
        if row is None:
            raise HTTPException(404, "Replay not found")
        if row["status"] != "succeeded":
            raise HTTPException(409, "Replay result is unavailable")
        return JSONResponse(build_replay_evidence(job_id, row["result"]), headers={"Cache-Control": "no-store"})
