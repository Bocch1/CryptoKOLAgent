"""Deployable research application."""
import os
from pathlib import Path

from fastapi import FastAPI

from cryptokolagent.application.research_service import research_paths
from cryptokolagent.infrastructure.research_jobs import ResearchJobs
from cryptokolagent.interfaces.research_web.routes import install_research_routes


def create_app(database: Path | None = None, *, data_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="CryptoKOLAgent Research", version="1.0.0")

    @app.get("/health", tags=["system"])
    def health():
        return {"status": "ok"}

    if database is None:
        _, database = research_paths()
    if data_dir is None and "CKA_DATA_DIR" in os.environ:
        data_dir = research_paths()[0]
    jobs = ResearchJobs(database)
    jobs.initialize()
    install_research_routes(app, jobs, data_dir=data_dir)
    return app
