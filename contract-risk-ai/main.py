"""FastAPI application entrypoint for Contract Risk AI.

Run from ``contract-risk-ai/``:
    uvicorn main:app --reload --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from config.settings import get_settings
from database.connection import init_db
from utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema, directories, and warm ML/RAG singletons on startup."""
    from api.dependencies import warmup_services

    settings = get_settings()
    settings.ensure_directories()
    init_db()
    warmup_services()
    logger.info("%s v%s initialized (env=%s)", settings.app_name, settings.app_version, settings.app_env)
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Intelligent Contract Analysis & Risk Detection System combining "
            "PDF extraction, NLP segmentation, scikit-learn classification, "
            "FAISS RAG retrieval, and Gemini explanations."
        ),
        lifespan=lifespan,
    )

    origins = [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["http://localhost:8501"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
