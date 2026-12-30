"""Shared singleton service container with startup warmup for FastAPI."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from config.settings import get_settings
from ml.predict import RiskPredictor
from rag.retriever import ReferenceClauseRetriever
from utils.gemini_client import GeminiExplainer
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class AppServices:
    """Reusable pipeline services shared across API requests."""

    predictor: RiskPredictor
    retriever: ReferenceClauseRetriever
    explainer: GeminiExplainer


@lru_cache(maxsize=1)
def get_services() -> AppServices:
    """Initialize and cache ML, RAG, and Gemini service instances once."""
    retriever = ReferenceClauseRetriever()
    retriever.ensure_ready()
    return AppServices(
        predictor=RiskPredictor(),
        retriever=retriever,
        explainer=GeminiExplainer(),
    )


def warmup_services() -> None:
    """Eagerly preload ML model, FAISS index, and embedder on API startup to eliminate cold-start latency."""
    settings = get_settings()
    services = get_services()
    if services.predictor.exists():
        try:
            services.predictor.load()
        except Exception as exc:
            logger.warning("ML model warmup skipped: %s", exc)
    if settings.rag_warmup_on_startup and services.retriever.backend_mode == "faiss":
        try:
            services.retriever.warmup_embedder()
        except Exception as exc:
            logger.warning("RAG embedder warmup skipped: %s", exc)
    logger.info(
        "Services warmed up | ml_loaded=%s | rag_backend=%s (%d chunks, embedder_loaded=%s) | gemini_configured=%s",
        services.predictor.is_loaded,
        services.retriever.backend_mode,
        services.retriever.chunk_count,
        services.retriever.index_stats().get("embedder_loaded", False),
        services.explainer.is_configured,
    )
