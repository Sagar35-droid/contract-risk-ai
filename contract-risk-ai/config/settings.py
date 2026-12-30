"""Centralized configuration settings loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings with safe local defaults."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Contract Risk AI"
    app_version: str = "1.0.0"
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Paths
    base_dir: Path = BASE_DIR
    data_raw_dir: Path = BASE_DIR / "data" / "raw"
    data_processed_dir: Path = BASE_DIR / "data" / "processed"
    models_dir: Path = BASE_DIR / "models"
    reports_dir: Path = BASE_DIR / "reports"
    uploads_dir: Path = BASE_DIR / "data" / "uploads"

    # Dataset & model artifacts
    dataset_path: Path = BASE_DIR / "data" / "raw" / "contract_clauses.csv"
    reference_clauses_path: Path = BASE_DIR / "data" / "raw" / "reference_clauses.json"
    best_model_path: Path = BASE_DIR / "models" / "best_risk_model.joblib"
    best_vectorizer_path: Path = BASE_DIR / "models" / "best_tfidf_vectorizer.joblib"
    model_metrics_path: Path = BASE_DIR / "models" / "model_metrics.json"
    faiss_index_path: Path = BASE_DIR / "models" / "reference_clauses.faiss"
    faiss_metadata_path: Path = BASE_DIR / "models" / "reference_clauses_meta.json"

    # ML & NLP settings
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = Field(default=5, alias="CV_FOLDS")
    max_tfidf_features: int = 3000
    ml_ambiguity_threshold: float = Field(default=0.45, alias="ML_AMBIGUITY_THRESHOLD")
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL_NAME",
    )
    rag_top_k: int = Field(default=3, alias="RAG_TOP_K")

    # Upload & PDF constraints
    max_upload_mb: int = Field(default=10, alias="MAX_UPLOAD_MB")
    max_pdf_pages: int = Field(default=120, alias="MAX_PDF_PAGES")
    max_clauses_per_contract: int = Field(default=60, alias="MAX_CLAUSES_PER_CONTRACT")
    enable_ocr_fallback: bool = Field(default=True, alias="ENABLE_OCR_FALLBACK")
    ocr_render_scale: float = Field(default=1.5, alias="OCR_RENDER_SCALE")
    ocr_max_pages: int = Field(default=25, alias="OCR_MAX_PAGES")
    pdf_cache_size: int = Field(default=16, alias="PDF_CACHE_SIZE")
    min_extracted_chars: int = 40
    min_chars_per_page_ocr_trigger: int = 25

    # RAG & performance tuning
    rag_embed_batch_size: int = Field(default=32, alias="RAG_EMBED_BATCH_SIZE")
    rag_embed_cache_size: int = Field(default=512, alias="RAG_EMBED_CACHE_SIZE")
    rag_warmup_on_startup: bool = Field(default=True, alias="RAG_WARMUP_ON_STARTUP")
    lazy_pdf_report: bool = Field(default=True, alias="LAZY_PDF_REPORT")

    # Database (SQLite by default; no raw PDF binaries stored)
    database_url: str = Field(
        default=f"sqlite:///{(BASE_DIR / 'contract_risk.db').as_posix()}",
        alias="DATABASE_URL",
    )
    store_clause_text: bool = Field(default=True, alias="STORE_CLAUSE_TEXT")

    # Gemini API (loaded strictly from environment; never hardcoded)
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    gemini_timeout_seconds: int = Field(default=30, alias="GEMINI_TIMEOUT_SECONDS")
    gemini_max_retries: int = Field(default=2, alias="GEMINI_MAX_RETRIES")
    gemini_batch_size: int = Field(default=8, alias="GEMINI_BATCH_SIZE")
    gemini_max_concurrency: int = Field(default=3, alias="GEMINI_MAX_CONCURRENCY")
    gemini_cache_size: int = Field(default=256, alias="GEMINI_CACHE_SIZE")

    # API & Frontend
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_base_url: str = Field(default="http://127.0.0.1:8000", alias="API_BASE_URL")
    cors_origins: str = Field(
        default="http://localhost:8501,http://127.0.0.1:8501",
        alias="CORS_ORIGINS",
    )

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not already exist."""
        for directory in (
            self.data_raw_dir,
            self.data_processed_dir,
            self.models_dir,
            self.reports_dir,
            self.uploads_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
