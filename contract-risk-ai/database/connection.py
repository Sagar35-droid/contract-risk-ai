"""SQLAlchemy engine and session management for SQLite."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from config.settings import get_settings


class Base(DeclarativeBase):
    """Base declarative class for all ORM models."""


settings = get_settings()
connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args, future=True)


@event.listens_for(Engine, "connect")
def _enable_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    """Enforce foreign keys and enable WAL mode for faster concurrent SQLite I/O."""
    if settings.database_url.startswith("sqlite"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.close()


SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db() -> None:
    """Create database tables if they do not exist and apply safe SQLite column additions."""
    from database import models  # noqa: F401 - register ORM metadata

    Base.metadata.create_all(bind=engine)
    if settings.database_url.startswith("sqlite"):
        _ensure_sqlite_analysis_columns()


def _ensure_sqlite_analysis_columns() -> None:
    """Safely add document-validation columns to pre-existing SQLite databases.

    Historical rows created before document-type validation existed are marked
    ``UNVERIFIED`` / ``LEGACY_UNVERIFIED`` so they are never silently relabeled
    as newly verified contracts.
    """
    required_columns = {
        "document_type": "VARCHAR(32) NOT NULL DEFAULT 'UNVERIFIED'",
        "document_confidence": "FLOAT NOT NULL DEFAULT 0.0",
        "analysis_status": "VARCHAR(32) NOT NULL DEFAULT 'LEGACY_UNVERIFIED'",
        "document_explanation": "TEXT NOT NULL DEFAULT 'Legacy record created before document-type validation was enabled.'",
        "detection_signals_json": "TEXT NOT NULL DEFAULT '{}'",
        "extracted_text": "TEXT NOT NULL DEFAULT ''",
    }
    with engine.begin() as conn:
        existing = {
            row[1]
            for row in conn.exec_driver_sql("PRAGMA table_info(analyses)").fetchall()
        }
        for col_name, col_ddl in required_columns.items():
            if col_name not in existing:
                conn.exec_driver_sql(f"ALTER TABLE analyses ADD COLUMN {col_name} {col_ddl}")


def get_db() -> Generator[Session, None, None]:
    """Yield a database session per request and always close it cleanly."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
