"""SQLAlchemy ORM models for contract metadata and risk analysis history.

Sensitive raw PDF binaries are intentionally NOT stored in the database.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.connection import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ContractRecord(Base):
    """Uploaded contract metadata (without raw PDF binary storage)."""

    __tablename__ = "contracts"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    char_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    word_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    analyses: Mapped[list[AnalysisRecord]] = relationship(
        back_populates="contract",
        cascade="all, delete-orphan",
    )


class AnalysisRecord(Base):
    """Completed risk screening summary for an uploaded contract."""

    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    contract_id: Mapped[str] = mapped_column(ForeignKey("contracts.id", ondelete="CASCADE"), nullable=False, index=True)
    document_type: Mapped[str] = mapped_column(String(32), nullable=False, default="UNVERIFIED")
    document_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    analysis_status: Mapped[str] = mapped_column(String(32), nullable=False, default="LEGACY_UNVERIFIED")
    document_explanation: Mapped[str] = mapped_column(Text, nullable=False, default="")
    detection_signals_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    extracted_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    overall_risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    overall_risk_level: Mapped[str] = mapped_column(String(32), nullable=False)
    total_clauses: Mapped[int] = mapped_column(Integer, nullable=False)
    high_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    medium_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    low_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    rag_backend: Mapped[str] = mapped_column(String(64), nullable=False)
    gemini_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    report_json_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    report_md_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    report_pdf_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    contract: Mapped[ContractRecord] = relationship(back_populates="analyses")
    clauses: Mapped[list[ClauseResultRecord]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
    )


class ClauseResultRecord(Base):
    """Individual clause risk classification and explanation record."""

    __tablename__ = "clause_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False, index=True)
    clause_number: Mapped[str] = mapped_column(String(32), nullable=False)
    heading: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(128), nullable=False)
    clause_text: Mapped[str] = mapped_column(Text, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(16), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    is_ambiguous: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    oov_ratio: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    prediction_note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    probabilities_json: Mapped[str] = mapped_column(Text, nullable=False)
    signal_terms_json: Mapped[str] = mapped_column(Text, nullable=False)
    risk_explanation: Mapped[str] = mapped_column(Text, nullable=False)
    potential_risk_reason: Mapped[str] = mapped_column(Text, nullable=False)
    suggested_improvement: Mapped[str] = mapped_column(Text, nullable=False)
    retrieved_references_json: Mapped[str] = mapped_column(Text, nullable=False)
    cited_reference_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    caution_note: Mapped[str] = mapped_column(Text, nullable=False)
    gemini_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    analysis: Mapped[AnalysisRecord] = relationship(back_populates="clauses")
