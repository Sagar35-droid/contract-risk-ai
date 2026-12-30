"""Repository helpers for persisting, listing, retrieving, and deleting analyses."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session, joinedload

from config.settings import get_settings
from database.models import AnalysisRecord, ClauseResultRecord, ContractRecord


def create_contract_record(
    db: Session,
    *,
    contract_id: str,
    filename: str,
    sha256_hash: str,
    page_count: int,
    char_count: int,
    word_count: int,
) -> ContractRecord:
    """Persist metadata for an uploaded PDF contract."""
    record = ContractRecord(
        id=contract_id,
        filename=filename,
        sha256_hash=sha256_hash,
        page_count=page_count,
        char_count=char_count,
        word_count=word_count,
    )
    db.add(record)
    db.commit()
    return record


def get_contract_by_id(db: Session, contract_id: str) -> ContractRecord | None:
    """Fetch contract metadata by identifier."""
    return db.get(ContractRecord, contract_id)


def save_analysis(
    db: Session,
    analysis_payload: dict[str, Any],
    report_paths: dict[str, str | None],
) -> AnalysisRecord:
    """Persist an analysis summary and batch-insert all clause results in one commit."""
    settings = get_settings()
    dist = analysis_payload["risk_distribution"]
    analysis_id = analysis_payload["analysis_id"]
    store_text = settings.store_clause_text
    raw_score = analysis_payload.get("overall_risk_score")
    status_val = str(analysis_payload.get("status") or "LEGACY_UNVERIFIED")
    stored_extracted_text = (
        str(analysis_payload.get("extracted_text") or "")
        if store_text
        else ""
    )
    record = AnalysisRecord(
        id=analysis_id,
        contract_id=analysis_payload["contract_id"],
        document_type=str(analysis_payload.get("document_type") or "UNVERIFIED"),
        document_confidence=float(analysis_payload.get("document_confidence", 0.0)),
        analysis_status=status_val,
        document_explanation=str(analysis_payload.get("document_explanation", "")),
        detection_signals_json=json.dumps(analysis_payload.get("detection_signals") or {}),
        extracted_text=stored_extracted_text,
        overall_risk_score=float(raw_score) if raw_score is not None else None,
        overall_risk_level=str(analysis_payload["overall_risk_level"]),
        total_clauses=int(analysis_payload["total_clauses"]),
        high_count=int(dist.get("HIGH", 0)),
        medium_count=int(dist.get("MEDIUM", 0)),
        low_count=int(dist.get("LOW", 0)),
        model_name=str(analysis_payload["model_name"]),
        rag_backend=str(analysis_payload["rag_backend"]),
        gemini_enabled=bool(analysis_payload["gemini_enabled"]),
        report_json_path=report_paths.get("json_path"),
        report_md_path=report_paths.get("markdown_path"),
        report_pdf_path=report_paths.get("pdf_path"),
    )
    db.add(record)

    store_text = settings.store_clause_text
    clause_rows = [
        ClauseResultRecord(
            analysis_id=analysis_id,
            clause_number=str(clause["clause_number"]),
            heading=str(clause["heading"]),
            category=str(clause["category"]),
            clause_text=str(clause["clause_text"]) if store_text else "[Text storage disabled by configuration]",
            risk_level=str(clause["risk_level"]),
            confidence=float(clause["confidence"]),
            is_ambiguous=bool(clause.get("is_ambiguous", False)),
            oov_ratio=float(clause.get("oov_ratio", 0.0)),
            prediction_note=str(clause.get("prediction_note", "")),
            probabilities_json=json.dumps(clause["probabilities"]),
            signal_terms_json=json.dumps(clause["signal_terms"]),
            risk_explanation=str(clause["risk_explanation"]),
            potential_risk_reason=str(clause["potential_risk_reason"]),
            suggested_improvement=str(clause["suggested_improvement"]),
            retrieved_references_json=json.dumps(clause["retrieved_references"]),
            cited_reference_ids_json=json.dumps(clause["cited_reference_ids"]),
            caution_note=str(clause["caution_note"]),
            gemini_used=bool(clause["gemini_used"]),
        )
        for clause in analysis_payload["clauses"]
    ]
    db.add_all(clause_rows)
    db.commit()
    return record


def update_report_pdf_path(db: Session, analysis_id: str, pdf_path: str) -> None:
    """Record lazily generated PDF path so subsequent downloads reuse the cached file."""
    record = db.get(AnalysisRecord, analysis_id)
    if record is None:
        return
    record.report_pdf_path = pdf_path
    db.commit()


def get_analysis_dict(db: Session, analysis_id: str) -> dict[str, Any] | None:
    """Load a stored analysis with eager-loaded contract and clauses in one query pattern."""
    stmt = (
        select(AnalysisRecord)
        .options(
            joinedload(AnalysisRecord.contract),
            joinedload(AnalysisRecord.clauses),
        )
        .where(AnalysisRecord.id == analysis_id)
    )
    record = db.execute(stmt).unique().scalar_one_or_none()
    if record is None:
        return None

    clauses = [
        {
            "clause_number": c.clause_number,
            "heading": c.heading,
            "category": c.category,
            "clause_text": c.clause_text,
            "risk_level": c.risk_level,
            "confidence": c.confidence,
            "is_ambiguous": c.is_ambiguous,
            "oov_ratio": c.oov_ratio,
            "prediction_note": c.prediction_note,
            "review_status": (
                "INSUFFICIENT_TEXT"
                if c.risk_level == "UNKNOWN"
                else ("NEEDS_REVIEW" if c.is_ambiguous else "OK")
            ),
            "requires_manual_review": bool(c.risk_level == "UNKNOWN" or c.is_ambiguous),
            "probabilities": json.loads(c.probabilities_json),
            "signal_terms": json.loads(c.signal_terms_json),
            "risk_explanation": c.risk_explanation,
            "potential_risk_reason": c.potential_risk_reason,
            "suggested_improvement": c.suggested_improvement,
            "retrieved_references": json.loads(c.retrieved_references_json),
            "cited_reference_ids": json.loads(c.cited_reference_ids_json),
            "caution_note": c.caution_note,
            "gemini_used": c.gemini_used,
        }
        for c in record.clauses
    ]
    unknown_count = sum(1 for c in record.clauses if c.risk_level == "UNKNOWN")
    risk_distribution = {
        "HIGH": record.high_count,
        "MEDIUM": record.medium_count,
        "LOW": record.low_count,
    }
    if unknown_count:
        risk_distribution["UNKNOWN"] = unknown_count

    try:
        detection_signals = json.loads(record.detection_signals_json or "{}")
    except (ValueError, TypeError):
        detection_signals = {}
    is_non_contract = record.analysis_status == "NOT_A_CONTRACT" or record.overall_risk_level == "NOT_APPLICABLE"

    return {
        "analysis_id": record.id,
        "contract_id": record.contract_id,
        "filename": record.contract.filename if record.contract else "contract.pdf",
        "created_at": record.created_at.isoformat(),
        "document_type": record.document_type or "UNVERIFIED",
        "document_confidence": float(record.document_confidence or 0.0),
        "status": record.analysis_status or "LEGACY_UNVERIFIED",
        "document_explanation": record.document_explanation or "",
        "detection_signals": detection_signals if isinstance(detection_signals, dict) else {},
        "extracted_text": record.extracted_text or None,
        "overall_risk_score": None if is_non_contract else record.overall_risk_score,
        "overall_risk_level": "NOT_APPLICABLE" if is_non_contract else record.overall_risk_level,
        "total_clauses": record.total_clauses,
        "risk_distribution": {} if is_non_contract else risk_distribution,
        "model_name": record.model_name,
        "rag_backend": record.rag_backend,
        "gemini_enabled": record.gemini_enabled,
        "report_paths": {
            "json_path": record.report_json_path,
            "markdown_path": record.report_md_path,
            "pdf_path": record.report_pdf_path,
        },
        "clauses": clauses,
        "disclaimer": (
            "Educational risk-screening output only. Not legal advice and not a "
            "replacement for review by a qualified attorney."
        ),
    }


def list_analyses(
    db: Session,
    *,
    limit: int = 25,
    offset: int = 0,
    risk_level: str | None = None,
) -> list[dict[str, Any]]:
    """List analysis history summaries ordered newest first (single JOIN, zero N+1)."""
    stmt = (
        select(AnalysisRecord)
        .options(joinedload(AnalysisRecord.contract))
        .order_by(desc(AnalysisRecord.created_at))
    )
    if risk_level:
        stmt = stmt.where(AnalysisRecord.overall_risk_level == risk_level.upper())
    stmt = stmt.limit(max(1, min(limit, 100))).offset(max(0, offset))
    rows = db.execute(stmt).scalars().all()

    return [
        {
            "analysis_id": row.id,
            "contract_id": row.contract_id,
            "filename": row.contract.filename if row.contract else "contract.pdf",
            "created_at": row.created_at.isoformat(),
            "document_type": row.document_type or "UNVERIFIED",
            "document_confidence": float(row.document_confidence or 0.0),
            "status": row.analysis_status or "LEGACY_UNVERIFIED",
            "overall_risk_score": (
                None
                if (row.analysis_status == "NOT_A_CONTRACT" or row.overall_risk_level == "NOT_APPLICABLE")
                else row.overall_risk_score
            ),
            "overall_risk_level": row.overall_risk_level,
            "total_clauses": row.total_clauses,
            "risk_distribution": (
                {}
                if (row.analysis_status == "NOT_A_CONTRACT" or row.overall_risk_level == "NOT_APPLICABLE")
                else {
                    "HIGH": row.high_count,
                    "MEDIUM": row.medium_count,
                    "LOW": row.low_count,
                }
            ),
            "model_name": row.model_name,
            "rag_backend": row.rag_backend,
            "gemini_enabled": row.gemini_enabled,
        }
        for row in rows
    ]


def delete_analysis(db: Session, analysis_id: str, remove_reports: bool = True) -> bool:
    """Delete an analysis, its clause results, optional report files, and orphaned contract."""
    record = db.get(AnalysisRecord, analysis_id)
    if record is None:
        return False

    settings = get_settings()
    report_files = [record.report_json_path, record.report_md_path, record.report_pdf_path]
    contract_id = record.contract_id

    db.delete(record)
    db.commit()

    contract = db.get(ContractRecord, contract_id)
    if contract is not None and len(contract.analyses) == 0:
        db.delete(contract)
        db.commit()

    if remove_reports:
        reports_root = settings.reports_dir.resolve()
        for raw_path in report_files:
            if not raw_path:
                continue
            try:
                candidate = Path(raw_path).resolve()
                if candidate.is_file() and candidate.is_relative_to(reports_root):
                    candidate.unlink()
            except OSError:
                pass

    return True
