"""FastAPI routes for Contract Risk AI."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import PlainTextResponse, Response
from sqlalchemy import text
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from api.dependencies import AppServices, get_services
from api.schemas import (
    AnalysisResponse,
    AnalysisSummaryItem,
    AnalyzeContractRequest,
    DeleteAnalysisResponse,
    HealthResponse,
    ReportResponse,
    RootResponse,
    UploadContractResponse,
)
from config.settings import get_settings
from database.connection import get_db
from database.repository import (
    create_contract_record,
    delete_analysis,
    get_analysis_dict,
    get_contract_by_id,
    list_analyses,
    save_analysis,
    update_report_pdf_path,
)
from ml.evaluate import load_model_metrics
from nlp.clause_segmenter import ContractClause, SegmentationResult, segment_clauses_with_stats
from nlp.document_classifier import DocumentClassification, classify_document_type
from nlp.pdf_extractor import extract_text_from_pdf_bytes, sanitize_filename
from utils.exceptions import (
    EmptyDocumentError,
    ModelNotFoundError,
    PDFExtractionError,
)
from utils.logger import get_logger
from utils.report_generator import (
    generate_pdf_report_bytes,
    render_markdown_report,
    save_analysis_reports,
)

logger = get_logger(__name__)
router = APIRouter()

RISK_WEIGHTS = {"LOW": 15.0, "MEDIUM": 55.0, "HIGH": 95.0}
HEX_ID_RE = re.compile(r"^[a-f0-9]{16}$")

_SEG_CACHE_MAX_SIZE = 32
_SEG_CACHE_LOCK = threading.Lock()
_SEG_BY_HASH_CACHE: OrderedDict[tuple[str, int], SegmentationResult] = OrderedDict()
_SEG_BY_CONTRACT_CACHE: OrderedDict[str, SegmentationResult] = OrderedDict()
_DOC_CLASS_BY_CONTRACT_CACHE: OrderedDict[str, DocumentClassification] = OrderedDict()


def clear_segmentation_cache() -> None:
    """Clear in-memory segmentation and document-type caches (useful for tests/benchmarks)."""
    with _SEG_CACHE_LOCK:
        _SEG_BY_HASH_CACHE.clear()
        _SEG_BY_CONTRACT_CACHE.clear()
        _DOC_CLASS_BY_CONTRACT_CACHE.clear()


def _doc_class_put(contract_id: str, doc_cls: DocumentClassification) -> None:
    with _SEG_CACHE_LOCK:
        _DOC_CLASS_BY_CONTRACT_CACHE[contract_id] = doc_cls
        _DOC_CLASS_BY_CONTRACT_CACHE.move_to_end(contract_id)
        while len(_DOC_CLASS_BY_CONTRACT_CACHE) > _SEG_CACHE_MAX_SIZE:
            _DOC_CLASS_BY_CONTRACT_CACHE.popitem(last=False)


def _doc_class_get(contract_id: str) -> DocumentClassification | None:
    with _SEG_CACHE_LOCK:
        cached = _DOC_CLASS_BY_CONTRACT_CACHE.get(contract_id)
        if cached is None:
            return None
        _DOC_CLASS_BY_CONTRACT_CACHE.move_to_end(contract_id)
        return cached


def _doc_class_pop(contract_id: str) -> None:
    with _SEG_CACHE_LOCK:
        _DOC_CLASS_BY_CONTRACT_CACHE.pop(contract_id, None)


def _seg_hash_get(sha256_hash: str, max_clauses: int) -> SegmentationResult | None:
    if not sha256_hash:
        return None
    key = (sha256_hash, max_clauses)
    with _SEG_CACHE_LOCK:
        cached = _SEG_BY_HASH_CACHE.get(key)
        if cached is None:
            return None
        _SEG_BY_HASH_CACHE.move_to_end(key)
        return cached


def _seg_hash_put(sha256_hash: str, max_clauses: int, seg: SegmentationResult) -> None:
    if not sha256_hash:
        return
    key = (sha256_hash, max_clauses)
    with _SEG_CACHE_LOCK:
        _SEG_BY_HASH_CACHE[key] = seg
        _SEG_BY_HASH_CACHE.move_to_end(key)
        while len(_SEG_BY_HASH_CACHE) > _SEG_CACHE_MAX_SIZE:
            _SEG_BY_HASH_CACHE.popitem(last=False)


def _seg_contract_get(contract_id: str) -> SegmentationResult | None:
    with _SEG_CACHE_LOCK:
        cached = _SEG_BY_CONTRACT_CACHE.get(contract_id)
        if cached is None:
            return None
        _SEG_BY_CONTRACT_CACHE.move_to_end(contract_id)
        return cached


def _seg_contract_put(contract_id: str, seg: SegmentationResult) -> None:
    with _SEG_CACHE_LOCK:
        _SEG_BY_CONTRACT_CACHE[contract_id] = seg
        _SEG_BY_CONTRACT_CACHE.move_to_end(contract_id)
        while len(_SEG_BY_CONTRACT_CACHE) > _SEG_CACHE_MAX_SIZE:
            _SEG_BY_CONTRACT_CACHE.popitem(last=False)


def _seg_contract_pop(contract_id: str) -> None:
    with _SEG_CACHE_LOCK:
        _SEG_BY_CONTRACT_CACHE.pop(contract_id, None)


def _validate_hex_id(value: str, label: str = "ID") -> str:
    if not HEX_ID_RE.match(value):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label} format.",
        )
    return value


def _transient_text_path(contract_id: str) -> Path:
    _validate_hex_id(contract_id, label="contract_id")
    settings = get_settings()
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    return settings.uploads_dir / f"{contract_id}.txt"


def _transient_clauses_path(contract_id: str) -> Path:
    _validate_hex_id(contract_id, label="contract_id")
    settings = get_settings()
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    return settings.uploads_dir / f"{contract_id}.clauses.json"


def _save_transient_segmentation(contract_id: str, raw_text: str, seg: SegmentationResult) -> None:
    """Cache pre-segmented clauses in memory and persist fallback files to disk."""
    _seg_contract_put(contract_id, seg)
    _transient_text_path(contract_id).write_text(raw_text, encoding="utf-8")
    payload = {
        "duplicates_removed": seg.duplicates_removed,
        "truncated": seg.truncated,
        "clauses": [
            {
                "clause_number": c.clause_number,
                "heading": c.heading,
                "category": c.category,
                "text": c.text,
            }
            for c in seg.clauses
        ],
    }
    _transient_clauses_path(contract_id).write_text(json.dumps(payload), encoding="utf-8")


def _load_transient_segmentation(contract_id: str) -> SegmentationResult | None:
    """Load pre-segmented clauses from in-memory LRU cache first, falling back to disk."""
    cached = _seg_contract_get(contract_id)
    if cached is not None:
        return cached
    clauses_file = _transient_clauses_path(contract_id)
    if not clauses_file.is_file():
        return None
    try:
        raw = json.loads(clauses_file.read_text(encoding="utf-8"))
        clauses = [
            ContractClause(
                clause_number=str(item["clause_number"]),
                heading=str(item["heading"]),
                category=str(item["category"]),
                text=str(item["text"]),
            )
            for item in raw.get("clauses", [])
        ]
        return SegmentationResult(
            clauses=clauses,
            duplicates_removed=int(raw.get("duplicates_removed", 0)),
            truncated=bool(raw.get("truncated", False)),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _cleanup_transient_files(contract_id: str) -> None:
    _seg_contract_pop(contract_id)
    _doc_class_pop(contract_id)
    for path in (_transient_text_path(contract_id), _transient_clauses_path(contract_id)):
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass


def _compute_overall_risk(distribution: dict[str, int]) -> tuple[float, str]:
    known_total = sum(int(distribution.get(level, 0)) for level in ("LOW", "MEDIUM", "HIGH"))
    if known_total == 0:
        if int(distribution.get("UNKNOWN", 0)) > 0:
            # Never masquerade unreadable/insufficient clauses as LOW risk.
            return 0.0, "MEDIUM"
        return 0.0, "LOW"
    weighted = sum(int(distribution.get(level, 0)) * RISK_WEIGHTS[level] for level in ("LOW", "MEDIUM", "HIGH"))
    score = round(weighted / known_total, 1)
    if distribution.get("HIGH", 0) >= max(2, int(known_total * 0.25)) or score >= 65.0:
        return score, "HIGH"
    if distribution.get("HIGH", 0) >= 1 or distribution.get("MEDIUM", 0) >= 1 or score >= 35.0:
        return score, "MEDIUM"
    return score, "LOW"


async def _read_upload_with_limit(file: UploadFile, max_bytes: int) -> bytes:
    """Read uploaded file in chunks to guard against oversized memory usage."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 256 * 1024
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Uploaded file exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _extract_and_segment(file_bytes: bytes, filename: str, max_clauses: int):
    """CPU/IO-bound PDF extraction, document-type validation, and cached clause segmentation."""
    extracted = extract_text_from_pdf_bytes(file_bytes, filename=filename)

    t_doc = time.perf_counter()
    doc_cls = classify_document_type(extracted.raw_text, filename=extracted.filename)
    doc_type_ms = (time.perf_counter() - t_doc) * 1000.0

    # Non-contract documents MUST NOT undergo clause segmentation or contract risk scoring.
    if not doc_cls.is_contract:
        return extracted, doc_cls, doc_type_ms, None, 0.0, False

    t_seg = time.perf_counter()
    cached_seg = _seg_hash_get(extracted.sha256_hash, max_clauses)
    seg_cache_hit = cached_seg is not None
    if cached_seg is not None:
        seg = cached_seg
    else:
        seg = segment_clauses_with_stats(extracted.raw_text, max_clauses=max_clauses)
        _seg_hash_put(extracted.sha256_hash, max_clauses, seg)
        if seg.truncated:
            logger.warning(
                "Contract '%s' exceeded max_clauses_per_contract=%d; clauses beyond limit were capped.",
                extracted.filename,
                max_clauses,
            )
    seg_ms = (time.perf_counter() - t_seg) * 1000.0
    return extracted, doc_cls, doc_type_ms, seg, seg_ms, seg_cache_hit


@router.get("/", response_model=RootResponse, tags=["System"])
def read_root() -> RootResponse:
    """Service welcome endpoint."""
    settings = get_settings()
    return RootResponse(
        message=f"Welcome to {settings.app_name} API",
        docs_url="/docs",
        disclaimer=(
            "Educational contract risk-screening tool only. Not a replacement "
            "for professional legal advice."
        ),
    )


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(
    db: Session = Depends(get_db),
    services: AppServices = Depends(get_services),
) -> HealthResponse:
    """Report runtime readiness of ML, RAG, Gemini, and SQLite."""
    settings = get_settings()
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        ml_model_ready=services.predictor.exists(),
        rag_backend=services.retriever.backend_mode,
        rag_chunk_count=services.retriever.chunk_count,
        gemini_configured=services.explainer.is_configured,
        database_ready=db_ok,
    )


@router.get("/models/metrics", tags=["ML"])
def get_model_metrics() -> dict[str, Any]:
    """Return saved ML training, cross-validation, and confusion matrix metrics."""
    try:
        return load_model_metrics()
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/upload-contract",
    response_model=UploadContractResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Contracts"],
)
async def upload_contract(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> UploadContractResponse:
    """Validate, extract text, and pre-segment clauses from an uploaded PDF contract."""
    t_total = time.perf_counter()
    settings = get_settings()
    filename = sanitize_filename(file.filename or "contract.pdf")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are accepted.",
        )

    file_bytes = await _read_upload_with_limit(file, settings.max_upload_mb * 1024 * 1024)
    try:
        extracted, doc_cls, doc_type_ms, seg, seg_ms, seg_cache_hit = await run_in_threadpool(
            _extract_and_segment,
            file_bytes,
            filename,
            settings.max_clauses_per_contract,
        )
    except EmptyDocumentError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except PDFExtractionError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    contract_id = uuid.uuid4().hex[:16]
    sha256_hash = extracted.sha256_hash or hashlib.sha256(file_bytes).hexdigest()

    t_db = time.perf_counter()
    create_contract_record(
        db,
        contract_id=contract_id,
        filename=extracted.filename,
        sha256_hash=sha256_hash,
        page_count=extracted.page_count,
        char_count=extracted.char_count,
        word_count=extracted.word_count,
    )
    db_ms = (time.perf_counter() - t_db) * 1000.0

    # Save document classification and extracted text (skip clause cache for non-contracts).
    _doc_class_put(contract_id, doc_cls)
    if seg is not None:
        await run_in_threadpool(_save_transient_segmentation, contract_id, extracted.raw_text, seg)
    else:
        await run_in_threadpool(
            lambda: _transient_text_path(contract_id).write_text(extracted.raw_text, encoding="utf-8")
        )

    clause_preview_count = len(seg.clauses) if seg is not None else 0
    total_ms = (time.perf_counter() - t_total) * 1000.0
    timings_ms = {
        "pdf_extraction_ms": round(extracted.extraction_ms, 2),
        "ocr_ms": round(extracted.ocr_ms, 2),
        "document_type_ms": round(doc_type_ms, 2),
        "segmentation_ms": round(seg_ms, 2),
        "database_ms": round(db_ms, 2),
        "total_ms": round(total_ms, 2),
        "cache_hit": 1.0 if extracted.cache_hit else 0.0,
        "segmentation_cache_hit": 1.0 if seg_cache_hit else 0.0,
    }
    logger.info(
        "Uploaded '%s' as contract_id=%s | type=%s (conf=%.2f, status=%s, clauses=%d, extract=%.1fms, doc_type=%.1fms, seg=%.1fms, total=%.1fms)",
        extracted.filename,
        contract_id,
        doc_cls.document_type,
        doc_cls.confidence,
        doc_cls.status,
        clause_preview_count,
        extracted.extraction_ms,
        doc_type_ms,
        seg_ms,
        total_ms,
    )
    upload_message = (
        "PDF validated as a contract and text extracted successfully. Call POST /analyze-contract with contract_id."
        if doc_cls.is_contract
        else f"Document classified as {doc_cls.document_type} ({doc_cls.status}). No contract clause segmentation was performed."
    )
    return UploadContractResponse(
        contract_id=contract_id,
        filename=extracted.filename,
        sha256_hash=sha256_hash,
        page_count=extracted.page_count,
        processed_pages=extracted.processed_pages,
        char_count=extracted.char_count,
        word_count=extracted.word_count,
        clause_preview_count=clause_preview_count,
        is_scanned_detected=extracted.is_scanned_detected,
        ocr_used=extracted.ocr_used,
        truncated_pages=extracted.truncated_pages,
        document_type=doc_cls.document_type,
        document_confidence=doc_cls.confidence,
        document_status=doc_cls.status,
        document_explanation=doc_cls.explanation,
        detection_signals=doc_cls.matched_signals,
        timings_ms=timings_ms,
        message=upload_message,
    )


@router.post(
    "/analyze-contract",
    response_model=AnalysisResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Analysis"],
)
def analyze_contract(
    payload: AnalyzeContractRequest,
    db: Session = Depends(get_db),
    services: AppServices = Depends(get_services),
) -> AnalysisResponse:
    """Analyze contract clauses using batched ML, batched RAG, and grouped Gemini calls.

    Declared as a synchronous endpoint so FastAPI runs it inside AnyIO's worker threadpool,
    keeping SQLAlchemy's Session single-threaded while preventing event-loop blocking.
    """
    t_total = time.perf_counter()
    settings = get_settings()
    if not payload.contract_id and not payload.contract_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either 'contract_id' (from /upload-contract) or 'contract_text'.",
        )

    contract_id = payload.contract_id or uuid.uuid4().hex[:16]
    filename = sanitize_filename(payload.filename)
    db_ms = 0.0
    doc_type_ms = 0.0
    seg_ms = 0.0
    seg: SegmentationResult | None = None
    doc_cls: DocumentClassification | None = None
    raw_text = ""

    if payload.contract_id:
        _validate_hex_id(payload.contract_id, label="contract_id")
        t_db = time.perf_counter()
        record = get_contract_by_id(db, payload.contract_id)
        db_ms += (time.perf_counter() - t_db) * 1000.0
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Contract '{payload.contract_id}' not found.",
            )
        filename = record.filename
        doc_cls = _doc_class_get(payload.contract_id)
        text_file = _transient_text_path(payload.contract_id)
        if text_file.exists():
            raw_text = text_file.read_text(encoding="utf-8")
        if not raw_text:
            if payload.contract_text:
                raw_text = payload.contract_text
            else:
                # Legacy upload fallback: only reconstruct text from .clauses.json so
                # document-type validation ALWAYS runs before deciding whether to analyze.
                legacy_seg = _load_transient_segmentation(payload.contract_id)
                if legacy_seg is not None and legacy_seg.clauses:
                    raw_text = "\n\n".join(
                        f"{c.heading}\n{c.text}".strip() for c in legacy_seg.clauses
                    )
                else:
                    raise HTTPException(
                        status_code=status.HTTP_410_GONE,
                        detail="Transient extracted text for this contract is no longer available. Please re-upload the PDF.",
                    )
    else:
        raw_text = (payload.contract_text or "").strip()
        sha256_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        t_db = time.perf_counter()
        create_contract_record(
            db,
            contract_id=contract_id,
            filename=filename,
            sha256_hash=sha256_hash,
            page_count=1,
            char_count=len(raw_text),
            word_count=len(raw_text.split()),
        )
        db_ms += (time.perf_counter() - t_db) * 1000.0

    # Document-type validation ALWAYS runs before clause loading, segmentation, ML, RAG, or Gemini.
    if doc_cls is None:
        t_doc = time.perf_counter()
        doc_cls = classify_document_type(raw_text, filename=filename)
        doc_type_ms = (time.perf_counter() - t_doc) * 1000.0

    if not doc_cls.is_contract:
        analysis_id = uuid.uuid4().hex[:16]
        non_contract_payload: dict[str, Any] = {
            "analysis_id": analysis_id,
            "contract_id": contract_id,
            "filename": filename,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "document_type": doc_cls.document_type,
            "document_confidence": doc_cls.confidence,
            "status": "NOT_A_CONTRACT",
            "document_explanation": doc_cls.explanation,
            "detection_signals": doc_cls.matched_signals,
            "extracted_text": raw_text if settings.store_clause_text else None,
            "overall_risk_score": None,
            "overall_risk_level": "NOT_APPLICABLE",
            "total_clauses": 0,
            "risk_distribution": {},
            "model_name": "not_run",
            "rag_backend": "not_run",
            "gemini_enabled": False,
            "report_paths": {"json_path": None, "markdown_path": None, "pdf_path": None},
            "clauses": [],
            "disclaimer": (
                "Educational contract risk-screening tool only. This document was not analyzed "
                "for contractual risk because it did not validate as a legal contract."
            ),
        }
        t_report = time.perf_counter()
        report_paths = save_analysis_reports(non_contract_payload, include_pdf=not settings.lazy_pdf_report)
        report_ms = (time.perf_counter() - t_report) * 1000.0
        non_contract_payload["report_paths"] = report_paths

        t_db = time.perf_counter()
        save_analysis(db, non_contract_payload, report_paths)
        db_ms += (time.perf_counter() - t_db) * 1000.0

        if payload.contract_id:
            _cleanup_transient_files(payload.contract_id)

        total_ms = (time.perf_counter() - t_total) * 1000.0
        non_contract_payload["timings_ms"] = {
            "document_type_ms": round(doc_type_ms, 2),
            "segmentation_ms": 0.0,
            "nlp_preprocessing_ms": 0.0,
            "ml_prediction_ms": 0.0,
            "ml_inference_ms": 0.0,
            "rag_embedding_ms": 0.0,
            "rag_faiss_search_ms": 0.0,
            "rag_retrieval_ms": 0.0,
            "gemini_explanation_ms": 0.0,
            "report_write_ms": round(report_ms, 2),
            "database_ms": round(db_ms, 2),
            "total_ms": round(total_ms, 2),
        }
        logger.info(
            "Skipped risk screening for non-contract '%s' (id=%s, type=%s, conf=%.2f, status=NOT_A_CONTRACT)",
            filename,
            analysis_id,
            doc_cls.document_type,
            doc_cls.confidence,
        )
        return AnalysisResponse(**non_contract_payload)

    # Only load cached/pre-segmented clauses AFTER validating document is a contract.
    if payload.contract_id and seg is None:
        seg = _load_transient_segmentation(payload.contract_id)

    if seg is None:
        t_seg = time.perf_counter()
        seg = segment_clauses_with_stats(raw_text, max_clauses=settings.max_clauses_per_contract)
        seg_ms = (time.perf_counter() - t_seg) * 1000.0

    clauses = seg.clauses
    if not clauses:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No analyzable contract clauses could be segmented from the document.",
        )

    if not services.predictor.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML model artifact not found. Run 'python -m ml.train' before analyzing contracts.",
        )

    clause_texts = [c.text for c in clauses]
    clause_categories = [c.category for c in clauses]

    try:
        # 1. Batched ML prediction (single vectorized predict_proba call)
        t_ml = time.perf_counter()
        predictions = services.predictor.predict_batch(clause_texts, categories=clause_categories)
        ml_ms = (time.perf_counter() - t_ml) * 1000.0

        # 2. Batched RAG retrieval (single batched embedding encode + single FAISS search)
        t_rag = time.perf_counter()
        all_references = services.retriever.retrieve_batch(
            clause_texts,
            category_hints=clause_categories,
            top_k=payload.top_k,
        )
        rag_ms = (time.perf_counter() - t_rag) * 1000.0

        # 3. Grouped Gemini explanations (bounded concurrency + LRU cache)
        # Skip live Gemini calls for UNKNOWN/INSUFFICIENT_TEXT clauses (no analyzable text to explain).
        t_gemini = time.perf_counter()
        if payload.use_gemini:
            explanations: list[dict[str, Any]] = [{} for _ in clauses]
            gemini_indices: list[int] = []
            gemini_items: list[dict[str, Any]] = []
            for idx, (clause, pred, refs) in enumerate(zip(clauses, predictions, all_references)):
                if pred.risk_level == "UNKNOWN" and pred.review_status == "INSUFFICIENT_TEXT":
                    explanations[idx] = services.explainer.build_fallback_response(
                        pred.risk_level,
                        clause.category,
                        refs,
                        reason="Insufficient text for live LLM explanation",
                    )
                else:
                    gemini_indices.append(idx)
                    gemini_items.append(
                        {
                            "clause_text": clause.text,
                            "category": clause.category,
                            "predicted_risk": pred.risk_level,
                            "confidence": pred.confidence,
                            "references": refs,
                        }
                    )
            if gemini_items:
                batch_explanations = services.explainer.explain_clauses_batch(gemini_items)
                for idx, expl in zip(gemini_indices, batch_explanations):
                    explanations[idx] = expl
        else:
            explanations = [
                services.explainer.build_fallback_response(
                    pred.risk_level,
                    clause.category,
                    refs,
                    reason="Gemini disabled for this request",
                )
                for clause, pred, refs in zip(clauses, predictions, all_references)
            ]
        gemini_ms = (time.perf_counter() - t_gemini) * 1000.0
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    distribution = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    analyzed_clauses: list[dict[str, Any]] = []
    model_name = predictions[0].model_name if predictions else "unknown"
    gemini_any_used = False

    for clause, prediction, references, explanation in zip(clauses, predictions, all_references, explanations):
        distribution[prediction.risk_level] = distribution.get(prediction.risk_level, 0) + 1
        if explanation.get("gemini_used"):
            gemini_any_used = True

        # ML prediction is strictly authoritative; Gemini NEVER overrides risk_level.
        analyzed_clauses.append(
            {
                "clause_number": clause.clause_number,
                "heading": clause.heading,
                "category": clause.category,
                "clause_text": clause.text,
                "risk_level": prediction.risk_level,
                "confidence": prediction.confidence,
                "is_ambiguous": prediction.is_ambiguous,
                "oov_ratio": prediction.oov_ratio,
                "prediction_note": prediction.prediction_note,
                "review_status": prediction.review_status,
                "requires_manual_review": prediction.requires_manual_review,
                "probabilities": prediction.probabilities,
                "signal_terms": prediction.signal_terms,
                "risk_explanation": explanation["risk_explanation"],
                "potential_risk_reason": explanation["potential_risk_reason"],
                "suggested_improvement": explanation["suggested_improvement"],
                "retrieved_references": references,
                "cited_reference_ids": explanation["cited_reference_ids"],
                "caution_note": explanation["caution_note"],
                "gemini_used": bool(explanation.get("gemini_used", False)),
            }
        )

    overall_score, overall_level = _compute_overall_risk(distribution)
    analysis_id = uuid.uuid4().hex[:16]
    analysis_payload: dict[str, Any] = {
        "analysis_id": analysis_id,
        "contract_id": contract_id,
        "filename": filename,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "document_type": doc_cls.document_type,
        "document_confidence": doc_cls.confidence,
        "status": "VALID_CONTRACT",
        "document_explanation": doc_cls.explanation,
        "detection_signals": doc_cls.matched_signals,
        "extracted_text": raw_text if settings.store_clause_text else None,
        "overall_risk_score": overall_score,
        "overall_risk_level": overall_level,
        "total_clauses": len(analyzed_clauses),
        "risk_distribution": distribution,
        "model_name": model_name,
        "rag_backend": services.retriever.backend_mode,
        "gemini_enabled": gemini_any_used,
        "report_paths": {"json_path": None, "markdown_path": None, "pdf_path": None},
        "clauses": analyzed_clauses,
        "disclaimer": (
            "Educational risk-screening output only. Not legal advice and not a "
            "replacement for review by a qualified attorney."
        ),
    }

    # Skip synchronous ReportLab PDF rendering during analysis when lazy_pdf_report=True.
    t_report = time.perf_counter()
    report_paths = save_analysis_reports(analysis_payload, include_pdf=not settings.lazy_pdf_report)
    report_ms = (time.perf_counter() - t_report) * 1000.0
    analysis_payload["report_paths"] = report_paths

    t_db = time.perf_counter()
    save_analysis(db, analysis_payload, report_paths)
    db_ms += (time.perf_counter() - t_db) * 1000.0

    if payload.contract_id:
        _cleanup_transient_files(payload.contract_id)

    ml_sub = services.predictor.last_timings_ms
    rag_sub = services.retriever.last_timings_ms
    total_ms = (time.perf_counter() - t_total) * 1000.0
    timings_ms = {
        "document_type_ms": round(doc_type_ms, 2),
        "segmentation_ms": round(seg_ms, 2),
        "nlp_preprocessing_ms": round(ml_sub.get("nlp_preprocessing_ms", 0.0), 2),
        "ml_prediction_ms": round(ml_ms, 2),
        "ml_inference_ms": round(ml_sub.get("ml_inference_ms", 0.0), 2),
        "rag_embedding_ms": round(rag_sub.get("rag_embedding_ms", 0.0), 2),
        "rag_faiss_search_ms": round(rag_sub.get("rag_faiss_search_ms", 0.0), 2),
        "rag_retrieval_ms": round(rag_ms, 2),
        "gemini_explanation_ms": round(gemini_ms, 2),
        "report_write_ms": round(report_ms, 2),
        "database_ms": round(db_ms, 2),
        "total_ms": round(total_ms, 2),
    }
    analysis_payload["timings_ms"] = timings_ms
    logger.info(
        "Analyzed '%s' (id=%s, clauses=%d): seg=%.1fms ml=%.1fms rag=%.1fms gemini=%.1fms report=%.1fms db=%.1fms total=%.1fms",
        filename,
        analysis_id,
        len(analyzed_clauses),
        seg_ms,
        ml_ms,
        rag_ms,
        gemini_ms,
        report_ms,
        db_ms,
        total_ms,
    )

    return AnalysisResponse(**analysis_payload)


@router.get("/analyses", response_model=list[AnalysisSummaryItem], tags=["Analysis"])
def get_analysis_history(
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    risk_level: str | None = Query(default=None, pattern="^(LOW|MEDIUM|HIGH|NOT_APPLICABLE)$"),
    db: Session = Depends(get_db),
) -> list[AnalysisSummaryItem]:
    """List past contract analyses ordered newest first."""
    items = list_analyses(db, limit=limit, offset=offset, risk_level=risk_level)
    return [AnalysisSummaryItem(**item) for item in items]


@router.get("/analysis/{analysis_id}", response_model=AnalysisResponse, tags=["Analysis"])
def get_analysis(analysis_id: str, db: Session = Depends(get_db)) -> AnalysisResponse:
    """Retrieve a previously stored contract risk analysis."""
    _validate_hex_id(analysis_id, label="analysis_id")
    result = get_analysis_dict(db, analysis_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis '{analysis_id}' not found.",
        )
    return AnalysisResponse(**result)


@router.delete("/analysis/{analysis_id}", response_model=DeleteAnalysisResponse, tags=["Analysis"])
def remove_analysis(analysis_id: str, db: Session = Depends(get_db)) -> DeleteAnalysisResponse:
    """Delete a stored analysis, its clauses, generated reports, and orphaned contract metadata."""
    _validate_hex_id(analysis_id, label="analysis_id")
    deleted = delete_analysis(db, analysis_id, remove_reports=True)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis '{analysis_id}' not found.",
        )
    return DeleteAnalysisResponse(
        analysis_id=analysis_id,
        deleted=True,
        message="Analysis and associated report files deleted.",
    )


@router.get("/report/{analysis_id}", response_model=ReportResponse, tags=["Reports"])
def get_report(
    analysis_id: str,
    format: str = Query(default="json", pattern="^(json|markdown|pdf)$"),
    db: Session = Depends(get_db),
):
    """Retrieve the complete risk assessment report as JSON, Markdown, or cached PDF."""
    _validate_hex_id(analysis_id, label="analysis_id")
    result = get_analysis_dict(db, analysis_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis '{analysis_id}' not found.",
        )

    if format == "pdf":
        settings = get_settings()
        reports_root = settings.reports_dir.resolve()
        cached_pdf_str = (result.get("report_paths") or {}).get("pdf_path")
        if cached_pdf_str:
            try:
                cached_path = Path(cached_pdf_str).resolve()
                if cached_path.is_file() and cached_path.is_relative_to(reports_root):
                    return Response(
                        content=cached_path.read_bytes(),
                        media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="contract_risk_{analysis_id}.pdf"'},
                    )
            except OSError:
                pass

        try:
            pdf_bytes = generate_pdf_report_bytes(result)
        except ImportError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="PDF export requires 'reportlab'. Run 'pip install reportlab'.",
            ) from exc

        # Cache generated PDF on disk and record path in SQLite for instant repeat downloads.
        try:
            settings.reports_dir.mkdir(parents=True, exist_ok=True)
            pdf_path = settings.reports_dir / f"report_{analysis_id}.pdf"
            pdf_path.write_bytes(pdf_bytes)
            update_report_pdf_path(db, analysis_id, str(pdf_path))
        except OSError:
            pass

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="contract_risk_{analysis_id}.pdf"'},
        )

    markdown = render_markdown_report(result)
    if format == "markdown":
        return PlainTextResponse(
            content=markdown,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="contract_risk_{analysis_id}.md"'},
        )

    return ReportResponse(
        analysis_id=analysis_id,
        filename=result["filename"],
        document_type=result.get("document_type", "UNVERIFIED"),
        status=result.get("status", "LEGACY_UNVERIFIED"),
        overall_risk_level=result["overall_risk_level"],
        overall_risk_score=result["overall_risk_score"],
        markdown_report=markdown,
        analysis=AnalysisResponse(**result),
    )
