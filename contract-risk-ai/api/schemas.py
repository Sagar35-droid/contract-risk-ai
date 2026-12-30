"""Pydantic v2 schemas for FastAPI request and response contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "NOT_APPLICABLE"]
ClauseRiskLevel = Literal["LOW", "MEDIUM", "HIGH", "UNKNOWN"]
ReviewStatus = Literal["OK", "NEEDS_REVIEW", "INSUFFICIENT_TEXT"]
DocumentType = Literal["CONTRACT", "RESUME", "INVOICE", "REPORT", "OTHER", "UNVERIFIED"]
AnalysisStatus = Literal["VALID_CONTRACT", "NOT_A_CONTRACT", "LEGACY_UNVERIFIED"]


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    app_name: str
    version: str
    ml_model_ready: bool
    rag_backend: str
    rag_chunk_count: int
    gemini_configured: bool
    database_ready: bool


class RootResponse(BaseModel):
    """Response payload for GET /."""

    message: str
    docs_url: str
    disclaimer: str


class UploadContractResponse(BaseModel):
    """Response payload for POST /upload-contract."""

    contract_id: str
    filename: str
    sha256_hash: str
    page_count: int
    processed_pages: int
    char_count: int
    word_count: int
    clause_preview_count: int
    is_scanned_detected: bool = False
    ocr_used: bool = False
    truncated_pages: bool = False
    document_type: DocumentType = "CONTRACT"
    document_confidence: float = 0.0
    document_status: AnalysisStatus = "VALID_CONTRACT"
    document_explanation: str = ""
    detection_signals: dict[str, list[str]] = Field(default_factory=dict)
    timings_ms: dict[str, float] | None = None
    message: str


class AnalyzeContractRequest(BaseModel):
    """JSON body for POST /analyze-contract."""

    contract_id: str | None = Field(
        default=None,
        description="Identifier returned by POST /upload-contract.",
    )
    contract_text: str | None = Field(
        default=None,
        min_length=40,
        description="Optional plain contract text if analyzing without a prior upload.",
    )
    filename: str = Field(default="pasted_contract.txt", max_length=255)
    use_gemini: bool = Field(
        default=True,
        description="Enable Gemini grounded explanations when GEMINI_API_KEY is configured.",
    )
    top_k: int = Field(default=3, ge=1, le=5)


class ReferenceClauseSchema(BaseModel):
    """Retrieved RAG reference clause metadata."""

    chunk_id: str
    reference_id: str
    category: str
    title: str
    risk_profile: str
    text: str
    guidance: str
    similarity_score: float
    retrieval_method: str | None = None


class ClauseAnalysisSchema(BaseModel):
    """Single analyzed contract clause output."""

    clause_number: str
    heading: str
    category: str
    clause_text: str
    risk_level: ClauseRiskLevel
    confidence: float
    is_ambiguous: bool = False
    oov_ratio: float = 0.0
    prediction_note: str = ""
    review_status: ReviewStatus = "OK"
    requires_manual_review: bool = False
    probabilities: dict[str, float]
    signal_terms: list[str]
    risk_explanation: str
    potential_risk_reason: str
    suggested_improvement: str
    retrieved_references: list[ReferenceClauseSchema]
    cited_reference_ids: list[str]
    caution_note: str
    gemini_used: bool


class AnalysisResponse(BaseModel):
    """Full contract risk analysis payload (or non-contract validation response)."""

    analysis_id: str
    contract_id: str
    filename: str
    created_at: str
    document_type: DocumentType = "CONTRACT"
    document_confidence: float = 0.0
    status: AnalysisStatus = "VALID_CONTRACT"
    document_explanation: str = ""
    detection_signals: dict[str, list[str]] = Field(default_factory=dict)
    extracted_text: str | None = None
    overall_risk_score: float | None
    overall_risk_level: RiskLevel
    total_clauses: int
    risk_distribution: dict[str, int]
    model_name: str
    rag_backend: str
    gemini_enabled: bool
    report_paths: dict[str, str | None]
    clauses: list[ClauseAnalysisSchema]
    timings_ms: dict[str, float] | None = None
    disclaimer: str


class AnalysisSummaryItem(BaseModel):
    """Compact summary row returned by GET /analyses."""

    analysis_id: str
    contract_id: str
    filename: str
    created_at: str
    document_type: DocumentType = "CONTRACT"
    document_confidence: float = 0.0
    status: AnalysisStatus = "VALID_CONTRACT"
    overall_risk_score: float | None
    overall_risk_level: RiskLevel
    total_clauses: int
    risk_distribution: dict[str, int]
    model_name: str
    rag_backend: str
    gemini_enabled: bool


class DeleteAnalysisResponse(BaseModel):
    """Response payload for DELETE /analysis/{analysis_id}."""

    analysis_id: str
    deleted: bool
    message: str


class ReportResponse(BaseModel):
    """Response payload for GET /report/{analysis_id} (JSON format)."""

    analysis_id: str
    filename: str
    document_type: DocumentType = "CONTRACT"
    status: AnalysisStatus = "VALID_CONTRACT"
    overall_risk_level: RiskLevel
    overall_risk_score: float | None
    markdown_report: str
    analysis: AnalysisResponse
