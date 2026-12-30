"""Custom exception hierarchy for Contract Risk AI."""

from __future__ import annotations


class ContractRiskError(Exception):
    """Base exception for application-level errors."""


class PDFExtractionError(ContractRiskError):
    """Raised when a PDF file cannot be validated or extracted."""


class EmptyDocumentError(PDFExtractionError):
    """Raised when extracted PDF text is empty or below minimum length."""


class DatasetValidationError(ContractRiskError):
    """Raised when training or reference datasets fail schema checks."""


class ModelNotFoundError(ContractRiskError):
    """Raised when a serialized ML model artifact has not been trained yet."""


class RAGIndexError(ContractRiskError):
    """Raised when FAISS index creation or retrieval fails."""


class GeminiServiceError(ContractRiskError):
    """Raised when Gemini API returns an error or invalid payload."""


class AnalysisNotFoundError(ContractRiskError):
    """Raised when a requested analysis record does not exist."""
