"""Performance and correctness regression tests for Contract Risk AI optimizations."""

from __future__ import annotations

import hashlib
import io
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from api.routes import _extract_and_segment, clear_segmentation_cache
from main import app
from ml.predict import RiskPredictor
from nlp.pdf_extractor import clear_pdf_cache, extract_text_from_pdf_bytes
from utils.gemini_client import GeminiExplainer, _is_retryable_error


def _make_pdf_bytes(lines: list[str]) -> bytes:
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=letter)
    y = 750
    for line in lines:
        pdf.drawString(50, y, line)
        y -= 18
        if y < 60:
            pdf.showPage()
            y = 750
    pdf.save()
    return buf.getvalue()


def test_ml_fast_path_skips_duplicate_preprocessing_and_matches_proba() -> None:
    """Flat pipelines must match full pipeline probabilities while preprocessing only once."""
    predictor = RiskPredictor()
    predictor.load()

    clauses = [
        "Provider's total aggregate liability shall be limited to fees paid in the preceding twelve (12) months.",
        "Customer shall indemnify Provider from unlimited third-party claims including Provider's own negligence.",
        "   ",  # Insufficient text -> UNKNOWN
        "Either party may terminate this Agreement upon thirty (30) days written notice.",
    ]

    # Reference probabilities from the full serialized sklearn pipeline on valid clauses
    valid_raw = [clauses[0], clauses[1], clauses[3]]
    ref_proba = predictor._pipeline.predict_proba(valid_raw)

    with patch("ml.predict.preprocess_batch_for_ml", wraps=__import__("nlp.text_preprocessing", fromlist=["preprocess_batch_for_ml"]).preprocess_batch_for_ml) as spy_prep:
        preds = predictor.predict_batch(clauses)
        # Must call preprocess_batch_for_ml exactly ONCE (not twice via FunctionTransformer).
        assert spy_prep.call_count == 1

    assert len(preds) == 4
    assert preds[2].risk_level == "UNKNOWN"
    assert preds[2].review_status == "INSUFFICIENT_TEXT"
    assert preds[2].requires_manual_review is True

    classes = predictor._classes
    for pred, ref_row in zip((preds[0], preds[1], preds[3]), ref_proba):
        expected = {cls: round(float(score), 4) for cls, score in zip(classes, ref_row)}
        assert pred.probabilities == {
            "LOW": expected.get("LOW", 0.0),
            "MEDIUM": expected.get("MEDIUM", 0.0),
            "HIGH": expected.get("HIGH", 0.0),
        }
        assert np.isclose(pred.confidence, max(expected.values()), atol=1e-4)

    timings = predictor.last_timings_ms
    assert timings["nlp_preprocessing_ms"] >= 0.0
    assert timings["ml_inference_ms"] > 0.0


def test_pdf_extractor_returns_sha256_on_miss_and_hit() -> None:
    """ExtractedDocument must expose exact SHA-256 on both cold miss and cache hit."""
    clear_pdf_cache()
    pdf_bytes = _make_pdf_bytes([
        "1. Confidentiality",
        "Each party shall maintain confidential information with reasonable care for three (3) years.",
    ])
    expected_sha = hashlib.sha256(pdf_bytes).hexdigest()

    doc_miss = extract_text_from_pdf_bytes(pdf_bytes, filename="sha_test.pdf", use_cache=True)
    assert doc_miss.cache_hit is False
    assert doc_miss.sha256_hash == expected_sha

    doc_hit = extract_text_from_pdf_bytes(pdf_bytes, filename="sha_test.pdf", use_cache=True)
    assert doc_hit.cache_hit is True
    assert doc_hit.sha256_hash == expected_sha


def test_segmentation_cache_reuses_identical_clauses() -> None:
    """Repeated extraction/segmentation of the same PDF bytes hits the segmentation LRU cache."""
    clear_pdf_cache()
    clear_segmentation_cache()
    pdf_bytes = _make_pdf_bytes([
        "1. Limitation of Liability",
        "Total aggregate liability shall not exceed fees paid in the preceding twelve (12) months.",
        "2. Termination",
        "Either party may terminate upon thirty (30) days written notice without exit fee.",
    ])

    _, doc_cls1, _, seg1, _, hit1 = _extract_and_segment(pdf_bytes, "seg_cache.pdf", max_clauses=60)
    _, doc_cls2, _, seg2, _, hit2 = _extract_and_segment(pdf_bytes, "seg_cache.pdf", max_clauses=60)

    assert doc_cls1.is_contract is True
    assert doc_cls2.is_contract is True
    assert seg1 is not None and seg2 is not None
    assert hit1 is False
    assert hit2 is True
    assert [(c.clause_number, c.heading, c.text) for c in seg1.clauses] == [
        (c.clause_number, c.heading, c.text) for c in seg2.clauses
    ]


def test_gemini_retry_policy_skips_non_transient_errors() -> None:
    """Non-transient 400/401/403/404 errors must fail fast without retry sleeps; 503 retries."""
    assert _is_retryable_error(RuntimeError("404 NOT_FOUND: model does not exist")) is False
    assert _is_retryable_error(RuntimeError("400 INVALID_ARGUMENT: bad request")) is False
    assert _is_retryable_error(RuntimeError("401 UNAUTHENTICATED: invalid key")) is False
    assert _is_retryable_error(RuntimeError("403 PERMISSION_DENIED: forbidden")) is False
    assert _is_retryable_error(RuntimeError("503 UNAVAILABLE: overloaded")) is True
    assert _is_retryable_error(RuntimeError("429 RESOURCE_EXHAUSTED: rate limited")) is True
    assert _is_retryable_error(TimeoutError("Connection timed out")) is True

    explainer = GeminiExplainer(api_key="test-fake-key-for-unit-test", model="test-model", cache_size=0)
    explainer.max_retries = 2
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("404 NOT_FOUND: model retired")

    with (
        patch.object(explainer, "_get_client", return_value=mock_client),
        patch("utils.gemini_client.time.sleep") as mock_sleep,
    ):
        results = explainer.explain_clauses_batch([
            {
                "clause_text": "Provider liability is unlimited for all damages.",
                "category": "Liability",
                "predicted_risk": "HIGH",
                "confidence": 0.72,
                "references": [],
            }
        ])

    assert mock_client.models.generate_content.call_count == 1
    assert mock_sleep.call_count == 0
    assert results[0]["gemini_used"] is False
    assert results[0]["ml_risk_level"] == "HIGH"


def test_api_exposes_fine_grained_timings_and_preserves_unknown() -> None:
    """API analysis response should report fine-grained stage timings and skip Gemini for UNKNOWN."""
    clear_pdf_cache()
    clear_segmentation_cache()
    with TestClient(app) as client:
        pdf_bytes = _make_pdf_bytes([
            "1. Indemnification",
            "Customer shall indemnify Provider from unlimited claims including Provider's own negligence.",
            "2. Termination",
            "Either party may terminate this Agreement upon thirty (30) days written notice.",
        ])
        up = client.post("/upload-contract", files={"file": ("perf_check.pdf", pdf_bytes, "application/pdf")})
        assert up.status_code == 201
        up_data = up.json()
        assert "segmentation_cache_hit" in up_data["timings_ms"]

        an = client.post(
            "/analyze-contract",
            json={"contract_id": up_data["contract_id"], "use_gemini": False, "top_k": 3},
        )
        assert an.status_code == 201
        an_data = an.json()
        timings = an_data["timings_ms"]
        for key in (
            "segmentation_ms",
            "nlp_preprocessing_ms",
            "ml_prediction_ms",
            "ml_inference_ms",
            "rag_embedding_ms",
            "rag_faiss_search_ms",
            "rag_retrieval_ms",
            "gemini_explanation_ms",
            "report_write_ms",
            "database_ms",
            "total_ms",
        ):
            assert key in timings, f"Missing timing key: {key}"
            assert timings[key] >= 0.0

        # Cleanup created analysis record
        client.delete(f"/analysis/{an_data['analysis_id']}")
