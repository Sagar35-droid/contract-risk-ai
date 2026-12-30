"""Integration tests for FastAPI endpoints and security validations."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root_and_health_endpoints(client: TestClient) -> None:
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "Contract Risk AI" in root_resp.json()["message"]

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert "ml_model_ready" in body
    assert "rag_backend" in body
    assert "rag_chunk_count" in body
    assert "gemini_configured" in body
    assert "database_ready" in body


def test_upload_rejects_non_pdf_file(client: TestClient) -> None:
    resp = client.post(
        "/upload-contract",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert resp.status_code == 400


def test_analyses_list_endpoint(client: TestClient) -> None:
    resp = client.get("/analyses?limit=5")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


def test_invalid_id_rejected_and_missing_id_404(client: TestClient) -> None:
    assert client.get("/analysis/../../etc/passwd").status_code in {400, 404}
    assert client.get("/analysis/not-hex-id").status_code == 400
    assert client.get("/analysis/0123456789abcdef").status_code == 404
    assert client.delete("/analysis/0123456789abcdef").status_code == 404
    assert client.get("/report/0123456789abcdef").status_code == 404


def test_response_schemas_include_optional_timings_ms() -> None:
    from api.schemas import AnalysisResponse, UploadContractResponse

    assert "timings_ms" in UploadContractResponse.model_fields
    assert "timings_ms" in AnalysisResponse.model_fields


def test_api_compatibility_review_status_and_unknown_risk() -> None:
    from api.routes import _compute_overall_risk
    from api.schemas import ClauseAnalysisSchema

    assert "review_status" in ClauseAnalysisSchema.model_fields
    assert "requires_manual_review" in ClauseAnalysisSchema.model_fields
    assert _compute_overall_risk({"LOW": 0, "MEDIUM": 0, "HIGH": 0, "UNKNOWN": 2}) == (0.0, "MEDIUM")
    score, level = _compute_overall_risk({"LOW": 2, "MEDIUM": 0, "HIGH": 0, "UNKNOWN": 1})
    assert level == "LOW" and score == 15.0


