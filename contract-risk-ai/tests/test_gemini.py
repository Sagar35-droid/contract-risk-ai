"""Unit tests for GeminiExplainer using mocks (no live API calls)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from utils.gemini_client import GeminiExplainer

SAMPLE_REFS = [
    {
        "reference_id": "REF-IND-01",
        "category": "Indemnification",
        "title": "Mutual Fault-Based Indemnification",
        "text": "Each party shall indemnify the other for its gross negligence or breach of law.",
        "guidance": "Tie indemnity to fault.",
    }
]


def test_missing_api_key_returns_grounded_fallback() -> None:
    explainer = GeminiExplainer(api_key="")
    result = explainer.explain_clause(
        clause_text="Client indemnifies Provider for everything.",
        category="Indemnification",
        predicted_risk="HIGH",
        confidence=0.91,
        references=SAMPLE_REFS,
    )
    assert result["gemini_used"] is False
    assert result["ml_risk_level"] == "HIGH"
    assert "REF-IND-01" in result["cited_reference_ids"]


def test_parse_and_validate_strips_fences_and_blocks_fake_citations() -> None:
    explainer = GeminiExplainer(api_key="test-key")
    fenced = """```json
    {
      "risk_explanation": "Broad uncapped indemnity aligns with HIGH risk screening.",
      "potential_risk_reason": "May expose client to losses outside its direct control.",
      "suggested_improvement": "Restrict indemnity to fault-based third-party claims with notice.",
      "cited_reference_ids": ["REF-IND-01", "FAKE-REF-999"],
      "caution_note": "Educational screening only."
    }
    ```"""
    parsed = explainer.parse_and_validate_response(
        raw_text=fenced,
        allowed_reference_ids={"REF-IND-01"},
        predicted_risk="HIGH",
    )
    assert parsed["gemini_used"] is True
    assert parsed["ml_risk_level"] == "HIGH"
    assert parsed["cited_reference_ids"] == ["REF-IND-01"]


def test_invalid_json_falls_back_gracefully() -> None:
    explainer = GeminiExplainer(api_key="test-key")
    explainer.max_retries = 0
    fake_client = MagicMock()
    fake_response = MagicMock()
    fake_response.text = "not valid json {{"
    fake_client.models.generate_content.return_value = fake_response
    explainer._client = fake_client  # noqa: SLF001

    result = explainer.explain_clause(
        clause_text="Client bears unlimited indemnity.",
        category="Indemnification",
        predicted_risk="HIGH",
        confidence=0.88,
        references=SAMPLE_REFS,
    )
    assert result["gemini_used"] is False
    assert result["ml_risk_level"] == "HIGH"
    assert "Invalid Gemini JSON" in result["fallback_reason"]


def test_valid_mocked_gemini_preserves_ml_prediction() -> None:
    explainer = GeminiExplainer(api_key="test-key")
    fake_client = MagicMock()
    fake_response = MagicMock()
    fake_response.text = json.dumps(
        {
            "risk_explanation": "The clause shifts liability heavily onto the customer.",
            "potential_risk_reason": "Uncapped exposure creates significant balance-sheet risk.",
            "suggested_improvement": "Cap indemnity and limit to direct fault with notice.",
            "cited_reference_ids": ["REF-IND-01"],
            "caution_note": "Verify with counsel.",
        }
    )
    fake_client.models.generate_content.return_value = fake_response
    explainer._client = fake_client  # noqa: SLF001

    result = explainer.explain_clause(
        clause_text="Client bears unlimited indemnity.",
        category="Indemnification",
        predicted_risk="MEDIUM",
        confidence=0.61,
        references=SAMPLE_REFS,
    )
    assert result["gemini_used"] is True
    assert result["ml_risk_level"] == "MEDIUM"


def test_batch_groups_multiple_clauses_filters_citations_and_handles_omission() -> None:
    explainer = GeminiExplainer(api_key="test-key", batch_size=8, max_concurrency=1)
    fake_client = MagicMock()
    fake_response = MagicMock()
    fake_response.text = json.dumps(
        {
            "explanations": [
                {
                    "item_id": "0",
                    "risk_explanation": "Broad indemnity aligns with the HIGH ML risk screening label.",
                    "potential_risk_reason": "Uncapped indemnity may expose the party to disproportionate loss.",
                    "suggested_improvement": "Tie indemnity to fault and third-party claims with prompt notice.",
                    "cited_reference_ids": ["REF-IND-01", "FAKE-REF-42"],
                    "caution_note": "Educational screening only.",
                }
                # Intentionally omit item_id "1" to verify graceful per-item fallback.
            ]
        }
    )
    fake_client.models.generate_content.return_value = fake_response
    explainer._client = fake_client  # noqa: SLF001

    items = [
        {
            "clause_text": "Client indemnifies Provider for all claims.",
            "category": "Indemnification",
            "predicted_risk": "HIGH",
            "confidence": 0.90,
            "references": SAMPLE_REFS,
        },
        {
            "clause_text": "Either party may terminate with 30 days written notice.",
            "category": "Termination",
            "predicted_risk": "LOW",
            "confidence": 0.85,
            "references": SAMPLE_REFS,
        },
    ]

    results = explainer.explain_clauses_batch(items)
    assert len(results) == 2
    assert fake_client.models.generate_content.call_count == 1
    assert results[0]["gemini_used"] is True
    assert results[0]["ml_risk_level"] == "HIGH"
    assert results[0]["cited_reference_ids"] == ["REF-IND-01"]
    assert results[1]["gemini_used"] is False
    assert results[1]["ml_risk_level"] == "LOW"
    assert "omitted" in (results[1]["fallback_reason"] or "").lower()

    # Second call for item 0 hits the LRU cache; only omitted item 1 retries.
    results_second = explainer.explain_clauses_batch([items[0]])
    assert results_second[0]["gemini_used"] is True
    assert fake_client.models.generate_content.call_count == 1

