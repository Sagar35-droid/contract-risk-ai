"""Tests for Markdown and PDF report generation."""

from __future__ import annotations

from utils.report_generator import generate_pdf_report_bytes, render_markdown_report


def test_markdown_and_pdf_report_generation() -> None:
    sample = {
        "analysis_id": "0123456789abcdef",
        "filename": "sample_msa.pdf",
        "created_at": "2026-12-30T00:00:00+00:00",
        "overall_risk_level": "HIGH",
        "overall_risk_score": 82.0,
        "total_clauses": 1,
        "model_name": "logistic_regression",
        "rag_backend": "tfidf_fallback",
        "gemini_enabled": False,
        "risk_distribution": {"HIGH": 1, "MEDIUM": 0, "LOW": 0},
        "clauses": [
            {
                "clause_number": "1",
                "heading": "Indemnification",
                "category": "Indemnification",
                "clause_text": "Client shall indemnify Provider for all losses without limit.",
                "risk_level": "HIGH",
                "confidence": 0.92,
                "is_ambiguous": False,
                "prediction_note": "",
                "risk_explanation": "Uncapped indemnity increases financial risk.",
                "potential_risk_reason": "No fault link or defense control.",
                "suggested_improvement": "Use mutual fault-based indemnity.",
                "retrieved_references": [
                    {
                        "reference_id": "REF-IND-01",
                        "title": "Mutual Fault-Based Indemnification",
                        "similarity_score": 0.742,
                    }
                ],
            }
        ],
    }

    md = render_markdown_report(sample)
    assert "Contract Risk AI" in md
    assert "REF-IND-01" in md

    pdf_bytes = generate_pdf_report_bytes(sample)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500


def test_markdown_report_displays_unknown_review_status() -> None:
    sample = {
        "analysis_id": "fedcba9876543210",
        "filename": "short.pdf",
        "created_at": "2026-12-30T00:00:00+00:00",
        "overall_risk_level": "MEDIUM",
        "overall_risk_score": 0.0,
        "total_clauses": 1,
        "model_name": "lr_bigram_c1_min1_f3000",
        "rag_backend": "tfidf_fallback",
        "gemini_enabled": False,
        "risk_distribution": {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "UNKNOWN": 1},
        "clauses": [
            {
                "clause_number": "1",
                "heading": "Placeholder",
                "category": "General Provisions",
                "clause_text": "ok",
                "risk_level": "UNKNOWN",
                "confidence": 0.0,
                "is_ambiguous": True,
                "review_status": "INSUFFICIENT_TEXT",
                "requires_manual_review": True,
                "prediction_note": "Clause contains insufficient recognizable contract text. Manual legal review required.",
                "risk_explanation": "Flagged as UNKNOWN.",
                "potential_risk_reason": "Cannot screen reliably.",
                "suggested_improvement": "Provide full clause text.",
                "retrieved_references": [],
            }
        ],
    }
    md = render_markdown_report(sample)
    assert "UNKNOWN (Insufficient Text — Review Required):** 1" in md
    assert "Insufficient text — manual review required" in md
    assert "ML Audit Note:" in md

