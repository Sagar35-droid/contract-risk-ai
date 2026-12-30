"""Tests for deterministic document-type validation and non-contract API/report/DB handling."""

from __future__ import annotations

import io
from unittest.mock import patch

from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from api.routes import clear_segmentation_cache
from main import app
from nlp.document_classifier import classify_document_type
from nlp.pdf_extractor import clear_pdf_cache
from utils.report_generator import generate_pdf_report_bytes, render_markdown_report


def _make_pdf_bytes(lines: list[str]) -> bytes:
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=letter)
    y = 750
    for line in lines:
        pdf.drawString(50, y, line)
        y -= 16
        if y < 60:
            pdf.showPage()
            y = 750
    pdf.save()
    return buf.getvalue()


SAMPLE_RESUME = """
ALEX MORGAN
alex.morgan@email.com | +1 (555) 234-5678 | linkedin.com/in/alex-morgan | github.com/alexmorgan

SUMMARY
Motivated software engineer passionate about building reliable Python backends, REST APIs, and machine learning tools.

SKILLS
Programming Languages: Python, SQL, TypeScript
Frameworks: FastAPI, Streamlit, scikit-learn, PyTorch
Databases: PostgreSQL, SQLite, FAISS

EXPERIENCE
Software Developer Intern — Acme Labs
Jun 2024 - Present
- Built REST endpoints and automated test suites with pytest.
- Improved data ingestion throughput across internal pipelines.

PROJECTS
Smart Expense Tracker
- Designed a personal finance web app using Python and SQLite.
Contract Risk Screening Demo
- Implemented TF-IDF classification and FAISS semantic search for educational purposes.

EDUCATION
B.Tech in Computer Science, State University (2021 - 2025) | CGPA: 8.7

CERTIFICATIONS
AWS Certified Cloud Practitioner
"""

SAMPLE_RESUME_WITH_CONTRACT_WORDS = """
PRIYA SHARMA
priya.sharma@example.com | +91 98765 43210 | linkedin.com/in/priyasharma

PROFESSIONAL SUMMARY
Final-year computer science student seeking a software developer position with hands-on project experience.

TECHNICAL SKILLS
Python, Java, FastAPI, Docker, Payment Gateway Integration, Git

EXPERIENCE
Backend Intern — FinPay Systems
Jan 2025 - May 2025
- Integrated a payment processing project to track customer refunds and reduce financial liability discrepancies.
- Worked on graceful service termination scripts and team agreement workflows for release checklists.

PROJECTS
E-Commerce Payment Microservice
- Built a secure payment verification API handling invoicing and transaction liability reporting.

EDUCATION
Bachelor of Technology in Computer Science, 2021 - 2025 | GPA: 3.8

CERTIFICATIONS
Google Data Analytics Certificate
"""

SAMPLE_MSA = """
MASTER SERVICES AGREEMENT

This Master Services Agreement (the "Agreement") is entered into as of January 15, 2026,
by and between Northstar Cloud Inc. ("Provider") and Harbor Retail Corp. ("Customer").

1. Payment Terms
Customer shall pay all undisputed invoices within Net 30 days of receipt. Late payments accrue interest at 1.5% per month.

2. Limitation of Liability
Provider's total aggregate liability arising out of this Agreement shall be limited to fees paid in the preceding twelve (12) months, and neither party shall be liable for indirect or consequential damages.

3. Indemnification
Customer shall indemnify, defend, and hold harmless Provider from unlimited third-party claims arising from Customer's breach of this Agreement.

4. Termination
Either party may terminate this Agreement for convenience upon thirty (30) days prior written notice.

5. Governing Law
This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware.

IN WITNESS WHEREOF, the parties have executed this Agreement by their duly authorized representatives.
By: ______________________    By: ______________________
"""

SAMPLE_EMPLOYMENT_AGREEMENT = """
EMPLOYMENT AGREEMENT

This Employment Agreement ("Agreement") is entered into on March 1, 2026, by and between
Vertex Robotics LLC ("Employer") and Jordan Lee ("Employee").

1. Position and Duties
Employee shall perform duties as a Senior Robotics Engineer and comply with Company policies.

2. Compensation and Benefits
Employer shall pay Employee an annual base salary of $145,000 payable in biweekly installments.

3. Confidentiality and Intellectual Property
Employee shall protect confidential information and hereby assigns all right, title, and interest in any work made for hire created during employment to Employer.

4. Termination
This is an at-will employment relationship. Either party may terminate employment upon fourteen (14) days written notice.

5. Governing Law
This Agreement shall be governed by the laws of the State of California.

IN WITNESS WHEREOF, the parties hereto have executed this Agreement.
Signature: ______________________
"""

SAMPLE_INVOICE = """
TAX INVOICE
Invoice Number: INV-2026-0419
Invoice Date: April 10, 2026
Due Date: May 10, 2026
PO Number: PO-77812

Bill To:
Meridian Design Studio
120 Market Street, Suite 400

Item Description | Qty | Unit Price | Amount
UI Prototyping Sprint | 10 | $150.00 | $1,500.00
Cloud Hosting Setup | 1 | $400.00 | $400.00

Subtotal: $1,900.00
Sales Tax (10%): $190.00
Total Due: $2,090.00

Remit To: Bank Account #: 0019283746 | Routing #: 021000021
Thank you for your business!
"""

SAMPLE_REPORT = """
QUARTERLY BUSINESS PERFORMANCE REPORT
Prepared for: Executive Leadership Team
Report Period: Q4 2026

Executive Summary
Overall revenue grew 18% year-over-year reaching $4.2M while operating margin improved to 21.5%.

Table of Contents
1. Introduction
2. Key Findings
3. Recommendations
4. Conclusion

Key Findings
Figure 1: Customer churn declined by 2.4% in Q4 2026 compared to Q3 2026.
Table 1: Key performance indicators (KPIs) show conversion rate rising across enterprise accounts.

Recommendations
Expand self-serve onboarding and review cloud unit costs in FY 2027.

Conclusion
Performance exceeded forecast targets; appendix contains full data sources and methodology.
"""


def test_classify_personal_resume() -> None:
    res = classify_document_type(SAMPLE_RESUME, filename="alex_morgan_resume.pdf")
    assert res.document_type == "RESUME"
    assert res.is_contract is False
    assert res.status == "NOT_A_CONTRACT"
    assert res.confidence >= 0.70
    assert "personal resume" in res.explanation.lower()


def test_classify_resume_with_ordinary_contract_words() -> None:
    """Words like 'payment', 'project', 'liability', 'agreement', 'termination' must NOT flip a resume."""
    res = classify_document_type(SAMPLE_RESUME_WITH_CONTRACT_WORDS, filename="resume_v2.pdf")
    assert res.document_type == "RESUME"
    assert res.is_contract is False
    assert res.status == "NOT_A_CONTRACT"
    assert res.confidence >= 0.70


def test_classify_commercial_service_agreement() -> None:
    res = classify_document_type(SAMPLE_MSA, filename="northstar_msa.pdf")
    assert res.document_type == "CONTRACT"
    assert res.is_contract is True
    assert res.status == "VALID_CONTRACT"
    assert res.confidence >= 0.70


def test_classify_employment_agreement_not_confused_with_resume() -> None:
    res = classify_document_type(SAMPLE_EMPLOYMENT_AGREEMENT, filename="offer_employment.pdf")
    assert res.document_type == "CONTRACT"
    assert res.is_contract is True
    assert res.status == "VALID_CONTRACT"
    assert res.confidence >= 0.65


def test_classify_invoice() -> None:
    res = classify_document_type(SAMPLE_INVOICE, filename="inv_2026_0419.pdf")
    assert res.document_type == "INVOICE"
    assert res.is_contract is False
    assert res.status == "NOT_A_CONTRACT"
    assert res.confidence >= 0.70


def test_classify_business_report() -> None:
    res = classify_document_type(SAMPLE_REPORT, filename="q4_business_report.pdf")
    assert res.document_type == "REPORT"
    assert res.is_contract is False
    assert res.status == "NOT_A_CONTRACT"
    assert res.confidence >= 0.70


def test_single_keyword_or_short_ambiguous_text_not_contract() -> None:
    """Never classify as CONTRACT based on a single keyword or short ambiguous snippet."""
    for text in (
        "payment",
        "This note discusses a payment update for the team lunch project next Friday.",
        "Meeting notes from Tuesday: reviewed project milestones, hiring schedule, and liability insurance renewal reminder.",
        "Short draft placeholder text.",
    ):
        res = classify_document_type(text, filename="notes.pdf")
        assert res.is_contract is False, f"False positive CONTRACT for: {text!r}"
        assert res.status == "NOT_A_CONTRACT"
        assert res.document_type == "OTHER"


def test_resume_pdf_end_to_end_skips_ml_rag_gemini_and_preserves_text() -> None:
    clear_pdf_cache()
    clear_segmentation_cache()
    resume_pdf = _make_pdf_bytes(SAMPLE_RESUME_WITH_CONTRACT_WORDS.strip().splitlines())

    with TestClient(app) as client:
        with (
            patch("ml.predict.RiskPredictor.predict_batch") as spy_ml,
            patch("rag.retriever.ReferenceClauseRetriever.retrieve_batch") as spy_rag,
            patch("utils.gemini_client.GeminiExplainer.explain_clauses_batch") as spy_gem,
        ):
            up = client.post(
                "/upload-contract",
                files={"file": ("my_resume.pdf", resume_pdf, "application/pdf")},
            )
            assert up.status_code == 201
            up_body = up.json()
            assert up_body["document_type"] == "RESUME"
            assert up_body["document_status"] == "NOT_A_CONTRACT"
            assert up_body["clause_preview_count"] == 0
            assert up_body["document_confidence"] >= 0.70

            an = client.post(
                "/analyze-contract",
                json={"contract_id": up_body["contract_id"], "use_gemini": True, "top_k": 3},
            )
            assert an.status_code == 201
            an_body = an.json()

            # Contract pipelines MUST NOT execute on non-contracts.
            assert spy_ml.call_count == 0
            assert spy_rag.call_count == 0
            assert spy_gem.call_count == 0

            # Exact expected contract-validation response shape.
            assert an_body["document_type"] == "RESUME"
            assert an_body["status"] == "NOT_A_CONTRACT"
            assert an_body["overall_risk_level"] == "NOT_APPLICABLE"
            assert an_body["overall_risk_score"] is None
            assert an_body["total_clauses"] == 0
            assert an_body["clauses"] == []
            assert an_body["risk_distribution"] == {}
            assert an_body["model_name"] == "not_run"
            assert an_body["rag_backend"] == "not_run"
            assert an_body["gemini_enabled"] is False
            assert (
                an_body["document_explanation"]
                == "This document appears to be a personal resume, not a legal contract. No contractual risk assessment was performed."
            )
            assert "PRIYA SHARMA" in (an_body["extracted_text"] or "")

            # Persisted record retrieval & history filter support.
            aid = an_body["analysis_id"]
            fetched = client.get(f"/analysis/{aid}")
            assert fetched.status_code == 200
            f_body = fetched.json()
            assert f_body["document_type"] == "RESUME"
            assert f_body["status"] == "NOT_A_CONTRACT"
            assert f_body["overall_risk_level"] == "NOT_APPLICABLE"
            assert f_body["overall_risk_score"] is None
            assert "PRIYA SHARMA" in (f_body["extracted_text"] or "")

            hist = client.get("/analyses?risk_level=NOT_APPLICABLE")
            assert hist.status_code == 200
            assert any(item["analysis_id"] == aid for item in hist.json())

            # Report formats must reflect NOT_A_CONTRACT and NOT APPLICABLE.
            md = render_markdown_report(an_body)
            assert "Document Type:** **RESUME**" in md
            assert "Contract Risk:** **NOT APPLICABLE**" in md
            assert "`NOT_A_CONTRACT`" in md
            assert "LOW" not in md and "MEDIUM" not in md and "HIGH" not in md

            pdf_bytes = generate_pdf_report_bytes(an_body)
            assert pdf_bytes.startswith(b"%PDF-")

            # Clean up test record.
            assert client.delete(f"/analysis/{aid}").status_code == 200


def test_valid_contract_text_pipeline_still_runs_normally() -> None:
    clear_pdf_cache()
    clear_segmentation_cache()
    with TestClient(app) as client:
        resp = client.post(
            "/analyze-contract",
            json={
                "contract_text": SAMPLE_MSA,
                "filename": "northstar_msa.txt",
                "use_gemini": False,
                "top_k": 3,
            },
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["document_type"] == "CONTRACT"
        assert body["status"] == "VALID_CONTRACT"
        assert body["overall_risk_level"] in {"LOW", "MEDIUM", "HIGH"}
        assert body["overall_risk_score"] is not None
        assert body["total_clauses"] >= 4
        assert body["model_name"] != "not_run"
        assert client.delete(f"/analysis/{body['analysis_id']}").status_code == 200


def test_bare_single_words_never_trigger_title_agreement_signal() -> None:
    """Regression test: 'services', 'vendor', 'operating', 'employment', 'license' must score CONTRACT=0.0."""
    text = (
        "Personal note describing services, vendor research, operating notes, "
        "employment ideas, consulting thoughts, license renewal, purchase list, "
        "supply options, rental reminders, and freelance schedules for next week."
    )
    res = classify_document_type(text, filename="notes.pdf")
    assert res.is_contract is False
    assert res.document_type == "OTHER"
    assert res.category_scores["CONTRACT"] == 0.0
    assert "title:agreement" not in res.matched_signals["CONTRACT"]


def test_inline_spaced_bulleted_resume_pdf_end_to_end_blocked() -> None:
    """Resume PDF with spaced uppercase headings, bullets, and inline colons must be blocked."""
    clear_pdf_cache()
    clear_segmentation_cache()
    tricky_resume = """
    ROHAN VERMA
    rohan.verma@email.com | +91 98111 22334 | linkedin.com/in/rohanverma
    S U M M A R Y
    Computer science graduate building backend services, APIs, and vendor dashboards.
    • SKILLS: Python, FastAPI, SQL, Docker, Git, PyTorch
    • PROJECTS: E-Commerce Payment Service and Operating Metrics Tracker
    • EXPERIENCE: Software Developer Intern, Jan 2025 - Present
    • EDUCATION: B.Tech Computer Science, CGPA: 8.6
    • CERTIFICATIONS: AWS Cloud Practitioner
    DECLARATION: I hereby confirm the information above is accurate.
    """
    pdf_bytes = _make_pdf_bytes([ln.strip() for ln in tricky_resume.strip().splitlines() if ln.strip()])

    with TestClient(app) as client:
        with (
            patch("ml.predict.RiskPredictor.predict_batch") as spy_ml,
            patch("rag.retriever.ReferenceClauseRetriever.retrieve_batch") as spy_rag,
            patch("utils.gemini_client.GeminiExplainer.explain_clauses_batch") as spy_gem,
        ):
            up = client.post(
                "/upload-contract",
                files={"file": ("new_resume.pdf", pdf_bytes, "application/pdf")},
            )
            assert up.status_code == 201
            up_body = up.json()
            assert up_body["document_type"] == "RESUME"
            assert up_body["document_status"] == "NOT_A_CONTRACT"
            assert up_body["clause_preview_count"] == 0

            an = client.post(
                "/analyze-contract",
                json={"contract_id": up_body["contract_id"], "use_gemini": True, "top_k": 3},
            )
            assert an.status_code == 201
            body = an.json()
            assert spy_ml.call_count == 0
            assert spy_rag.call_count == 0
            assert spy_gem.call_count == 0
            assert body["document_type"] == "RESUME"
            assert body["status"] == "NOT_A_CONTRACT"
            assert body["overall_risk_level"] == "NOT_APPLICABLE"
            assert body["overall_risk_score"] is None
            assert body["clauses"] == []
            assert body["total_clauses"] == 0
            assert client.delete(f"/analysis/{body['analysis_id']}").status_code == 200


def test_invoice_and_report_pdfs_end_to_end_blocked() -> None:
    """Invoice and Report PDFs through /upload-contract -> /analyze-contract skip ML/RAG/Gemini."""
    clear_pdf_cache()
    clear_segmentation_cache()
    cases = [
        ("invoice_april.pdf", SAMPLE_INVOICE, "INVOICE"),
        ("q4_report.pdf", SAMPLE_REPORT, "REPORT"),
    ]
    with TestClient(app) as client:
        for fname, content, expected_type in cases:
            pdf_bytes = _make_pdf_bytes(content.strip().splitlines())
            with (
                patch("ml.predict.RiskPredictor.predict_batch") as spy_ml,
                patch("rag.retriever.ReferenceClauseRetriever.retrieve_batch") as spy_rag,
                patch("utils.gemini_client.GeminiExplainer.explain_clauses_batch") as spy_gem,
            ):
                up = client.post(
                    "/upload-contract",
                    files={"file": (fname, pdf_bytes, "application/pdf")},
                )
                assert up.status_code == 201
                up_body = up.json()
                assert up_body["document_type"] == expected_type
                assert up_body["document_status"] == "NOT_A_CONTRACT"
                assert up_body["clause_preview_count"] == 0

                an = client.post(
                    "/analyze-contract",
                    json={"contract_id": up_body["contract_id"], "use_gemini": True, "top_k": 3},
                )
                assert an.status_code == 201
                body = an.json()
                assert spy_ml.call_count == 0
                assert spy_rag.call_count == 0
                assert spy_gem.call_count == 0
                assert body["document_type"] == expected_type
                assert body["status"] == "NOT_A_CONTRACT"
                assert body["overall_risk_level"] == "NOT_APPLICABLE"
                assert body["overall_risk_score"] is None
                assert body["clauses"] == []
                assert body["total_clauses"] == 0
                assert body["extracted_text"]

                md = render_markdown_report(body)
                md_header = md.split("## Extracted Text Preview")[0]
                assert "NOT APPLICABLE" in md_header
                assert "`NOT_A_CONTRACT`" in md_header
                assert "LOW" not in md_header and "MEDIUM" not in md_header and "HIGH" not in md_header

                assert client.delete(f"/analysis/{body['analysis_id']}").status_code == 200


def test_valid_contract_pdf_end_to_end_regression() -> None:
    """Genuine contract PDF uploaded through /upload-contract -> /analyze-contract runs normally."""
    clear_pdf_cache()
    clear_segmentation_cache()
    msa_pdf = _make_pdf_bytes(SAMPLE_MSA.strip().splitlines())
    with TestClient(app) as client:
        up = client.post(
            "/upload-contract",
            files={"file": ("northstar_msa.pdf", msa_pdf, "application/pdf")},
        )
        assert up.status_code == 201
        up_body = up.json()
        assert up_body["document_type"] == "CONTRACT"
        assert up_body["document_status"] == "VALID_CONTRACT"
        assert up_body["clause_preview_count"] >= 4

        an = client.post(
            "/analyze-contract",
            json={"contract_id": up_body["contract_id"], "use_gemini": False, "top_k": 3},
        )
        assert an.status_code == 201
        body = an.json()
        assert body["document_type"] == "CONTRACT"
        assert body["status"] == "VALID_CONTRACT"
        assert body["overall_risk_level"] in {"LOW", "MEDIUM", "HIGH"}
        assert body["overall_risk_score"] is not None
        assert body["total_clauses"] >= 4
        assert body["model_name"] != "not_run"
        assert body["rag_backend"] != "not_run"
        assert client.delete(f"/analysis/{body['analysis_id']}").status_code == 200


def test_stale_clauses_json_cannot_bypass_document_validation_after_cache_clear() -> None:
    """Even if server restarts (memory cache empty) and a stale .clauses.json exists, resumes are blocked."""
    import json

    from api.routes import _transient_clauses_path, _transient_text_path
    from database.connection import SessionLocal
    from database.repository import create_contract_record

    clear_pdf_cache()
    clear_segmentation_cache()
    cid = "deadbeefcafebabe"
    with TestClient(app) as client:
        with SessionLocal() as db:
            create_contract_record(
                db,
                contract_id=cid,
                filename="stale_resume.pdf",
                sha256_hash="0" * 64,
                page_count=1,
                char_count=len(SAMPLE_RESUME),
                word_count=len(SAMPLE_RESUME.split()),
            )
        _transient_text_path(cid).write_text(SAMPLE_RESUME, encoding="utf-8")
        _transient_clauses_path(cid).write_text(
            json.dumps(
                {
                    "duplicates_removed": 0,
                    "truncated": False,
                    "clauses": [
                        {
                            "clause_number": "1",
                            "heading": "SUMMARY",
                            "category": "Payment Terms",
                            "text": "Motivated software engineer.",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        # Ensure in-memory document classification cache is empty (simulates restart).
        clear_segmentation_cache()
        with (
            patch("ml.predict.RiskPredictor.predict_batch") as spy_ml,
            patch("rag.retriever.ReferenceClauseRetriever.retrieve_batch") as spy_rag,
            patch("utils.gemini_client.GeminiExplainer.explain_clauses_batch") as spy_gem,
        ):
            resp = client.post(
                "/analyze-contract",
                json={"contract_id": cid, "use_gemini": True, "top_k": 3},
            )
            assert resp.status_code == 201
            body = resp.json()
            assert spy_ml.call_count == 0
            assert spy_rag.call_count == 0
            assert spy_gem.call_count == 0
            assert body["document_type"] == "RESUME"
            assert body["status"] == "NOT_A_CONTRACT"
            assert body["overall_risk_level"] == "NOT_APPLICABLE"
            assert body["overall_risk_score"] is None
            assert body["clauses"] == []
            assert client.delete(f"/analysis/{body['analysis_id']}").status_code == 200


def test_legacy_sqlite_migration_marks_historical_rows_unverified(tmp_path) -> None:
    """Pre-validation SQLite rows MUST migrate as UNVERIFIED / LEGACY_UNVERIFIED, never VALID_CONTRACT."""
    import sqlite3

    from sqlalchemy import create_engine

    import database.connection as db_conn

    legacy_db = tmp_path / "legacy.db"
    con = sqlite3.connect(str(legacy_db))
    con.execute(
        """
        CREATE TABLE analyses (
            id VARCHAR(64) PRIMARY KEY,
            contract_id VARCHAR(64) NOT NULL,
            overall_risk_score FLOAT,
            overall_risk_level VARCHAR(32) NOT NULL,
            total_clauses INTEGER NOT NULL,
            high_count INTEGER NOT NULL DEFAULT 0,
            medium_count INTEGER NOT NULL DEFAULT 0,
            low_count INTEGER NOT NULL DEFAULT 0,
            model_name VARCHAR(64) NOT NULL,
            rag_backend VARCHAR(64) NOT NULL,
            gemini_enabled BOOLEAN NOT NULL DEFAULT 0
        )
        """
    )
    con.execute(
        "INSERT INTO analyses VALUES ('abc123def4567890', 'c1', 26.4, 'MEDIUM', 7, 0, 2, 5, 'tfidf', 'faiss', 0)"
    )
    con.commit()
    con.close()

    orig_engine = db_conn.engine
    temp_engine = create_engine(f"sqlite:///{legacy_db}", future=True)
    try:
        db_conn.engine = temp_engine
        db_conn._ensure_sqlite_analysis_columns()
    finally:
        db_conn.engine = orig_engine
        temp_engine.dispose()

    con = sqlite3.connect(str(legacy_db))
    row = con.execute(
        "SELECT document_type, analysis_status, document_explanation FROM analyses WHERE id='abc123def4567890'"
    ).fetchone()
    con.close()
    assert row is not None
    assert row[0] == "UNVERIFIED"
    assert row[1] == "LEGACY_UNVERIFIED"
    assert "before document-type validation" in row[2].lower()

    md = render_markdown_report(
        {
            "analysis_id": "abc123def4567890",
            "filename": "old_resume.pdf",
            "created_at": "2026-01-01T00:00:00",
            "document_type": "UNVERIFIED",
            "document_confidence": 0.0,
            "status": "LEGACY_UNVERIFIED",
            "overall_risk_level": "MEDIUM",
            "overall_risk_score": 26.4,
            "total_clauses": 7,
            "model_name": "tfidf",
            "rag_backend": "faiss",
            "gemini_enabled": False,
            "risk_distribution": {"HIGH": 0, "MEDIUM": 2, "LOW": 5},
            "clauses": [],
        }
    )
    assert "Legacy Unverified Record" in md
    assert "LEGACY_UNVERIFIED" in md
    assert "NOT been verified as a legal contract" in md

