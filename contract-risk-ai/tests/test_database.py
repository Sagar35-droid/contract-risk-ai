"""Tests for SQLite repository CRUD operations and cascading delete."""

from __future__ import annotations

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from database.connection import Base
from database.repository import (
    create_contract_record,
    delete_analysis,
    get_analysis_dict,
    list_analyses,
    save_analysis,
)


def _make_memory_session():
    engine = create_engine("sqlite:///:memory:", future=True)

    @event.listens_for(Engine, "connect")
    def _fk(conn, _rec):
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, expire_on_commit=False)()


def test_sqlite_save_list_get_and_delete_cascade() -> None:
    session = _make_memory_session()
    try:
        create_contract_record(
            session,
            contract_id="1111222233334444",
            filename="vendor_msa.pdf",
            sha256_hash="a" * 64,
            page_count=4,
            char_count=1200,
            word_count=200,
        )
        payload = {
            "analysis_id": "aaaa1111bbbb2222",
            "contract_id": "1111222233334444",
            "overall_risk_score": 75.0,
            "overall_risk_level": "HIGH",
            "total_clauses": 1,
            "risk_distribution": {"HIGH": 1, "MEDIUM": 0, "LOW": 0},
            "model_name": "logistic_regression",
            "rag_backend": "tfidf_fallback",
            "gemini_enabled": False,
            "clauses": [
                {
                    "clause_number": "1",
                    "heading": "Indemnification",
                    "category": "Indemnification",
                    "clause_text": "Unlimited indemnity clause.",
                    "risk_level": "HIGH",
                    "confidence": 0.89,
                    "is_ambiguous": False,
                    "oov_ratio": 0.1,
                    "prediction_note": "",
                    "probabilities": {"LOW": 0.05, "MEDIUM": 0.06, "HIGH": 0.89},
                    "signal_terms": ["unlimited"],
                    "risk_explanation": "High risk.",
                    "potential_risk_reason": "Uncapped.",
                    "suggested_improvement": "Add cap.",
                    "retrieved_references": [],
                    "cited_reference_ids": [],
                    "caution_note": "Educational only.",
                    "gemini_used": False,
                }
            ],
        }
        save_analysis(session, payload, {"json_path": None, "markdown_path": None, "pdf_path": None})

        history = list_analyses(session, limit=10)
        assert len(history) == 1
        assert history[0]["analysis_id"] == "aaaa1111bbbb2222"

        loaded = get_analysis_dict(session, "aaaa1111bbbb2222")
        assert loaded is not None
        assert loaded["clauses"][0]["risk_level"] == "HIGH"

        assert delete_analysis(session, "aaaa1111bbbb2222", remove_reports=False) is True
        assert get_analysis_dict(session, "aaaa1111bbbb2222") is None
        assert list_analyses(session) == []
    finally:
        session.close()
