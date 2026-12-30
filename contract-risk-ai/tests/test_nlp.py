"""Unit tests for NLP preprocessing, PDF validation, scanned detection, and segmentation."""

from __future__ import annotations

import pytest

from nlp.clause_segmenter import (
    identify_clause_category,
    segment_clauses,
    segment_clauses_with_stats,
)
from nlp.pdf_extractor import (
    is_likely_scanned_pdf,
    sanitize_filename,
    validate_pdf_bytes,
)
from nlp.text_preprocessing import clean_contract_text, preprocess_for_ml
from utils.exceptions import PDFExtractionError


def test_clean_contract_text_preserves_legal_negations() -> None:
    sample = "Vendor shall terminate WITHOUT cause and with NO cap on liability."
    cleaned = preprocess_for_ml(sample)
    assert "without" in cleaned
    assert "no" in cleaned
    assert "liability" in cleaned
    assert clean_contract_text("  Fee: $100  ") == "fee $100"


def test_sanitize_filename_removes_traversal() -> None:
    assert sanitize_filename("../../secret/contract.pdf") == "contract.pdf"
    assert sanitize_filename("weird<>name?.pdf").endswith(".pdf")


def test_validate_pdf_rejects_non_pdf_and_corrupt_header() -> None:
    with pytest.raises(PDFExtractionError):
        validate_pdf_bytes(b"%PDF-1.4 dummy", "contract.txt")

    with pytest.raises(PDFExtractionError):
        validate_pdf_bytes(b"not a pdf", "contract.pdf")

    with pytest.raises(PDFExtractionError):
        validate_pdf_bytes(b"", "empty.pdf")


def test_is_likely_scanned_pdf_heuristic() -> None:
    assert is_likely_scanned_pdf(page_count=5, char_count=20, threshold_per_page=25) is True
    assert is_likely_scanned_pdf(page_count=2, char_count=1500, threshold_per_page=25) is False


def test_segment_clauses_deduplicates_repeated_boilerplate() -> None:
    text = (
        "1. Limitation of Liability\n"
        "Each party's aggregate liability shall not exceed twelve (12) months of fees paid.\n\n"
        "2. Limitation of Liability\n"
        "Each party's aggregate liability shall not exceed twelve (12) months of fees paid.\n\n"
        "3. Termination\n"
        "Either party may terminate for material breach upon thirty (30) days written notice."
    )
    res = segment_clauses_with_stats(text)
    assert len(res.clauses) == 2
    assert res.duplicates_removed == 1
    assert identify_clause_category(res.clauses[1].text) == "Termination"
    assert len(segment_clauses(text)) == 2


def test_preprocess_batch_matches_single_and_pdf_cache_clears() -> None:
    from nlp.pdf_extractor import clear_pdf_cache
    from nlp.text_preprocessing import preprocess_batch_for_ml

    samples = [
        "Vendor shall terminate WITHOUT cause and with NO cap on liability.",
        "   Fee: $100  —  Net 30 days.  ",
        "",
    ]
    assert preprocess_batch_for_ml(samples) == [preprocess_for_ml(s) for s in samples]
    clear_pdf_cache()


def test_legal_negations_and_contractions_preserved() -> None:
    from nlp.text_preprocessing import LEGAL_PROTECTED_TERMS, LEGAL_SAFE_STOPWORDS

    assert LEGAL_SAFE_STOPWORDS.isdisjoint(LEGAL_PROTECTED_TERMS)
    sample = "Provider can't disclaim liability, won't notify, and neither party shall waive without consent."
    cleaned = preprocess_for_ml(sample)
    tokens = set(cleaned.split())
    for required in ("cannot", "will", "not", "neither", "shall", "waive", "without", "disclaim"):
        assert required in tokens, f"Expected legal term '{required}' in {tokens}"


def test_obligations_exceptions_and_compound_phrases_preserved() -> None:
    sample = (
        "Services are provided AS IS and AS AVAILABLE; Customer must pay pro rata under Net 30, "
        "except unless otherwise required notwithstanding prior agreements."
    )
    tokens = set(preprocess_for_ml(sample).split())
    for required in ("as-is", "as-available", "pro-rata", "net-30", "must", "except", "unless", "notwithstanding", "required", "under", "prior"):
        assert required in tokens, f"Expected token '{required}' in {tokens}"


def test_monetary_and_numeric_limits_preserved() -> None:
    sample = (
        "Cap is $50,000 or $12.50 per seat, late fee 1.0% monthly, uptime 99.5%, "
        "exit fee 50%, super-cap 2x annual value, term 5 years, notice 7 days."
    )
    tokens = set(preprocess_for_ml(sample).split())
    for required in ("$50000", "$12.50", "1.0%", "99.5%", "50%", "2x", "5", "7"):
        assert required in tokens, f"Expected numeric/monetary token '{required}' in {tokens}"


def test_preprocessing_has_no_nltk_dependency() -> None:
    import sys

    sample = "Provider shall not terminate without thirty (30) days prior written notice."
    first = preprocess_for_ml(sample)
    second = preprocess_for_ml(sample)
    assert first == second
    assert "nltk" not in sys.modules
