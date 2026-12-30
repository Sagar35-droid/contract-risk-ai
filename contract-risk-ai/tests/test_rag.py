"""Tests for RAG chunking and retrieval fallback grounding."""

from __future__ import annotations

from config.settings import get_settings
from rag.chunker import chunk_text, load_reference_chunks
from rag.retriever import ReferenceClauseRetriever


def test_chunk_text_splits_with_overlap() -> None:
    words = " ".join(f"word{i}" for i in range(250))
    chunks = chunk_text(words, max_words=100, overlap_words=20)
    assert len(chunks) >= 3


def test_retriever_returns_grounded_reference_clauses() -> None:
    settings = get_settings()
    chunks = load_reference_chunks(settings.reference_clauses_path)
    assert len(chunks) >= 10

    retriever = ReferenceClauseRetriever(use_faiss=False)
    results = retriever.retrieve(
        "Client liability shall be unlimited even for Vendor gross negligence.",
        category_hint="Limitation of Liability",
        top_k=3,
    )
    assert len(results) == 3
    valid_ids = {c.reference_id for c in chunks}
    assert all(item["reference_id"] in valid_ids for item in results)
    assert all("similarity_score" in item for item in results)


def test_retriever_batch_preserves_order_and_grounding() -> None:
    settings = get_settings()
    chunks = load_reference_chunks(settings.reference_clauses_path)
    valid_ids = {c.reference_id for c in chunks}

    retriever = ReferenceClauseRetriever(use_faiss=False)
    queries = [
        "Client liability shall be unlimited for all claims.",
        "Either party may terminate for material breach with thirty days written notice.",
    ]
    hints = ["Limitation of Liability", "Termination"]
    batch = retriever.retrieve_batch(queries, category_hints=hints, top_k=2)
    assert len(batch) == 2
    assert all(len(row) == 2 for row in batch)
    assert all(item["reference_id"] in valid_ids for row in batch for item in row)
    assert all("similarity_score" in item for row in batch for item in row)
    # Single and batched TF-IDF fallback retrieval must agree on top reference.
    single_first = retriever.retrieve(queries[0], category_hint=hints[0], top_k=2)
    assert batch[0][0]["reference_id"] == single_first[0]["reference_id"]

