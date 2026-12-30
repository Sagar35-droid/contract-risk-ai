"""High-level RAG retriever with thread-safe initialization and batch retrieval.

Performance optimizations:
- Persistent FAISS index is loaded once (never rebuilt per request).
- SentenceTransformer model is loaded once and reuses an LRU embedding cache.
- ``retrieve_batch()`` embeds all query clauses in ONE batch and executes ONE
  matrix similarity search against FAISS (or TF-IDF matrix fallback).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from config.settings import get_settings
from rag.chunker import ReferenceChunk, load_reference_chunks
from rag.embeddings import EmbeddingModel
from rag.vector_store import FAISSVectorStore
from utils.logger import get_logger

logger = get_logger(__name__)


class ReferenceClauseRetriever:
    """Retrieve grounded reference clauses for single or batched contract clauses."""

    def __init__(
        self,
        reference_path: str | Path | None = None,
        top_k: int | None = None,
        use_faiss: bool = True,
    ) -> None:
        settings = get_settings()
        self.reference_path = Path(reference_path) if reference_path else settings.reference_clauses_path
        self.top_k = top_k if top_k is not None else settings.rag_top_k
        self.use_faiss = use_faiss

        self._init_lock = threading.Lock()
        self._timing_local = threading.local()
        self._chunks: list[ReferenceChunk] = load_reference_chunks(self.reference_path)
        self._chunk_dicts: list[dict[str, Any]] = [c.to_dict() for c in self._chunks]
        self._embedder = EmbeddingModel()
        self._store = FAISSVectorStore()
        self._tfidf_vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None
        self.backend_mode: str = "uninitialized"

    @property
    def last_timings_ms(self) -> dict[str, float]:
        """Return thread-local embedding and search timings from the latest retrieve_batch() call."""
        return {
            "rag_embedding_ms": float(getattr(self._timing_local, "embedding_ms", 0.0)),
            "rag_faiss_search_ms": float(getattr(self._timing_local, "search_ms", 0.0)),
        }

    def warmup_embedder(self) -> bool:
        """Eagerly load SentenceTransformer model when FAISS mode is active."""
        mode = self.ensure_ready()
        if mode != "faiss":
            return False
        self._embedder.warmup()
        return self._embedder.is_loaded

    @property
    def chunk_count(self) -> int:
        """Return total number of reference chunks in the corpus."""
        return len(self._chunks)

    def index_stats(self) -> dict[str, Any]:
        """Return diagnostic metadata about the RAG index state."""
        return {
            "backend_mode": self.backend_mode,
            "chunk_count": self.chunk_count,
            "reference_path": str(self.reference_path),
            "embedding_model": self._embedder.model_name,
            "embedder_loaded": self._embedder.is_loaded,
            "faiss_index_exists": self._store.exists(),
            "faiss_loaded": self._store.is_ready,
            "default_top_k": self.top_k,
        }

    def build_index(self, save: bool = True) -> str:
        """Build the FAISS semantic index from reference clauses."""
        texts = [f"{chunk.category} - {chunk.title}: {chunk.text}" for chunk in self._chunks]
        embeddings = self._embedder.encode(texts, use_cache=False)
        self._store.build(embeddings, self._chunks)
        if save:
            self._store.save()
        self.backend_mode = "faiss"
        return self.backend_mode

    def _ensure_tfidf_fallback(self) -> None:
        if self._tfidf_vectorizer is not None and self._tfidf_matrix is not None:
            return
        with self._init_lock:
            if self._tfidf_vectorizer is not None and self._tfidf_matrix is not None:
                return
            corpus = [f"{c.category} {c.title} {c.text} {c.guidance}" for c in self._chunks]
            self._tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(corpus)
            self.backend_mode = "tfidf_fallback"

    def ensure_ready(self) -> str:
        """Load persisted FAISS index once if possible; otherwise initialize fallback."""
        if self.backend_mode == "faiss" and self._store.is_ready:
            return self.backend_mode
        if self.backend_mode == "tfidf_fallback" and self._tfidf_matrix is not None:
            return self.backend_mode

        with self._init_lock:
            if self.use_faiss and self._store.is_ready:
                self.backend_mode = "faiss"
                return self.backend_mode
            if self.use_faiss and self._store.exists():
                try:
                    self._store.load()
                    self.backend_mode = "faiss"
                    return self.backend_mode
                except Exception as exc:
                    logger.warning("Could not load FAISS index (%s). Using TF-IDF fallback.", exc)

        self._ensure_tfidf_fallback()
        return self.backend_mode

    def retrieve_batch(
        self,
        query_texts: list[str],
        category_hints: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Retrieve top-k reference clauses for all queries in ONE batched vector lookup."""
        self._timing_local.embedding_ms = 0.0
        self._timing_local.search_ms = 0.0
        if not query_texts:
            return []
        if not self._chunks:
            return [[] for _ in query_texts]

        k = min(max(1, top_k if top_k is not None else self.top_k), len(self._chunks))
        hints = category_hints if category_hints and len(category_hints) == len(query_texts) else [""] * len(query_texts)
        queries = [f"{hint} {hint} {text}".strip() for hint, text in zip(hints, query_texts)]

        mode = self.ensure_ready()

        if mode == "faiss":
            try:
                t_emb = time.perf_counter()
                query_vecs = self._embedder.encode(queries, use_cache=True)
                self._timing_local.embedding_ms = (time.perf_counter() - t_emb) * 1000.0
                t_search = time.perf_counter()
                batch_results = self._store.search_batch(query_vecs, top_k=k)
                self._timing_local.search_ms = (time.perf_counter() - t_search) * 1000.0
                for row in batch_results:
                    for item in row:
                        item["retrieval_method"] = "faiss_minilm"
                return batch_results
            except Exception as exc:
                logger.warning("Batch FAISS query failed (%s); falling back to TF-IDF retrieval.", exc)
                self._ensure_tfidf_fallback()

        assert self._tfidf_vectorizer is not None and self._tfidf_matrix is not None
        # L2-normalized TF-IDF rows allow linear_kernel == cosine_similarity (faster).
        t_emb = time.perf_counter()
        q_mat = self._tfidf_vectorizer.transform(queries)
        self._timing_local.embedding_ms = (time.perf_counter() - t_emb) * 1000.0
        t_search = time.perf_counter()
        sims_mat = linear_kernel(q_mat, self._tfidf_matrix)

        all_results: list[list[dict[str, Any]]] = []
        chunk_dicts = self._chunk_dicts
        for row_sims in sims_mat:
            ranked_indices = row_sims.argsort()[::-1][:k]
            row_items: list[dict[str, Any]] = []
            for idx in ranked_indices:
                item = dict(chunk_dicts[int(idx)])
                item["similarity_score"] = round(min(1.0, max(0.0, float(row_sims[int(idx)]))), 4)
                item["retrieval_method"] = "tfidf_fallback"
                row_items.append(item)
            all_results.append(row_items)
        self._timing_local.search_ms = (time.perf_counter() - t_search) * 1000.0
        return all_results

    def retrieve(self, query_text: str, category_hint: str = "", top_k: int | None = None) -> list[dict[str, Any]]:
        """Retrieve top-k unmodified reference clauses for a single query."""
        if not f"{category_hint} {query_text}".strip():
            return []
        return self.retrieve_batch([query_text], category_hints=[category_hint], top_k=top_k)[0]


if __name__ == "__main__":
    retriever = ReferenceClauseRetriever()
    mode = retriever.build_index(save=True)
    print(f"RAG index built successfully using backend: {mode} ({retriever.chunk_count} chunks)")
