"""FAISS cosine-similarity vector store with batched matrix search."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from config.settings import get_settings
from rag.chunker import ReferenceChunk
from utils.exceptions import RAGIndexError
from utils.logger import get_logger

logger = get_logger(__name__)


class FAISSVectorStore:
    """Persistent FAISS ``IndexFlatIP`` store over normalized embeddings."""

    def __init__(
        self,
        index_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
    ) -> None:
        settings = get_settings()
        self.index_path = Path(index_path) if index_path else settings.faiss_index_path
        self.metadata_path = Path(metadata_path) if metadata_path else settings.faiss_metadata_path
        self._index = None
        self._metadata: list[dict[str, Any]] = []

    @property
    def is_ready(self) -> bool:
        """Return True when the FAISS index and metadata are loaded."""
        return self._index is not None and len(self._metadata) > 0

    def exists(self) -> bool:
        """Return True when persisted index and sidecar metadata exist."""
        return self.index_path.exists() and self.metadata_path.exists()

    def build(self, embeddings: np.ndarray, chunks: list[ReferenceChunk]) -> None:
        """Build a FAISS inner-product index (cosine similarity for unit vectors)."""
        if embeddings.size == 0 or len(chunks) != embeddings.shape[0]:
            raise RAGIndexError("Embeddings shape does not match number of reference chunks.")

        try:
            import faiss  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RAGIndexError("faiss-cpu is not installed.") from exc

        dim = int(embeddings.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(np.ascontiguousarray(embeddings, dtype=np.float32))

        self._index = index
        self._metadata = [chunk.to_dict() for chunk in chunks]
        logger.info("Built FAISS index with %d reference chunks (dim=%d).", len(chunks), dim)

    def save(self) -> None:
        """Persist FAISS index and JSON metadata to disk."""
        if not self.is_ready:
            raise RAGIndexError("Cannot save an empty FAISS index.")
        import faiss  # type: ignore[import-untyped]

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self.index_path))
        self.metadata_path.write_text(json.dumps(self._metadata, indent=2), encoding="utf-8")
        logger.info("Saved FAISS index to %s", self.index_path)

    def load(self) -> None:
        """Load persisted FAISS index and JSON metadata from disk."""
        if not self.exists():
            raise RAGIndexError(f"FAISS index files missing at '{self.index_path}'.")
        import faiss  # type: ignore[import-untyped]

        self._index = faiss.read_index(str(self.index_path))
        self._metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        logger.info("Loaded FAISS index with %d chunks.", len(self._metadata))

    def search_batch(self, query_embeddings: np.ndarray, top_k: int = 3) -> list[list[dict[str, Any]]]:
        """Run a single vectorized FAISS search for a batch ``(N, dim)`` of query embeddings."""
        if not self.is_ready:
            raise RAGIndexError("FAISS index is not loaded.")
        assert self._index is not None

        matrix = np.asarray(query_embeddings, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.shape[0] == 0:
            return []

        contiguous = np.ascontiguousarray(matrix, dtype=np.float32)
        k = min(max(1, top_k), len(self._metadata))
        scores_mat, indices_mat = self._index.search(contiguous, k)

        all_results: list[list[dict[str, Any]]] = []
        metadata = self._metadata
        meta_len = len(metadata)
        for row_scores, row_indices in zip(scores_mat, indices_mat):
            row_items: list[dict[str, Any]] = []
            for score, idx in zip(row_scores, row_indices):
                if idx < 0 or idx >= meta_len:
                    continue
                item = dict(metadata[int(idx)])
                item["similarity_score"] = round(min(1.0, max(0.0, float(score))), 4)
                row_items.append(item)
            all_results.append(row_items)
        return all_results

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[dict[str, Any]]:
        """Return top-k closest reference chunks for a single query vector."""
        results = self.search_batch(query_embedding, top_k=top_k)
        return results[0] if results else []
