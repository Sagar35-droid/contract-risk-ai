"""Sentence Transformers embedding wrapper with singleton loading, batching, and LRU cache."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

import numpy as np

from config.settings import get_settings
from utils.exceptions import RAGIndexError
from utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingModel:
    """Thread-safe lazy-loading wrapper producing L2-normalized dense embeddings."""

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int | None = None,
        cache_size: int | None = None,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model_name
        self.batch_size = batch_size or settings.rag_embed_batch_size
        self.cache_size = settings.rag_embed_cache_size if cache_size is None else cache_size
        self._load_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._model = None

    @property
    def is_loaded(self) -> bool:
        """Return True when the underlying SentenceTransformer model is initialized."""
        return self._model is not None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]

                logger.info("Loading embedding model '%s' (one-time)...", self.model_name)
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise RAGIndexError(
                    f"Failed to load SentenceTransformer model '{self.model_name}': {exc}"
                ) from exc

    def warmup(self) -> None:
        """Eagerly load the embedding model once (e.g. during API startup)."""
        self._ensure_loaded()

    def _encode_raw(self, texts: list[str]) -> np.ndarray:
        """Encode texts in a single batched pass under torch.inference_mode() when available."""
        assert self._model is not None
        try:
            import torch  # type: ignore[import-untyped]

            with torch.inference_mode():
                embeddings = self._model.encode(
                    texts,
                    batch_size=self.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
        except ImportError:
            embeddings = self._model.encode(
                texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return np.asarray(embeddings, dtype=np.float32)

    @staticmethod
    def _hash_text(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def clear_cache(self) -> None:
        """Clear cached query embeddings."""
        with self._cache_lock:
            self._cache.clear()

    def encode(self, texts: list[str], use_cache: bool = True) -> np.ndarray:
        """Encode texts in a single batched pass with optional SHA-256 LRU caching."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        if not use_cache or self.cache_size <= 0:
            self._ensure_loaded()
            return self._encode_raw(texts)

        keys = [self._hash_text(t) for t in texts]
        vectors: list[np.ndarray | None] = [None] * len(texts)
        miss_indices: list[int] = []
        miss_texts: list[str] = []
        seen_misses: dict[str, int] = {}

        with self._cache_lock:
            for idx, key in enumerate(keys):
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    vectors[idx] = cached
                elif key not in seen_misses:
                    seen_misses[key] = len(miss_texts)
                    miss_indices.append(idx)
                    miss_texts.append(texts[idx])

        if miss_texts:
            self._ensure_loaded()
            computed = self._encode_raw(miss_texts)
            with self._cache_lock:
                for local_pos, text in enumerate(miss_texts):
                    key = self._hash_text(text)
                    vec = computed[local_pos]
                    self._cache[key] = vec
                    self._cache.move_to_end(key)
                    while len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
                for idx, key in enumerate(keys):
                    if vectors[idx] is None:
                        vectors[idx] = self._cache[key]

        return np.vstack([v for v in vectors if v is not None]).astype(np.float32, copy=False)
