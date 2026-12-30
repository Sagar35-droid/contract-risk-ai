"""Chunking utilities for reference contract clauses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from utils.exceptions import DatasetValidationError


@dataclass(frozen=True)
class ReferenceChunk:
    """Single retrievable reference clause chunk with source metadata."""

    chunk_id: str
    reference_id: str
    category: str
    title: str
    risk_profile: str
    text: str
    guidance: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize chunk metadata for FAISS sidecar storage."""
        return {
            "chunk_id": self.chunk_id,
            "reference_id": self.reference_id,
            "category": self.category,
            "title": self.title,
            "risk_profile": self.risk_profile,
            "text": self.text,
            "guidance": self.guidance,
        }


def chunk_text(text: str, max_words: int = 120, overlap_words: int = 20) -> list[str]:
    """Split long clause text into overlapping word chunks."""
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()]

    step = max(1, max_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        segment = " ".join(words[start : start + max_words]).strip()
        if segment:
            chunks.append(segment)
        if start + max_words >= len(words):
            break
    return chunks


def load_reference_chunks(json_path: str | Path, max_words: int = 120) -> list[ReferenceChunk]:
    """Load reference clauses JSON and produce chunked retrieval objects."""
    path = Path(json_path)
    if not path.exists():
        raise DatasetValidationError(f"Reference clauses file not found: {path}")

    raw_items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list) or not raw_items:
        raise DatasetValidationError("Reference clauses JSON must contain a non-empty list.")

    chunks: list[ReferenceChunk] = []
    seen_ref_ids: set[str] = set()
    for item in raw_items:
        ref_id = str(item.get("id", "")).strip()
        text = str(item.get("text", "")).strip()
        if not ref_id or not text:
            continue
        if ref_id in seen_ref_ids:
            raise DatasetValidationError(f"Duplicate reference clause ID found: '{ref_id}'")
        seen_ref_ids.add(ref_id)
        category = str(item.get("category", "General Provisions")).strip()
        title = str(item.get("title", ref_id)).strip()
        risk_profile = str(item.get("risk_profile", "STANDARD_LOW")).strip()
        guidance = str(item.get("guidance", "")).strip()

        parts = chunk_text(text, max_words=max_words)
        for idx, part in enumerate(parts):
            chunk_id = f"{ref_id}#{idx + 1}" if len(parts) > 1 else ref_id
            chunks.append(
                ReferenceChunk(
                    chunk_id=chunk_id,
                    reference_id=ref_id,
                    category=category,
                    title=title,
                    risk_profile=risk_profile,
                    text=part,
                    guidance=guidance,
                )
            )
    return chunks
