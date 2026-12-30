"""Gemini API integration with grouped batching, bounded concurrency, caching, and validation.

Performance optimizations:
- ``explain_clauses_batch()`` groups multiple clauses into a single structured JSON
  request (default 8 clauses/call) and deduplicates shared RAG reference clauses to
  minimize input tokens and eliminate N sequential HTTP round-trips.
- Multiple batch chunks execute with controlled concurrency (``ThreadPoolExecutor``).
- Applies explicit HTTP timeout, exponential backoff on HTTP 429 / transient errors,
  and a bounded SHA-256 LRU cache to skip duplicate Gemini calls.
- Preserves strict separation: ML owns ``predicted_risk``; Gemini NEVER overrides it.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)

SYSTEM_INSTRUCTION = (
    "You are an educational contract risk-screening assistant. You explain why "
    "segmented contract clauses received their ML-predicted risk categories, strictly "
    "grounded in the supplied retrieved reference clauses. Rules: "
    "(1) Never invent reference clauses or cite IDs not present in the allowed list for that clause. "
    "(2) Never claim a clause is legally invalid, unenforceable, or illegal without sufficient context. "
    "(3) Do NOT change or contradict any clause's supplied ML risk category. "
    "(4) Use cautious educational phrasing ('may expose', 'consider negotiating'). "
    "(5) Return ONLY valid JSON matching the requested schema."
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", flags=re.DOTALL | re.IGNORECASE)


class GeminiClauseExplanation(BaseModel):
    """Validated structured JSON schema for a single clause explanation."""

    risk_explanation: str = Field(min_length=10, max_length=2000)
    potential_risk_reason: str = Field(min_length=10, max_length=2000)
    suggested_improvement: str = Field(min_length=10, max_length=2000)
    cited_reference_ids: list[str] = Field(default_factory=list)
    caution_note: str = Field(
        default="Educational risk screening only; verify with qualified legal counsel.",
        max_length=500,
    )


class GeminiBatchClauseItem(GeminiClauseExplanation):
    """Single item inside a grouped batch JSON response."""

    item_id: str = Field(min_length=1, max_length=64)


class GeminiBatchResponse(BaseModel):
    """Validated container returned by a grouped Gemini call."""

    explanations: list[GeminiBatchClauseItem] = Field(default_factory=list)


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional ```json ... ``` markdown fences around model output."""
    cleaned = raw_text.strip()
    fence_match = _FENCE_RE.match(cleaned)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _is_rate_limit_error(exc: Exception) -> bool:
    """Detect HTTP 429 / quota / RESOURCE_EXHAUSTED errors from Gemini SDK."""
    msg = f"{type(exc).__name__} {exc}".upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "RATE" in msg or "QUOTA" in msg


def _is_retryable_error(exc: Exception) -> bool:
    """Return True only for transient/retryable network or server errors (never 400/401/403/404)."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code in {408, 429, 500, 502, 503, 504}
    msg = f"{type(exc).__name__} {exc}".upper()
    non_retryable_markers = (
        "400 ", "401 ", "403 ", "404 ",
        "BAD_REQUEST", "INVALID_ARGUMENT", "UNAUTHENTICATED",
        "PERMISSION_DENIED", "NOT_FOUND",
    )
    if any(marker in msg for marker in non_retryable_markers):
        return False
    retryable_markers = (
        "429", "500", "502", "503", "504",
        "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED",
        "INTERNAL", "TIMEOUT", "TIMED OUT", "CONNECTION", "RESET",
    )
    return any(marker in msg for marker in retryable_markers)


class GeminiExplainer:
    """Thread-safe ``google-genai`` wrapper supporting batched & cached explanations."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        batch_size: int | None = None,
        max_concurrency: int | None = None,
        timeout_seconds: int | None = None,
        cache_size: int | None = None,
    ) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.gemini_api_key
        self.model = model or settings.gemini_model
        self.max_retries = settings.gemini_max_retries
        self.batch_size = max(1, batch_size or settings.gemini_batch_size)
        self.max_concurrency = max(1, max_concurrency or settings.gemini_max_concurrency)
        self.timeout_seconds = max(5, timeout_seconds or settings.gemini_timeout_seconds)
        self.cache_size = settings.gemini_cache_size if cache_size is None else cache_size

        self._client_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._client = None

    @property
    def is_configured(self) -> bool:
        """Return True when a non-placeholder GEMINI_API_KEY is available."""
        return bool(
            self.api_key
            and self.api_key.strip()
            and "MY_GEMINI" not in self.api_key
            and "your_gemini_api_key" not in self.api_key.lower()
        )

    def _get_client(self):
        if not self.is_configured:
            return None
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is not None:
                return self._client
            from google import genai  # type: ignore[import-untyped]
            from google.genai import types  # type: ignore[import-untyped]

            try:
                http_opts = types.HttpOptions(timeout=self.timeout_seconds * 1000)
                self._client = genai.Client(api_key=self.api_key, http_options=http_opts)
            except TypeError:
                # Compatibility with SDK versions lacking HttpOptions timeout kwarg.
                self._client = genai.Client(api_key=self.api_key)
        return self._client

    def clear_cache(self) -> None:
        """Clear cached clause explanations."""
        with self._cache_lock:
            self._cache.clear()

    def _cache_key(self, item: dict[str, Any]) -> str:
        ref_ids = sorted(str(r.get("reference_id", "")) for r in item.get("references", []) if r.get("reference_id"))
        raw = json.dumps(
            {
                "m": self.model,
                "r": str(item.get("predicted_risk", "")),
                "c": str(item.get("category", "")),
                "t": str(item.get("clause_text", "")).strip(),
                "refs": ref_ids,
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        if self.cache_size <= 0:
            return None
        with self._cache_lock:
            cached = self._cache.get(key)
            if cached is None:
                return None
            self._cache.move_to_end(key)
            return dict(cached)

    def _cache_put(self, key: str, value: dict[str, Any]) -> None:
        if self.cache_size <= 0 or not value.get("gemini_used"):
            return
        with self._cache_lock:
            self._cache[key] = dict(value)
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

    def _build_prompt(
        self,
        clause_text: str,
        category: str,
        predicted_risk: str,
        confidence: float,
        references: list[dict[str, Any]],
    ) -> str:
        ref_block = "\n\n".join(
            f"[{ref.get('reference_id', 'REF')}] {ref.get('title', '')} ({ref.get('category', '')})\n"
            f"Text: {ref.get('text', '')}\n"
            f"Guidance: {ref.get('guidance', '')}"
            for ref in references
        )
        return (
            f"Provide a grounded educational explanation for the clause below.\n\n"
            f"Clause Category: {category}\n"
            f"Fixed ML Predicted Risk (DO NOT MODIFY): {predicted_risk} (confidence: {confidence:.2f})\n"
            f"Clause Text:\n\"\"\"{clause_text}\"\"\"\n\n"
            f"Retrieved Reference Clauses (ONLY cite exact IDs from this list):\n"
            f"{ref_block or 'No reference clauses retrieved.'}\n\n"
            "Return ONLY a JSON object with exact keys:\n"
            "{\n"
            '  "risk_explanation": "string explaining why this clause aligns with the ML risk screening",\n'
            '  "potential_risk_reason": "string naming concrete commercial/operational exposure",\n'
            '  "suggested_improvement": "string suggesting balanced negotiation wording",\n'
            '  "cited_reference_ids": ["exact IDs from Retrieved Reference Clauses above"],\n'
            '  "caution_note": "short reminder that context and legal review matter"\n'
            "}"
        )

    def _build_batch_prompt(self, batch_items: list[tuple[str, dict[str, Any]]]) -> str:
        """Build a compact grouped prompt deduplicating shared reference clauses."""
        shared_refs: dict[str, dict[str, str]] = {}
        clause_payload: list[dict[str, Any]] = []

        for item_id, item in batch_items:
            ref_ids: list[str] = []
            for ref in item.get("references", []):
                ref_id = str(ref.get("reference_id", "")).strip()
                if not ref_id:
                    continue
                ref_ids.append(ref_id)
                if ref_id not in shared_refs:
                    shared_refs[ref_id] = {
                        "title": str(ref.get("title", "")),
                        "category": str(ref.get("category", "")),
                        "text": str(ref.get("text", "")),
                        "guidance": str(ref.get("guidance", "")),
                    }

            clause_payload.append(
                {
                    "item_id": item_id,
                    "category": str(item.get("category", "")),
                    "fixed_ml_risk_do_not_modify": str(item.get("predicted_risk", "")),
                    "ml_confidence": round(float(item.get("confidence", 0.0)), 2),
                    "allowed_reference_ids": ref_ids,
                    "clause_text": str(item.get("clause_text", ""))[:1800],
                }
            )

        body = json.dumps(
            {"shared_reference_clauses": shared_refs, "clauses": clause_payload},
            ensure_ascii=False,
        )
        return (
            "Explain each clause in 'clauses' strictly grounded in 'shared_reference_clauses'. "
            "For every item_id, cite ONLY IDs from its 'allowed_reference_ids' and NEVER change "
            "its 'fixed_ml_risk_do_not_modify'. Keep each field concise (1-3 sentences).\n\n"
            f"{body}\n\n"
            "Return ONLY JSON matching:\n"
            "{\n"
            '  "explanations": [\n'
            "    {\n"
            '      "item_id": "exact item_id from input",\n'
            '      "risk_explanation": "string",\n'
            '      "potential_risk_reason": "string",\n'
            '      "suggested_improvement": "string",\n'
            '      "cited_reference_ids": ["exact allowed IDs"],\n'
            '      "caution_note": "string"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

    def build_fallback_response(
        self,
        predicted_risk: str,
        category: str,
        references: list[dict[str, Any]],
        reason: str,
    ) -> dict[str, Any]:
        """Construct a transparent, reference-grounded fallback when Gemini is unavailable."""
        top_ref = references[0] if references else None
        cited = [str(ref["reference_id"]) for ref in references if ref.get("reference_id")]
        guidance = top_ref.get("guidance", "") if top_ref else ""
        explanation_lead = (
            f"Flagged as UNKNOWN (insufficient text for reliable ML screening) in the '{category}' category."
            if predicted_risk == "UNKNOWN"
            else f"Classified as {predicted_risk} risk in the '{category}' category by the ML screening model."
        )
        return {
            "ml_risk_level": predicted_risk,
            "risk_explanation": (
                f"{explanation_lead} Narrative explanation used local fallback ({reason})."
            ),
            "potential_risk_reason": (
                f"Review this clause against balanced commercial norms in '{category}'."
                + (f" Reference note: {guidance}" if guidance else "")
            ),
            "suggested_improvement": (
                f"Compare with reference clause {top_ref['reference_id']} ({top_ref['title']}) for balanced drafting cues."
                if top_ref
                else "Consider requesting mutual obligations, reasonable caps, and clear written notice periods."
            ),
            "cited_reference_ids": cited[:2],
            "caution_note": "Educational screening only; verify with qualified legal counsel.",
            "gemini_used": False,
            "fallback_reason": reason,
        }

    def parse_and_validate_response(
        self,
        raw_text: str,
        allowed_reference_ids: set[str],
        predicted_risk: str,
    ) -> dict[str, Any]:
        """Parse, Pydantic-validate, and citation-filter raw JSON text for one clause."""
        cleaned = _strip_json_fences(raw_text)
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("Gemini output must be a JSON object.")

        validated = GeminiClauseExplanation.model_validate(data)
        dedup_citations = list(
            dict.fromkeys(ref_id for ref_id in validated.cited_reference_ids if ref_id in allowed_reference_ids)
        )
        return {
            "ml_risk_level": predicted_risk,
            "risk_explanation": validated.risk_explanation.strip(),
            "potential_risk_reason": validated.potential_risk_reason.strip(),
            "suggested_improvement": validated.suggested_improvement.strip(),
            "cited_reference_ids": dedup_citations,
            "caution_note": validated.caution_note.strip(),
            "gemini_used": True,
            "fallback_reason": None,
        }

    def _call_model_json(self, client: Any, prompt: str) -> str:
        from google.genai import types  # type: ignore[import-untyped]

        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise ValueError("Gemini returned an empty response body.")
        return raw_text

    def _run_batch_chunk(
        self,
        client: Any,
        batch_items: list[tuple[str, dict[str, Any]]],
    ) -> dict[str, dict[str, Any]]:
        """Send ONE grouped Gemini call with retries & return per-item validated dicts."""
        prompt = self._build_batch_prompt(batch_items)
        item_lookup = dict(batch_items)
        last_error = "unknown error"

        for attempt in range(self.max_retries + 1):
            try:
                raw_text = self._call_model_json(client, prompt)
                parsed_json = json.loads(_strip_json_fences(raw_text))
                validated_batch = GeminiBatchResponse.model_validate(parsed_json)

                out: dict[str, dict[str, Any]] = {}
                for entry in validated_batch.explanations:
                    source = item_lookup.get(entry.item_id)
                    if source is None:
                        continue
                    allowed_ids = {
                        str(r.get("reference_id", ""))
                        for r in source.get("references", [])
                        if r.get("reference_id")
                    }
                    dedup_citations = list(
                        dict.fromkeys(rid for rid in entry.cited_reference_ids if rid in allowed_ids)
                    )
                    out[entry.item_id] = {
                        "ml_risk_level": str(source["predicted_risk"]),
                        "risk_explanation": entry.risk_explanation.strip(),
                        "potential_risk_reason": entry.potential_risk_reason.strip(),
                        "suggested_improvement": entry.suggested_improvement.strip(),
                        "cited_reference_ids": dedup_citations,
                        "caution_note": entry.caution_note.strip(),
                        "gemini_used": True,
                        "fallback_reason": None,
                    }

                # Fill only missing items with transparent grounded fallback (never drop valid ones).
                for item_id, source in batch_items:
                    if item_id not in out:
                        out[item_id] = self.build_fallback_response(
                            str(source["predicted_risk"]),
                            str(source["category"]),
                            list(source.get("references", [])),
                            reason="Clause omitted from grouped Gemini response",
                        )
                return out
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = f"Invalid Gemini JSON ({type(exc).__name__}): {exc}"
                logger.warning("Gemini batch attempt %d/%d validation failed: %s", attempt + 1, self.max_retries + 1, last_error)
            except Exception as exc:
                rate_limited = _is_rate_limit_error(exc)
                retryable = _is_retryable_error(exc)
                last_error = f"{'Rate limit' if rate_limited else type(exc).__name__}: {exc}"
                logger.warning("Gemini batch attempt %d/%d error (retryable=%s): %s", attempt + 1, self.max_retries + 1, retryable, last_error)
                if not retryable:
                    break
                if attempt < self.max_retries:
                    time.sleep((3.0 * (2 ** attempt)) if rate_limited else (1.2 * (attempt + 1)))
                    continue

            if attempt < self.max_retries:
                time.sleep(0.8 * (attempt + 1))

        return {
            item_id: self.build_fallback_response(
                str(source["predicted_risk"]),
                str(source["category"]),
                list(source.get("references", [])),
                reason=last_error,
            )
            for item_id, source in batch_items
        }

    def explain_clauses_batch(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Explain many clauses using grouped Gemini calls, caching, and bounded concurrency.

        Each item dict expects keys:
            ``clause_text``, ``category``, ``predicted_risk``, ``confidence``, ``references``.
        """
        if not items:
            return []

        if not self.is_configured:
            return [
                self.build_fallback_response(
                    str(item["predicted_risk"]),
                    str(item["category"]),
                    list(item.get("references", [])),
                    reason="GEMINI_API_KEY not configured",
                )
                for item in items
            ]

        client = self._get_client()
        if client is None:
            return [
                self.build_fallback_response(
                    str(item["predicted_risk"]),
                    str(item["category"]),
                    list(item.get("references", [])),
                    reason="Gemini client initialization failed",
                )
                for item in items
            ]

        results: list[dict[str, Any] | None] = [None] * len(items)
        keys = [self._cache_key(item) for item in items]
        pending_by_key: dict[str, list[int]] = {}

        for idx, key in enumerate(keys):
            cached = self._cache_get(key)
            if cached is not None:
                results[idx] = cached
            else:
                pending_by_key.setdefault(key, []).append(idx)

        unique_pending: list[tuple[str, dict[str, Any]]] = [
            (str(indices[0]), items[indices[0]])
            for indices in pending_by_key.values()
        ]
        if not unique_pending:
            return [r for r in results if r is not None]

        chunks = [
            unique_pending[i : i + self.batch_size]
            for i in range(0, len(unique_pending), self.batch_size)
        ]

        batch_outputs: dict[str, dict[str, Any]] = {}
        if len(chunks) == 1 or self.max_concurrency == 1:
            for chunk in chunks:
                batch_outputs.update(self._run_batch_chunk(client, chunk))
        else:
            workers = min(self.max_concurrency, len(chunks))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(self._run_batch_chunk, client, chunk) for chunk in chunks]
                for future in as_completed(futures):
                    batch_outputs.update(future.result())

        for key, indices in pending_by_key.items():
            rep_id = str(indices[0])
            explanation = batch_outputs[rep_id]
            self._cache_put(key, explanation)
            for idx in indices:
                results[idx] = dict(explanation)

        return [r for r in results if r is not None]

    def explain_clause(
        self,
        clause_text: str,
        category: str,
        predicted_risk: str,
        confidence: float,
        references: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Generate a grounded JSON explanation for a single clause with cache & retries."""
        if not self.is_configured:
            return self.build_fallback_response(
                predicted_risk, category, references, reason="GEMINI_API_KEY not configured"
            )

        item = {
            "clause_text": clause_text,
            "category": category,
            "predicted_risk": predicted_risk,
            "confidence": confidence,
            "references": references,
        }
        cache_key = self._cache_key(item)
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached

        client = self._get_client()
        if client is None:
            return self.build_fallback_response(
                predicted_risk, category, references, reason="Gemini client initialization failed"
            )

        prompt = self._build_prompt(clause_text, category, predicted_risk, confidence, references)
        allowed_ids = {str(ref.get("reference_id", "")) for ref in references if ref.get("reference_id")}
        last_error = "unknown error"

        for attempt in range(self.max_retries + 1):
            try:
                raw_text = self._call_model_json(client, prompt)
                parsed = self.parse_and_validate_response(
                    raw_text=raw_text,
                    allowed_reference_ids=allowed_ids,
                    predicted_risk=predicted_risk,
                )
                self._cache_put(cache_key, parsed)
                return parsed
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = f"Invalid Gemini JSON ({type(exc).__name__}): {exc}"
                logger.warning("Gemini attempt %d/%d validation failed: %s", attempt + 1, self.max_retries + 1, last_error)
            except Exception as exc:
                rate_limited = _is_rate_limit_error(exc)
                retryable = _is_retryable_error(exc)
                last_error = f"{'Rate limit' if rate_limited else type(exc).__name__}: {exc}"
                logger.warning("Gemini attempt %d/%d error (retryable=%s): %s", attempt + 1, self.max_retries + 1, retryable, last_error)
                if not retryable:
                    break
                if attempt < self.max_retries:
                    time.sleep((3.0 * (2 ** attempt)) if rate_limited else (1.2 * (attempt + 1)))
                    continue

            if attempt < self.max_retries:
                time.sleep(0.8 * (attempt + 1))

        return self.build_fallback_response(predicted_risk, category, references, reason=last_error)
