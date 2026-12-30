"""PDF validation, selective per-page OCR fallback, caching, and text extraction.

Performance optimizations:
- Single pass over pages to collect embedded text and identify ONLY sparse/scanned
  pages that genuinely require OCR (mixed digital + scanned PDFs skip OCR on text pages).
- Renders OCR pages in grayscale at configurable scale (default 1.5 instead of 2.0)
  to cut bitmap memory and Tesseract latency while maintaining legibility.
- Bounded in-memory SHA-256 cache avoids re-parsing identical PDFs on repeated uploads.
- Reports stage timings (``extraction_ms``, ``ocr_ms``) for profiling.
"""

from __future__ import annotations

import hashlib
import io
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config.settings import get_settings
from utils.exceptions import EmptyDocumentError, PDFExtractionError
from utils.logger import get_logger

logger = get_logger(__name__)

PDF_MAGIC_HEADER = b"%PDF-"

_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_SPACES_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_UNSAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._\- ]+")

_CACHE_LOCK = threading.Lock()
_EXTRACTION_CACHE: OrderedDict[str, ExtractedDocument] = OrderedDict()


@dataclass(frozen=True)
class ExtractedDocument:
    """Result returned by PDF extraction."""

    filename: str
    page_count: int
    processed_pages: int
    raw_text: str
    char_count: int
    word_count: int
    is_scanned_detected: bool = False
    ocr_used: bool = False
    ocr_pages_count: int = 0
    truncated_pages: bool = False
    extraction_ms: float = 0.0
    ocr_ms: float = 0.0
    cache_hit: bool = False
    sha256_hash: str = ""


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal segments and unsafe control characters."""
    base = Path(filename or "contract.pdf").name
    cleaned = _UNSAFE_NAME_RE.sub("_", base).strip(" ._")
    if not cleaned:
        cleaned = "contract.pdf"
    return cleaned[:200]


def validate_pdf_bytes(file_bytes: bytes, filename: str) -> None:
    """Validate basic PDF integrity, extension, and size constraints."""
    settings = get_settings()
    safe_name = sanitize_filename(filename)
    if not safe_name.lower().endswith(".pdf"):
        raise PDFExtractionError(
            f"Unsupported file type for '{safe_name}'. Only PDF files are accepted."
        )

    if not file_bytes:
        raise PDFExtractionError("Uploaded PDF file is empty (0 bytes).")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise PDFExtractionError(
            f"PDF size ({len(file_bytes) / (1024 * 1024):.2f} MB) exceeds limit of {settings.max_upload_mb} MB."
        )

    if not file_bytes.lstrip()[:5].startswith(PDF_MAGIC_HEADER):
        raise PDFExtractionError("File does not appear to be a valid PDF document (invalid header).")


def _clean_pdf_artifacts(text: str) -> str:
    """Remove common PDF extraction artifacts without altering legal meaning."""
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACES_RE.sub(" ", text)
    text = _MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def _cache_get(sha256_hash: str) -> ExtractedDocument | None:
    with _CACHE_LOCK:
        cached = _EXTRACTION_CACHE.get(sha256_hash)
        if cached is None:
            return None
        _EXTRACTION_CACHE.move_to_end(sha256_hash)
        return cached


def _cache_put(sha256_hash: str, doc: ExtractedDocument, max_size: int) -> None:
    if max_size <= 0:
        return
    with _CACHE_LOCK:
        _EXTRACTION_CACHE[sha256_hash] = doc
        _EXTRACTION_CACHE.move_to_end(sha256_hash)
        while len(_EXTRACTION_CACHE) > max_size:
            _EXTRACTION_CACHE.popitem(last=False)


def clear_pdf_cache() -> None:
    """Clear the in-memory PDF extraction cache (useful for tests/benchmarks)."""
    with _CACHE_LOCK:
        _EXTRACTION_CACHE.clear()


def _try_ocr_selected_pages(
    file_bytes: bytes,
    page_indices: list[int],
    render_scale: float = 1.5,
) -> tuple[dict[int, str], float]:
    """Run OCR ONLY on specific sparse/scanned page indices.

    Returns ``(page_index_to_text, ocr_elapsed_ms)``.
    """
    if not page_indices:
        return {}, 0.0

    t0 = time.perf_counter()
    try:
        import pypdfium2 as pdfium  # type: ignore[import-untyped]
        import pytesseract  # type: ignore[import-untyped]
    except ImportError:
        logger.info("OCR fallback skipped: install 'pypdfium2', 'pytesseract', and system Tesseract OCR.")
        return {}, 0.0

    results: dict[int, str] = {}
    pdf_doc = None
    try:
        pdf_doc = pdfium.PdfDocument(file_bytes)
        for idx in page_indices:
            if idx < 0 or idx >= len(pdf_doc):
                continue
            page = pdf_doc[idx]
            bitmap = page.render(scale=render_scale, grayscale=True)
            pil_image = bitmap.to_pil()
            page_text = pytesseract.image_to_string(pil_image, config="--psm 6") or ""
            cleaned = page_text.strip()
            if cleaned:
                results[idx] = cleaned
    except Exception as exc:
        logger.warning("Selective OCR fallback failed: %s", exc)
    finally:
        if pdf_doc is not None:
            close_fn = getattr(pdf_doc, "close", None)
            if callable(close_fn):
                close_fn()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return results, elapsed_ms


def is_likely_scanned_pdf(page_count: int, char_count: int, threshold_per_page: int = 25) -> bool:
    """Heuristic check indicating whether a PDF lacks embedded text layers."""
    if page_count <= 0:
        return False
    return (char_count / page_count) < threshold_per_page


def extract_text_from_pdf_bytes(
    file_bytes: bytes,
    filename: str = "contract.pdf",
    use_cache: bool = True,
) -> ExtractedDocument:
    """Extract, validate, and selectively OCR text from raw PDF bytes."""
    t_start = time.perf_counter()
    safe_name = sanitize_filename(filename)
    validate_pdf_bytes(file_bytes, safe_name)
    settings = get_settings()

    sha256_hash = hashlib.sha256(file_bytes).hexdigest()
    if use_cache:
        cached = _cache_get(sha256_hash)
        if cached is not None:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            logger.info("PDF cache HIT for '%s' (%.2f ms).", safe_name, elapsed_ms)
            return ExtractedDocument(
                filename=safe_name,
                page_count=cached.page_count,
                processed_pages=cached.processed_pages,
                raw_text=cached.raw_text,
                char_count=cached.char_count,
                word_count=cached.word_count,
                is_scanned_detected=cached.is_scanned_detected,
                ocr_used=cached.ocr_used,
                ocr_pages_count=cached.ocr_pages_count,
                truncated_pages=cached.truncated_pages,
                extraction_ms=round(elapsed_ms, 2),
                ocr_ms=0.0,
                cache_hit=True,
                sha256_hash=sha256_hash,
            )

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except (PdfReadError, OSError, ValueError) as exc:
        logger.warning("Failed to open PDF '%s': %s", safe_name, exc)
        raise PDFExtractionError("PDF document appears corrupted or unreadable.") from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
            if decrypted == 0:
                raise PDFExtractionError("PDF document is password-protected and cannot be read.")
        except Exception as exc:
            raise PDFExtractionError("PDF document is encrypted and cannot be decrypted.") from exc

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise EmptyDocumentError("PDF document contains 0 pages.")

    truncated = total_pages > settings.max_pdf_pages
    pages_to_process = min(total_pages, settings.max_pdf_pages)
    if truncated:
        logger.warning(
            "Large PDF '%s' (%d pages) truncated to max_pdf_pages=%d.",
            safe_name,
            total_pages,
            settings.max_pdf_pages,
        )

    # Single pass over pages: collect text and flag ONLY sparse pages for OCR.
    page_texts: list[str] = [""] * pages_to_process
    sparse_page_indices: list[int] = []
    raw_char_total = 0

    for idx in range(pages_to_process):
        try:
            content = (reader.pages[idx].extract_text() or "").strip()
        except Exception as exc:  # pragma: no cover - defensive for malformed pages
            logger.warning("Skipping unreadable page %d in '%s': %s", idx + 1, safe_name, exc)
            content = ""
        page_texts[idx] = content
        raw_char_total += len(content)
        if len(content) < settings.min_chars_per_page_ocr_trigger:
            sparse_page_indices.append(idx)

    scanned = is_likely_scanned_pdf(
        pages_to_process,
        raw_char_total,
        threshold_per_page=settings.min_chars_per_page_ocr_trigger,
    )
    ocr_used = False
    ocr_pages_count = 0
    ocr_ms = 0.0

    # Selective OCR: only run on sparse pages (capped by ocr_max_pages).
    if sparse_page_indices and settings.enable_ocr_fallback:
        targets = sparse_page_indices[: settings.ocr_max_pages]
        logger.info(
            "Selective OCR triggered for %d/%d sparse page(s) in '%s'.",
            len(targets),
            pages_to_process,
            safe_name,
        )
        ocr_results, ocr_ms = _try_ocr_selected_pages(
            file_bytes,
            targets,
            render_scale=settings.ocr_render_scale,
        )
        for idx, ocr_text in ocr_results.items():
            if len(ocr_text) > len(page_texts[idx]):
                page_texts[idx] = ocr_text
                ocr_pages_count += 1
        ocr_used = ocr_pages_count > 0

    combined = _clean_pdf_artifacts("\n\n".join(text for text in page_texts if text))
    if len(combined) < settings.min_extracted_chars:
        if scanned:
            raise EmptyDocumentError(
                "PDF appears to be a scanned image document with insufficient embedded text. "
                "Install 'pypdfium2', 'pytesseract', and Tesseract OCR (or run OCR first) to analyze it."
            )
        raise EmptyDocumentError(
            "Extracted PDF text is empty or too short to analyze (minimum "
            f"{settings.min_extracted_chars} characters)."
        )

    words = combined.split()
    total_ms = (time.perf_counter() - t_start) * 1000.0
    doc = ExtractedDocument(
        filename=safe_name,
        page_count=total_pages,
        processed_pages=pages_to_process,
        raw_text=combined,
        char_count=len(combined),
        word_count=len(words),
        is_scanned_detected=scanned,
        ocr_used=ocr_used,
        ocr_pages_count=ocr_pages_count,
        truncated_pages=truncated,
        extraction_ms=round(total_ms, 2),
        ocr_ms=round(ocr_ms, 2),
        cache_hit=False,
        sha256_hash=sha256_hash,
    )

    if use_cache:
        _cache_put(sha256_hash, doc, max_size=settings.pdf_cache_size)

    logger.info(
        "PDF extraction '%s': %d chars, %d/%d pages, scanned=%s, ocr_pages=%d, extract=%.1fms, ocr=%.1fms.",
        safe_name,
        len(combined),
        pages_to_process,
        total_pages,
        scanned,
        ocr_pages_count,
        total_ms,
        ocr_ms,
    )
    return doc


def extract_text_from_pdf_path(path: str | Path) -> ExtractedDocument:
    """Convenience wrapper to read and extract text from a local PDF path."""
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise PDFExtractionError(f"PDF file not found: {pdf_path}")
    return extract_text_from_pdf_bytes(pdf_path.read_bytes(), filename=pdf_path.name)
