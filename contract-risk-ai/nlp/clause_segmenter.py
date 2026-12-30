"""Contract clause segmentation, deduplication, and category identification."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from nlp.text_preprocessing import normalize_whitespace

SECTION_HEADER_RE = re.compile(
    r"(?:^|\n)(?=(?:"
    r"(?:SECTION|Section|ARTICLE|Article|CLAUSE|Clause)\s+\d+(?:\.\d+)*[:.\-\s]+|"
    r"\d+(?:\.\d+)*\.\s+[A-Z][A-Za-z0-9,&/\-\s]{2,60}(?:[:.]|\n)|"
    r"[A-Z][A-Z\s,&/\-]{4,50}(?:\n|$)"
    r"))"
)

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Limitation of Liability": (
        "liability", "consequential damages", "indirect damages", "cap", "aggregate liability", "disclaims all liability",
    ),
    "Indemnification": (
        "indemnify", "indemnification", "hold harmless", "defend", "third-party claim",
    ),
    "Termination": (
        "terminate", "termination", "material breach", "cure period", "suspend", "exit fee", "cancel",
    ),
    "Auto-Renewal": (
        "auto-renew", "automatically renew", "renewal", "non-renewal", "evergreen", "successive terms",
    ),
    "Confidentiality": (
        "confidential", "non-disclosure", "trade secret", "proprietary information", "discloser",
    ),
    "Intellectual Property": (
        "intellectual property", "copyright", "patent", "trademark", "deliverables", "royalty-free", "license",
    ),
    "Payment Terms": (
        "invoice", "payment", "net 30", "net 60", "late fee", "interest", "non-refundable", "fees", "retainer",
    ),
    "Data Privacy & Security": (
        "personal data", "breach", "soc 2", "iso 27001", "gdpr", "encryption", "sub-processor", "security incident", "backup",
    ),
    "Governing Law & Dispute": (
        "governing law", "jurisdiction", "arbitration", "jury", "venue", "dispute", "delaware", "statute of limitations",
    ),
    "Warranties & SLA": (
        "warranty", "warranties", "uptime", "service level", "sla", "as is", "merchantability", "downtime",
    ),
    "Non-Compete & Exclusivity": (
        "non-compete", "non-solicitation", "exclusive", "exclusivity", "competing",
    ),
    "Assignment & Modification": (
        "assign", "assignment", "amend", "amendment", "modify", "modification", "entire agreement",
    ),
    "Force Majeure": (
        "force majeure", "beyond reasonable control", "act of god", "natural disaster",
    ),
}


@dataclass(frozen=True)
class ContractClause:
    """Single segmented clause extracted from a contract."""

    clause_number: str
    heading: str
    category: str
    text: str


@dataclass(frozen=True)
class SegmentationResult:
    """Structured segmentation result including duplicate/truncation counts."""

    clauses: list[ContractClause]
    duplicates_removed: int = 0
    truncated: bool = False


def identify_clause_category(text: str, heading: str = "") -> str:
    """Infer the closest legal clause category using keyword overlap."""
    haystack = f"{heading} {text}".lower()
    best_category = "General Provisions"
    best_score = 0

    for category, keywords in CATEGORY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in haystack)
        if score > best_score:
            best_score = score
            best_category = category

    return best_category


def _split_heading_and_body(block: str, index: int) -> tuple[str, str, str]:
    """Extract optional section number and heading from a raw clause block."""
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    if not lines:
        return (str(index), f"Clause {index}", "")

    first_line = lines[0]
    match = re.match(
        r"^(?:(?:SECTION|Section|ARTICLE|Article|CLAUSE|Clause)\s+)?(\d+(?:\.\d+)*)[.)\s:\-]*(.+)?$",
        first_line,
    )
    if match:
        clause_number = match.group(1)
        remainder = (match.group(2) or "").strip(" :.-")
        if len(lines) > 1 and len(remainder) <= 65:
            return (clause_number, remainder or f"Section {clause_number}", " ".join(lines[1:]).strip())
        inline = re.match(r"^([A-Za-z][A-Za-z0-9,&/\-\s]{2,55})[:.]\s+(.*)$", remainder)
        if inline:
            body_parts = [inline.group(2).strip(), *lines[1:]]
            return (clause_number, inline.group(1).strip(), " ".join(body_parts).strip())
        return (clause_number, f"Section {clause_number}", " ".join([remainder, *lines[1:]]).strip())

    if len(lines) > 1 and len(first_line) <= 60 and (first_line.isupper() or first_line.endswith(":")):
        return (str(index), first_line.rstrip(":").title(), " ".join(lines[1:]).strip())

    return (str(index), f"Clause {index}", " ".join(lines).strip())


def _clause_fingerprint(text: str) -> str:
    """Compute normalized fingerprint to detect repeated/duplicate boilerplate clauses."""
    norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", text.lower())).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def segment_clauses_with_stats(
    raw_text: str,
    min_clause_chars: int = 35,
    max_clauses: int = 60,
    deduplicate: bool = True,
) -> SegmentationResult:
    """Segment contract text into deduplicated clauses with processing stats."""
    normalized = normalize_whitespace(raw_text)
    if not normalized:
        return SegmentationResult(clauses=[], duplicates_removed=0, truncated=False)

    raw_blocks = [block.strip() for block in SECTION_HEADER_RE.split(normalized) if block.strip()]
    if len(raw_blocks) <= 1:
        raw_blocks = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]

    clauses: list[ContractClause] = []
    seen_hashes: set[str] = set()
    duplicates_removed = 0

    for idx, block in enumerate(raw_blocks, start=1):
        clause_number, heading, body = _split_heading_and_body(block, idx)
        candidate_text = body if len(body) >= min_clause_chars else block.strip()
        if len(candidate_text) < min_clause_chars:
            continue

        if deduplicate:
            fp = _clause_fingerprint(candidate_text)
            if fp in seen_hashes:
                duplicates_removed += 1
                continue
            seen_hashes.add(fp)

        category = identify_clause_category(candidate_text, heading=heading)
        if heading.startswith("Clause ") or heading.startswith("Section "):
            heading = f"{heading} — {category}" if category != "General Provisions" else heading

        clauses.append(
            ContractClause(
                clause_number=clause_number,
                heading=heading[:120],
                category=category,
                text=candidate_text,
            )
        )

    if not clauses and len(normalized) >= min_clause_chars:
        category = identify_clause_category(normalized)
        clauses.append(
            ContractClause(
                clause_number="1",
                heading=category,
                category=category,
                text=normalized,
            )
        )

    truncated = len(clauses) > max_clauses
    if truncated:
        clauses = clauses[:max_clauses]

    return SegmentationResult(
        clauses=clauses,
        duplicates_removed=duplicates_removed,
        truncated=truncated,
    )


def segment_clauses(raw_text: str, min_clause_chars: int = 35, max_clauses: int = 60) -> list[ContractClause]:
    """Convenience wrapper returning only the deduplicated list of clauses."""
    return segment_clauses_with_stats(
        raw_text,
        min_clause_chars=min_clause_chars,
        max_clauses=max_clauses,
        deduplicate=True,
    ).clauses
