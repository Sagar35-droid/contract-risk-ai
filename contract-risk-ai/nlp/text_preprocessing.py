"""Deterministic, legal-aware text normalization and NLP preprocessing utilities.

Design goals:
- Zero runtime dependency on optional NLTK corpus downloads so training and
  inference behave identically across every environment.
- Explicitly protects legal negations, obligations, modal verbs, exceptions,
  quantifiers, numeric limits, percentages, multipliers, and monetary amounts.
- Kept strictly separate from ML model training/prediction logic so preprocessing
  remains reusable and testable across NLP, ML, and RAG components.
"""

from __future__ import annotations

import re

STOPWORD_POLICY_VERSION = "legal-deterministic-v2"

# Minimal, carefully reviewed stopword set containing only low-signal syntactic glue.
# Never add legal negations, modal/obligation verbs, exceptions, or quantifiers here.
LEGAL_SAFE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "am", "are", "at", "be", "been", "being", "by",
        "did", "do", "does", "for", "from", "had", "has", "have", "he", "her",
        "here", "him", "his", "in", "into", "is", "it", "its", "of", "on",
        "onto", "or", "our", "she", "that", "the", "their", "them", "there",
        "these", "they", "this", "those", "to", "us", "was", "we", "were",
        "which", "who", "whom", "whose", "you", "your",
    }
)

# Legally consequential terms explicitly guarded against accidental stopword removal.
LEGAL_PROTECTED_TERMS: frozenset[str] = frozenset(
    {
        # Negations
        "no", "not", "nor", "neither", "never", "none", "nothing", "without",
        "lack", "lacks", "lacking", "absent", "cannot",
        # Obligations & modality
        "shall", "must", "may", "should", "will", "would", "required",
        "requires", "obligated", "obligation", "mandatory", "prohibited",
        "forbidden", "waive", "waives", "waiver", "disclaim", "disclaims",
        # Exceptions, conditions & quantifiers
        "except", "unless", "until", "provided", "subject", "regardless",
        "notwithstanding", "excluding", "exclude", "excludes", "including",
        "include", "beyond", "above", "below", "over", "under", "only",
        "sole", "solely", "entire", "all", "any", "both", "each", "either",
        "other", "own", "same", "even", "before", "after", "prior", "during",
        "within", "more", "less", "most", "least", "exceed", "maximum",
        "minimum", "cap", "capped", "uncapped", "unlimited", "zero", "mutual",
        "unilateral", "non", "as-is", "as-available", "pro-rata",
    }
)

# Hard safety invariant verified at import time.
assert LEGAL_SAFE_STOPWORDS.isdisjoint(LEGAL_PROTECTED_TERMS), (
    "Overlap detected between LEGAL_SAFE_STOPWORDS and LEGAL_PROTECTED_TERMS: "
    f"{sorted(LEGAL_SAFE_STOPWORDS & LEGAL_PROTECTED_TERMS)}"
)

# Public alias maintained for backwards compatibility with existing imports.
DEFAULT_STOPWORDS: frozenset[str] = LEGAL_SAFE_STOPWORDS
STOPWORDS: frozenset[str] = LEGAL_SAFE_STOPWORDS

# Precompiled regex patterns for deterministic normalization & throughput.
_SPACES_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_CURLY_APOS_RE = re.compile(r"[\u2018\u2019\u201b\u02bc]")
_DASH_VARIANTS_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015]")
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")

# Preserve important contractions by expanding negations BEFORE punctuation stripping.
_CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bshan't\b"), "shall not"),
    (re.compile(r"\bdon't\b"), "do not"),
    (re.compile(r"\bdoesn't\b"), "does not"),
    (re.compile(r"\bdidn't\b"), "did not"),
    (re.compile(r"\bshouldn't\b"), "should not"),
    (re.compile(r"\bwouldn't\b"), "would not"),
    (re.compile(r"\bmustn't\b"), "must not"),
    (re.compile(r"\bisn't\b"), "is not"),
    (re.compile(r"\baren't\b"), "are not"),
    (re.compile(r"\bwasn't\b"), "was not"),
    (re.compile(r"\bweren't\b"), "were not"),
    (re.compile(r"\bhaven't\b"), "have not"),
    (re.compile(r"\bhasn't\b"), "has not"),
    (re.compile(r"\bhadn't\b"), "had not"),
    (re.compile(r"\bmayn't\b"), "may not"),
)

# Preserve multi-word legal expressions as canonical hyphenated tokens so stopwords
# like "as" never erase expressions such as "AS IS" or "AS AVAILABLE".
_LEGAL_PHRASE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bas\s+is\b"), "as-is"),
    (re.compile(r"\bas\s+available\b"), "as-available"),
    (re.compile(r"\bpro\s+rata\b"), "pro-rata"),
    (re.compile(r"\bnet\s+(\d+)\b"), r"net-\1"),
)

_POSSESSIVE_RE = re.compile(r"'s\b")
_NON_LEGAL_CHAR_RE = re.compile(r"[^a-z0-9$%.\-\s]")
_ISOLATED_DOT_RE = re.compile(r"(?<!\d)\.(?!\d)|\.(?!\d)|(?<!\d)\.")
_EDGE_HYPHEN_RE = re.compile(r"(?<![a-z0-9])-+|-+(?![a-z0-9])")
_COLLAPSE_WS_RE = re.compile(r"\s+")

# Token pattern preserves:
# - Currency values with optional decimals: $100, $50000, $12.50
# - Percentages with optional decimals: 50%, 1.0%, 99.5%
# - Multipliers: 2x, 3x
# - Decimal / integer limits: 12, 90, 5, 7, 1.5
# - Words & hyphenated legal compounds: non-refundable, as-is, third-party
_TOKEN_RE = re.compile(
    r"\$\d+(?:\.\d+)?|\d+(?:\.\d+)?%|\d+x|[a-z0-9]+(?:-[a-z0-9]+)*"
)


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace while keeping clean paragraph spacing."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _SPACES_RE.sub(" ", cleaned)
    cleaned = _MULTI_NL_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def clean_contract_text(text: str) -> str:
    """Normalize text deterministically while preserving legal semantics and numbers.

    Preserves:
    - Negations (``no``, ``not``, ``without``, ``never``, ``cannot``).
    - Obligations and exceptions (``shall``, ``must``, ``may``, ``except``, ``unless``).
    - Multi-word legal phrases (``as-is``, ``as-available``, ``pro-rata``, ``net-30``).
    - Numeric limits, decimals, percentages, multipliers, and currency amounts
      (e.g., ``$50000``, ``1.0%``, ``99.5%``, ``5``, ``7``, ``2x``).
    """
    if not text or not isinstance(text, str):
        return ""

    normalized = normalize_whitespace(text)
    if not normalized:
        return ""

    lowered = _CURLY_APOS_RE.sub("'", normalized.lower())
    lowered = _DASH_VARIANTS_RE.sub("-", lowered)

    for pattern, replacement in _CONTRACTIONS:
        lowered = pattern.sub(replacement, lowered)
    lowered = _POSSESSIVE_RE.sub("", lowered)

    # Collapse thousands commas inside numbers ($50,000 -> $50000) before punctuation cleanup.
    while True:
        updated = _THOUSANDS_COMMA_RE.sub("", lowered)
        if updated == lowered:
            break
        lowered = updated

    for pattern, replacement in _LEGAL_PHRASE_PATTERNS:
        lowered = pattern.sub(replacement, lowered)

    lowered = _NON_LEGAL_CHAR_RE.sub(" ", lowered)
    lowered = _ISOLATED_DOT_RE.sub(" ", lowered)
    lowered = _EDGE_HYPHEN_RE.sub(" ", lowered)
    return _COLLAPSE_WS_RE.sub(" ", lowered).strip()


def tokenize(text: str) -> list[str]:
    """Tokenize normalized contract text into clean word, phrase, and numeric tokens."""
    cleaned = clean_contract_text(text)
    if not cleaned:
        return []
    return _TOKEN_RE.findall(cleaned)


def _keep_token(tok: str, remove_stopwords: bool, stopwords: frozenset[str]) -> bool:
    """Keep all numeric/currency/percentage tokens (including single digits) and non-stopwords."""
    if not tok:
        return False
    if remove_stopwords and tok in stopwords:
        return False
    # Always retain single-digit numeric limits (e.g., "5" years, "7" days, "0" liability).
    if len(tok) == 1:
        return tok.isdigit()
    return True


def preprocess_for_ml(text: str, remove_stopwords: bool = True) -> str:
    """Produce a deterministic cleaned token string suitable for TF-IDF vectorization."""
    tokens = tokenize(text)
    if not tokens:
        return ""
    if remove_stopwords:
        tokens = [tok for tok in tokens if _keep_token(tok, True, STOPWORDS)]
    return " ".join(tokens)


def preprocess_batch_for_ml(texts: list[str], remove_stopwords: bool = True) -> list[str]:
    """Preprocess a batch of contract clauses with exact parity to ``preprocess_for_ml``."""
    return [preprocess_for_ml(text, remove_stopwords=remove_stopwords) for text in texts]

