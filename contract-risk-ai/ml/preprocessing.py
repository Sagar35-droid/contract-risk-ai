"""Dataset loading, strict validation, duplicate/conflict auditing, and quality reporting.

Key guarantees:
- Detects missing/blank text, short clauses, invalid labels, and missing values BEFORE
  casting values to strings.
- Distinguishes exact duplicate clauses from normalized duplicate clauses.
- Detects conflicting risk labels assigned to identical normalized clauses and NEVER
  silently discards them (raises ``DatasetValidationError`` by default).
- TF-IDF fitting is intentionally NOT performed here; preprocessing and vectorization
  run inside the scikit-learn ``Pipeline`` in ``ml.train`` to prevent leakage.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import logging
from nlp.text_preprocessing import STOPWORD_POLICY_VERSION, preprocess_for_ml
from utils.exceptions import DatasetValidationError

try:
    from utils.logger import get_logger

    logger = get_logger(__name__)
except ImportError:  # Allows stdlib-only dataset auditing without pydantic installed.
    logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {"clause_text", "risk_level"}
VALID_RISK_LABELS = ("LOW", "MEDIUM", "HIGH")
VALID_RISK_LABEL_SET = frozenset(VALID_RISK_LABELS)
_NULL_SENTINELS = frozenset({"", "nan", "none", "null", "n/a", "na"})


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    text = str(value).strip()
    return text.lower() in _NULL_SENTINELS


def audit_dataset_csv(
    csv_path: str | Path,
    *,
    min_clause_chars: int = 15,
    on_conflicts: str = "raise",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate a CSV dataset using only the Python standard library.

    Args:
        csv_path: Path to the raw CSV dataset.
        min_clause_chars: Minimum raw character count for a clause to be valid.
        on_conflicts: Policy for conflicting labels on identical normalized text:
            - ``"raise"`` (default): raise ``DatasetValidationError`` (never silently drop).
            - ``"quarantine"``: exclude ALL rows in conflicting groups and record them.

    Returns:
        Tuple of ``(clean_rows, quality_report)``.
    """
    if on_conflicts not in {"raise", "quarantine"}:
        raise ValueError("on_conflicts must be either 'raise' or 'quarantine'.")

    path = Path(csv_path)
    if not path.exists():
        raise DatasetValidationError(f"Dataset file not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        missing_cols = sorted(REQUIRED_COLUMNS - set(columns))
        if missing_cols:
            raise DatasetValidationError(f"Dataset is missing required columns: {missing_cols}")
        raw_rows = list(reader)

    missing_values: dict[str, int] = {col: 0 for col in columns}
    empty_text_rows: list[int] = []
    short_text_rows: list[int] = []
    invalid_label_rows: list[dict[str, Any]] = []
    empty_after_preprocess_rows: list[int] = []

    exact_text_seen: dict[str, int] = {}
    exact_duplicates: list[dict[str, Any]] = []
    valid_candidates: list[dict[str, Any]] = []

    for idx, row in enumerate(raw_rows, start=2):  # 1-based CSV header is row 1
        for col in columns:
            if _is_missing(row.get(col)):
                missing_values[col] += 1

        raw_text_val = row.get("clause_text")
        raw_label_val = row.get("risk_level")
        raw_category_val = row.get("category")
        clause_id = (str(row.get("clause_id") or "").strip()) or f"ROW-{idx}"

        if _is_missing(raw_text_val):
            empty_text_rows.append(idx)
            continue

        clause_text = str(raw_text_val).strip()
        if len(clause_text) < min_clause_chars:
            short_text_rows.append(idx)
            continue

        if _is_missing(raw_label_val):
            invalid_label_rows.append({"row": idx, "clause_id": clause_id, "label": str(raw_label_val)})
            continue

        risk_label = str(raw_label_val).strip().upper()
        if risk_label not in VALID_RISK_LABEL_SET:
            invalid_label_rows.append({"row": idx, "clause_id": clause_id, "label": risk_label})
            continue

        category = "General Provisions" if _is_missing(raw_category_val) else str(raw_category_val).strip()

        cleaned_text = preprocess_for_ml(clause_text)
        if not cleaned_text:
            empty_after_preprocess_rows.append(idx)
            continue

        if clause_text in exact_text_seen:
            exact_duplicates.append(
                {
                    "row": idx,
                    "clause_id": clause_id,
                    "first_row": exact_text_seen[clause_text],
                    "risk_level": risk_label,
                }
            )
        else:
            exact_text_seen[clause_text] = idx

        valid_candidates.append(
            {
                "row": idx,
                "clause_id": clause_id,
                "category": category,
                "clause_text": clause_text,
                "risk_level": risk_label,
                "label_rationale": "" if _is_missing(row.get("label_rationale")) else str(row.get("label_rationale")).strip(),
                "cleaned_text": cleaned_text,
            }
        )

    # Group valid rows by normalized text to detect BOTH duplicates and conflicting labels.
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in valid_candidates:
        groups[item["cleaned_text"]].append(item)

    conflicting_label_groups: list[dict[str, Any]] = []
    normalized_duplicates: list[dict[str, Any]] = []
    clean_rows: list[dict[str, Any]] = []
    quarantined_rows = 0

    for cleaned_text, group in groups.items():
        distinct_labels = sorted({item["risk_level"] for item in group})
        if len(group) > 1:
            normalized_duplicates.append(
                {
                    "cleaned_preview": cleaned_text[:100],
                    "count": len(group),
                    "clause_ids": [item["clause_id"] for item in group],
                    "rows": [item["row"] for item in group],
                    "labels": [item["risk_level"] for item in group],
                    "conflicting_labels": len(distinct_labels) > 1,
                }
            )

        if len(distinct_labels) > 1:
            conflicting_label_groups.append(
                {
                    "cleaned_preview": cleaned_text[:120],
                    "distinct_labels": distinct_labels,
                    "clause_ids": [item["clause_id"] for item in group],
                    "rows": [item["row"] for item in group],
                    "entries": [
                        {"row": item["row"], "clause_id": item["clause_id"], "risk_level": item["risk_level"]}
                        for item in group
                    ],
                }
            )
            if on_conflicts == "quarantine":
                quarantined_rows += len(group)
            continue

        # Safe deduplication: all copies share the exact same validated risk label.
        clean_rows.append(group[0])

    class_counts = {label: sum(1 for r in clean_rows if r["risk_level"] == label) for label in VALID_RISK_LABELS}
    category_counts = dict(Counter(r["category"] for r in clean_rows).most_common())
    word_counts = [len(r["clause_text"].split()) for r in clean_rows]
    word_stats = (
        {
            "min": int(min(word_counts)),
            "max": int(max(word_counts)),
            "mean": round(sum(word_counts) / len(word_counts), 2),
            "median": round(float(statistics.median(word_counts)), 2),
        }
        if word_counts
        else {"min": 0, "max": 0, "mean": 0.0, "median": 0.0}
    )

    quality_report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(path),
        "preprocessing_policy": STOPWORD_POLICY_VERSION,
        "columns": columns,
        "raw_row_count": len(raw_rows),
        "valid_candidate_rows": len(valid_candidates),
        "clean_unique_rows": len(clean_rows),
        "missing_values_raw": missing_values,
        "empty_text_row_count": len(empty_text_rows),
        "empty_text_rows": empty_text_rows,
        "short_text_row_count": len(short_text_rows),
        "short_text_rows": short_text_rows,
        "invalid_label_row_count": len(invalid_label_rows),
        "invalid_label_rows": invalid_label_rows,
        "empty_after_preprocess_count": len(empty_after_preprocess_rows),
        "empty_after_preprocess_rows": empty_after_preprocess_rows,
        "exact_duplicate_count": len(exact_duplicates),
        "exact_duplicates": exact_duplicates,
        "normalized_duplicate_group_count": len(normalized_duplicates),
        "normalized_duplicate_extra_rows": sum(g["count"] - 1 for g in normalized_duplicates),
        "normalized_duplicates": normalized_duplicates,
        "conflicting_label_group_count": len(conflicting_label_groups),
        "conflicting_label_groups": conflicting_label_groups,
        "conflict_policy": on_conflicts,
        "quarantined_conflict_rows": quarantined_rows,
        "class_distribution": class_counts,
        "category_distribution": category_counts,
        "word_count_stats": word_stats,
        "status": "FAILED_CONFLICTS" if (conflicting_label_groups and on_conflicts == "raise") else "PASS",
        "limitations": [
            "Educational curated dataset (small sample size relative to production legal corpora).",
            "Does not capture jurisdiction-specific statutes, case precedent, or negotiated commercial context.",
            "Class labels reflect general commercial risk-screening heuristics, not formal legal validity.",
        ],
    }

    if conflicting_label_groups and on_conflicts == "raise":
        sample_ids = ", ".join(
            str(g["clause_ids"]) for g in conflicting_label_groups[:5]
        )
        logger.error(
            "Dataset '%s' has %d conflicting-label duplicate group(s): %s",
            path.name,
            len(conflicting_label_groups),
            sample_ids,
        )
        raise DatasetValidationError(
            f"Dataset contains {len(conflicting_label_groups)} conflicting-label duplicate group(s) "
            f"({sample_ids}). Resolve label conflicts explicitly or pass on_conflicts='quarantine'."
        )

    logger.info(
        "Validated dataset '%s': raw=%d, valid=%d, clean_unique=%d, exact_dupes=%d, norm_dupe_groups=%d, conflicts=%d (policy=%s)",
        path.name,
        len(raw_rows),
        len(valid_candidates),
        len(clean_rows),
        len(exact_duplicates),
        len(normalized_duplicates),
        len(conflicting_label_groups),
        on_conflicts,
    )
    return clean_rows, quality_report


def render_dataset_quality_markdown(report: dict[str, Any]) -> str:
    """Format a dataset quality report dict as readable Markdown."""
    lines = [
        "# Dataset Quality Report — Contract Risk AI",
        "",
        f"- **Generated At:** `{report['generated_at']}`",
        f"- **Source Dataset:** `{report['dataset_path']}`",
        f"- **Preprocessing Policy:** `{report['preprocessing_policy']}`",
        f"- **Validation Status:** **{report['status']}**",
        f"- **Conflict Policy:** `{report['conflict_policy']}`",
        "",
        "## Summary Counts",
        "",
        "| Metric | Count |",
        "|--------|-------|",
        f"| Raw rows | {report['raw_row_count']} |",
        f"| Valid candidate rows | {report['valid_candidate_rows']} |",
        f"| Clean unique rows (post-dedup) | {report['clean_unique_rows']} |",
        f"| Empty / null text rows | {report['empty_text_row_count']} |",
        f"| Short text rows (<15 chars) | {report['short_text_row_count']} |",
        f"| Invalid / missing label rows | {report['invalid_label_row_count']} |",
        f"| Empty after preprocessing | {report['empty_after_preprocess_count']} |",
        f"| Exact duplicate rows | {report['exact_duplicate_count']} |",
        f"| Normalized duplicate groups | {report['normalized_duplicate_group_count']} |",
        f"| Conflicting-label duplicate groups | {report['conflicting_label_group_count']} |",
        f"| Quarantined conflict rows | {report['quarantined_conflict_rows']} |",
        "",
        "## Missing Values (Raw CSV)",
        "",
        "| Column | Missing Count |",
        "|--------|---------------|",
    ]
    for col, count in report.get("missing_values_raw", {}).items():
        lines.append(f"| `{col}` | {count} |")

    lines.extend(
        [
            "",
            "## Class Distribution (Clean Unique Clauses)",
            "",
            "| Risk Level | Count | Share |",
            "|------------|-------|-------|",
        ]
    )
    total = max(int(report["clean_unique_rows"]), 1)
    for label in VALID_RISK_LABELS:
        count = int(report.get("class_distribution", {}).get(label, 0))
        lines.append(f"| `{label}` | {count} | {count / total:.1%} |")

    wc = report.get("word_count_stats", {})
    lines.extend(
        [
            "",
            "## Word Count Statistics",
            "",
            f"- Min: **{wc.get('min', 0)}** · Median: **{wc.get('median', 0)}** · Mean: **{wc.get('mean', 0)}** · Max: **{wc.get('max', 0)}**",
            "",
            "## Conflicting Labels Detail",
            "",
        ]
    )
    conflicts = report.get("conflicting_label_groups", [])
    if conflicts:
        for grp in conflicts:
            lines.append(
                f"- Rows `{grp['rows']}` / IDs `{grp['clause_ids']}` — labels `{grp['distinct_labels']}`: "
                f"`{grp['cleaned_preview']}`"
            )
    else:
        lines.append("- None detected.")

    lines.extend(["", "## Category Distribution", ""])
    for cat, count in report.get("category_distribution", {}).items():
        lines.append(f"- **{cat}:** {count}")

    lines.extend(["", "## Dataset Limitations", ""])
    for lim in report.get("limitations", []):
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def save_dataset_quality_report(
    report: dict[str, Any],
    json_path: str | Path,
    markdown_path: str | Path,
) -> dict[str, str]:
    """Persist dataset quality report as both JSON and Markdown."""
    jp = Path(json_path)
    mp = Path(markdown_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    mp.write_text(render_dataset_quality_markdown(report), encoding="utf-8")
    return {"json_path": str(jp), "markdown_path": str(mp)}


def validate_dataset_with_report(
    csv_path: str | Path,
    *,
    min_clause_chars: int = 15,
    min_unique_rows: int = 15,
    on_conflicts: str = "raise",
):
    """Load and validate CSV into a pandas DataFrame alongside the full quality report."""
    import pandas as pd  # Imported lazily so stdlib audit tools work without pandas.

    clean_rows, quality_report = audit_dataset_csv(
        csv_path,
        min_clause_chars=min_clause_chars,
        on_conflicts=on_conflicts,
    )
    if len(clean_rows) < min_unique_rows:
        raise DatasetValidationError(
            f"Dataset contains too few valid unique clauses ({len(clean_rows)} < {min_unique_rows}) to train."
        )
    df = pd.DataFrame(clean_rows)
    return df, quality_report


def load_and_validate_dataset(
    csv_path: str | Path,
    *,
    on_conflicts: str = "raise",
) -> Any:
    """Load CSV dataset, validate schema, check duplicates/conflicts, and return DataFrame."""
    df, _ = validate_dataset_with_report(csv_path, on_conflicts=on_conflicts)
    return df


if __name__ == "__main__":
    from config.settings import get_settings

    settings = get_settings()
    _, report = audit_dataset_csv(settings.dataset_path)
    paths = save_dataset_quality_report(
        report,
        settings.data_processed_dir / "dataset_quality_report.json",
        settings.reports_dir / "dataset_quality_report.md",
    )
    print(f"Dataset quality report saved: {paths}")

