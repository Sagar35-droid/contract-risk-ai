"""Exploratory data analysis (EDA) utilities for the contract risk dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config.settings import get_settings
from ml.preprocessing import audit_dataset_csv, save_dataset_quality_report
from utils.logger import get_logger

logger = get_logger(__name__)


def run_eda(
    csv_path: str | Path | None = None,
    output_path: str | Path | None = None,
    on_conflicts: str = "raise",
) -> dict[str, Any]:
    """Compute EDA and strict data-quality statistics on the contract dataset."""
    settings = get_settings()
    source_path = Path(csv_path) if csv_path else settings.dataset_path

    _, quality_report = audit_dataset_csv(source_path, on_conflicts=on_conflicts)
    save_dataset_quality_report(
        quality_report,
        settings.data_processed_dir / "dataset_quality_report.json",
        settings.reports_dir / "dataset_quality_report.md",
    )

    report: dict[str, Any] = {
        "dataset_path": str(source_path),
        "raw_row_count": quality_report["raw_row_count"],
        "clean_row_count": quality_report["clean_unique_rows"],
        "missing_values_raw": quality_report["missing_values_raw"],
        "duplicate_clause_rows": quality_report["exact_duplicate_count"],
        "exact_duplicate_count": quality_report["exact_duplicate_count"],
        "normalized_duplicate_group_count": quality_report["normalized_duplicate_group_count"],
        "conflicting_label_group_count": quality_report["conflicting_label_group_count"],
        "empty_text_row_count": quality_report["empty_text_row_count"],
        "invalid_label_row_count": quality_report["invalid_label_row_count"],
        "class_distribution": quality_report["class_distribution"],
        "category_distribution": quality_report["category_distribution"],
        "word_count_stats": quality_report["word_count_stats"],
        "limitations": quality_report["limitations"],
    }

    target_output = Path(output_path) if output_path else settings.data_processed_dir / "eda_summary.json"
    target_output.parent.mkdir(parents=True, exist_ok=True)
    target_output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved EDA summary to %s", target_output)
    return report


if __name__ == "__main__":
    summary = run_eda()
    print(json.dumps(summary, indent=2))

