"""Evaluation report inspection and Markdown comparison report generators."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config.settings import get_settings
from utils.exceptions import ModelNotFoundError


def load_model_metrics(metrics_path: str | Path | None = None) -> dict[str, Any]:
    """Load saved evaluation metrics JSON produced by ``ml.train``."""
    settings = get_settings()
    path = Path(metrics_path) if metrics_path else settings.model_metrics_path
    if not path.exists():
        raise ModelNotFoundError(
            f"Model metrics file not found at '{path}'. Run 'python -m ml.train' first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def format_comparison_table(metrics_payload: dict[str, Any]) -> str:
    """Return a clean human-readable model comparison table highlighting CV stats and MEDIUM recall."""
    lines = [
        f"Best Model (CV-selected): {metrics_payload['best_model_name']}",
        f"Selection Policy: {metrics_payload['selection_metric']} (test set used for selection: {metrics_payload.get('selection_uses_test_set', False)})",
        f"Samples: total={metrics_payload.get('total_unique_samples', 'n/a')}, "
        f"train={metrics_payload['train_samples']}, test={metrics_payload['test_samples']}",
        "",
        f"{'Model':<28} {'CV-F1-Mac':>13} {'CV-MED-Rec':>13} {'Test-Acc':>10} {'Test-F1':>9}",
        "-" * 79,
    ]
    for name, info in metrics_payload.get("models", {}).items():
        cv = info.get("cross_validation", {})
        cv_f1 = f"{cv['f1_macro_mean']:.3f}±{cv['f1_macro_std']:.3f}" if "f1_macro_mean" in cv else "n/a"
        cv_med = f"{cv['recall_MEDIUM_mean']:.3f}±{cv['recall_MEDIUM_std']:.3f}" if "recall_MEDIUM_mean" in cv else "n/a"
        t_acc = f"{info['accuracy']:.4f}" if info.get("accuracy") is not None else "isolated"
        t_f1 = f"{info['f1_macro']:.4f}" if info.get("f1_macro") is not None else "isolated"
        lines.append(f"{name:<28} {cv_f1:>13} {cv_med:>13} {t_acc:>10} {t_f1:>9}")

    imbalance = metrics_payload.get("class_imbalance")
    if imbalance:
        lines.extend(
            [
                "",
                f"Class Distribution: {imbalance.get('counts')} "
                f"(max/min ratio={imbalance.get('max_min_ratio')}, "
                f"imbalanced={imbalance.get('is_imbalanced')})",
            ]
        )

    limitations = metrics_payload.get("eda_limitations", [])
    if limitations:
        lines.append("")
        lines.append("Dataset Limitations:")
        for item in limitations:
            lines.append(f"  - {item}")

    return "\n".join(lines)


def render_model_comparison_markdown(metrics_payload: dict[str, Any]) -> str:
    """Render a detailed Markdown model comparison and isolated evaluation report."""
    winner = metrics_payload["best_model_name"]
    w_info = metrics_payload["models"][winner]
    lines = [
        "# Model Comparison Report — Contract Risk AI",
        "",
        "> **Educational Disclaimer:** This report evaluates an educational contract-risk screening model trained on a small curated dataset. It is **not** production legal AI and not a substitute for legal counsel.",
        "",
        f"- **Trained At:** `{metrics_payload.get('trained_at', 'n/a')}`",
        f"- **Preprocessing Policy:** `{metrics_payload.get('preprocessing_version', 'n/a')}`",
        f"- **Best Model (CV-selected):** `{winner}`",
        f"- **Selection Metric:** `{metrics_payload.get('selection_metric', 'cv_f1_macro_mean')}`",
        f"- **Held-Out Test Set Used for Selection:** `{metrics_payload.get('selection_uses_test_set', False)}`",
        f"- **Samples:** total=`{metrics_payload.get('total_unique_samples')}`, train=`{metrics_payload.get('train_samples')}`, test=`{metrics_payload.get('test_samples')}` (CV folds=`{metrics_payload.get('cv_folds')}`)",
        "",
        "## Stratified Cross-Validation Comparison (Training Split Only)",
        "",
        "| Experiment | Description | CV Accuracy | CV Macro-F1 | CV Macro-P | CV Macro-R | CV MEDIUM Recall |",
        "|------------|-------------|-------------|-------------|------------|------------|------------------|",
    ]
    for name, info in metrics_payload.get("models", {}).items():
        cv = info.get("cross_validation", {})
        marker = " **" if name == winner else ""
        end_m = "**" if name == winner else ""
        lines.append(
            f"| {marker}`{name}`{end_m} | {info.get('description', '')} | "
            f"{cv.get('accuracy_mean', 0):.4f} ± {cv.get('accuracy_std', 0):.4f} | "
            f"{cv.get('f1_macro_mean', 0):.4f} ± {cv.get('f1_macro_std', 0):.4f} | "
            f"{cv.get('precision_macro_mean', 0):.4f} ± {cv.get('precision_macro_std', 0):.4f} | "
            f"{cv.get('recall_macro_mean', 0):.4f} ± {cv.get('recall_macro_std', 0):.4f} | "
            f"{cv.get('recall_MEDIUM_mean', 0):.4f} ± {cv.get('recall_MEDIUM_std', 0):.4f} |"
        )

    lines.extend(
        [
            "",
            f"## Isolated Held-Out Test Set Evaluation (`{winner}`)",
            "",
            f"- **Accuracy:** `{w_info.get('accuracy')}`",
            f"- **Macro Precision / Recall / F1:** `{w_info.get('precision_macro')}` / `{w_info.get('recall_macro')}` / `{w_info.get('f1_macro')}`",
            f"- **MEDIUM-Risk Recall:** `{w_info.get('medium_recall')}`",
            f"- **Fitted TF-IDF Vocabulary Size:** `{w_info.get('vocabulary_size')}`",
            "",
            "### Per-Class Metrics",
            "",
            "| Class | Precision | Recall | F1-Score | Support |",
            "|-------|-----------|--------|----------|---------|",
        ]
    )
    per_class = w_info.get("per_class") or {}
    for label in ("LOW", "MEDIUM", "HIGH"):
        row = per_class.get(label, {})
        lines.append(
            f"| `{label}` | {row.get('precision', 'n/a')} | {row.get('recall', 'n/a')} | {row.get('f1', 'n/a')} | {row.get('support', 'n/a')} |"
        )

    cm = w_info.get("confusion_matrix") or []
    if cm:
        lines.extend(
            [
                "",
                "### Confusion Matrix (Rows = True, Columns = Predicted)",
                "",
                "| True \\\\ Pred | LOW | MEDIUM | HIGH |",
                "|-------------|-----|--------|------|",
            ]
        )
        for label, row in zip(("LOW", "MEDIUM", "HIGH"), cm):
            lines.append(f"| `{label}` | {row[0]} | {row[1]} | {row[2]} |")

    lines.extend(["", "## Dataset Quality & Limitations", ""])
    dq = metrics_payload.get("dataset_quality_summary")
    if dq:
        lines.append(
            f"- Raw rows: `{dq.get('raw_row_count')}` · Clean unique rows: `{dq.get('clean_unique_rows')}` · "
            f"Exact dupes: `{dq.get('exact_duplicate_count')}` · Normalized dupe groups: `{dq.get('normalized_duplicate_group_count')}` · "
            f"Conflicting label groups: `{dq.get('conflicting_label_group_count')}` (policy=`{dq.get('conflict_policy')}`)"
        )
    for lim in metrics_payload.get("eda_limitations", []):
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_comparison_table(load_model_metrics()))

