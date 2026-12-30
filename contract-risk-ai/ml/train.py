"""Train, experiment, cross-validate, select, evaluate, and persist Contract Risk AI models.

Pipeline guarantees:
- Strict dataset validation & conflicting-label check before splitting.
- Stratified train/test split performed BEFORE any CV, preprocessing fitting, or TF-IDF fitting.
- Every candidate pipeline embeds deterministic legal-aware preprocessing + TF-IDF
  (+ optional OneHotEncoder for category) strictly INSIDE each CV training fold.
- Model selection uses Stratified K-Fold CV metrics ONLY (``f1_macro_mean``, tie-break
  by ``recall_MEDIUM_mean``, then lower ``f1_macro_std``). The held-out test set is
  kept completely isolated and evaluated ONLY on the winning selected model.
- Note: Do NOT claim production readiness from a small educational dataset.

Run from ``contract-risk-ai/``:
    python -m ml.train
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    make_scorer,
    precision_recall_fscore_support,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from config.settings import get_settings
from ml.eda import run_eda
from ml.evaluate import render_model_comparison_markdown
from ml.preprocessing import validate_dataset_with_report
from nlp.text_preprocessing import STOPWORD_POLICY_VERSION, preprocess_batch_for_ml
from utils.logger import get_logger

logger = get_logger(__name__)

LABELS = ["LOW", "MEDIUM", "HIGH"]

UNSEEN_VALIDATION_SAMPLES: list[tuple[str, str, str]] = [
    (
        "Each party's total liability shall not exceed fees paid in the preceding twelve (12) months, "
        "with mutual thirty (30) day cure periods for material breach.",
        "LOW",
        "Limitation of Liability",
    ),
    (
        "Early cancellation requires a fifty percent (50%) exit fee and automatic renewal unless "
        "canceled via certified mail 120 days prior to expiration.",
        "MEDIUM",
        "Termination",
    ),
    (
        "Customer bears unlimited liability for any loss whatsoever, indemnifies Provider even for "
        "Provider's own gross negligence, and waives all notice rights.",
        "HIGH",
        "Indemnification",
    ),
]


@dataclass(frozen=True)
class ExperimentSpec:
    """Metadata describing a single ML candidate experiment."""

    name: str
    description: str
    model_family: str
    ngram_range: tuple[int, int]
    min_df: int
    max_features: int
    uses_category_features: bool
    pipeline: Pipeline


def _make_text_pipeline(
    ngram_range: tuple[int, int],
    min_df: int,
    max_features: int,
    classifier: Any,
) -> Pipeline:
    """Build a raw-text -> deterministic preprocessing -> TF-IDF -> classifier pipeline."""
    return Pipeline(
        steps=[
            ("preprocess", FunctionTransformer(preprocess_batch_for_ml, validate=False)),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_features=max_features,
                    sublinear_tf=True,
                    token_pattern=r"(?u)\S+",
                ),
            ),
            ("classifier", classifier),
        ]
    )


def _make_category_aware_pipeline(
    ngram_range: tuple[int, int],
    min_df: int,
    max_features: int,
    classifier: Any,
) -> Pipeline:
    """Build a leak-free text + category ColumnTransformer pipeline fitted per fold."""
    text_branch = Pipeline(
        steps=[
            ("preprocess", FunctionTransformer(preprocess_batch_for_ml, validate=False)),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_features=max_features,
                    sublinear_tf=True,
                    token_pattern=r"(?u)\S+",
                ),
            ),
        ]
    )
    features = ColumnTransformer(
        transformers=[
            ("text", text_branch, "clause_text"),
            ("category", OneHotEncoder(handle_unknown="ignore"), ["category"]),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("features", features), ("classifier", classifier)])


def _extract_tfidf(pipeline: Pipeline) -> TfidfVectorizer | None:
    if "tfidf" in pipeline.named_steps:
        return pipeline.named_steps["tfidf"]
    features = pipeline.named_steps.get("features")
    if features is not None and hasattr(features, "named_transformers_"):
        text_pipe = features.named_transformers_.get("text")
        if text_pipe is not None and "tfidf" in text_pipe.named_steps:
            return text_pipe.named_steps["tfidf"]
    return None


def build_experiment_candidates(
    random_state: int = 42,
    include_category_experiment: bool = True,
) -> list[ExperimentSpec]:
    """Construct structured experimentation matrix covering requested hyperparameters."""
    candidates: list[ExperimentSpec] = [
        ExperimentSpec(
            name="lr_unigram_c1_min1_f3000",
            description="TF-IDF (1,1), min_df=1, max_features=3000, LogReg C=1.0",
            model_family="logistic_regression",
            ngram_range=(1, 1),
            min_df=1,
            max_features=3000,
            uses_category_features=False,
            pipeline=_make_text_pipeline(
                (1, 1),
                1,
                3000,
                LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=random_state),
            ),
        ),
        ExperimentSpec(
            name="lr_bigram_c05_min1_f3000",
            description="TF-IDF (1,2), min_df=1, max_features=3000, LogReg C=0.5",
            model_family="logistic_regression",
            ngram_range=(1, 2),
            min_df=1,
            max_features=3000,
            uses_category_features=False,
            pipeline=_make_text_pipeline(
                (1, 2),
                1,
                3000,
                LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=random_state),
            ),
        ),
        ExperimentSpec(
            name="lr_bigram_c1_min1_f3000",
            description="TF-IDF (1,2), min_df=1, max_features=3000, LogReg C=1.0",
            model_family="logistic_regression",
            ngram_range=(1, 2),
            min_df=1,
            max_features=3000,
            uses_category_features=False,
            pipeline=_make_text_pipeline(
                (1, 2),
                1,
                3000,
                LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=random_state),
            ),
        ),
        ExperimentSpec(
            name="lr_bigram_c2_min1_f3000",
            description="TF-IDF (1,2), min_df=1, max_features=3000, LogReg C=2.0",
            model_family="logistic_regression",
            ngram_range=(1, 2),
            min_df=1,
            max_features=3000,
            uses_category_features=False,
            pipeline=_make_text_pipeline(
                (1, 2),
                1,
                3000,
                LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=random_state),
            ),
        ),
        ExperimentSpec(
            name="lr_bigram_c5_min1_f3000",
            description="TF-IDF (1,2), min_df=1, max_features=3000, LogReg C=5.0",
            model_family="logistic_regression",
            ngram_range=(1, 2),
            min_df=1,
            max_features=3000,
            uses_category_features=False,
            pipeline=_make_text_pipeline(
                (1, 2),
                1,
                3000,
                LogisticRegression(C=5.0, max_iter=1000, class_weight="balanced", random_state=random_state),
            ),
        ),
        ExperimentSpec(
            name="lr_bigram_c1_min2_f1500",
            description="TF-IDF (1,2), min_df=2, max_features=1500, LogReg C=1.0",
            model_family="logistic_regression",
            ngram_range=(1, 2),
            min_df=2,
            max_features=1500,
            uses_category_features=False,
            pipeline=_make_text_pipeline(
                (1, 2),
                2,
                1500,
                LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=random_state),
            ),
        ),
        ExperimentSpec(
            name="lr_bigram_c2_min2_f5000",
            description="TF-IDF (1,2), min_df=2, max_features=5000, LogReg C=2.0",
            model_family="logistic_regression",
            ngram_range=(1, 2),
            min_df=2,
            max_features=5000,
            uses_category_features=False,
            pipeline=_make_text_pipeline(
                (1, 2),
                2,
                5000,
                LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=random_state),
            ),
        ),
        ExperimentSpec(
            name="rf_bigram_200_d12_min1",
            description="TF-IDF (1,2), min_df=1, max_features=3000, RF 200 trees max_depth=12",
            model_family="random_forest",
            ngram_range=(1, 2),
            min_df=1,
            max_features=3000,
            uses_category_features=False,
            pipeline=_make_text_pipeline(
                (1, 2),
                1,
                3000,
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_leaf=1,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ),
        ExperimentSpec(
            name="rf_bigram_300_dnone_min2",
            description="TF-IDF (1,2), min_df=1, max_features=3000, RF 300 trees min_samples_leaf=2",
            model_family="random_forest",
            ngram_range=(1, 2),
            min_df=1,
            max_features=3000,
            uses_category_features=False,
            pipeline=_make_text_pipeline(
                (1, 2),
                1,
                3000,
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ),
    ]

    if include_category_experiment:
        candidates.append(
            ExperimentSpec(
                name="lr_cat_bigram_c1_min1_f3000",
                description="TF-IDF (1,2) + OneHot(category), min_df=1, max_features=3000, LogReg C=1.0",
                model_family="logistic_regression_category",
                ngram_range=(1, 2),
                min_df=1,
                max_features=3000,
                uses_category_features=True,
                pipeline=_make_category_aware_pipeline(
                    (1, 2),
                    1,
                    3000,
                    LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=random_state),
                ),
            )
        )
    return candidates


def _check_class_imbalance(labels: list[str]) -> dict[str, Any]:
    """Compute class counts, ratios, and imbalance warning flag."""
    total = max(len(labels), 1)
    counts = {label: int(labels.count(label)) for label in LABELS}
    ratios = {label: round(counts[label] / total, 4) for label in LABELS}
    nonzero = [c for c in counts.values() if c > 0]
    max_min_ratio = round(max(nonzero) / min(nonzero), 2) if len(nonzero) >= 2 else 0.0
    return {
        "counts": counts,
        "ratios": ratios,
        "max_min_ratio": max_min_ratio,
        "is_imbalanced": max_min_ratio >= 1.5,
        "mitigation": "class_weight='balanced' and stratified splitting/CV enabled.",
    }


def _class_recall_scorer(target_label: str):
    def _score(y_true, y_pred) -> float:
        return float(
            recall_score(
                y_true,
                y_pred,
                labels=[target_label],
                average="macro",
                zero_division=0,
            )
        )

    return make_scorer(_score)


def _run_cross_validation(
    spec: ExperimentSpec,
    x_train_input: Any,
    y_train: list[str],
    n_splits: int,
    random_state: int,
) -> dict[str, Any]:
    """Evaluate pipeline via Stratified K-Fold CV strictly inside the training split."""
    min_class_count = min(y_train.count(label) for label in LABELS if y_train.count(label) > 0)
    effective_splits = max(2, min(n_splits, min_class_count))
    cv = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)

    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "recall_LOW": _class_recall_scorer("LOW"),
        "recall_MEDIUM": _class_recall_scorer("MEDIUM"),
        "recall_HIGH": _class_recall_scorer("HIGH"),
    }
    scores = cross_validate(
        spec.pipeline,
        x_train_input,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
    )

    return {
        "folds": effective_splits,
        "accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
        "accuracy_std": round(float(np.std(scores["test_accuracy"])), 4),
        "f1_macro_mean": round(float(np.mean(scores["test_f1_macro"])), 4),
        "f1_macro_std": round(float(np.std(scores["test_f1_macro"])), 4),
        "precision_macro_mean": round(float(np.mean(scores["test_precision_macro"])), 4),
        "precision_macro_std": round(float(np.std(scores["test_precision_macro"])), 4),
        "recall_macro_mean": round(float(np.mean(scores["test_recall_macro"])), 4),
        "recall_macro_std": round(float(np.std(scores["test_recall_macro"])), 4),
        "recall_LOW_mean": round(float(np.mean(scores["test_recall_LOW"])), 4),
        "recall_LOW_std": round(float(np.std(scores["test_recall_LOW"])), 4),
        "recall_MEDIUM_mean": round(float(np.mean(scores["test_recall_MEDIUM"])), 4),
        "recall_MEDIUM_std": round(float(np.std(scores["test_recall_MEDIUM"])), 4),
        "recall_HIGH_mean": round(float(np.mean(scores["test_recall_HIGH"])), 4),
        "recall_HIGH_std": round(float(np.std(scores["test_recall_HIGH"])), 4),
    }


def _evaluate_isolated_test_set(model: Pipeline, x_test_input: Any, y_test: list[str]) -> dict[str, Any]:
    """Compute final held-out test metrics ONLY for the CV-selected winner."""
    y_pred = model.predict(x_test_input)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=LABELS, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=LABELS, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)
    cls_report = classification_report(y_test, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    per_class = {
        label: {
            "precision": round(float(cls_report[label]["precision"]), 4),
            "recall": round(float(cls_report[label]["recall"]), 4),
            "f1": round(float(cls_report[label]["f1-score"]), 4),
            "support": int(cls_report[label]["support"]),
        }
        for label in LABELS
    }
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(float(precision_macro), 4),
        "recall_macro": round(float(recall_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(precision_weighted), 4),
        "recall_weighted": round(float(recall_weighted), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "medium_recall": per_class["MEDIUM"]["recall"],
        "per_class": per_class,
        "labels": LABELS,
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "classification_report_text": classification_report(y_test, y_pred, labels=LABELS, zero_division=0),
    }


def save_confusion_matrix_plot(
    cm: list[list[int]],
    labels: list[str],
    model_name: str,
    output_path: Path,
) -> str | None:
    """Save a clean confusion matrix PNG using matplotlib (headless Agg backend)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping confusion matrix image export.")
        return None

    matrix = np.asarray(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=140)
    im = ax.imshow(matrix, cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=f"Isolated Test Confusion Matrix — {model_name}",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > threshold else "#0F172A"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color, fontweight="bold")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    logger.info("Saved confusion matrix plot to %s", output_path)
    return str(output_path)


def _validate_unseen_samples(spec: ExperimentSpec, model: Pipeline) -> list[dict[str, Any]]:
    """Run smoke predictions on unseen synthetic clauses using exact pipeline parity."""
    classes = list(model.classes_)
    checks: list[dict[str, Any]] = []
    for text, expected, category in UNSEEN_VALIDATION_SAMPLES:
        sample_in: Any = pd.DataFrame({"clause_text": [text], "category": [category]}) if spec.uses_category_features else [text]
        proba = model.predict_proba(sample_in)[0]
        prob_map = {str(cls): round(float(score), 4) for cls, score in zip(classes, proba)}
        predicted = max(prob_map, key=lambda key: prob_map[key])
        checks.append(
            {
                "expected_hint": expected,
                "predicted": predicted,
                "confidence": prob_map[predicted],
                "matched_hint": predicted == expected,
                "snippet": text[:90] + ("..." if len(text) > 90 else ""),
            }
        )
    return checks


def train_and_select_best_model(
    csv_path: str | Path | None = None,
    save_artifacts: bool = True,
    on_conflicts: str = "raise",
    include_category_experiment: bool = True,
) -> dict[str, Any]:
    """Execute strict validation, CV experimentation, CV-only selection, and isolated test eval."""
    settings = get_settings()
    source_path = Path(csv_path) if csv_path else settings.dataset_path

    eda_summary = run_eda(csv_path=source_path, on_conflicts=on_conflicts)
    df, quality_report = validate_dataset_with_report(source_path, on_conflicts=on_conflicts)

    if save_artifacts:
        cleaned_csv = settings.data_processed_dir / "contract_clauses_cleaned.csv"
        df.to_csv(cleaned_csv, index=False)

    all_labels = df["risk_level"].tolist()
    imbalance_report = _check_class_imbalance(all_labels)

    # Split BEFORE any CV, preprocessing fitting, or TF-IDF fitting.
    # The test split remains completely isolated until AFTER model selection.
    train_df, test_df = train_test_split(
        df[["clause_text", "category", "risk_level"]],
        test_size=settings.test_size,
        random_state=settings.random_state,
        stratify=all_labels,
    )
    y_train = train_df["risk_level"].tolist()
    y_test = test_df["risk_level"].tolist()

    candidates = build_experiment_candidates(
        random_state=settings.random_state,
        include_category_experiment=include_category_experiment,
    )

    results: dict[str, dict[str, Any]] = {}
    candidate_lookup: dict[str, ExperimentSpec] = {}

    for spec in candidates:
        x_train_in: Any = train_df[["clause_text", "category"]] if spec.uses_category_features else train_df["clause_text"].tolist()
        logger.info("Cross-validating '%s' (%s)...", spec.name, spec.description)
        cv_metrics = _run_cross_validation(
            spec,
            x_train_in,
            y_train,
            n_splits=settings.cv_folds,
            random_state=settings.random_state,
        )
        logger.info(
            "CV '%s' | f1_macro=%.4f±%.4f | recall_MEDIUM=%.4f±%.4f | acc=%.4f±%.4f",
            spec.name,
            cv_metrics["f1_macro_mean"],
            cv_metrics["f1_macro_std"],
            cv_metrics["recall_MEDIUM_mean"],
            cv_metrics["recall_MEDIUM_std"],
            cv_metrics["accuracy_mean"],
            cv_metrics["accuracy_std"],
        )
        results[spec.name] = {
            "description": spec.description,
            "model_family": spec.model_family,
            "ngram_range": list(spec.ngram_range),
            "min_df": spec.min_df,
            "max_features": spec.max_features,
            "uses_category_features": spec.uses_category_features,
            "cross_validation": cv_metrics,
            # Held-out test metrics stay None for unselected models so the test split
            # is never used (even informally) to pick hyperparameters.
            "accuracy": None,
            "precision_macro": None,
            "recall_macro": None,
            "f1_macro": None,
            "medium_recall": None,
            "per_class": None,
            "confusion_matrix": None,
            "vocabulary_size": None,
        }
        candidate_lookup[spec.name] = spec

    # CV-ONLY selection: prioritize macro-F1, tie-break by MEDIUM-risk recall, then stability.
    best_model_name = max(
        results.keys(),
        key=lambda m: (
            results[m]["cross_validation"]["f1_macro_mean"],
            results[m]["cross_validation"]["recall_MEDIUM_mean"],
            -results[m]["cross_validation"]["f1_macro_std"],
        ),
    )
    best_spec = candidate_lookup[best_model_name]
    best_pipeline = best_spec.pipeline

    x_train_best: Any = train_df[["clause_text", "category"]] if best_spec.uses_category_features else train_df["clause_text"].tolist()
    x_test_best: Any = test_df[["clause_text", "category"]] if best_spec.uses_category_features else test_df["clause_text"].tolist()

    logger.info("Fitting selected winner '%s' on %d training samples...", best_model_name, len(train_df))
    best_pipeline.fit(x_train_best, y_train)
    isolated_test = _evaluate_isolated_test_set(best_pipeline, x_test_best, y_test)
    tfidf_step = _extract_tfidf(best_pipeline)
    vocab_size = int(len(tfidf_step.vocabulary_)) if tfidf_step is not None and tfidf_step.vocabulary_ else 0

    results[best_model_name].update(isolated_test)
    results[best_model_name]["vocabulary_size"] = vocab_size

    if save_artifacts:
        cm_path = settings.reports_dir / f"confusion_matrix_{best_model_name}.png"
        results[best_model_name]["confusion_matrix_plot"] = save_confusion_matrix_plot(
            isolated_test["confusion_matrix"],
            LABELS,
            best_model_name,
            cm_path,
        )

    unseen_checks = _validate_unseen_samples(best_spec, best_pipeline)

    payload: dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "preprocessing_version": STOPWORD_POLICY_VERSION,
        "dataset_path": str(source_path),
        "total_unique_samples": int(len(df)),
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "test_size": settings.test_size,
        "cv_folds": settings.cv_folds,
        "random_state": settings.random_state,
        "selection_metric": "cv_f1_macro_mean (tie-break: cv_recall_MEDIUM_mean, -cv_f1_macro_std)",
        "selection_uses_test_set": False,
        "best_model_name": best_model_name,
        "best_model_uses_category_features": best_spec.uses_category_features,
        "class_imbalance": imbalance_report,
        "dataset_quality_summary": {
            "raw_row_count": quality_report["raw_row_count"],
            "clean_unique_rows": quality_report["clean_unique_rows"],
            "exact_duplicate_count": quality_report["exact_duplicate_count"],
            "normalized_duplicate_group_count": quality_report["normalized_duplicate_group_count"],
            "conflicting_label_group_count": quality_report["conflicting_label_group_count"],
            "conflict_policy": quality_report["conflict_policy"],
        },
        "models": results,
        "unseen_clause_checks": unseen_checks,
        "eda_limitations": eda_summary["limitations"],
    }

    if save_artifacts:
        settings.models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_name": best_model_name,
                "pipeline": best_pipeline,
                "labels": LABELS,
                "trained_at": payload["trained_at"],
                "preprocessing_version": STOPWORD_POLICY_VERSION,
                "uses_category_features": best_spec.uses_category_features,
                "vocabulary_size": vocab_size,
            },
            settings.best_model_path,
        )
        if tfidf_step is not None:
            joblib.dump(tfidf_step, settings.best_vectorizer_path)
        settings.model_metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        report_md_path = settings.reports_dir / "model_comparison_report.md"
        report_md_path.parent.mkdir(parents=True, exist_ok=True)
        report_md_path.write_text(render_model_comparison_markdown(payload), encoding="utf-8")
        logger.info("Saved best pipeline (%s) to %s", best_model_name, settings.best_model_path)
        logger.info("Saved evaluation metrics to %s", settings.model_metrics_path)
        logger.info("Saved model comparison report to %s", report_md_path)

    return payload


if __name__ == "__main__":
    output = train_and_select_best_model()
    winner = output["best_model_name"]
    w_metrics = output["models"][winner]
    cv = w_metrics["cross_validation"]
    print(f"\nBest model selected (CV-only): {winner}")
    print(f"CV F1-Macro: {cv['f1_macro_mean']:.4f} ± {cv['f1_macro_std']:.4f} | CV MEDIUM Recall: {cv['recall_MEDIUM_mean']:.4f} ± {cv['recall_MEDIUM_std']:.4f}")
    print(f"Isolated Test: Acc={w_metrics['accuracy']:.4f}, Macro-F1={w_metrics['f1_macro']:.4f}, MEDIUM Recall={w_metrics['medium_recall']:.4f}")
    print("\nUnseen clause sanity checks:")
    for item in output["unseen_clause_checks"]:
        print(
            f"  - expected={item['expected_hint']:<6} predicted={item['predicted']:<6} "
            f"conf={item['confidence']:.2f} | {item['snippet']}"
        )

