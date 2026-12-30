"""Tests for ML preprocessing, CV training, artifact comparison, and unseen predictions."""

from __future__ import annotations

from config.settings import get_settings
from ml.predict import RiskPredictor
from ml.preprocessing import load_and_validate_dataset
from ml.train import train_and_select_best_model


def test_dataset_validation_has_balanced_labels() -> None:
    settings = get_settings()
    df = load_and_validate_dataset(settings.dataset_path)
    assert len(df) >= 80
    assert set(df["risk_level"].unique()) == {"LOW", "MEDIUM", "HIGH"}
    assert df["cleaned_text"].duplicated().sum() == 0


def test_train_pipeline_runs_cv_and_unseen_checks_without_saving() -> None:
    result = train_and_select_best_model(save_artifacts=False, include_category_experiment=True)
    assert result["selection_uses_test_set"] is False
    assert result["best_model_name"] in result["models"]
    assert "lr_unigram_c1_min1_f3000" in result["models"]
    assert "lr_bigram_c1_min1_f3000" in result["models"]
    assert "rf_bigram_200_d12_min1" in result["models"]
    assert "lr_cat_bigram_c1_min1_f3000" in result["models"]
    assert "class_imbalance" in result
    assert len(result["unseen_clause_checks"]) == 3

    winner = result["models"][result["best_model_name"]]
    assert 0.0 <= winner["accuracy"] <= 1.0
    assert 0.0 <= winner["f1_macro"] <= 1.0
    assert "medium_recall" in winner
    assert "per_class" in winner
    assert len(winner["confusion_matrix"]) == 3
    for name, metrics in result["models"].items():
        assert "recall_MEDIUM_mean" in metrics["cross_validation"]
        if name != result["best_model_name"]:
            # Unselected experiments must keep held-out test split isolated.
            assert metrics["accuracy"] is None


def test_conflicting_duplicate_labels_rejected_or_quarantined(tmp_path) -> None:
    import pytest
    from ml.preprocessing import audit_dataset_csv
    from utils.exceptions import DatasetValidationError

    csv_file = tmp_path / "conflicts.csv"
    csv_file.write_text(
        "clause_id,category,clause_text,risk_level\n"
        'C1,Termination,"Either party may terminate upon thirty days written notice.",LOW\n'
        'C2,Termination,"Either party may terminate upon thirty days written notice!",HIGH\n'
        'C3,Liability,"Customer bears unlimited liability for all claims and losses.",HIGH\n',
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="conflicting-label"):
        audit_dataset_csv(csv_file, on_conflicts="raise")

    clean_rows, report = audit_dataset_csv(csv_file, on_conflicts="quarantine")
    assert report["conflicting_label_group_count"] == 1
    assert report["quarantined_conflict_rows"] == 2
    assert len(clean_rows) == 1
    assert clean_rows[0]["clause_id"] == "C3"


def test_predictor_handles_empty_or_ambiguous_clause(tmp_path) -> None:
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", LogisticRegression())])
    pipe.fit(["mutual cap liability", "exit fee renewal", "unlimited own negligence"], ["LOW", "MEDIUM", "HIGH"])
    model_file = tmp_path / "model.joblib"
    joblib.dump({"model_name": "logistic_regression", "pipeline": pipe, "labels": ["LOW", "MEDIUM", "HIGH"]}, model_file)

    predictor = RiskPredictor(model_path=model_file)
    empty_pred = predictor.predict("   ")
    assert empty_pred.risk_level == "UNKNOWN"
    assert empty_pred.review_status == "INSUFFICIENT_TEXT"
    assert empty_pred.requires_manual_review is True
    assert empty_pred.confidence == 0.0
    assert empty_pred.is_ambiguous is True
    assert empty_pred.oov_ratio == 1.0

    short_pred = predictor.predict("ok")
    assert short_pred.risk_level == "UNKNOWN"
    assert short_pred.review_status == "INSUFFICIENT_TEXT"

    oov_pred = predictor.predict("zebra astrophysics quantum banana")
    assert oov_pred.is_ambiguous is True
    assert oov_pred.review_status == "NEEDS_REVIEW"
    assert oov_pred.requires_manual_review is True
    assert oov_pred.oov_ratio >= 0.70


def test_predictor_batch_matches_single_in_one_call(tmp_path) -> None:
    import joblib
    from unittest.mock import patch
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())])
    pipe.fit(
        ["mutual cap liability twelve months", "exit fee renewal notice", "unlimited own negligence without notice"],
        ["LOW", "MEDIUM", "HIGH"],
    )
    model_file = tmp_path / "model.joblib"
    joblib.dump({"model_name": "logistic_regression", "pipeline": pipe, "labels": ["LOW", "MEDIUM", "HIGH"]}, model_file)

    predictor = RiskPredictor(model_path=model_file)
    predictor.load()
    clauses = [
        "Mutual liability cap of twelve months fees.",
        "   ",
        "Unlimited liability for own negligence without notice.",
    ]
    single_preds = [predictor.predict(c) for c in clauses]
    with patch.object(predictor._pipeline, "predict_proba", wraps=predictor._pipeline.predict_proba) as spy:
        batch_preds = predictor.predict_batch(clauses)
        assert spy.call_count == 1
    assert [p.risk_level for p in batch_preds] == [p.risk_level for p in single_preds]
    assert [p.confidence for p in batch_preds] == [p.confidence for p in single_preds]
    assert [p.review_status for p in batch_preds] == [p.review_status for p in single_preds]
    assert batch_preds[1].risk_level == "UNKNOWN"
    assert batch_preds[1].is_ambiguous is True


def test_raw_text_pipeline_training_inference_parity(tmp_path) -> None:
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer
    from nlp.text_preprocessing import STOPWORD_POLICY_VERSION, preprocess_batch_for_ml

    pipe = Pipeline(
        [
            ("preprocess", FunctionTransformer(preprocess_batch_for_ml, validate=False)),
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\S+")),
            ("clf", LogisticRegression()),
        ]
    )
    pipe.fit(
        ["Mutual liability cap $50,000.", "50% exit fee renewal.", "Unlimited liability without notice."],
        ["LOW", "MEDIUM", "HIGH"],
    )
    model_file = tmp_path / "raw_model.joblib"
    joblib.dump(
        {
            "model_name": "lr_raw",
            "pipeline": pipe,
            "labels": ["LOW", "MEDIUM", "HIGH"],
            "preprocessing_version": STOPWORD_POLICY_VERSION,
        },
        model_file,
    )
    predictor = RiskPredictor(model_path=model_file)
    pred = predictor.predict("Unlimited liability without notice.")
    assert pred.risk_level == "HIGH"
    assert pred.review_status in {"OK", "NEEDS_REVIEW"}


def test_audit_dataset_even_length_median(tmp_path) -> None:
    from ml.preprocessing import audit_dataset_csv

    csv_file = tmp_path / "even_wc.csv"
    csv_file.write_text(
        "clause_id,category,clause_text,risk_level\n"
        'W1,General,"one two three four",LOW\n'
        'W2,General,"one two three four five six seven eight",HIGH\n',
        encoding="utf-8",
    )
    _, report = audit_dataset_csv(csv_file, min_clause_chars=10)
    assert report["word_count_stats"]["median"] == 6.0
