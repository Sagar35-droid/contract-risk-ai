"""Inference pipeline for safe, auditable batch and single-clause risk prediction.

Safety & auditability guarantees:
- Empty, blank, or insufficient text is NEVER classified as ``LOW`` risk. It receives
  ``risk_level="UNKNOWN"``, ``review_status="INSUFFICIENT_TEXT"``,
  ``requires_manual_review=True``, ``confidence=0.0``, and zeroed probabilities.
- Ambiguous predictions (low confidence < threshold OR high unigram OOV ratio >= 0.70)
  are flagged with ``review_status="NEEDS_REVIEW"`` and ``requires_manual_review=True``.
- ``oov_ratio`` compares cleaned **unigram** tokens strictly against the fitted TF-IDF
  unigram vocabulary (excluding bigram keys so scores are never distorted):
      ``oov_ratio = (# unigram tokens absent from TF-IDF unigram vocab) / (# tokens)``
- ``RISK_SIGNAL_PHRASES`` are post-hoc heuristic display cues ONLY; they are strictly
  separate from ML probabilities and NEVER influence ``risk_level`` or ``confidence``.
- Supports both modern raw-text pipelines (with preprocessing / optional category
  features inside the sklearn ``Pipeline``) and legacy pre-cleaned pipelines.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from config.settings import get_settings
from nlp.text_preprocessing import STOPWORD_POLICY_VERSION, preprocess_batch_for_ml
from utils.exceptions import ModelNotFoundError
from utils.logger import get_logger

logger = get_logger(__name__)

INSUFFICIENT_RISK_LABEL = "UNKNOWN"
MIN_PREDICTABLE_TOKENS = 2
MIN_PREDICTABLE_CHARS = 8
HIGH_OOV_THRESHOLD = 0.70

# Display-only heuristic signal phrases (strictly separated from ML prediction logic).
RISK_SIGNAL_PHRASES: dict[str, tuple[str, ...]] = {
    "HIGH": (
        "unlimited", "own negligence", "gross negligence", "without notice",
        "non-refundable", "perpetual", "irrevocable", "unilateral",
        "sell, rent", "waives the right", "permanently barred", "solely funded",
        "100% of remaining", "cannot be terminated", "no obligation to notify",
        "modify any term", "disclaims all liability",
    ),
    "MEDIUM": (
        "as is", "sole and exclusive remedy", "exit fee", "fifty percent",
        "120 days", "certified mail", "accelerate", "without rollover",
        "no refund", "exclusively", "ten percent", "three months",
        "best-effort", "dispute", "prevailing party",
    ),
    "LOW": (
        "mutual", "twelve (12) months", "thirty (30) days", "sixty (60) days",
        "reasonable care", "good faith", "soc 2", "iso 27001", "72 hours",
        "pro rata", "written consent", "either party may terminate",
    ),
}

_ALL_SIGNALS: tuple[str, ...] = (
    *RISK_SIGNAL_PHRASES["HIGH"],
    *RISK_SIGNAL_PHRASES["MEDIUM"],
    *RISK_SIGNAL_PHRASES["LOW"],
)


@dataclass(frozen=True)
class ClausePrediction:
    """Structured ML prediction output for a single contract clause."""

    risk_level: str
    confidence: float
    probabilities: dict[str, float]
    model_name: str
    signal_terms: list[str]
    is_ambiguous: bool = False
    oov_ratio: float = 0.0
    prediction_note: str = ""
    review_status: str = "OK"
    requires_manual_review: bool = False


def _extract_tfidf_step(pipeline: Any) -> Any:
    """Locate the fitted TfidfVectorizer inside flat or ColumnTransformer pipelines."""
    named = getattr(pipeline, "named_steps", None)
    if not named:
        return None
    if "tfidf" in named:
        return named["tfidf"]
    features = named.get("features")
    if features is not None and hasattr(features, "named_transformers_"):
        text_pipe = features.named_transformers_.get("text")
        if text_pipe is not None and hasattr(text_pipe, "named_steps"):
            return text_pipe.named_steps.get("tfidf")
    return None


class RiskPredictor:
    """Thread-safe, lazy-loading wrapper around the serialized scikit-learn pipeline."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        settings = get_settings()
        self.model_path = Path(model_path) if model_path else settings.best_model_path
        self.ambiguity_threshold = settings.ml_ambiguity_threshold
        self._load_lock = threading.Lock()
        self._timing_local = threading.local()
        self._artifact: dict[str, Any] | None = None
        self._pipeline: Any = None
        self._model_name: str = ""
        self._classes: list[str] = []
        self._unigram_vocab: frozenset[str] | None = None
        self._pipeline_handles_preprocessing: bool = False
        self._uses_category_features: bool = False
        self._flat_tfidf_step: Any = None
        self._flat_classifier_step: Any = None

    @property
    def last_timings_ms(self) -> dict[str, float]:
        """Return thread-local micro-stage timings from the most recent predict_batch() call."""
        return {
            "nlp_preprocessing_ms": float(getattr(self._timing_local, "prep_ms", 0.0)),
            "ml_inference_ms": float(getattr(self._timing_local, "infer_ms", 0.0)),
        }

    @property
    def is_loaded(self) -> bool:
        """Return True when the serialized model is loaded into memory."""
        return self._artifact is not None

    def exists(self) -> bool:
        """Return True when the model file exists on disk."""
        return self.model_path.exists()

    def load(self) -> None:
        """Load the joblib model bundle once in a thread-safe manner."""
        if self._artifact is not None:
            return
        with self._load_lock:
            if self._artifact is not None:
                return
            if not self.model_path.exists():
                raise ModelNotFoundError(
                    f"Trained model not found at '{self.model_path}'. Run 'python -m ml.train' to train it."
                )
            artifact = joblib.load(self.model_path)
            pipeline = artifact["pipeline"]
            named = getattr(pipeline, "named_steps", {})
            tfidf = _extract_tfidf_step(pipeline)
            raw_vocab = getattr(tfidf, "vocabulary_", None)

            artifact_policy = artifact.get("preprocessing_version")
            if artifact_policy and artifact_policy != STOPWORD_POLICY_VERSION:
                logger.warning(
                    "Model artifact preprocessing_version='%s' differs from runtime '%s'. Retrain recommended.",
                    artifact_policy,
                    STOPWORD_POLICY_VERSION,
                )

            uses_cat = bool(artifact.get("uses_category_features", False))
            flat_keys = tuple(named.keys()) if named else ()
            flat_tfidf = None
            flat_clf = None
            # For standard flat ('preprocess', 'tfidf', 'classifier') pipelines we can pass
            # already-cleaned text directly to tfidf->classifier to skip duplicate preprocessing.
            if not uses_cat and flat_keys == ("preprocess", "tfidf", "classifier"):
                flat_tfidf = named["tfidf"]
                flat_clf = named["classifier"]

            # Eliminate joblib threadpool overhead on small/medium inference batches (identical outputs).
            clf_for_tuning = flat_clf if flat_clf is not None else (named.get("classifier") if named else None)
            if clf_for_tuning is not None and hasattr(clf_for_tuning, "n_jobs"):
                current_n_jobs = getattr(clf_for_tuning, "n_jobs", None)
                if isinstance(current_n_jobs, int) and current_n_jobs != 1:
                    try:
                        clf_for_tuning.set_params(n_jobs=1)
                        logger.info(
                            "Runtime inference tuning: set %s.n_jobs from %s -> 1 (avoids small-batch threadpool overhead).",
                            type(clf_for_tuning).__name__,
                            current_n_jobs,
                        )
                    except (ValueError, TypeError):
                        pass

            self._artifact = artifact
            self._pipeline = pipeline
            self._model_name = str(artifact["model_name"])
            self._classes = [str(cls) for cls in pipeline.classes_]
            self._uses_category_features = uses_cat
            self._pipeline_handles_preprocessing = bool(uses_cat or ("preprocess" in named))
            self._flat_tfidf_step = flat_tfidf
            self._flat_classifier_step = flat_clf
            if raw_vocab is not None:
                # Filter to unigram keys only so ngram=(1,2) bigrams don't distort token OOV math.
                self._unigram_vocab = frozenset(term for term in raw_vocab if " " not in term)
            else:
                self._unigram_vocab = None

            logger.info(
                "Loaded ML model '%s' from %s (unigram_vocab=%s, category_features=%s, raw_pipeline=%s, fast_tfidf_path=%s)",
                self._model_name,
                self.model_path,
                len(self._unigram_vocab) if self._unigram_vocab is not None else "n/a",
                self._uses_category_features,
                self._pipeline_handles_preprocessing,
                self._flat_tfidf_step is not None,
            )

    def _extract_display_signal_terms(self, raw_text: str) -> list[str]:
        """Extract heuristic display hints ONLY (never used for ML classification)."""
        lowered = (raw_text or "").lower()
        found: list[str] = []
        for phrase in _ALL_SIGNALS:
            if phrase in lowered:
                found.append(phrase)
                if len(found) == 6:
                    break
        return found

    def _compute_oov_ratio(self, cleaned_text: str) -> float:
        """Compute fraction of cleaned unigram tokens absent from the TF-IDF unigram vocabulary.

        Returns 1.0 when ``cleaned_text`` contains no tokens; returns 0.0 only when the
        pipeline exposes no vocabulary mapping to audit.
        """
        tokens = cleaned_text.split()
        if not tokens:
            return 1.0
        if self._unigram_vocab is None:
            return 0.0
        vocab = self._unigram_vocab
        in_vocab = sum(1 for tok in tokens if tok in vocab)
        return round(1.0 - (in_vocab / len(tokens)), 4)

    def _is_insufficient_text(self, cleaned_text: str) -> bool:
        """Return True if cleaned text lacks enough tokens/chars for reliable ML screening."""
        if not cleaned_text or len(cleaned_text) < MIN_PREDICTABLE_CHARS:
            return True
        return len(cleaned_text.split()) < MIN_PREDICTABLE_TOKENS

    def _build_insufficient_prediction(self, reason: str) -> ClausePrediction:
        """Return safe UNKNOWN status instead of misleadingly classifying empty text as LOW."""
        return ClausePrediction(
            risk_level=INSUFFICIENT_RISK_LABEL,
            confidence=0.0,
            probabilities={"LOW": 0.0, "MEDIUM": 0.0, "HIGH": 0.0},
            model_name=self._model_name,
            signal_terms=[],
            is_ambiguous=True,
            oov_ratio=1.0,
            prediction_note=f"{reason} Manual legal review required.",
            review_status="INSUFFICIENT_TEXT",
            requires_manual_review=True,
        )

    def _run_model_proba(
        self,
        raw_texts: list[str],
        cleaned_texts: list[str],
        categories: list[str],
    ):
        """Invoke predict_proba without re-running preprocessing on flat pipelines."""
        if self._flat_tfidf_step is not None and self._flat_classifier_step is not None:
            features = self._flat_tfidf_step.transform(cleaned_texts)
            return self._flat_classifier_step.predict_proba(features)
        if self._uses_category_features:
            import pandas as pd  # Lazy import; only needed for category-aware artifacts.

            frame = pd.DataFrame({"clause_text": raw_texts, "category": categories})
            return self._pipeline.predict_proba(frame)
        if self._pipeline_handles_preprocessing:
            return self._pipeline.predict_proba(raw_texts)
        return self._pipeline.predict_proba(cleaned_texts)

    def predict_batch(
        self,
        clause_texts: list[str],
        categories: list[str] | None = None,
    ) -> list[ClausePrediction]:
        """Predict risk classes for multiple clauses in ONE vectorized ML pass."""
        self._timing_local.prep_ms = 0.0
        self._timing_local.infer_ms = 0.0
        if not clause_texts:
            return []
        if not self.is_loaded:
            self.load()

        if categories is not None and len(categories) == len(clause_texts):
            resolved_categories = [str(cat or "General Provisions") for cat in categories]
        else:
            resolved_categories = ["General Provisions"] * len(clause_texts)

        t_prep = time.perf_counter()
        cleaned_list = preprocess_batch_for_ml(clause_texts)
        self._timing_local.prep_ms = (time.perf_counter() - t_prep) * 1000.0
        results: list[ClausePrediction | None] = [None] * len(clause_texts)
        valid_indices: list[int] = []
        valid_raw: list[str] = []
        valid_cleaned: list[str] = []
        valid_categories: list[str] = []

        for idx, cleaned in enumerate(cleaned_list):
            if self._is_insufficient_text(cleaned):
                reason = (
                    "Clause is empty after preprocessing."
                    if not cleaned
                    else "Clause contains insufficient recognizable contract text for ML risk screening."
                )
                results[idx] = self._build_insufficient_prediction(reason)
            else:
                valid_indices.append(idx)
                valid_raw.append(clause_texts[idx])
                valid_cleaned.append(cleaned)
                valid_categories.append(resolved_categories[idx])

        if valid_cleaned:
            t_infer = time.perf_counter()
            proba_matrix = self._run_model_proba(valid_raw, valid_cleaned, valid_categories)
            self._timing_local.infer_ms = (time.perf_counter() - t_infer) * 1000.0
            classes = self._classes
            threshold = self.ambiguity_threshold

            for pos, orig_idx in enumerate(valid_indices):
                row_proba = proba_matrix[pos]
                prob_map = {cls: round(float(score), 4) for cls, score in zip(classes, row_proba)}
                predicted_label = max(prob_map, key=lambda key: prob_map[key])
                confidence = prob_map[predicted_label]
                oov_ratio = self._compute_oov_ratio(valid_cleaned[pos])

                reasons: list[str] = []
                if confidence < threshold:
                    reasons.append(f"low class confidence ({confidence:.2f} < {threshold:.2f})")
                if oov_ratio >= HIGH_OOV_THRESHOLD:
                    reasons.append(f"high out-of-vocabulary ratio ({oov_ratio:.0%})")

                is_ambiguous = bool(reasons)
                review_status = "NEEDS_REVIEW" if is_ambiguous else "OK"
                note = (
                    f"Ambiguous prediction ({'; '.join(reasons)}). Manual legal review recommended."
                    if is_ambiguous
                    else ""
                )

                results[orig_idx] = ClausePrediction(
                    risk_level=predicted_label,
                    confidence=confidence,
                    probabilities={
                        "LOW": prob_map.get("LOW", 0.0),
                        "MEDIUM": prob_map.get("MEDIUM", 0.0),
                        "HIGH": prob_map.get("HIGH", 0.0),
                    },
                    model_name=self._model_name,
                    signal_terms=self._extract_display_signal_terms(clause_texts[orig_idx]),
                    is_ambiguous=is_ambiguous,
                    oov_ratio=oov_ratio,
                    prediction_note=note,
                    review_status=review_status,
                    requires_manual_review=is_ambiguous,
                )

        return [item for item in results if item is not None]

    def predict(self, clause_text: str, category: str = "General Provisions") -> ClausePrediction:
        """Predict risk class for a single clause (delegates to ``predict_batch`` for parity)."""
        return self.predict_batch([clause_text], categories=[category])[0]

