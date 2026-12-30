# Model Comparison Report — Contract Risk AI

> **Educational Disclaimer:** This report evaluates an educational contract-risk screening model trained on a small curated dataset. It is **not** production legal AI and not a substitute for legal counsel.

- **Trained At:** `2026-12-30T17:00:57.239296+00:00`
- **Preprocessing Policy:** `legal-deterministic-v2`
- **Best Model (CV-selected):** `rf_bigram_200_d12_min1`
- **Selection Metric:** `cv_f1_macro_mean (tie-break: cv_recall_MEDIUM_mean, -cv_f1_macro_std)`
- **Held-Out Test Set Used for Selection:** `False`
- **Samples:** total=`90`, train=`72`, test=`18` (CV folds=`5`)

## Stratified Cross-Validation Comparison (Training Split Only)

| Experiment | Description | CV Accuracy | CV Macro-F1 | CV Macro-P | CV Macro-R | CV MEDIUM Recall |
|------------|-------------|-------------|-------------|------------|------------|------------------|
| `lr_unigram_c1_min1_f3000` | TF-IDF (1,1), min_df=1, max_features=3000, LogReg C=1.0 | 0.5143 ± 0.1071 | 0.4560 ± 0.1177 | 0.4519 ± 0.1362 | 0.4833 ± 0.1156 | 0.2000 ± 0.1871 |
| `lr_bigram_c05_min1_f3000` | TF-IDF (1,2), min_df=1, max_features=3000, LogReg C=0.5 | 0.5286 ± 0.0992 | 0.4817 ± 0.0953 | 0.4932 ± 0.1044 | 0.5000 ± 0.1020 | 0.2500 ± 0.1581 |
| `lr_bigram_c1_min1_f3000` | TF-IDF (1,2), min_df=1, max_features=3000, LogReg C=1.0 | 0.5286 ± 0.0992 | 0.4817 ± 0.0953 | 0.4932 ± 0.1044 | 0.5000 ± 0.1020 | 0.2500 ± 0.1581 |
| `lr_bigram_c2_min1_f3000` | TF-IDF (1,2), min_df=1, max_features=3000, LogReg C=2.0 | 0.5143 ± 0.1071 | 0.4558 ± 0.1176 | 0.4539 ± 0.1371 | 0.4833 ± 0.1156 | 0.2000 ± 0.1871 |
| `lr_bigram_c5_min1_f3000` | TF-IDF (1,2), min_df=1, max_features=3000, LogReg C=5.0 | 0.5143 ± 0.1071 | 0.4558 ± 0.1176 | 0.4539 ± 0.1371 | 0.4833 ± 0.1156 | 0.2000 ± 0.1871 |
| `lr_bigram_c1_min2_f1500` | TF-IDF (1,2), min_df=2, max_features=1500, LogReg C=1.0 | 0.5124 ± 0.1217 | 0.4870 ± 0.1333 | 0.4967 ± 0.1503 | 0.4989 ± 0.1367 | 0.3000 ± 0.1871 |
| `lr_bigram_c2_min2_f5000` | TF-IDF (1,2), min_df=2, max_features=5000, LogReg C=2.0 | 0.5124 ± 0.1217 | 0.4870 ± 0.1333 | 0.4967 ± 0.1503 | 0.4989 ± 0.1367 | 0.3000 ± 0.1871 |
|  **`rf_bigram_200_d12_min1`** | TF-IDF (1,2), min_df=1, max_features=3000, RF 200 trees max_depth=12 | 0.5410 ± 0.0601 | 0.5061 ± 0.0512 | 0.5885 ± 0.0841 | 0.5089 ± 0.0532 | 0.3000 ± 0.1000 |
| `rf_bigram_300_dnone_min2` | TF-IDF (1,2), min_df=1, max_features=3000, RF 300 trees min_samples_leaf=2 | 0.4714 ± 0.0965 | 0.4559 ± 0.1053 | 0.4878 ± 0.1203 | 0.4644 ± 0.1005 | 0.5000 ± 0.1581 |
| `lr_cat_bigram_c1_min1_f3000` | TF-IDF (1,2) + OneHot(category), min_df=1, max_features=3000, LogReg C=1.0 | 0.3476 ± 0.0629 | 0.2999 ± 0.0446 | 0.3234 ± 0.0880 | 0.3200 ± 0.0639 | 0.1500 ± 0.2000 |

## Isolated Held-Out Test Set Evaluation (`rf_bigram_200_d12_min1`)

- **Accuracy:** `0.5`
- **Macro Precision / Recall / F1:** `0.4573` / `0.4556` / `0.4026`
- **MEDIUM-Risk Recall:** `0.2`
- **Fitted TF-IDF Vocabulary Size:** `1738`

### Per-Class Metrics

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| `LOW` | 0.5385 | 1.0 | 0.7 | 7 |
| `MEDIUM` | 0.5 | 0.2 | 0.2857 | 5 |
| `HIGH` | 0.3333 | 0.1667 | 0.2222 | 6 |

### Confusion Matrix (Rows = True, Columns = Predicted)

| True \\ Pred | LOW | MEDIUM | HIGH |
|-------------|-----|--------|------|
| `LOW` | 7 | 0 | 0 |
| `MEDIUM` | 2 | 1 | 2 |
| `HIGH` | 4 | 1 | 1 |

## Dataset Quality & Limitations

- Raw rows: `90` · Clean unique rows: `90` · Exact dupes: `0` · Normalized dupe groups: `0` · Conflicting label groups: `0` (policy=`raise`)
- Educational curated dataset (small sample size relative to production legal corpora).
- Does not capture jurisdiction-specific statutes, case precedent, or negotiated commercial context.
- Class labels reflect general commercial risk-screening heuristics, not formal legal validity.
