# Contract Risk AI

**Intelligent Contract Analysis & Risk Detection System** — an end-to-end Python, Machine Learning, NLP, RAG, and Google Gemini portfolio project.

> **Educational Disclaimer:** This project is an educational contract risk-screening tool only. It is **not** legal advice, does not claim production readiness, and is **not** a substitute for review by a qualified attorney.

## Project Overview

Upload a digital or scanned contract PDF (or paste contract text) and **Contract Risk AI** screens each clause for potential risk, retrieves balanced reference clauses via dense vector search (RAG), explains findings cautiously with Google Gemini, stores history in SQLite, and exports structured JSON, Markdown, and PDF reports.

## Architecture & Workflow

```text
PDF Upload / Pasted Text
  -> Validation & Single-Pass Extraction (pypdf + optional selective OCR)
  -> Document-Type Validation (CONTRACT / RESUME / INVOICE / REPORT / OTHER)
     |-- Non-contract -> NOT_A_CONTRACT + Contract Risk: NOT APPLICABLE (skips ML/RAG/Gemini)
     +-- Valid contract -> Clause Segmentation, Deduplication & Category Identification
  -> Deterministic Legal-Aware Preprocessing (legal-deterministic-v2)
  -> Batched ML Classification (TF-IDF + RandomForest / LogReg; UNKNOWN for insufficient text)
  -> Batched RAG Retrieval (all-MiniLM-L6-v2 + FAISS IndexFlatIP / TF-IDF fallback)
  -> Grouped Gemini Explanations (gemini-3.5-flash-lite, strict citation filtering)
  -> FastAPI REST API + SQLite (SQLAlchemy, WAL mode)
  -> Streamlit Dashboard + JSON / Markdown / ReportLab PDF Export
```

## Tech Stack

- **Language:** Python 3.11+ (Windows 3.13 compatible ranges pinned in `requirements.txt`)
- **Machine Learning & Data:** NumPy, Pandas, Scikit-learn, Joblib, Matplotlib
- **NLP & PDF:** Custom legal-aware preprocessor (`legal-deterministic-v2`, zero NLTK runtime dependency), `pypdf`, optional `pypdfium2` + `pytesseract` + Tesseract OCR
- **RAG & Vector DB:** `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu` (`IndexFlatIP`, 384-dim), automatic TF-IDF cosine fallback
- **Generative AI:** `google-genai` (`gemini-3.5-flash-lite` default, structured JSON output)
- **Backend & Database:** FastAPI, Uvicorn, Pydantic v2, Pydantic Settings, SQLAlchemy, SQLite
- **Frontend:** Streamlit, Requests
- **Reporting & Testing:** ReportLab, Pytest, HTTPX

## Key Features

- **Document-Type Validation Layer (`nlp/document_classifier.py`):** Deterministically distinguishes `CONTRACT`, `RESUME`, `INVOICE`, `REPORT`, and `OTHER` using multi-group structural, heading (including inline, bulleted, and spaced uppercase PDF headings), and legal-phrasing signals before clause loading/segmentation or ML scoring. Non-contract files return `status="NOT_A_CONTRACT"`, `overall_risk_level="NOT_APPLICABLE"`, `overall_risk_score=None`, preserve extracted text, and skip ML/RAG/Gemini entirely. Pre-validation historical SQLite rows migrate safely as `UNVERIFIED` / `LEGACY_UNVERIFIED` rather than being silently relabeled as verified contracts.
- **Deterministic Legal-Aware Preprocessing:** Preserves negations (`no`, `not`, `without`, `never`, expanded contractions like `can't` → `cannot`, `won't` → `will not`), obligations (`shall`, `must`, `may`), exceptions (`except`, `unless`, `notwithstanding`), compound terms (`as-is`, `as-available`, `pro-rata`, `net-30`), currency amounts, decimals, percentages, multipliers, and single-digit limits—with zero runtime NLTK dependency.
- **Strict Dataset Validation:** `ml.preprocessing.audit_dataset_csv()` detects missing values, empty/short clauses, invalid labels, exact duplicates, normalized duplicates, and conflicting-label duplicate groups (`on_conflicts="raise"` by default; never silently drops conflicts).
- **Prediction Safety & Manual Review Flags:** Empty or insufficient text returns `risk_level="UNKNOWN"`, `review_status="INSUFFICIENT_TEXT"`, `requires_manual_review=True`, `confidence=0.0`, and zeroed probabilities (never `LOW`). Low-confidence or high-OOV clauses (unigram-only TF-IDF vocabulary) trigger `review_status="NEEDS_REVIEW"`. Heuristic `RISK_SIGNAL_PHRASES` are display-only and never alter ML probabilities.
- **Leak-Free ML Pipeline:** Stratified 80/20 split before CV; preprocessing + TF-IDF (+ optional `OneHotEncoder`) fitted strictly inside each CV training fold; model selection uses **CV metrics only** (`selection_uses_test_set: False`).
- **Pre-Built Artifacts Included:** Trained ML model (`models/best_risk_model.joblib`), vectorizer (`models/best_tfidf_vectorizer.joblib`), metrics (`models/model_metrics.json`), and persisted FAISS index (`models/reference_clauses.faiss`, `models/reference_clauses_meta.json`).
- **Grounded RAG + Immutable ML/LLM Separation:** ML owns the risk label; Gemini only explains the clause grounded in retrieved reference clauses with Pydantic validation and citation allow-list filtering, plus automatic local fallback when offline.
- **Performance Optimizations (`reports/performance_benchmark.md`):** Startup embedder warmup, runtime `n_jobs=1` RandomForest tuning (eliminating joblib threadpool overhead), single-pass ML preprocessing, `torch.inference_mode()` embeddings, bounded PDF/segmentation/embedding LRU caches, fast-fail Gemini retries on non-transient `400/401/403/404` errors, and lazy PDF report generation.
- **FastAPI + SQLite + Streamlit + Report Exports:** Raw PDF binaries are never stored; reports export as JSON, Markdown, or cached ReportLab PDF.

## Project Structure

```text
contract-risk-ai/
├── api/                 # FastAPI routes, Pydantic schemas, singleton dependencies
├── config/              # Environment settings (Pydantic Settings)
├── data/
│   ├── raw/             # contract_clauses.csv (90 clauses), reference_clauses.json (16 refs)
│   └── processed/       # Cleaned CSV, EDA summary, dataset quality report (JSON)
├── database/            # SQLAlchemy models, SQLite connection (WAL), repository CRUD
├── frontend/            # Streamlit dashboard (app.py)
├── ml/                  # EDA, validation, CV training, evaluation, safe predictor
├── models/              # Trained joblib model/vectorizer, metrics JSON, FAISS index
├── nlp/                 # PDF extraction/OCR, document-type validator, segmenter, preprocessor
├── rag/                 # Chunker, SentenceTransformer embeddings, FAISS store, retriever
├── reports/             # Dataset quality, model comparison, performance & test reports, CM plot
├── tests/               # 54 pytest unit & integration tests across 9 modules
├── utils/               # Exceptions, Gemini batch client, logger, report generator
├── .env.example         # Environment variable template (safe placeholders only)
├── .gitignore           # Excludes secrets, .env, .db, venvs, caches, temp uploads
├── Dockerfile
├── docker-compose.yml
├── main.py              # FastAPI entrypoint
└── requirements.txt
```

## Installation Instructions

### Windows PowerShell (`venv`)

```powershell
cd contract-risk-ai
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
cd contract-risk-ai
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Optional Scanned-PDF OCR Setup

```powershell
pip install pypdfium2 pytesseract
# Also install Tesseract OCR and ensure tesseract.exe (Windows) / tesseract (Linux/macOS) is on PATH.
```

> Core preprocessing has **zero** NLTK runtime dependency (`nltk` is commented out in `requirements.txt`).

## Environment Variable Setup (`.env.example`)

Copy `.env.example` to `.env` and fill in your local values (**never commit `.env`**):

```powershell
Copy-Item .env.example .env
```

Key variables in `.env.example`:
- `GEMINI_API_KEY`: Your Gemini API key (optional; without it, explanations use local grounded fallback).
- `GEMINI_MODEL`: Defaults to `gemini-3.5-flash-lite` (verified live; note `gemini-2.5-flash` returned `404` for new users).
- `DATABASE_URL`: Defaults to `sqlite:///./contract_risk.db`.
- `STORE_CLAUSE_TEXT`: Set `false` to omit storing raw clause text in SQLite.
- `EMBEDDING_MODEL_NAME`: Defaults to `sentence-transformers/all-MiniLM-L6-v2`.
- `ENABLE_OCR_FALLBACK`: Set `true`/`false` to toggle selective OCR on sparse PDF pages.
- `ML_AMBIGUITY_THRESHOLD`: Defaults to `0.45`.

## Running FastAPI & Streamlit

```powershell
# Terminal 1 — FastAPI backend
.\venv\Scripts\Activate.ps1
uvicorn main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2 — Streamlit frontend
.\venv\Scripts\Activate.ps1
streamlit run frontend/app.py
```

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`
- **Streamlit Dashboard:** `http://127.0.0.1:8501`

> **After updating code files:** Stop and restart **both** the FastAPI server (`uvicorn`) and Streamlit (`streamlit run frontend/app.py`) so stale in-memory code or cached responses are not served. Old analyses created before document-type validation remain flagged as `LEGACY_UNVERIFIED` in History until deleted or re-uploaded.

### Key API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Welcome message and educational disclaimer |
| `GET` | `/health` | Readiness of ML model, RAG backend, Gemini key, and SQLite |
| `GET` | `/models/metrics` | Cross-validation comparison, isolated test metrics, confusion matrix |
| `POST` | `/upload-contract` | Validate, extract/OCR PDF, save metadata (raw PDF discarded) |
| `POST` | `/analyze-contract` | Segment, batch-predict (ML), batch-retrieve (RAG), explain (Gemini), save |
| `GET` | `/analyses` | List history (`limit`, `offset`, `risk_level=LOW\|MEDIUM\|HIGH\|NOT_APPLICABLE`) |
| `GET` | `/analysis/{analysis_id}` | Fetch single full analysis |
| `DELETE` | `/analysis/{analysis_id}` | Delete analysis, clause rows, reports, and orphaned contract |
| `GET` | `/report/{analysis_id}?format=json\|markdown\|pdf` | Export JSON, Markdown, or cached ReportLab PDF |

### Docker Compose

```powershell
Copy-Item .env.example .env
docker compose up --build
```

## Testing & Verification Commands

```powershell
.\venv\Scripts\Activate.ps1
python -m pytest tests/ -v        # 54 automated unit & integration tests
python -m ml.preprocessing        # Regenerate dataset quality reports
python -m ml.train                # Re-run 10 CV experiments & retrain winner
python -m ml.evaluate             # Print comparison table & isolated test metrics
python -m rag.retriever           # Rebuild persistent FAISS semantic index
```

**Verified Test Suite Result:**
- `pytest`: **`54 passed, 0 failed, 45 warnings in 21.06s`** (includes 15 document-type validation & end-to-end PDF/migration regression tests and 5 performance regression tests).
- **Document-Type Validation:** End-to-end `/upload-contract` → `/analyze-contract` PDF tests verify `RESUME` (standard, contract-word-heavy, and inline/bulleted/spaced-uppercase), `INVOICE`, and `REPORT` return `NOT_A_CONTRACT` / `NOT_APPLICABLE` with `null` risk score, `0` clauses, preserved text, and `0` ML/RAG/Gemini calls — even after clearing memory caches with a stale `.clauses.json` file on disk. Bare single words (`services`, `vendor`, `operating`, `employment`, `license`, etc.) score `CONTRACT=0.0`. Genuine MSA PDF and Employment Agreements validate as `CONTRACT`. Legacy SQLite rows migrate to `UNVERIFIED` / `LEGACY_UNVERIFIED`.
- **Streamlit `AppTest`:** `PASS` (verified `NOT_A_CONTRACT` warning + notice download buttons, `LEGACY_UNVERIFIED` warning banner, and `VALID_CONTRACT` dashboard render with zero exceptions).
- **Prediction Safety (8 runtime cases):** `EMPTY`, `WHITESPACE`, `VERY_SHORT` → `UNKNOWN` / `INSUFFICIENT_TEXT` / `manual=True`; `MEDIUM_sample` & `UNSEEN_VOCAB` → `NEEDS_REVIEW` / `manual=True`; `batch == single` parity verified.
- **Dense RAG (`all-MiniLM-L6-v2` + FAISS `IndexFlatIP`, 384-dim):** `PASS` (`16` chunks indexed; cached repeat query `0.33ms` end-to-end).
- **Live Gemini API (`gemini-3.5-flash-lite`):** `PASS` (single, grouped batch, retry recovery on `503`, citation allow-listing, LRU cache hit).
- **Combined FastAPI + ML + FAISS + Gemini + SQLite Run:** `PASS` (`POST /analyze-contract` returned `201`, `rag_backend=faiss`, `gemini_enabled=True`).

## ML Evaluation Metrics (Verified Run)

- **Dataset:** `data/raw/contract_clauses.csv` (`90` raw / `90` clean unique clauses across `13` categories; `LOW=36`, `MEDIUM=25`, `HIGH=29`; `0` missing/invalid/duplicates/conflicts; `train=72`, `test=18`).
- **CV-Selected Winner:** `rf_bigram_200_d12_min1` (`TF-IDF (1,2), min_df=1, max_features=3000, RF 200 trees max_depth=12`, `selection_uses_test_set: False`).
- **5-Fold Stratified CV (Train Split Only):**
  - Accuracy: `0.5410 ± 0.0601`
  - Macro-F1: `0.5061 ± 0.0512`
  - MEDIUM Recall: `0.3000 ± 0.1000`
- **Isolated Held-Out Test Split (18 Clauses):**
  - Accuracy: `0.5000` · Macro Precision: `0.4573` · Macro Recall: `0.4556` · Macro-F1: `0.4026` · MEDIUM Recall: `0.2000`
  - Confusion Matrix (`True \ Pred` LOW/MED/HIGH): `LOW=[7, 0, 0]`, `MEDIUM=[2, 1, 2]`, `HIGH=[4, 1, 1]`
- **Notable Experiment Finding:** Adding `OneHotEncoder(category)` (`lr_cat_bigram_c1_min1_f3000`) dropped CV Macro-F1 to `0.2999 ± 0.0446`, confirming CV-only selection prevented overfitting on sparse categories.
- Full report: `reports/model_comparison_report.md` · Plot: `reports/confusion_matrix_rf_bigram_200_d12_min1.png`.

## Known Limitations

- **Small educational dataset:** `90` curated clauses are far too few for statistically reliable accuracy claims or production deployment.
- **OCR status (`NOT TESTED / BLOCKED` in Linux sandbox):** `pypdfium2` grayscale page rendering and scanned-PDF detection / graceful `EmptyDocumentError` fallback are verified (`PASS`), but native **Tesseract OCR text recognition** could not execute in the sandbox because the OS `tesseract` binary is absent and `apt-get` requires root privileges. Install Tesseract OCR locally to test scanned image PDFs end-to-end.
- **Not legal advice:** Class labels reflect general commercial screening heuristics, not jurisdiction-specific statutes or legal enforceability.
- **Probability tie margin:** Exact 2-way probability ties above the ambiguity threshold (`0.45`, e.g., `0.50/0.50/0.00`) are not separately margin-flagged yet.
- **Optional dependencies:** Without `sentence-transformers` / `faiss-cpu`, RAG falls back to TF-IDF cosine retrieval; without `GEMINI_API_KEY`, explanations fall back to local reference-grounded text.

## Security & Privacy Notes

- Raw PDF binaries are never stored in SQLite or left on disk after analysis.
- Set `STORE_CLAUSE_TEXT=false` in `.env` to avoid saving clause text in SQLite.
- Filenames are sanitized against traversal; `contract_id` / `analysis_id` are validated as 16-char lowercase hex IDs.
- API keys are loaded strictly from environment variables and never logged or committed.
