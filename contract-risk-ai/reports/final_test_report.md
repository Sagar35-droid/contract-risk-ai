# Final Runtime & Integration Verification Report — Contract Risk AI

- **Date (UTC):** `2026-12-30`
- **Python Runtime:** `3.11.2` in isolated temporary virtualenv (`/tmp/crai_venv`, `pip 26.3.1`)
- **Educational Disclaimer:** Technical verification of an educational contract risk-screening tool only—not legal advice and not a production-readiness certification.

## 1. Remaining 3 Integrations — Final Verification Results

| Integration | Status | Verified Details |
|-------------|--------|------------------|
| **SentenceTransformer Dense RAG** (`all-MiniLM-L6-v2` + `faiss-cpu` `IndexFlatIP`) | `PASS` | Installed `torch 2.6.0+cpu` and `sentence-transformers 3.4.1`. Built and saved `models/reference_clauses.faiss` + `models/reference_clauses_meta.json` (`16` chunks, `dim=384`, `29,091.7ms` including one-time model load). Reloaded in a fresh retriever (`mode=faiss`). Batch semantic query returned relevant matches (`REF-LOL-02` `sim=0.6785`, `REF-TER-01` `sim=0.8323`, `REF-MOD-01` `sim=0.5411`, all `retrieval_method='faiss_minilm'`). Repeat cached query: `0.09ms`. |
| **Live Google Gemini API** (`google-genai 1.75.0`) | `PASS` | **Bug found & fixed:** default `gemini-2.5-flash` returned `404 NOT_FOUND` (deprecated for new users). Updated `config/settings.py` and `.env.example` to `gemini-3.5-flash-lite`. Verified live single call (`gemini_used=True`, `ml_risk=HIGH`, `cited=['REF-IND-01']`, recovered from transient `503` via retry, `8,196.9ms`), live grouped batch call (3 items / 2 unique, all `gemini_used=True`, ML risk labels preserved, `1,828.3ms`), and LRU cache hit (`0.08ms`). API key never printed or exposed. |
| **OCR for Scanned PDFs** (`pypdfium2` + `pytesseract` + Tesseract) | `NOT TESTED / BLOCKED` (OS binary missing) | Installed `pypdfium2 4.30.0` and `pytesseract 0.3.13`. Confirmed grayscale page rendering (`PASS`, `(918, 1188)`, mode `L`) and graceful scanned-PDF detection + `EmptyDocumentError` fallback (`PASS`). Actual OCR text recognition **could not run** because system `tesseract` binary is not installed and `apt-get install tesseract-ocr` requires root privileges (container runs as unprivileged `appuser` uid=1000 without `sudo`). |

## 2. Combined Live End-to-End FastAPI Run (Zero Mocks)

Executed `POST /analyze-contract` with `use_gemini=True` using default `config/settings.py` (`gemini-3.5-flash-lite`), real trained `rf_bigram_200_d12_min1`, persisted FAISS index (`all-MiniLM-L6-v2`), and SQLite:
- `GET /health`: `{'status': 'ok', 'ml_model_ready': True, 'rag_backend': 'faiss', 'rag_chunk_count': 16, 'gemini_configured': True, 'database_ready': True}`
- `POST /analyze-contract`: `201`, `rag_backend=faiss`, `gemini_enabled=True`, `overall=MEDIUM (55.0)`
  - Clause 1 (`Indemnification`): `risk=HIGH`, `conf=0.3994`, `gemini_used=True`, `rag_methods=['faiss_minilm', 'faiss_minilm']`, `cited=['REF-IND-01', 'REF-IND-02']`
  - Clause 2 (`Termination`): `risk=LOW`, `conf=0.8164`, `gemini_used=True`, `rag_methods=['faiss_minilm', 'faiss_minilm']`, `cited=['REF-TER-01', 'REF-TER-02']`
- Timings: `seg=0.48ms`, `ml=50.37ms`, `rag=9,336.48ms` (includes one-time model load), `gemini=3,472.02ms`, `report=0.71ms`, `db=19.02ms`, `total=12,879.34ms`.
- Test record deleted cleanly via `DELETE /analysis/{id}` (`200`).

## 3. Prior Verified Results Retained

- **Pytest Suite:** `34 passed, 0 failed, 44 warnings in 13.03s` (after fixing `tests/test_api.py` to enter `with TestClient(app)` so FastAPI lifespan initializes SQLite tables on fresh checkouts).
- **ML Training & Evaluation (`ml.train` / `ml.evaluate`):** Winner `rf_bigram_200_d12_min1` (CV-only selection, `selection_uses_test_set: False`). CV F1-Macro `0.5061 ± 0.0512`, CV MEDIUM Recall `0.3000 ± 0.1000`. Isolated test (18 clauses): Acc `0.5000`, Macro-F1 `0.4026`, MEDIUM Recall `0.2000`. Full table: `reports/model_comparison_report.md`.
- **Prediction Safety (8 cases):** `EMPTY`, `WHITESPACE`, `VERY_SHORT` → `UNKNOWN` / `INSUFFICIENT_TEXT` / `manual=True`; `MEDIUM_sample` & `UNSEEN_VOCAB` → `NEEDS_REVIEW` / `manual=True`; `batch == single` parity verified.
- **Dataset Quality (`data/raw/contract_clauses.csv`):** `90` raw / `90` clean unique, `LOW=36`, `MEDIUM=25`, `HIGH=29`, `0` missing/invalid/duplicates/conflicts (`PASS`).
- **Streamlit Frontend:** Headless `AppTest` rendered with `0` exceptions.
- **Bug fixes retained:** `ml/preprocessing.py` (`statistics.median`), `utils/report_generator.py` (PDF `UNKNOWN` & `ML Audit Note`), `frontend/app.py` (`UNKNOWN` bar chart), `utils/gemini_client.py` (`UNKNOWN` fallback phrasing), `tests/test_api.py` (`TestClient` lifespan fixture), `config/settings.py` & `.env.example` (`gemini-3.5-flash-lite`).

## 4. Only Remaining Unverified Item

- **Tesseract OCR text recognition:** Requires installing the native OS `tesseract-ocr` binary on your Windows machine (`tesseract.exe` on `PATH`), then re-testing with a scanned image PDF.
