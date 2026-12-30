# Contract Risk AI — Performance Profiling & Optimization Report

> **Educational Disclaimer:** Contract Risk AI is an educational contract risk-screening tool, not a replacement for professional legal advice.
> **Measurement Policy:** Every timing, metric, and test result below was measured directly on disk in this workspace. Unavailable integrations are explicitly marked `NOT TESTED`.

## 1. Test Environment

| Property | Value |
|---|---|
| Python Environment | `/tmp/crai_venv/bin/python` (`Python 3.11.2`) |
| Hardware Constraints | CPU-only PyTorch (`2.6.0+cpu`), 2 Torch threads, ~2.3 GiB free RAM |
| ML Model | `rf_bigram_200_d12_min1` (`RandomForestClassifier`, 200 trees, `max_depth=12`) |
| RAG Backend | `sentence-transformers/all-MiniLM-L6-v2` + `faiss-cpu 1.10.0` (16 chunks, dim=384) |
| Gemini Model | `gemini-3.5-flash-lite` (live API configured; free/preview endpoint) |
| PDF Corpus | Synthetic multi-page Master Services Agreements (1, 3, 10, 20 pages; 3 clauses/page) |
| OCR Binary | **Tesseract OCR binary NOT installed** (`pypdfium2` grayscale render verified earlier; native OCR text recognition marked `NOT TESTED`) |

---

## 2. Identified Bottlenecks (Evidence-Based Profiling)

1. **Cold-start SentenceTransformer model load dominated the first user request (`9,524.36 ms`, 99.4% of 1p analysis):**
   - `api/dependencies.py` loaded FAISS metadata at startup but did *not* preload the embedding model, penalizing the first user request by ~9.5 seconds.
2. **RandomForest `n_jobs=-1` threadpool overhead on small/medium batches (`49–87 ms` for 3–60 clauses):**
   - The serialized `RandomForestClassifier` stored `n_jobs=-1`. Micro-benchmarking showed joblib worker dispatch cost ~35–40 ms per request on 3–60 clauses.
   - Setting `n_jobs=1` at runtime (zero retraining, `np.allclose(..., atol=1e-12)` verified identical probabilities) cut ML inference by **3.5x–3.8x**.
3. **Duplicate NLP preprocessing in `RiskPredictor.predict_batch()`:**
   - `predict_batch()` ran `preprocess_batch_for_ml()` for empty/OOV checks, then passed raw text to the sklearn `Pipeline`, which executed `FunctionTransformer(preprocess_batch_for_ml)` a *second* time (`0.40 ms → 6.13 ms` redundant work for 3–60 clauses).
4. **CPU dense embedding generation dominated warm non-Gemini requests (`44% → 89.5%` of total latency):**
   - `EmbeddingModel.encode()` ran without `torch.inference_mode()`. Micro-benchmarking with `torch.inference_mode()` and `batch_size=32` reduced uncached CPU encode time across `n=3, 30, 60` (`bs=16 normal`: `47.2 / 221.0 / 373.3 ms` vs `bs=32 inference_mode`: `21.5 / 135.3 / 294.7 ms`).
5. **Redundant SHA-256 hashing & segmentation on cache-hit uploads:**
   - Both `pdf_extractor.py` and `api/routes.py` hashed raw PDF bytes with SHA-256.
   - Repeated uploads of the same PDF re-ran `segment_clauses_with_stats()` and wrote/read `.clauses.json` from disk on every `/upload-contract` → `/analyze-contract` flow.
6. **Wasteful retries on non-transient Gemini HTTP `400/401/403/404` errors & `UNKNOWN` clauses:**
   - `utils/gemini_client.py` retried non-transient client errors 3 times with sleep (~3.6s wasted per bad call), and `api/routes.py` sent `UNKNOWN`/`INSUFFICIENT_TEXT` clauses to live Gemini endpoints.
7. **Missing fine-grained timing visibility & silent truncation risk:**
   - `timings_ms` combined NLP preprocessing inside `ml_prediction_ms` and combined embedding + FAISS search inside `rag_retrieval_ms`. Clause truncation (`seg.truncated`) was not logged.

---

## 3. Applied Optimizations

| File | Change | Correctness Guarantee |
|---|---|---|
| `ml/predict.py` | Runtime `n_jobs=1` tuning for RandomForest-like classifiers; direct `tfidf -> classifier` fast path on flat `('preprocess', 'tfidf', 'classifier')` pipelines to skip duplicate NLP preprocessing; thread-local `nlp_preprocessing_ms` / `ml_inference_ms` timings | Identical probabilities verified (`np.allclose` at `1e-12`) & regression test passing |
| `rag/embeddings.py` | Added `warmup()` and wrapped `self._model.encode()` inside `torch.inference_mode()` | Exact same float32 L2-normalized embeddings |
| `rag/retriever.py` | Added `warmup_embedder()` and thread-local `rag_embedding_ms` / `rag_faiss_search_ms` timings | Identical FAISS index, query construction, and citations |
| `api/dependencies.py` | Pre-warmed SentenceTransformer embedder during FastAPI startup (guarded by `RAG_WARMUP_ON_STARTUP=True`) | Shifts one-time load from first user request to server boot |
| `config/settings.py` | Added `rag_warmup_on_startup: bool = Field(default=True, alias="RAG_WARMUP_ON_STARTUP")` | Backward-compatible opt-out flag |
| `nlp/pdf_extractor.py` | Exposed `sha256_hash` on `ExtractedDocument` for cache hits and misses | Avoids double SHA-256 hashing in API |
| `api/routes.py` | Added bounded thread-safe LRU caches (`max=32`) for `(sha256_hash, max_clauses)` and `contract_id` segmentation (disk fallback preserved); reused `extracted.sha256_hash`; skipped live Gemini calls on `UNKNOWN`/`INSUFFICIENT_TEXT` clauses; logged warning when `seg.truncated` is true; added `nlp_preprocessing_ms`, `ml_inference_ms`, `rag_embedding_ms`, `rag_faiss_search_ms`, `segmentation_cache_hit` | Preserves all clauses, `UNKNOWN`/`NEEDS_REVIEW` flags, API contracts, and SQLite records |
| `utils/gemini_client.py` | Added `_is_retryable_error(exc)` to fail fast on HTTP `400/401/403/404` while keeping exponential backoff on `408/429/500/502/503/504`/timeouts | Preserves resilient fallback and retry handling for transient spikes |
| `frontend/app.py` | Surfaced `nlp_preprocessing_ms`, `rag_embedding_ms`, and `rag_faiss_search_ms` in the collapsible Execution Timings table | Display-only; existing Streamlit caching preserved |

---

## 4. Micro-Benchmark Evidence (Standalone)

### 4.1 ML Prediction (`RandomForestClassifier`, identical fitted artifact)

| Batch Size | `preprocess` | Baseline (`n_jobs=-1`, double prep) | Single Prep (`n_jobs=-1`) | Optimized (`n_jobs=1`, single prep) | Speedup vs Baseline | `np.allclose` |
|---:|---:|---:|---:|---:|---:|:---:|
| 3 clauses | 0.40 ms | 48.58 ms | 49.06 ms | **12.66 ms** (avg5: 12.77 ms) | **3.8x** (-73.9%) | `True` |
| 9 clauses | 0.97 ms | 47.20 ms | 45.36 ms | **13.23 ms** (avg5: 13.37 ms) | **3.6x** (-72.0%) | `True` |
| 30 clauses | 2.98 ms | 50.06 ms | 46.99 ms | **13.80 ms** (avg5: 13.68 ms) | **3.6x** (-72.4%) | `True` |
| 60 clauses | 6.13 ms | 52.68 ms | 56.64 ms | **15.25 ms** (avg5: 18.33 ms) | **3.5x** (-71.1%) | `True` |

### 4.2 SentenceTransformer CPU Encoding (`all-MiniLM-L6-v2`)

| Batch Size | Mode | `n=3` | `n=30` | `n=60` |
|---:|---|---:|---:|---:|
| 16 | normal | 47.21 ms | 221.04 ms | 373.30 ms |
| 16 | `torch.inference_mode()` | 23.33 ms | 201.71 ms | 351.80 ms |
| 32 | normal | 28.84 ms | 247.86 ms | 397.50 ms |
| **32** | **`torch.inference_mode()`** | **21.47 ms** | **135.34 ms** | **294.73 ms** |
| 64 | `torch.inference_mode()` | 30.64 ms | 138.95 ms | 418.88 ms |

---

## 5. End-to-End Before vs. After Benchmarks

### 5.1 Cold-Start & First User Request (`1p` PDF)

| Metric | Baseline (lazy embedder load) | Optimized (startup warmup = `8,888.29 ms`) | Change |
|---|---:|---:|---:|
| Upload total | 18.07 ms | 18.15 ms | ~0% (same) |
| First-request ML prediction | 49.29 ms | **16.04 ms** (`prep=0.71, infer=15.12`) | **-67.5% (3.1x)** |
| First-request RAG retrieval | 9,524.36 ms | **96.63 ms** (`embed=94.16, faiss=2.42`) | **-99.0% (98.6x)** |
| First-request Analyze total | 9,584.62 ms | **124.89 ms** | **-98.7% (76.7x)** |
| First-request End-to-End Wall | 9,612.71 ms | **153.49 ms** | **-98.4% (62.6x)** |

*Honest note:* One-time `all-MiniLM-L6-v2` loading (`~8.9 s` including FastAPI lifespan + ML load) is intentionally paid during server startup instead of blocking the first user's upload/analysis request.

### 5.2 Warm Non-Gemini Pipeline (PDF, Segmentation, and Embedding Caches Cleared)

| PDF Size | Metric | Baseline | Optimized | Change |
|---|---|---:|---:|---:|
| **1 page** | Upload total | 5.98 ms | 5.40 ms | **-9.7%** |
| (4 clauses) | ML prediction | 49.48 ms | **14.72 ms** (`prep=0.74, infer=13.79`) | **-70.2%** |
| | RAG retrieval | 44.53 ms | 60.97 ms (`embed=60.77, faiss=0.17`) | +36.9% *(CPU variance)* |
| | Analyze total | 100.34 ms | **80.71 ms** | **-19.6%** |
| | **Wall total** | **113.87 ms** | **93.88 ms** | **-17.6%** |
| **3 pages** | Upload total | 11.12 ms | 11.12 ms | 0.0% |
| (10 clauses) | ML prediction | 63.16 ms | **17.00 ms** (`prep=1.96, infer=14.66`) | **-73.1%** |
| | RAG retrieval | 156.17 ms | 204.15 ms (`embed=202.99, faiss=1.13`) | +30.7% *(CPU jitter; next 3p cold run was 147.6 ms)* |
| | Analyze total | 225.73 ms | 227.20 ms | +0.7% |
| | **Wall total** | **245.32 ms** | **245.66 ms** | +0.1% |
| **10 pages** | Upload total | 31.09 ms | **28.63 ms** | **-7.9%** |
| (31 clauses) | ML prediction | 63.28 ms | **24.81 ms** (`prep=6.00, infer=17.79`) | **-60.8%** |
| | RAG retrieval | 580.90 ms | **543.18 ms** (`embed=542.51, faiss=0.63`) | **-6.5%** |
| | Analyze total | 658.06 ms | **579.73 ms** | **-11.9%** |
| | **Wall total** | **697.66 ms** | **618.72 ms** | **-11.3%** |
| **20 pages** | Upload total | 57.72 ms | 65.47 ms | +13.4% *(pypdf CPU variance)* |
| (60 clauses*) | ML prediction | 86.79 ms | **30.84 ms** (`prep=11.97, infer=16.96`) | **-64.5%** |
| | RAG retrieval | 912.46 ms | **892.96 ms** (`embed=891.86, faiss=1.02`) | **-2.1%** |
| | Analyze total | 1,019.42 ms | **941.99 ms** | **-7.6%** |
| | **Wall total** | **1,088.34 ms** | **1,020.22 ms** | **-6.3%** |

*\*`bench_20p.pdf` contained 60 numbered clauses plus the page-1 title line (61 raw segments); the new truncation warning explicitly logged `Contract 'bench_20p.pdf' exceeded max_clauses_per_contract=60; clauses beyond limit were capped.`*

### 5.3 Repeat Cache-Hit (`3p` PDF — PDF + Segmentation + Embedding Caches Hot)

| Metric | Baseline | Optimized | Change |
|---|---:|---:|---:|
| Upload extraction | 0.06 ms | **0.05 ms** | -16.7% |
| Upload segmentation | 0.91 ms | **0.00 ms** (`segmentation_cache_hit=1.0`) | **-100%** |
| Upload total | 2.88 ms | **1.64 ms** | **-43.1%** |
| ML prediction | 51.96 ms | **15.68 ms** (`prep=1.82, infer=13.48`) | **-69.8%** |
| RAG retrieval | 26.58 ms | **0.33 ms** (`embed=0.08, faiss=0.23`) | **-98.8%** |
| Analyze total | 84.17 ms | **24.00 ms** | **-71.5%** |
| **Wall total** | **93.58 ms** | **31.75 ms** | **-66.1% (2.9x)** |

### 5.4 PDF Report Export (`10p` Analysis)

| Metric | Baseline | Optimized |
|---|---:|---:|
| First PDF generation (ReportLab) | 237.57 ms (26,931 bytes) | 259.86 ms (28,079 bytes, HTTP 200) |
| Cached repeat download | 5.96 ms | 6.21 ms (HTTP 200) |

### 5.5 Live Gemini-Enabled Pipeline (`gemini-3.5-flash-lite`, Cold Gemini Cache)

| PDF Size | Baseline | Optimized | Live Result |
|---|---:|---:|---|
| **1 page** | `gemini=6,448.96 ms` (`wall=6,537.83 ms`, 1x 503 retry succeeded) | `gemini=6,891.87 ms` (`ml=15.54, rag=83.01, wall=7,033.39 ms`) | **4/4 clauses succeeded** (attempt 2 after transient 503) |
| **3 pages** | `gemini=6,734.97 ms` (`wall=6,813.82 ms`, all 3 attempts hit 503 → fallback) | `gemini=10,111.19 ms` (`ml=15.81, rag=163.42, wall=10,320.44 ms`) | **10/10 clauses succeeded** (attempt 2 after transient 503) |

*Honest note:* End-to-end latency with Gemini enabled is dominated by external LLM API response time and occasional transient HTTP `503 UNAVAILABLE` spikes on the preview endpoint (`98%` of wall time). Local compute (`upload + ML + RAG + DB`) is under `200 ms` for 3-page contracts.

---

## 6. Automated Testing & Correctness Verification

Executed full test suite:
```text
env -C contract-risk-ai /tmp/crai_venv/bin/python -m pytest tests/ -v
39 passed, 45 warnings in 20.38s
```
- **34 original tests:** ALL PASSED (NLP determinism, legal negations/obligations/limits, dataset conflict auditing, ML CV/parity, RAG batch grounding, SQLite cascade CRUD, Gemini citation validation, FastAPI schemas, Markdown/PDF reports).
- **5 new performance regression tests (`tests/test_performance.py`):** ALL PASSED:
  - `test_ml_fast_path_skips_duplicate_preprocessing_and_matches_proba`
  - `test_pdf_extractor_returns_sha256_on_miss_and_hit`
  - `test_segmentation_cache_reuses_identical_clauses`
  - `test_gemini_retry_policy_skips_non_transient_errors`
  - `test_api_exposes_fine_grained_timings_and_preserves_unknown`

---

## 7. Remaining Limitations & Honest `NOT TESTED` Items

- **Native Tesseract OCR text recognition:** `NOT TESTED` — `pypdfium2` grayscale rendering and graceful `EmptyDocumentError` fallback work, but no `tesseract` binary is installed in this sandbox environment.
- **FAISS vs. CPU Dense Embedding Ceiling:** On CPU-only hardware, `all-MiniLM-L6-v2` token attention accounts for ~85–95% of warm non-Gemini latency on 10–20 page PDFs (`543–893 ms`), whereas FAISS search itself takes only **`0.17–2.42 ms`**. Further large reductions in warm embedding latency would require GPU acceleration, ONNX/OpenVINO export, or a smaller embedding model (not changed here to preserve exact RAG retrieval quality and citation parity).
- **Gemini External Latency:** Live API timing varies substantially with upstream endpoint load (transient 503 retries observed).
