"""Streamlit dashboard for Contract Risk AI.

Run from ``contract-risk-ai/``:
    streamlit run frontend/app.py
"""

from __future__ import annotations

import json
import os
from typing import Any

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Contract Risk AI",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_http_session() -> requests.Session:
    """Reuse a single HTTP session for TCP/keep-alive connection pooling."""
    return requests.Session()


def fetch_json(endpoint: str, timeout: int = 8) -> tuple[bool, Any]:
    """Perform safe GET against FastAPI without crashing if backend is offline."""
    try:
        resp = get_http_session().get(f"{API_BASE_URL}{endpoint}", timeout=timeout)
        if resp.ok:
            return True, resp.json()
        return False, resp.text
    except requests.Timeout:
        return False, f"Request timed out after {timeout}s."
    except requests.RequestException as exc:
        return False, str(exc)


@st.cache_data(ttl=15, show_spinner=False)
def get_cached_health() -> tuple[bool, Any]:
    return fetch_json("/health", timeout=4)


@st.cache_data(ttl=10, show_spinner=False)
def get_cached_analyses(limit: int = 50) -> tuple[bool, Any]:
    return fetch_json(f"/analyses?limit={limit}", timeout=8)


@st.cache_data(ttl=30, show_spinner=False)
def get_cached_model_metrics() -> tuple[bool, Any]:
    return fetch_json("/models/metrics", timeout=8)


def _fetch_report_cached(analysis_id: str, fmt: str, timeout: int = 20) -> tuple[bool, bytes | str]:
    """Fetch a Markdown or PDF report once per analysis and store it in session_state."""
    cache: dict[str, bytes | str] = st.session_state.setdefault("report_cache", {})
    key = f"{analysis_id}:{fmt}"
    if key in cache:
        return True, cache[key]
    try:
        resp = get_http_session().get(f"{API_BASE_URL}/report/{analysis_id}?format={fmt}", timeout=timeout)
        if resp.ok:
            payload: bytes | str = resp.content if fmt == "pdf" else resp.text
            cache[key] = payload
            return True, payload
        return False, resp.text
    except requests.Timeout:
        return False, f"Timed out generating {fmt.upper()} report after {timeout}s."
    except requests.RequestException as exc:
        return False, str(exc)


def _format_timings_banner(timings: dict[str, float] | None, upload_timings: dict[str, float] | None = None) -> None:
    if not timings and not upload_timings:
        return
    with st.expander("Execution Timings", expanded=False):
        rows: list[dict[str, str]] = []
        if upload_timings:
            for label, key in (
                ("PDF Extraction", "pdf_extraction_ms"),
                ("Selective OCR", "ocr_ms"),
                ("Document Type Validation", "document_type_ms"),
                ("Upload Segmentation", "segmentation_ms"),
                ("Upload DB Write", "database_ms"),
            ):
                if key in upload_timings:
                    rows.append({"Stage": label, "Duration (ms)": f"{upload_timings[key]:.1f}"})
            if upload_timings.get("cache_hit", 0.0) >= 1.0:
                rows.append({"Stage": "PDF Cache", "Duration (ms)": "HIT"})
        if timings:
            for label, key in (
                ("Document Type Validation", "document_type_ms"),
                ("Clause Segmentation", "segmentation_ms"),
                ("NLP Preprocessing", "nlp_preprocessing_ms"),
                ("ML Batch Prediction", "ml_prediction_ms"),
                ("RAG Embedding Encode", "rag_embedding_ms"),
                ("RAG FAISS Search", "rag_faiss_search_ms"),
                ("RAG Batch Retrieval (Total)", "rag_retrieval_ms"),
                ("Gemini Grouped Explanations", "gemini_explanation_ms"),
                ("Report Write (JSON/MD)", "report_write_ms"),
                ("Database Persistence", "database_ms"),
                ("Total Analysis Time", "total_ms"),
            ):
                if key in timings:
                    rows.append({"Stage": label, "Duration (ms)": f"{timings[key]:.1f}"})
        if rows:
            st.dataframe(rows, use_container_width=True, hide_index=True)


def risk_color(level: str) -> str:
    """Return accessible hex color per risk class."""
    return {"HIGH": "#B91C1C", "MEDIUM": "#B45309", "LOW": "#15803D", "UNKNOWN": "#475569"}.get(level, "#334155")


def render_sidebar(health: dict[str, Any] | None) -> tuple[bool, int]:
    """Render sidebar controls and live backend readiness summary."""
    with st.sidebar:
        st.title("Contract Risk AI")
        st.caption("Educational risk-screening dashboard. Not legal advice.")
        st.divider()

        use_gemini = st.checkbox("Use Gemini explanations", value=True)
        top_k = st.slider("RAG reference clauses per clause", min_value=1, max_value=5, value=3)

        st.divider()
        st.subheader("System Status")
        if health:
            st.success("FastAPI connected")
            st.write(f"- ML model ready: **{health.get('ml_model_ready')}**")
            st.write(f"- RAG backend: **{health.get('rag_backend')}** ({health.get('rag_chunk_count', 0)} chunks)")
            st.write(f"- Gemini configured: **{health.get('gemini_configured')}**")
            st.write(f"- SQLite ready: **{health.get('database_ready')}**")
        else:
            st.error(f"FastAPI unreachable at `{API_BASE_URL}`")
            st.caption("Start API: `uvicorn main:app --reload`")

        st.divider()
        st.caption(
            "Pipeline: PDF -> Selective OCR -> Clause Segmentation -> Batch ML -> "
            "Batch RAG -> Grouped Gemini -> Report."
        )
    return use_gemini, top_k


def render_results(analysis: dict[str, Any]) -> None:
    """Render document validation result and, for valid contracts, risk assessment details."""
    doc_type = analysis.get("document_type", "CONTRACT")
    doc_conf = float(analysis.get("document_confidence", 0.0) or 0.0)
    status_val = analysis.get("status", "VALID_CONTRACT")
    is_non_contract = (
        status_val == "NOT_A_CONTRACT"
        or analysis.get("overall_risk_level") == "NOT_APPLICABLE"
    )

    if is_non_contract:
        st.subheader(f"Document Validation — {analysis['filename']}")
        explanation = analysis.get(
            "document_explanation",
            "This document does not appear to be a legal contract. No contractual risk assessment was performed.",
        )
        st.warning(
            f"**Not a Legal Contract ({status_val})**\n\n"
            f"- **Document Type:** `{doc_type}` (confidence: **{doc_conf * 100:.1f}%**)\n"
            f"- **Contract Risk:** **NOT APPLICABLE**\n"
            f"- **Status:** `{status_val}`\n\n"
            f"{explanation}\n\n"
            "Contract Risk AI is designed for legal contract analysis (such as Master Services Agreements, "
            "NDAs, Service Agreements, Employment Agreements, or Leases). Please upload a contract document "
            "to receive clause-level risk screening."
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Document Type", doc_type)
        m2.metric("Detection Confidence", f"{doc_conf * 100:.1f}%")
        m3.metric("Contract Risk", "NOT APPLICABLE")

        signals = analysis.get("detection_signals") or {}
        if any(signals.values()):
            with st.expander("Document Validation Signals", expanded=False):
                for cat, items in signals.items():
                    if items:
                        st.markdown(f"- **{cat}:** {', '.join(items)}")

        if analysis.get("extracted_text"):
            with st.expander("Extracted Document Text (preserved)", expanded=False):
                st.text(analysis["extracted_text"])

        analysis_id = analysis["analysis_id"]
        report_cache: dict[str, bytes | str] = st.session_state.setdefault("report_cache", {})
        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                label="Download JSON Notice",
                data=json.dumps(analysis, indent=2),
                file_name=f"document_validation_{analysis_id}.json",
                mime="application/json",
                use_container_width=True,
            )
        with dl2:
            md_key = f"{analysis_id}:markdown"
            if md_key in report_cache:
                st.download_button(
                    label="Download Markdown Notice",
                    data=str(report_cache[md_key]),
                    file_name=f"document_validation_{analysis_id}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            elif st.button("Prepare Markdown Notice", key=f"prep_md_{analysis_id}", use_container_width=True):
                with st.spinner("Loading Markdown notice..."):
                    ok, md_data = _fetch_report_cached(analysis_id, "markdown", timeout=15)
                if ok:
                    st.rerun()
                else:
                    st.error(f"Markdown export failed: {md_data}")
        with dl3:
            pdf_key = f"{analysis_id}:pdf"
            if pdf_key in report_cache:
                st.download_button(
                    label="Download PDF Notice",
                    data=bytes(report_cache[pdf_key]),
                    file_name=f"document_validation_{analysis_id}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            elif st.button("Prepare PDF Notice", key=f"prep_pdf_{analysis_id}", use_container_width=True):
                with st.spinner("Generating PDF notice..."):
                    ok, pdf_data = _fetch_report_cached(analysis_id, "pdf", timeout=30)
                if ok:
                    st.rerun()
                else:
                    st.error(f"PDF export failed: {pdf_data}")

        _format_timings_banner(
            analysis.get("timings_ms"),
            st.session_state.get("last_upload_timings")
            if st.session_state.get("last_analysis_id") == analysis.get("analysis_id")
            else None,
        )
        return

    is_legacy = status_val == "LEGACY_UNVERIFIED" or doc_type == "UNVERIFIED"
    st.subheader(f"Risk Assessment — {analysis['filename']}")
    if is_legacy:
        st.warning(
            "**Legacy Unverified Record (`LEGACY_UNVERIFIED`)**\n\n"
            "This historical analysis was created before document-type validation was enabled "
            "and has **not** been verified as a legal contract. Re-upload the original document "
            "to validate its document type."
        )

    col0, col1, col2, col3, col4 = st.columns(5)
    col0.metric("Document Type", doc_type, f"{doc_conf * 100:.0f}% conf.")
    score_val = analysis.get("overall_risk_score")
    col1.metric("Overall Risk Score", f"{float(score_val):.1f} / 100" if score_val is not None else "N/A")
    col2.metric("Overall Risk Level", analysis["overall_risk_level"])
    col3.metric("Clauses Analyzed", analysis["total_clauses"])
    col4.metric("High-Risk Clauses", analysis["risk_distribution"].get("HIGH", 0))

    _format_timings_banner(
        analysis.get("timings_ms"),
        st.session_state.get("last_upload_timings")
        if st.session_state.get("last_analysis_id") == analysis.get("analysis_id")
        else None,
    )

    dist = analysis["risk_distribution"]
    chart_counts = {
        "HIGH": dist.get("HIGH", 0),
        "MEDIUM": dist.get("MEDIUM", 0),
        "LOW": dist.get("LOW", 0),
    }
    if dist.get("UNKNOWN", 0) > 0:
        chart_counts["UNKNOWN"] = dist["UNKNOWN"]
    st.markdown("#### Risk Distribution")
    st.bar_chart({"Clause Count": chart_counts})

    # Export controls: JSON is instant; Markdown/PDF fetch only on demand and cache in session_state.
    analysis_id = analysis["analysis_id"]
    report_cache: dict[str, bytes | str] = st.session_state.setdefault("report_cache", {})
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label="Download JSON Report",
            data=json.dumps(analysis, indent=2),
            file_name=f"contract_risk_{analysis_id}.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl2:
        md_key = f"{analysis_id}:markdown"
        if md_key in report_cache:
            st.download_button(
                label="Download Markdown Report",
                data=str(report_cache[md_key]),
                file_name=f"contract_risk_{analysis_id}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        elif st.button("Prepare Markdown Report", key=f"prep_md_{analysis_id}", use_container_width=True):
            with st.spinner("Loading Markdown report..."):
                ok, md_data = _fetch_report_cached(analysis_id, "markdown", timeout=15)
            if ok:
                st.rerun()
            else:
                st.error(f"Markdown export failed: {md_data}")
    with dl3:
        pdf_key = f"{analysis_id}:pdf"
        if pdf_key in report_cache:
            st.download_button(
                label="Download PDF Report",
                data=bytes(report_cache[pdf_key]),
                file_name=f"contract_risk_{analysis_id}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        elif st.button("Prepare PDF Report", key=f"prep_pdf_{analysis_id}", use_container_width=True):
            with st.spinner("Generating PDF report..."):
                ok, pdf_data = _fetch_report_cached(analysis_id, "pdf", timeout=30)
            if ok:
                st.rerun()
            else:
                st.error(f"PDF export failed: {pdf_data}")

    st.divider()
    st.markdown("#### Clause-by-Clause Analysis")
    selected_filter = st.radio(
        "Filter by ML risk level",
        options=["ALL", "HIGH", "MEDIUM", "LOW", "UNKNOWN"],
        horizontal=True,
    )

    for clause in analysis["clauses"]:
        if selected_filter != "ALL" and clause["risk_level"] != selected_filter:
            continue

        color = risk_color(clause["risk_level"])
        review_status = clause.get("review_status")
        if review_status == "INSUFFICIENT_TEXT" or clause["risk_level"] == "UNKNOWN":
            amb_flag = " [Insufficient Text — Review]"
        elif clause.get("is_ambiguous") or review_status == "NEEDS_REVIEW":
            amb_flag = " [Needs Manual Review]"
        else:
            amb_flag = ""
        header = (
            f"{clause['clause_number']}. {clause['heading']} — "
            f"[{clause['risk_level']}] ({clause['confidence'] * 100:.0f}%){amb_flag}"
        )
        with st.expander(header, expanded=(clause["risk_level"] in {"HIGH", "UNKNOWN"})):
            st.markdown(
                f"<span style='color:{color};font-weight:700;'>ML PREDICTION: {clause['risk_level']}</span> · "
                f"{clause['category']} · Confidence {clause['confidence'] * 100:.1f}% · "
                f"Gemini active: {clause.get('gemini_used', False)}",
                unsafe_allow_html=True,
            )
            if clause.get("prediction_note"):
                st.warning(clause["prediction_note"])

            st.markdown("**Extracted Clause Text**")
            st.write(clause["clause_text"])

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Risk Explanation**")
                st.write(clause["risk_explanation"])
                st.markdown("**Potential Risk Reason**")
                st.write(clause["potential_risk_reason"])
            with col_b:
                st.markdown("**Suggested Improvement**")
                st.write(clause["suggested_improvement"])
                if clause.get("signal_terms"):
                    st.markdown(f"**Detected Signal Terms:** {', '.join(clause['signal_terms'])}")

            refs = clause.get("retrieved_references", [])
            if refs:
                st.markdown("**Retrieved Reference Clauses (RAG Grounding)**")
                cited = set(clause.get("cited_reference_ids", []))
                for ref in refs:
                    tag = " _(cited)_" if ref["reference_id"] in cited else ""
                    st.markdown(
                        f"- **{ref['reference_id']} — {ref['title']}**{tag} "
                        f"(sim: `{ref['similarity_score']:.3f}`): {ref['text']}"
                    )
            st.caption(clause.get("caution_note", "Educational screening only."))


def render_history_tab() -> None:
    """Display persisted analysis history with cached listing, load, and delete controls."""
    head_col, refresh_col = st.columns([5, 1])
    head_col.subheader("Analysis History")
    if refresh_col.button("Refresh", key="refresh_history", use_container_width=True):
        get_cached_analyses.clear()

    ok, data = get_cached_analyses(limit=50)
    if not ok:
        st.info("Start the FastAPI backend to load saved SQLite analysis history.")
        return

    if not data:
        st.info("No saved analyses yet. Analyze a contract PDF or text to create your first record.")
        return

    for item in data:
        cols = st.columns([4, 2, 1.5, 1.5])
        item_doc_type = item.get("document_type", "UNVERIFIED")
        item_status = item.get("status", "LEGACY_UNVERIFIED")
        cols[0].markdown(f"**{item['filename']}**  \n`{item['analysis_id']}` · {item_doc_type} · {item['created_at'][:19]}")
        if item_status == "NOT_A_CONTRACT" or item.get("overall_risk_level") == "NOT_APPLICABLE":
            cols[1].markdown(f"**NOT APPLICABLE** (`{item_doc_type}`) · NOT_A_CONTRACT")
        elif item_status == "LEGACY_UNVERIFIED" or item_doc_type == "UNVERIFIED":
            score_val = item.get("overall_risk_score")
            score_txt = f"{float(score_val):.1f}/100" if score_val is not None else "N/A"
            cols[1].markdown(
                f"**{item['overall_risk_level']}** ({score_txt}) · "
                "LEGACY_UNVERIFIED (not validated)"
            )
        else:
            score_val = item.get("overall_risk_score")
            score_txt = f"{float(score_val):.1f}/100" if score_val is not None else "N/A"
            cols[1].markdown(
                f"**{item['overall_risk_level']}** ({score_txt}) · "
                f"{item['total_clauses']} clauses"
            )
        if cols[2].button("Open", key=f"open_{item['analysis_id']}", use_container_width=True):
            detail_ok, detail = fetch_json(f"/analysis/{item['analysis_id']}")
            if detail_ok:
                st.session_state["last_analysis"] = detail
                st.session_state["last_analysis_id"] = detail.get("analysis_id")
                st.session_state.pop("last_upload_timings", None)
                st.success(f"Loaded analysis for {item['filename']} — switch to Analyze tab to view.")
            else:
                st.error(f"Could not load analysis details: {detail}")
        if cols[3].button("Delete", key=f"del_{item['analysis_id']}", use_container_width=True):
            try:
                del_resp = get_http_session().delete(f"{API_BASE_URL}/analysis/{item['analysis_id']}", timeout=8)
                if del_resp.ok:
                    get_cached_analyses.clear()
                    if st.session_state.get("last_analysis", {}).get("analysis_id") == item["analysis_id"]:
                        st.session_state.pop("last_analysis", None)
                        st.session_state.pop("last_analysis_id", None)
                        st.session_state.pop("last_upload_timings", None)
                    st.rerun()
                else:
                    st.error(f"Delete failed: {del_resp.text}")
            except requests.Timeout:
                st.error("Delete request timed out.")
            except requests.RequestException as exc:
                st.error(f"Request failed: {exc}")
        st.divider()


def render_model_metrics_tab() -> None:
    """Display cached ML training, cross-validation, and confusion matrix outputs."""
    st.subheader("ML Model Evaluation")
    ok, metrics = get_cached_model_metrics()
    if not ok:
        st.info(
            "Model metrics not available yet. Run `python -m ml.train` and start FastAPI "
            "to inspect cross-validation scores and confusion matrices."
        )
        return

    st.write(
        f"**Selected Best Model:** `{metrics['best_model_name']}` "
        f"(selection metric: `{metrics['selection_metric']}`) · "
        f"Total unique clauses: **{metrics['total_unique_samples']}** "
        f"(train={metrics['train_samples']}, test={metrics['test_samples']})"
    )

    rows = []
    for name, info in metrics.get("models", {}).items():
        cv = info.get("cross_validation", {})
        rows.append(
            {
                "Model": name,
                "CV F1-Macro": f"{cv.get('f1_macro_mean', 0):.4f} ± {cv.get('f1_macro_std', 0):.4f}",
                "CV MED Recall": f"{cv.get('recall_MEDIUM_mean', 0):.4f} ± {cv.get('recall_MEDIUM_std', 0):.4f}"
                if "recall_MEDIUM_mean" in cv
                else "n/a",
                "Test Accuracy": info.get("accuracy") if info.get("accuracy") is not None else "— (isolated)",
                "Test Precision": info.get("precision_macro") if info.get("precision_macro") is not None else "— (isolated)",
                "Test Recall": info.get("recall_macro") if info.get("recall_macro") is not None else "— (isolated)",
                "Test F1-Macro": info.get("f1_macro") if info.get("f1_macro") is not None else "— (isolated)",
                "Vocab Size": info.get("vocabulary_size"),
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)

    imbalance = metrics.get("class_imbalance", {})
    if imbalance:
        st.caption(
            f"Class distribution: {imbalance.get('counts')} · "
            f"max/min ratio={imbalance.get('max_min_ratio')} · "
            f"Mitigation: {imbalance.get('mitigation')}"
        )

    for item in metrics.get("eda_limitations", []):
        st.write(f"- {item}")


def main() -> None:
    """Entry point for the Streamlit UI."""
    ok, health_payload = get_cached_health()
    health = health_payload if ok else None
    use_gemini, top_k = render_sidebar(health)

    st.title("Contract Risk AI")
    st.caption(
        "Intelligent Contract Analysis & Risk Detection System — Educational risk-screening tool, "
        "not legal advice."
    )

    tab_home, tab_analyze, tab_history, tab_models = st.tabs(
        ["Home", "Analyze Contract", "History", "Model Metrics"]
    )

    with tab_home:
        st.markdown(
            """
            ### Welcome to Contract Risk AI
            Upload digital or scanned contract PDFs (or paste clause text) to run an end-to-end
            automated screening pipeline:

            1. **PDF Extraction & Selective OCR** — extracts embedded text in one pass and runs OCR only on sparse scanned pages.
            2. **Clause Segmentation & Deduplication** — separates numbered sections once and caches them for analysis.
            3. **Batched Machine Learning Classification** — predicts `LOW`, `MEDIUM`, or `HIGH` risk in a single vectorized pass.
            4. **Batched RAG Reference Retrieval** — embeds and queries reference clauses together via Sentence Transformers + FAISS.
            5. **Grouped Gemini Explanations** — explains clauses in batched structured JSON calls without altering ML predictions.
            6. **SQLite Persistence & Lazy Reports** — saves metadata/results with WAL mode and generates PDF exports on demand.
            """
        )

    with tab_analyze:
        input_pdf, input_text = st.tabs(["Upload PDF Contract", "Paste Contract Text"])
        session = get_http_session()

        with input_pdf:
            uploaded_file = st.file_uploader("Choose a PDF contract", type=["pdf"])
            if st.button("Analyze Contract", type="primary", disabled=uploaded_file is None, key="analyze_pdf"):
                if uploaded_file is not None:
                    # Clear previous analysis state so a stale contract dashboard never lingers.
                    st.session_state.pop("last_analysis", None)
                    st.session_state.pop("last_analysis_id", None)
                    st.session_state.pop("last_upload_timings", None)
                    with st.status("Running contract screening pipeline...", expanded=True) as status_box:
                        progress = st.progress(10)
                        try:
                            status_box.write("1/3 Uploading PDF, extracting text, and validating document type...")
                            upload_resp = session.post(
                                f"{API_BASE_URL}/upload-contract",
                                files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                                timeout=60,
                            )
                            if not upload_resp.ok:
                                status_box.update(label="Upload failed", state="error")
                                st.error(f"Upload failed: {upload_resp.text}")
                            else:
                                upload_data = upload_resp.json()
                                contract_id = upload_data["contract_id"]
                                progress.progress(45)
                                doc_type = upload_data.get("document_type", "CONTRACT")
                                doc_status = upload_data.get("document_status", "VALID_CONTRACT")
                                if doc_status == "NOT_A_CONTRACT":
                                    status_box.write(
                                        f"2/3 Document detected as **{doc_type}** (`NOT_A_CONTRACT`). "
                                        "Skipping contract clause risk classification..."
                                    )
                                else:
                                    status_box.write(
                                        f"2/3 Validated as **{doc_type}** ({upload_data['clause_preview_count']} clauses, "
                                        f"OCR used: {upload_data.get('ocr_used', False)}). "
                                        "Running batched ML, RAG, and Gemini..."
                                    )
                                analyze_resp = session.post(
                                    f"{API_BASE_URL}/analyze-contract",
                                    json={
                                        "contract_id": contract_id,
                                        "use_gemini": use_gemini,
                                        "top_k": top_k,
                                    },
                                    timeout=120,
                                )
                                if not analyze_resp.ok:
                                    status_box.update(label="Analysis failed", state="error")
                                    st.error(f"Analysis failed: {analyze_resp.text}")
                                else:
                                    result = analyze_resp.json()
                                    st.session_state["last_analysis"] = result
                                    st.session_state["last_analysis_id"] = result.get("analysis_id")
                                    st.session_state["last_upload_timings"] = upload_data.get("timings_ms")
                                    get_cached_analyses.clear()
                                    progress.progress(100)
                                    status_box.update(label="Analysis complete", state="complete", expanded=False)
                        except requests.Timeout:
                            status_box.update(label="Request timed out", state="error")
                            st.error("The backend timed out while processing this PDF. Try a smaller file or disable Gemini.")
                        except requests.RequestException as exc:
                            status_box.update(label="Connection error", state="error")
                            st.error(f"Connection error communicating with FastAPI: {exc}")

        with input_text:
            pasted_text = st.text_area(
                "Paste contract text",
                height=220,
                placeholder="1. Indemnification\nClient shall indemnify Provider from all claims...",
            )
            if st.button("Analyze Pasted Text", disabled=len(pasted_text.strip()) < 40, key="analyze_text"):
                # Clear previous analysis state so a stale contract dashboard never lingers.
                st.session_state.pop("last_analysis", None)
                st.session_state.pop("last_analysis_id", None)
                st.session_state.pop("last_upload_timings", None)
                with st.status("Analyzing pasted text...", expanded=True) as status_box:
                    progress = st.progress(20)
                    try:
                        status_box.write("Validating document type before segmentation, ML, RAG, and Gemini...")
                        analyze_resp = session.post(
                            f"{API_BASE_URL}/analyze-contract",
                            json={
                                "contract_text": pasted_text,
                                "filename": "pasted_contract.txt",
                                "use_gemini": use_gemini,
                                "top_k": top_k,
                            },
                            timeout=120,
                        )
                        if not analyze_resp.ok:
                            status_box.update(label="Analysis failed", state="error")
                            st.error(f"Analysis failed: {analyze_resp.text}")
                        else:
                            result = analyze_resp.json()
                            st.session_state["last_analysis"] = result
                            st.session_state["last_analysis_id"] = result.get("analysis_id")
                            st.session_state.pop("last_upload_timings", None)
                            get_cached_analyses.clear()
                            progress.progress(100)
                            status_box.update(label="Analysis complete", state="complete", expanded=False)
                    except requests.Timeout:
                        status_box.update(label="Request timed out", state="error")
                        st.error("The backend timed out while analyzing text. Try shorter text or disable Gemini.")
                    except requests.RequestException as exc:
                        status_box.update(label="Connection error", state="error")
                        st.error(f"Connection error communicating with FastAPI: {exc}")

        if "last_analysis" in st.session_state:
            st.divider()
            render_results(st.session_state["last_analysis"])

    with tab_history:
        render_history_tab()

    with tab_models:
        render_model_metrics_tab()


if __name__ == "__main__":
    main()
