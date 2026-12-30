"""Report generation utilities: JSON, Markdown, and PDF (via ReportLab)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from config.settings import get_settings


def render_markdown_report(analysis: dict[str, Any]) -> str:
    """Format a complete contract risk assessment (or non-contract notice) as Markdown."""
    doc_type = analysis.get("document_type", "CONTRACT")
    doc_conf = float(analysis.get("document_confidence", 0.0) or 0.0)
    status = analysis.get("status", "VALID_CONTRACT")
    is_non_contract = status == "NOT_A_CONTRACT" or analysis.get("overall_risk_level") == "NOT_APPLICABLE"
    is_legacy = status == "LEGACY_UNVERIFIED" or doc_type == "UNVERIFIED"

    if is_non_contract:
        explanation = analysis.get(
            "document_explanation",
            "This document does not appear to be a legal contract. No contractual risk assessment was performed.",
        )
        lines = [
            "# Contract Risk AI — Document Validation Notice",
            "",
            "> **Disclaimer:** This tool is intended for educational contract risk screening only and does not constitute legal advice.",
            "",
            f"- **Analysis ID:** `{analysis['analysis_id']}`",
            f"- **Document:** {analysis['filename']}",
            f"- **Analyzed At:** {analysis['created_at']}",
            f"- **Document Type:** **{doc_type}** (confidence: {doc_conf * 100:.1f}%)",
            "- **Contract Risk:** **NOT APPLICABLE**",
            "- **Status:** `NOT_A_CONTRACT`",
            "",
            "## Explanation",
            "",
            explanation,
            "",
            "Please upload a valid legal contract (such as a Master Services Agreement, NDA, Service Agreement, Lease, or Employment Agreement) to perform clause-by-clause risk analysis.",
        ]
        extracted = analysis.get("extracted_text")
        if extracted:
            preview = extracted[:1500] + ("..." if len(extracted) > 1500 else "")
            lines.extend(["", "## Extracted Text Preview", "", "```text", preview, "```"])
        return "\n".join(lines).strip() + "\n"

    score_val = analysis.get("overall_risk_score")
    score_str = f"{float(score_val):.1f} / 100" if score_val is not None else "N/A"
    lines = [
        "# Contract Risk AI — Risk Assessment Report",
        "",
        "> **Disclaimer:** This report is generated for educational risk-screening purposes only and does not constitute legal advice.",
        "",
        f"- **Analysis ID:** `{analysis['analysis_id']}`",
        f"- **Document:** {analysis['filename']}",
        f"- **Analyzed At:** {analysis['created_at']}",
        f"- **Document Type:** **{doc_type}** (confidence: {doc_conf * 100:.1f}%)",
        f"- **Validation Status:** `{status}`",
        *(
            [
                "",
                "> **Warning — Legacy Unverified Record:** This historical analysis was created before "
                "document-type validation was enabled and has NOT been verified as a legal contract. "
                "Re-upload the original document to validate its type.",
                "",
            ]
            if is_legacy
            else []
        ),
        f"- **Overall Risk Level:** **{analysis['overall_risk_level']}**",
        f"- **Overall Risk Score:** {score_str}",
        f"- **Total Clauses Analyzed:** {analysis['total_clauses']}",
        f"- **ML Model Used:** `{analysis['model_name']}`",
        f"- **RAG Backend:** `{analysis['rag_backend']}`",
        f"- **Gemini Narrative Active:** `{analysis['gemini_enabled']}`",
        "",
        "## Risk Distribution",
        "",
        f"- **HIGH:** {analysis['risk_distribution'].get('HIGH', 0)}",
        f"- **MEDIUM:** {analysis['risk_distribution'].get('MEDIUM', 0)}",
        f"- **LOW:** {analysis['risk_distribution'].get('LOW', 0)}",
        *(
            [f"- **UNKNOWN (Insufficient Text — Review Required):** {analysis['risk_distribution']['UNKNOWN']}"]
            if analysis["risk_distribution"].get("UNKNOWN", 0) > 0
            else []
        ),
        "",
        "## Clause-by-Clause Findings",
        "",
    ]

    for clause in analysis.get("clauses", []):
        status = clause.get("review_status")
        if status == "INSUFFICIENT_TEXT" or clause.get("risk_level") == "UNKNOWN":
            ambiguous_tag = " *(Insufficient text — manual review required)*"
        elif clause.get("is_ambiguous") or status == "NEEDS_REVIEW":
            ambiguous_tag = " *(Ambiguous — manual review recommended)*"
        else:
            ambiguous_tag = ""
        lines.extend(
            [
                f"### {clause['clause_number']}. {clause['heading']} ({clause['risk_level']}){ambiguous_tag}",
                "",
                f"- **Category:** {clause['category']}",
                f"- **ML Confidence:** {clause['confidence'] * 100:.1f}%",
                f"- **Clause Excerpt:** {clause['clause_text'][:450]}{'...' if len(clause['clause_text']) > 450 else ''}",
                f"- **Risk Explanation:** {clause['risk_explanation']}",
                f"- **Potential Risk Reason:** {clause['potential_risk_reason']}",
                f"- **Suggested Improvement:** {clause['suggested_improvement']}",
            ]
        )
        if clause.get("prediction_note"):
            lines.append(f"- **ML Audit Note:** {clause['prediction_note']}")
        refs = clause.get("retrieved_references", [])
        if refs:
            ref_labels = ", ".join(
                f"{r.get('reference_id')} ({r.get('title')}, sim={r.get('similarity_score')})"
                for r in refs
            )
            lines.append(f"- **Retrieved References:** {ref_labels}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def generate_pdf_report_bytes(analysis: dict[str, Any]) -> bytes:
    """Render a clean downloadable PDF report using pure-Python ReportLab."""
    from reportlab.lib import colors  # type: ignore[import-untyped]
    from reportlab.lib.pagesizes import letter  # type: ignore[import-untyped]
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # type: ignore[import-untyped]
    from reportlab.lib.units import inch  # type: ignore[import-untyped]
    from reportlab.platypus import (  # type: ignore[import-untyped]
        HRFlowable,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=f"Contract Risk AI Report - {analysis.get('filename', 'contract')}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CRAITitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "CRAISub",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "CRAISec",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#1E3A5F"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "CRAIBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=4,
    )
    small_style = ParagraphStyle(
        "CRAISmall",
        parent=styles["Normal"],
        fontSize=8,
        leading=10.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=3,
    )

    risk_hex = {"HIGH": "#B91C1C", "MEDIUM": "#B45309", "LOW": "#15803D", "UNKNOWN": "#475569"}

    story: list[Any] = [
        Paragraph("Contract Risk AI — Risk Assessment Report", title_style),
        Paragraph(
            "Educational risk-screening output only. Not legal advice and not a substitute "
            "for review by a qualified attorney.",
            subtitle_style,
        ),
        HRFlowable(width="100%", thickness=0.75, color=colors.HexColor("#CBD5E1")),
        Spacer(1, 10),
    ]

    doc_type = str(analysis.get("document_type", "CONTRACT"))
    doc_conf = float(analysis.get("document_confidence", 0.0) or 0.0)
    is_non_contract = (
        analysis.get("status") == "NOT_A_CONTRACT"
        or analysis.get("overall_risk_level") == "NOT_APPLICABLE"
    )
    if is_non_contract:
        explanation = str(
            analysis.get(
                "document_explanation",
                "This document does not appear to be a legal contract. No contractual risk assessment was performed.",
            )
        )
        summary_rows = [
            ["Document", escape(str(analysis.get("filename", ""))), "Analysis ID", escape(str(analysis.get("analysis_id", "")))],
            ["Document Type", escape(f"{doc_type} ({doc_conf * 100:.1f}%)"), "Status", "NOT_A_CONTRACT"],
            ["Contract Risk", "NOT APPLICABLE", "Clauses Analyzed", "0 (skipped)"],
        ]
        summary_table = Table(summary_rows, colWidths=[1.15 * inch, 2.5 * inch, 1.2 * inch, 2.35 * inch])
        summary_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#FEF3C7")),
                    ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#FEF3C7")),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#F59E0B")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.extend(
            [
                summary_table,
                Spacer(1, 12),
                Paragraph("Document Validation Result", section_style),
                Paragraph(escape(explanation), body_style),
                Paragraph(
                    "Please upload a valid legal contract (such as a Service Agreement, NDA, "
                    "Lease, or Employment Agreement) to run clause-level risk screening.",
                    small_style,
                ),
            ]
        )
        doc.build(story)
        return buffer.getvalue()

    dist = analysis.get("risk_distribution", {})
    unknown_count = int(dist.get("UNKNOWN", 0))
    dist_label = "High / Med / Low / Unk" if unknown_count else "High / Med / Low"
    dist_value = (
        f"{dist.get('HIGH', 0)} / {dist.get('MEDIUM', 0)} / {dist.get('LOW', 0)} / {unknown_count}"
        if unknown_count
        else f"{dist.get('HIGH', 0)} / {dist.get('MEDIUM', 0)} / {dist.get('LOW', 0)}"
    )
    score_val = analysis.get("overall_risk_score")
    score_text = f"{float(score_val):.1f} / 100" if score_val is not None else "N/A"
    is_legacy = (
        analysis.get("status") == "LEGACY_UNVERIFIED"
        or doc_type == "UNVERIFIED"
    )
    summary_rows = [
        ["Document", escape(str(analysis.get("filename", ""))), "Analysis ID", escape(str(analysis.get("analysis_id", "")))],
        ["Document Type", escape(f"{doc_type} ({doc_conf * 100:.1f}%)"), "Status", escape(str(analysis.get("status", "LEGACY_UNVERIFIED")))],
        ["Overall Risk", str(analysis.get("overall_risk_level", "")), "Risk Score", score_text],
        ["Total Clauses", str(analysis.get("total_clauses", 0)), dist_label, dist_value],
        ["ML Model", escape(str(analysis.get("model_name", ""))), "RAG Backend", escape(str(analysis.get("rag_backend", "")))],
    ]
    summary_table = Table(summary_rows, colWidths=[1.15 * inch, 2.5 * inch, 1.2 * inch, 2.35 * inch])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([summary_table, Spacer(1, 10)])
    if is_legacy:
        story.append(
            Paragraph(
                "<b>Legacy Unverified Record:</b> This historical analysis predates document-type "
                "validation and has not been verified as a legal contract. Re-upload the original "
                "document to validate its type.",
                small_style,
            )
        )
        story.append(Spacer(1, 6))
    story.append(Paragraph("Clause-by-Clause Findings", section_style))

    for clause in analysis.get("clauses", []):
        level = str(clause.get("risk_level", "LOW"))
        color_code = risk_hex.get(level, "#334155")
        heading_html = (
            f"<b>{escape(str(clause.get('clause_number', '')))}."
            f" {escape(str(clause.get('heading', '')))}</b> — "
            f"<font color='{color_code}'><b>{escape(level)} RISK</b></font> "
            f"({float(clause.get('confidence', 0)) * 100:.1f}%)"
        )
        story.append(Paragraph(heading_html, body_style))
        story.append(Paragraph(f"<i>Category:</i> {escape(str(clause.get('category', '')))}", small_style))
        excerpt = str(clause.get("clause_text", ""))[:500]
        if len(str(clause.get("clause_text", ""))) > 500:
            excerpt += "..."
        story.append(Paragraph(f"<b>Clause Text:</b> {escape(excerpt)}", small_style))
        story.append(Paragraph(f"<b>Risk Explanation:</b> {escape(str(clause.get('risk_explanation', '')))}", body_style))
        story.append(Paragraph(f"<b>Potential Risk Reason:</b> {escape(str(clause.get('potential_risk_reason', '')))}", body_style))
        story.append(Paragraph(f"<b>Suggested Improvement:</b> {escape(str(clause.get('suggested_improvement', '')))}", body_style))
        if clause.get("prediction_note"):
            story.append(Paragraph(f"<b>ML Audit Note:</b> {escape(str(clause['prediction_note']))}", small_style))

        refs = clause.get("retrieved_references", [])
        if refs:
            ref_str = "; ".join(
                f"{r.get('reference_id')} ({r.get('title')}, sim={r.get('similarity_score')})"
                for r in refs
            )
            story.append(Paragraph(f"<b>RAG References:</b> {escape(ref_str)}", small_style))

        story.append(Spacer(1, 6))
        story.append(HRFlowable(width="100%", thickness=0.4, color=colors.HexColor("#E2E8F0")))
        story.append(Spacer(1, 6))

    doc.build(story)
    return buffer.getvalue()


def save_analysis_reports(
    analysis: dict[str, Any],
    reports_dir: str | Path | None = None,
    include_pdf: bool = True,
) -> dict[str, str | None]:
    """Persist JSON, Markdown, and optionally PDF reports under ``reports/``."""
    settings = get_settings()
    base_dir = Path(reports_dir) if reports_dir else settings.reports_dir
    base_dir.mkdir(parents=True, exist_ok=True)

    analysis_id = analysis["analysis_id"]
    json_path = base_dir / f"report_{analysis_id}.json"
    md_path = base_dir / f"report_{analysis_id}.md"
    pdf_path = base_dir / f"report_{analysis_id}.pdf"

    json_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(analysis), encoding="utf-8")

    saved_pdf: str | None = None
    if include_pdf:
        try:
            pdf_bytes = generate_pdf_report_bytes(analysis)
            pdf_path.write_bytes(pdf_bytes)
            saved_pdf = str(pdf_path)
        except Exception:
            saved_pdf = None

    return {
        "json_path": str(json_path),
        "markdown_path": str(md_path),
        "pdf_path": saved_pdf,
    }
