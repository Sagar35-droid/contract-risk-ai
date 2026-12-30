"""Deterministic, multi-signal document-type validation layer.

Classifies extracted document text BEFORE contract clause segmentation, ML risk
classification, RAG retrieval, or Gemini explanation so non-contract documents
(resumes, invoices, business reports, or ambiguous files) are never scored as
LOW/MEDIUM/HIGH contractual risk.

Design principles:
- Zero external ML/LLM calls; fast, reproducible, auditable regex & heading rules.
- Never classifies a document as a CONTRACT from a single keyword (such as
  "payment", "project", "liability", "agreement", or "shall").
- Distinguishes true bilateral/legal contractual phrasing and clause headings from
  ordinary resume/invoice/report vocabulary.
- Ambiguous or short texts without strong contract evidence default to OTHER
  (NOT_A_CONTRACT) rather than risking false-positive contract screening.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

DocumentType = Literal["CONTRACT", "RESUME", "INVOICE", "REPORT", "OTHER"]
ValidationStatus = Literal["VALID_CONTRACT", "NOT_A_CONTRACT"]

# ---------------------------------------------------------------------------
# RESUME signals (headings, contact blocks, education, career timeline)
# ---------------------------------------------------------------------------
_RESUME_HEADING_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("heading:summary", re.compile(r"^\s*(?:[•\-\*▪▸]\s*)?(?:professional\s+|executive\s+|career\s+|profile\s+)?(?:summary|profile|about\s+me)\s*(?:[:\-–—]|$)", re.I | re.M), 2.2),
    ("heading:objective", re.compile(r"^\s*(?:[•\-\*▪▸]\s*)?(?:career\s+)?objective\s*(?:[:\-–—]|$)", re.I | re.M), 2.2),
    ("heading:skills", re.compile(r"^\s*(?:[•\-\*▪▸]\s*)?(?:technical\s+|core\s+|key\s+|soft\s+|programming\s+)?skills(?:\s*(?:&|and|/)\s*(?:tools|technologies|competencies|expertise))?\s*(?:[:\-–—]|$)", re.I | re.M), 2.6),
    ("heading:tools_tech", re.compile(r"^\s*(?:[•\-\*▪▸]\s*)?tools\s*(?:&|and)\s*technologies\s*(?:[:\-–—]|$)", re.I | re.M), 2.0),
    ("heading:education", re.compile(r"^\s*(?:[•\-\*▪▸]\s*)?(?:education(?:\s*(?:&|and)\s*certifications)?|academic\s+background|academic\s+qualifications|qualifications)\s*(?:[:\-–—]|$)", re.I | re.M), 2.6),
    ("heading:experience", re.compile(r"^\s*(?:[•\-\*▪▸]\s*)?(?:work\s+|professional\s+|relevant\s+|industry\s+)?experience\s*(?:[:\-–—]|$)", re.I | re.M), 2.6),
    ("heading:employment_history", re.compile(r"^\s*(?:[•\-\*▪▸]\s*)?employment\s+history\s*(?:[:\-–—]|$)", re.I | re.M), 2.2),
    ("heading:projects", re.compile(r"^\s*(?:[•\-\*▪▸]\s*)?(?:key\s+|personal\s+|academic\s+|selected\s+|technical\s+|major\s+)?projects\s*(?:[:\-–—]|$)", re.I | re.M), 2.4),
    ("heading:certifications", re.compile(r"^\s*(?:[•\-\*▪▸]\s*)?(?:licenses\s*(?:&|and)\s*)?certifications?(?:\s*(?:&|and)\s*(?:courses|training|awards|licenses))?\s*(?:[:\-–—]|$)", re.I | re.M), 2.4),
    ("heading:achievements", re.compile(r"^\s*(?:[•\-\*▪▸]\s*)?(?:key\s+)?(?:achievements|awards|honors|honours|accomplishments)(?:\s*(?:&|and)\s*(?:awards|honors))?\s*(?:[:\-–—]|$)", re.I | re.M), 1.8),
    ("heading:internships", re.compile(r"^\s*(?:[•\-\*▪▸]\s*)?internships?\s*(?:[:\-–—]|$)", re.I | re.M), 2.0),
    ("heading:languages", re.compile(r"^\s*(?:[•\-\*▪▸]\s*)?(?:languages|interests|hobbies|strengths|coursework|relevant\s+coursework|personal\s+details|declaration)\s*(?:[:\-–—]|$)", re.I | re.M), 1.5),
    ("heading:core_competencies", re.compile(r"^\s*(?:[•\-\*▪▸]\s*)?core\s+competencies\s*(?:[:\-–—]|$)", re.I | re.M), 1.8),
    ("heading:publications", re.compile(r"^\s*(?:[•\-\*▪▸]\s*)?(?:publications|volunteer\s+experience|extracurriculars?)\s*(?:[:\-–—]|$)", re.I | re.M), 1.6),
    ("heading:resume_title", re.compile(r"^\s*(?:resume|curriculum\s+vitae|cv)\s*$", re.I | re.M), 3.0),
)

_RESUME_CONTENT_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("contact:email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), 1.6),
    ("contact:phone", re.compile(r"(?:\+?\d{1,3}[\s\-.]?)?(?:\(\d{2,4}\)[\s\-.]?|\b\d{3}[\s\-.])\d{3,4}[\s\-.]\d{4}\b|\+91[\s\-]?\d{5}[\s\-]?\d{5}\b"), 1.4),
    ("contact:linkedin", re.compile(r"(?:linkedin\.com/in/|(?<!\w)linkedin\s*:|\blinkedin\b)", re.I), 2.0),
    ("contact:github", re.compile(r"(?:github\.com/[A-Za-z0-9_-]+|(?<!\w)github\s*:)", re.I), 1.6),
    ("contact:portfolio", re.compile(r"\bportfolio\s*:|\bleetcode\.com/|\bhackerrank\.com/", re.I), 1.4),
    ("edu:degree", re.compile(r"\b(?:b\.?\s?tech|b\.?\s?e\.?|b\.?\s?sc\.?|m\.?\s?tech|m\.?\s?sc\.?|m\.?\s?s\.?|b\.?\s?s\.?|mba|bca|mca|ph\.?\s?d\.?|bachelor(?:'s)?\s+(?:of|in)|master(?:'s)?\s+(?:of|in))\b", re.I), 1.8),
    ("edu:gpa", re.compile(r"\b(?:cgpa|gpa)\s*[:=]?\s*\d(?:\.\d{1,2})?", re.I), 1.6),
    ("timeline:date_range", re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+20\d{2}\s*[–\-—to]+\s*(?:present|current|now|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+20\d{2})\b|\b20\d{2}\s*[–\-—]\s*(?:present|current|20\d{2})\b", re.I), 1.6),
    ("skills:tech_labels", re.compile(r"\b(?:programming\s+languages|frameworks?|databases?|cloud\s+platforms?|developer\s+tools|tech\s+stack|technologies)\s*:", re.I), 1.6),
    ("role:title_hint", re.compile(r"\b(?:software\s+(?:engineer|developer)|full[\s\-]stack\s+developer|data\s+(?:scientist|analyst)|ml\s+engineer|machine\s+learning\s+engineer|backend\s+developer|frontend\s+developer|devops\s+engineer|intern)\b", re.I), 1.2),
    ("summary:self_intro", re.compile(r"\b(?:seeking\s+a\s+(?:role|position|opportunity)|motivated\s+(?:computer|software|data)|passionate\s+about\s+building|entry[\s\-]level\s+developer|fresher\b|final[\s\-]year\s+student|years?\s+of\s+experience\s+in)\b", re.I), 1.8),
)

# ---------------------------------------------------------------------------
# INVOICE signals
# ---------------------------------------------------------------------------
_INVOICE_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("heading:invoice", re.compile(r"^\s*(?:tax\s+|pro\s*forma\s+|commercial\s+)?invoice\s*(?:#|no\.?|number)?\s*[:\-]?\s*[A-Z0-9\-]*\s*$", re.I | re.M), 3.4),
    ("field:invoice_number", re.compile(r"\binvoice\s*(?:#|no\.?|number|id)\s*[:\-]?\s*[A-Z0-9\-]{2,}", re.I), 2.8),
    ("field:invoice_date", re.compile(r"\binvoice\s+date\s*[:\-]?", re.I), 2.0),
    ("field:due_date", re.compile(r"\bdue\s+date\s*[:\-]?", re.I), 1.8),
    ("field:bill_to", re.compile(r"\b(?:bill\s+to|billed\s+to|ship\s+to|sold\s+to|remit\s+to)\s*[:\-]?", re.I), 2.4),
    ("field:po_number", re.compile(r"\b(?:p\.?o\.?\s*(?:#|no\.?|number)|purchase\s+order\s*(?:#|no\.?|number)?)\s*[:\-]?\s*[A-Z0-9\-]*", re.I), 1.6),
    ("table:line_items", re.compile(r"\b(?:qty|quantity)\b.{0,40}\b(?:unit\s+price|rate|price)\b.{0,40}\b(?:amount|total)\b", re.I), 2.8),
    ("table:description_rate", re.compile(r"\b(?:item\s+description|description\s+of\s+(?:goods|services))\b", re.I), 1.8),
    ("total:subtotal", re.compile(r"\bsub[\s\-]?total\s*[:\-]?\s*[$€£₹]?\s*\d", re.I), 2.4),
    ("total:amount_due", re.compile(r"\b(?:total\s+due|amount\s+due|balance\s+due|grand\s+total|total\s+amount\s+payable|invoice\s+total)\s*[:\-]?\s*[$€£₹]?\s*\d", re.I), 2.6),
    ("total:tax_line", re.compile(r"\b(?:sales\s+tax|tax\s+rate|gst|vat|cgst|sgst|igst|hst)\s*(?:\(\d+(?:\.\d+)?%\)|@?\s*\d+(?:\.\d+)?%|:)", re.I), 1.8),
    ("bank:remittance", re.compile(r"\b(?:iban|swift\s*code|ifsc|routing\s*(?:#|number)|account\s*(?:#|no\.?|number)\s*:|wire\s+transfer\s+instructions|make\s+all\s+checks\s+payable\s+to|thank\s+you\s+for\s+your\s+business)\b", re.I), 1.8),
)

# ---------------------------------------------------------------------------
# REPORT signals (business, analytical, technical, financial reports)
# ---------------------------------------------------------------------------
_REPORT_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("heading:report_title", re.compile(r"\b(?:annual|quarterly|monthly|weekly|executive|financial|status|progress|project|research|technical|market|audit|performance|business|industry|summary)\s+report\b", re.I), 3.0),
    ("heading:executive_summary", re.compile(r"^\s*(?:\d+\.?\s+)?executive\s+summary\s*:?\s*$", re.I | re.M), 2.6),
    ("heading:toc", re.compile(r"^\s*table\s+of\s+contents\s*$", re.I | re.M), 2.4),
    ("heading:abstract", re.compile(r"^\s*(?:abstract|introduction|methodology|research\s+methodology|literature\s+review)\s*:?\s*$", re.I | re.M), 2.0),
    ("heading:findings", re.compile(r"^\s*(?:\d+\.?\s+)?(?:key\s+)?(?:findings|results|observations|key\s+takeaways|discussion|key\s+metrics)\s*:?\s*$", re.I | re.M), 2.2),
    ("heading:recommendations", re.compile(r"^\s*(?:\d+\.?\s+)?(?:recommendations|next\s+steps|action\s+items|strategic\s+recommendations)\s*:?\s*$", re.I | re.M), 2.0),
    ("heading:conclusion", re.compile(r"^\s*(?:\d+\.?\s+)?(?:conclusion|conclusions|outlook|closing\s+remarks)\s*:?\s*$", re.I | re.M), 1.8),
    ("heading:appendix", re.compile(r"^\s*(?:appendix(?:\s+[a-z0-9]+)?|bibliography|data\s+sources|scope\s+and\s+limitations)\s*:?\s*$", re.I | re.M), 1.8),
    ("meta:prepared_for_by", re.compile(r"\b(?:prepared\s+for|prepared\s+by|submitted\s+to|submitted\s+by|report\s+period|reporting\s+period|fiscal\s+year|fy\s*20\d{2})\b", re.I), 1.8),
    ("metric:period_growth", re.compile(r"\b(?:q[1-4]\s+20\d{2}|year[\s\-]over[\s\-]year|yoy\b|quarter[\s\-]over[\s\-]quarter|qoq\b|kpi[s]?\b|key\s+performance\s+indicators?|operating\s+margin|net\s+income|revenue\s+(?:grew|increased|declined|fell|reached)|gross\s+margin|customer\s+churn|conversion\s+rate|market\s+share)\b", re.I), 1.6),
    ("ref:figure_table_chart", re.compile(r"\b(?:figure|fig\.?|chart|table|exhibit)\s+\d+(?:\.\d+)?\s*[:\-–]", re.I), 1.8),
)

# ---------------------------------------------------------------------------
# CONTRACT signals — grouped so classification requires >=2 distinct groups!
# Ordinary single words ("payment", "project", "liability") DO NOT match.
# ---------------------------------------------------------------------------
_CONTRACT_GROUPS: tuple[tuple[str, str, re.Pattern[str], float], ...] = (
    # Group A: Formal contract title / preamble / party recitals
    ("title", "title:agreement", re.compile(r"\b(?:(?:master\s+services?|services?|service\s+level|employment|consulting|independent\s+contractor|non[\s\-]?disclosure|confidentiality|software\s+license|saas\s+subscription|license|lease|rental|purchase|vendor|supply|partnership|operating|settlement|subcontractor|freelance|retainer|engagement)\s+(?:agreement|contract)|memorandum\s+of\s+understanding|terms\s+(?:of\s+service|and\s+conditions)|statement\s+of\s+work)\b", re.I), 2.8),
    ("preamble", "preamble:entered_into", re.compile(r"\b(?:this\s+(?:agreement|contract|addendum|amendment|sow|nda|lease)\s+(?:is\s+)?(?:made|entered\s+into|executed|effective)|entered\s+into\s+(?:as\s+of|on|by\s+and\s+between)|by\s+and\s+between\s+.{3,100}?\band\b|made\s+and\s+entered\s+into)\b", re.I), 3.0),
    ("preamble", "preamble:hereinafter", re.compile(r"\b(?:hereinafter\s+(?:referred\s+to\s+as|called)|whereas\s*,|now\s*,?\s*therefore\s*,?\s*in\s+consideration|for\s+good\s+and\s+valuable\s+consideration|party\s+hereto|parties\s+hereto)\b", re.I), 2.4),
    ("preamble", "preamble:party_defs", re.compile(r'\(\s*(?:the\s+)?["“\'](?:company|client|customer|provider|vendor|supplier|employer|employee|contractor|consultant|licensor|licensee|landlord|tenant|buyer|seller|party|parties|disclosing\s+party|receiving\s+party)["”\']\s*\)', re.I), 2.2),

    # Group B: Legal section headings (line-anchored, optional numbering)
    ("heading", "heading:indemnification", re.compile(r"^\s*(?:section\s+|\d+(?:\.\d+)*\.?\s+)?indemnification\s*:?\s*$", re.I | re.M), 2.4),
    ("heading", "heading:limitation_of_liability", re.compile(r"^\s*(?:section\s+|\d+(?:\.\d+)*\.?\s+)?limitation(?:s)?\s+of\s+liability\s*:?\s*$", re.I | re.M), 2.6),
    ("heading", "heading:governing_law", re.compile(r"^\s*(?:section\s+|\d+(?:\.\d+)*\.?\s+)?governing\s+law(?:\s*(?:&|and)\s*(?:jurisdiction|venue|dispute\s+resolution))?\s*:?\s*$", re.I | re.M), 2.6),
    ("heading", "heading:termination", re.compile(r"^\s*(?:section\s+|\d+(?:\.\d+)*\.?\s+)?(?:term\s+(?:&|and)\s+)?termination\s*:?\s*$", re.I | re.M), 2.2),
    ("heading", "heading:confidentiality", re.compile(r"^\s*(?:section\s+|\d+(?:\.\d+)*\.?\s+)?confidentiality(?:\s*(?:&|and)\s*(?:data\s+security|privacy|non[\s\-]?disclosure))?\s*:?\s*$", re.I | re.M), 2.0),
    ("heading", "heading:warranties", re.compile(r"^\s*(?:section\s+|\d+(?:\.\d+)*\.?\s+)?(?:representations?\s+(?:&|and)\s+)?warranties(?:\s+disclaimer)?\s*:?\s*$", re.I | re.M), 2.2),
    ("heading", "heading:payment_terms", re.compile(r"^\s*(?:section\s+|\d+(?:\.\d+)*\.?\s+)?(?:fees?\s+(?:&|and)\s+)?(?:payment\s+terms|renewal\s+(?:&|and)\s+payment|compensation(?:\s+(?:&|and)\s+benefits)?)\s*:?\s*$", re.I | re.M), 2.0),
    ("heading", "heading:ip_rights", re.compile(r"^\s*(?:section\s+|\d+(?:\.\d+)*\.?\s+)?intellectual\s+property(?:\s+rights)?\s*:?\s*$", re.I | re.M), 2.0),
    ("heading", "heading:dispute_force_majeure", re.compile(r"^\s*(?:section\s+|\d+(?:\.\d+)*\.?\s+)?(?:dispute\s+resolution|arbitration|force\s+majeure|entire\s+agreement|severability|non[\s\-]?compete|non[\s\-]?solicitation|assignment|notices|amendments?)\s*:?\s*$", re.I | re.M), 2.2),

    # Group C: Binding obligations & party-shall grammar
    ("obligation", "obligation:party_shall", re.compile(r"\b(?:either\s+party|neither\s+party|each\s+party|the\s+parties|party|provider|vendor|supplier|client|customer|company|employer|employee|contractor|consultant|licensor|licensee|buyer|seller|landlord|tenant|receiving\s+party|disclosing\s+party)\s+shall(?:\s+not)?\b", re.I), 2.6),
    ("obligation", "obligation:hereby_agrees", re.compile(r"\b(?:hereby\s+agrees?|agrees?\s+to\s+(?:indemnify|comply|defend|hold\s+harmless|maintain|keep\s+confidential|assign|pay|provide)|is\s+obligated\s+to|acknowledges\s+and\s+agrees)\b", re.I), 2.0),
    ("obligation", "obligation:termination_mechanics", re.compile(r"\b(?:terminate\s+this\s+(?:agreement|contract|employment)|termination\s+for\s+(?:cause|convenience)|upon\s+(?:\w+\s*\(\d+\)|\d+)\s+days['’]?\s+(?:prior\s+)?written\s+notice|prior\s+written\s+consent|material\s+breach|cure\s+period)\b", re.I), 2.4),

    # Group D: Specific risk / legal clauses & boilerplate (NOT single bare words!)
    ("legal_clause", "clause:indemnify_hold_harmless", re.compile(r"\bindemnify,?\s+(?:defend,?\s+)?(?:and\s+)?hold\s+harmless\b|\bindemnify\s+(?:provider|vendor|client|customer|company|employer)\s+from\b", re.I), 2.6),
    ("legal_clause", "clause:liability_cap", re.compile(r"\b(?:limitation\s+of\s+liability|total\s+aggregate\s+liability|aggregate\s+liability|consequential\s+damages|indirect\s+or\s+consequential|punitive\s+damages|unlimited\s+liability|disclaims\s+all\s+liability)\b", re.I), 2.4),
    ("legal_clause", "clause:governing_law_text", re.compile(r"\b(?:governed\s+by\s+(?:and\s+construed\s+in\s+accordance\s+with\s+)?the\s+laws?\s+of|exclusive\s+jurisdiction\s+of\s+the\s+courts|binding\s+arbitration|venue\s+shall\s+lie)\b", re.I), 2.6),
    ("legal_clause", "clause:boilerplate", re.compile(r"\b(?:entire\s+agreement|supersedes\s+all\s+prior|force\s+majeure|severable|shall\s+not\s+assign|written\s+amendment\s+signed\s+by|as[\s\-]is\s+without\s+warranty|sole\s+and\s+exclusive\s+remedy|automatically\s+renews?)\b", re.I), 2.2),
    ("legal_clause", "clause:employment_terms", re.compile(r"\b(?:at[\s\-]will\s+employment|base\s+salary\s+of|annual\s+salary\s+of|work[\s\-]made[\s\-]for[\s\-]hire|non[\s\-]compete\s+period|non[\s\-]solicitation|confidential\s+information\s+owned\s+by|assigns?\s+all\s+right,?\s+title,?\s+and\s+interest|probationary\s+period)\b", re.I), 2.2),
    ("legal_clause", "clause:payment_terms_legal", re.compile(r"\b(?:payment\s+terms\s*[:.]|invoices?\s+(?:are\s+due|shall\s+be\s+paid)|fees?\s+are\s+(?:due|non[\s\-]?refundable)|net\s+(?:15|30|45|60|90)\s+days|late\s+payments?\s+accrue\s+interest)\b", re.I), 1.8),
    ("legal_clause", "clause:confidential_info_def", re.compile(r"\b(?:confidential\s+information\s+(?:means|includes|shall\s+not)|obligations?\s+survive\s+(?:termination|for))\b", re.I), 1.8),

    # Group E: Execution / signature blocks
    ("signature", "sig:in_witness", re.compile(r"\b(?:in\s+witness\s+whereof|executed\s+by\s+their\s+duly\s+authorized|authorized\s+representatives?|duly\s+executed)\b", re.I), 2.6),
    ("signature", "sig:signature_block", re.compile(r"^\s*(?:signatures?|accepted\s+and\s+agreed|agreed\s+and\s+accepted)\s*:?\s*$|^\s*by\s*:\s*_{2,}|^\s*signature\s*:\s*_{2,}|^\s*signed\s+by\s*:", re.I | re.M), 2.4),
)

_FILENAME_HINTS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("RESUME", re.compile(r"\b(?:resume|cv|curriculum[_\-\s]?vitae)\b", re.I), 1.2),
    ("INVOICE", re.compile(r"\b(?:invoice|inv[_\-]?\d+|receipt|bill)\b", re.I), 1.2),
    ("REPORT", re.compile(r"\b(?:report|whitepaper|analysis[_\-\s]report|quarterly|annual[_\-\s]review)\b", re.I), 0.9),
)

EXPLANATION_TEMPLATES: dict[str, str] = {
    "RESUME": (
        "This document appears to be a personal resume, not a legal contract. "
        "No contractual risk assessment was performed."
    ),
    "INVOICE": (
        "This document appears to be an invoice or billing statement, not a legal contract. "
        "No contractual risk assessment was performed. Please upload an executed or draft contract "
        "(such as a Service Agreement, NDA, or Employment Agreement)."
    ),
    "REPORT": (
        "This document appears to be a business or analytical report, not a legal contract. "
        "No contractual risk assessment was performed. Please upload a legal contract "
        "(such as a Master Services Agreement, NDA, or Lease Agreement)."
    ),
    "OTHER": (
        "This document could not be validated as a legal contract (insufficient or ambiguous contractual structure). "
        "No contractual risk assessment was performed. Please upload a valid contract document "
        "containing parties, mutual obligations, and legal terms."
    ),
}


@dataclass(frozen=True)
class DocumentClassification:
    """Result returned by the deterministic document-type validation layer."""

    document_type: DocumentType
    is_contract: bool
    status: ValidationStatus
    confidence: float
    explanation: str
    matched_signals: dict[str, list[str]] = field(default_factory=dict)
    category_scores: dict[str, float] = field(default_factory=dict)
    signal_count: int = 0


def _score_to_confidence(top_score: float, second_score: float, *, is_ambiguous: bool = False) -> float:
    """Map deterministic evidence score and margin onto a calibrated [0.15, 0.98] confidence."""
    if top_score <= 0.0:
        return 0.25
    strength = min(1.0, top_score / 12.0)
    margin = (top_score - second_score) / max(top_score, 1.0)
    conf = 0.42 + (0.34 * strength) + (0.22 * max(0.0, margin))
    if is_ambiguous:
        conf = min(conf, 0.54)
    return round(max(0.15, min(0.98, conf)), 3)


def _match_contract_signals(text: str) -> tuple[float, list[str], set[str]]:
    score = 0.0
    matched: list[str] = []
    groups: set[str] = set()
    for group_name, label, pattern, weight in _CONTRACT_GROUPS:
        if pattern.search(text):
            score += weight
            matched.append(label)
            groups.add(group_name)
    # Count repeated standalone party-obligations phrasing modestly when already in a legal context.
    shall_hits = len(re.findall(r"\bshall\b", text, flags=re.I))
    if shall_hits >= 3 and len(groups) >= 1:
        bonus = min(1.8, 0.4 * (shall_hits - 2))
        score += bonus
        matched.append(f"obligation:shall_count({shall_hits})")
        groups.add("obligation")
    return score, matched, groups


_SPACED_HEADING_RE = re.compile(r"^[ \t]*([A-Z](?:[ \t]+[A-Z]){3,})[ \t]*(:?)[ \t]*$", re.M)


def _normalize_spaced_headings(text: str) -> str:
    """Collapse single-letter-spaced PDF heading artifacts like 'S U M M A R Y' -> 'SUMMARY'."""
    def _collapse(match: re.Match[str]) -> str:
        collapsed = re.sub(r"[ \t]+", "", match.group(1))
        return f"{collapsed}{match.group(2)}"

    return _SPACED_HEADING_RE.sub(_collapse, text)


def classify_document_type(text: str, filename: str = "") -> DocumentClassification:
    """Validate whether ``text`` is a legal contract or a non-contract document.

    Requires multiple independent signals and at least two distinct contractual
    signal groups before returning ``CONTRACT``; never relies on a single keyword.
    """
    cleaned = _normalize_spaced_headings((text or "").strip())
    word_count = len(cleaned.split())
    if word_count < 12:
        return DocumentClassification(
            document_type="OTHER",
            is_contract=False,
            status="NOT_A_CONTRACT",
            confidence=0.25,
            explanation=EXPLANATION_TEMPLATES["OTHER"],
            matched_signals={"CONTRACT": [], "RESUME": [], "INVOICE": [], "REPORT": []},
            category_scores={"CONTRACT": 0.0, "RESUME": 0.0, "INVOICE": 0.0, "REPORT": 0.0},
            signal_count=0,
        )

    # 1. Resume evidence
    resume_score = 0.0
    resume_matched: list[str] = []
    resume_headings = 0
    for label, pattern, weight in _RESUME_HEADING_PATTERNS:
        if pattern.search(cleaned):
            resume_score += weight
            resume_matched.append(label)
            resume_headings += 1
    for label, pattern, weight in _RESUME_CONTENT_PATTERNS:
        if pattern.search(cleaned):
            resume_score += weight
            resume_matched.append(label)

    # 2. Invoice evidence
    invoice_score = 0.0
    invoice_matched: list[str] = []
    for label, pattern, weight in _INVOICE_PATTERNS:
        if pattern.search(cleaned):
            invoice_score += weight
            invoice_matched.append(label)

    # 3. Report evidence
    report_score = 0.0
    report_matched: list[str] = []
    report_headings = 0
    for label, pattern, weight in _REPORT_PATTERNS:
        if pattern.search(cleaned):
            report_score += weight
            report_matched.append(label)
            if label.startswith("heading:"):
                report_headings += 1

    # 4. Contract evidence (multi-group, ordinary single words excluded)
    contract_score, contract_matched, contract_groups = _match_contract_signals(cleaned)

    # 5. Modest filename hints ONLY as tie-breaking reinforcement (never sole trigger)
    fname = filename or ""
    for target, pattern, boost in _FILENAME_HINTS:
        if pattern.search(fname):
            if target == "RESUME" and resume_score > 0:
                resume_score += boost
                resume_matched.append("filename:resume")
            elif target == "INVOICE" and invoice_score > 0:
                invoice_score += boost
                invoice_matched.append("filename:invoice")
            elif target == "REPORT" and report_score > 0:
                report_score += boost
                report_matched.append("filename:report")

    scores = {
        "CONTRACT": round(contract_score, 2),
        "RESUME": round(resume_score, 2),
        "INVOICE": round(invoice_score, 2),
        "REPORT": round(report_score, 2),
    }
    signals = {
        "CONTRACT": contract_matched,
        "RESUME": resume_matched,
        "INVOICE": invoice_matched,
        "REPORT": report_matched,
    }

    # --- Strict Resume / Invoice / Report checks first against weak incidental contract words ---
    # A strong resume (e.g., >=2 resume headings or >=5.5 score with contact/skills) must not
    # be misclassified as a contract even if project descriptions mention "payment", "liability", etc.
    strong_resume = (resume_headings >= 2 and resume_score >= 6.0) or (resume_score >= 8.0)
    strong_invoice = invoice_score >= 6.0 and len(invoice_matched) >= 3
    strong_report = (report_headings >= 2 and report_score >= 5.5) or (report_score >= 7.0 and len(report_matched) >= 3)

    # Strong contract requires multi-group legal structure — NEVER a single keyword!
    has_contract_structure = (
        contract_score >= 6.0
        and len(contract_matched) >= 3
        and len(contract_groups) >= 2
    )
    # Exception: very compact genuine 2-clause contract excerpt (like legal headings + party-shall + termination)
    if (
        not has_contract_structure
        and contract_score >= 6.0
        and len(contract_groups) >= 2
        and len(contract_matched) >= 2
        and resume_score < 2.0
        and invoice_score < 2.0
        and report_score < 2.0
    ):
        has_contract_structure = True

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_score = ranked[0]
    second_score = ranked[1][1]

    # Pick winner with strict contract gating
    if top_label == "RESUME" and strong_resume and not (
        contract_score >= resume_score + 2.0 and {"preamble", "signature"}.issubset(contract_groups)
    ):
        doc_type: DocumentType = "RESUME"
        conf = _score_to_confidence(resume_score, max(contract_score, invoice_score, report_score))
        return DocumentClassification(
            document_type=doc_type,
            is_contract=False,
            status="NOT_A_CONTRACT",
            confidence=conf,
            explanation=EXPLANATION_TEMPLATES["RESUME"],
            matched_signals=signals,
            category_scores=scores,
            signal_count=len(resume_matched),
        )

    if top_label == "INVOICE" and strong_invoice and not (
        contract_score >= invoice_score + 2.0 and {"preamble", "signature"}.issubset(contract_groups)
    ):
        doc_type = "INVOICE"
        conf = _score_to_confidence(invoice_score, max(contract_score, resume_score, report_score))
        return DocumentClassification(
            document_type=doc_type,
            is_contract=False,
            status="NOT_A_CONTRACT",
            confidence=conf,
            explanation=EXPLANATION_TEMPLATES["INVOICE"],
            matched_signals=signals,
            category_scores=scores,
            signal_count=len(invoice_matched),
        )

    if top_label == "REPORT" and strong_report and not (
        contract_score >= report_score + 2.0 and {"preamble", "signature"}.issubset(contract_groups)
    ):
        doc_type = "REPORT"
        conf = _score_to_confidence(report_score, max(contract_score, resume_score, invoice_score))
        return DocumentClassification(
            document_type=doc_type,
            is_contract=False,
            status="NOT_A_CONTRACT",
            confidence=conf,
            explanation=EXPLANATION_TEMPLATES["REPORT"],
            matched_signals=signals,
            category_scores=scores,
            signal_count=len(report_matched),
        )

    # Check genuine CONTRACT classification (must pass multi-group gate + beat runner-up clearly)
    if (
        has_contract_structure
        and top_label == "CONTRACT"
        and (contract_score - second_score >= 1.5 or second_score < 4.0)
        and not (strong_resume and "preamble" not in contract_groups)
        and not (strong_invoice and "preamble" not in contract_groups)
    ):
        conf = _score_to_confidence(contract_score, second_score)
        return DocumentClassification(
            document_type="CONTRACT",
            is_contract=True,
            status="VALID_CONTRACT",
            confidence=conf,
            explanation="Document validated as a legal contract based on multiple structural and legal signals.",
            matched_signals=signals,
            category_scores=scores,
            signal_count=len(contract_matched),
        )

    # Non-contract fallthrough: strong non-contract winner even if below contract gate
    if top_label in {"RESUME", "INVOICE", "REPORT"} and top_score >= 4.0 and (top_score - second_score >= 1.0):
        conf = _score_to_confidence(top_score, second_score, is_ambiguous=top_score < 6.0)
        return DocumentClassification(
            document_type=top_label,  # type: ignore[arg-type]
            is_contract=False,
            status="NOT_A_CONTRACT",
            confidence=conf,
            explanation=EXPLANATION_TEMPLATES[top_label],
            matched_signals=signals,
            category_scores=scores,
            signal_count=len(signals[top_label]),
        )

    # Ambiguous or short document -> OTHER (NOT_A_CONTRACT)
    conf = round(max(0.20, min(0.55, 0.30 + (0.04 * min(5.0, top_score)))), 3)
    return DocumentClassification(
        document_type="OTHER",
        is_contract=False,
        status="NOT_A_CONTRACT",
        confidence=conf,
        explanation=EXPLANATION_TEMPLATES["OTHER"],
        matched_signals=signals,
        category_scores=scores,
        signal_count=len(signals.get(top_label, [])),
    )
