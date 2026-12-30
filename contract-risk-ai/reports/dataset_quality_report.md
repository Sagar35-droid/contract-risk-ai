# Dataset Quality Report — Contract Risk AI

- **Generated At:** `2026-12-30T18:03:16.492536+00:00`
- **Source Dataset:** `/app/applet/contract-risk-ai/data/raw/contract_clauses.csv`
- **Preprocessing Policy:** `legal-deterministic-v2`
- **Validation Status:** **PASS**
- **Conflict Policy:** `raise`

## Summary Counts

| Metric | Count |
|--------|-------|
| Raw rows | 90 |
| Valid candidate rows | 90 |
| Clean unique rows (post-dedup) | 90 |
| Empty / null text rows | 0 |
| Short text rows (<15 chars) | 0 |
| Invalid / missing label rows | 0 |
| Empty after preprocessing | 0 |
| Exact duplicate rows | 0 |
| Normalized duplicate groups | 0 |
| Conflicting-label duplicate groups | 0 |
| Quarantined conflict rows | 0 |

## Missing Values (Raw CSV)

| Column | Missing Count |
|--------|---------------|
| `clause_id` | 0 |
| `category` | 0 |
| `clause_text` | 0 |
| `risk_level` | 0 |
| `label_rationale` | 0 |

## Class Distribution (Clean Unique Clauses)

| Risk Level | Count | Share |
|------------|-------|-------|
| `LOW` | 36 | 40.0% |
| `MEDIUM` | 25 | 27.8% |
| `HIGH` | 29 | 32.2% |

## Word Count Statistics

- Min: **16** · Median: **23.0** · Mean: **23.07** · Max: **31**

## Conflicting Labels Detail

- None detected.

## Category Distribution

- **Limitation of Liability:** 9
- **Indemnification:** 9
- **Termination:** 9
- **Confidentiality:** 8
- **Intellectual Property:** 8
- **Payment Terms:** 8
- **Data Privacy & Security:** 8
- **Governing Law & Dispute:** 8
- **Auto-Renewal:** 6
- **Warranties & SLA:** 5
- **Non-Compete & Exclusivity:** 5
- **Assignment & Modification:** 4
- **Force Majeure:** 3

## Dataset Limitations

- Educational curated dataset (small sample size relative to production legal corpora).
- Does not capture jurisdiction-specific statutes, case precedent, or negotiated commercial context.
- Class labels reflect general commercial risk-screening heuristics, not formal legal validity.
