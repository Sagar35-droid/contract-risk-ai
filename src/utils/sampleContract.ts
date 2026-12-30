import type { ContractAnalysisResult } from "../types";

export const SAMPLE_CONTRACT_TEXT = `1. Limitation of Liability
Customer's liability under this Agreement shall be unlimited for any breach, delay, or negligent act, while Provider disclaims all liability to the fullest extent permitted by law, including for data loss or security interruption caused by Provider's own gross negligence.

2. Indemnification
Client shall indemnify, defend, and hold harmless Provider, its affiliates, officers, and subcontractors from any and all claims, losses, liabilities, and legal fees whatsoever, even if caused by Provider's own negligence.

3. Confidentiality
Each party shall protect the other party's Confidential Information using at least the same degree of care it uses for its own confidential information, and no less than reasonable care, for a period of three (3) years following termination.

4. Auto-Renewal
The subscription renews automatically for additional two-year terms unless written notice is sent via certified mail at least one hundred twenty (120) days before expiration. Upon renewal, fees may increase automatically by up to ten percent (10%) per year.

5. Termination
Either party may terminate for material breach if the breaching party fails to cure within thirty (30) days after receiving written notice specifying the breach in reasonable detail.

6. Assignment & Modification
Provider may amend, update, or modify any term of this Agreement, including pricing and liability limits, by posting a revised version on its website without direct notice; continued use constitutes acceptance.

7. Payment Terms
Undisputed invoices are payable within thirty (30) days of receipt. Customer may withhold any portion disputed in good faith upon written notice before the due date.

8. Data Privacy & Security
Provider does not warrant the security of stored data and assumes no obligation to notify Customer in the event of unauthorized access, disclosure, or ransomware incident.`;

export function renderMarkdownReport(analysis: ContractAnalysisResult): string {
  const lines: string[] = [
    "# Contract Risk AI — Risk Assessment Report",
    "",
    "> **Disclaimer:** Generated for educational risk-screening purposes only. Not legal advice.",
    "",
    `- **Analysis ID:** \`${analysis.analysis_id}\``,
    `- **Document:** ${analysis.filename}`,
    `- **Analyzed At:** ${new Date(analysis.created_at).toLocaleString()}`,
    `- **Overall Risk Level:** **${analysis.overall_risk_level}**`,
    `- **Overall Risk Score:** ${analysis.overall_risk_score.toFixed(1)} / 100`,
    `- **Total Clauses Analyzed:** ${analysis.total_clauses}`,
    "",
    "## Risk Distribution",
    "",
    `- **HIGH:** ${analysis.risk_distribution.HIGH}`,
    `- **MEDIUM:** ${analysis.risk_distribution.MEDIUM}`,
    `- **LOW:** ${analysis.risk_distribution.LOW}`,
    "",
    "## Clause-by-Clause Findings",
    "",
  ];

  for (const clause of analysis.clauses) {
    lines.push(
      `### ${clause.clause_number}. ${clause.heading} (${clause.risk_level})`,
      "",
      `- **Category:** ${clause.category}`,
      `- **Confidence:** ${(clause.confidence * 100).toFixed(1)}%`,
      `- **Clause Text:** ${clause.clause_text}`,
      `- **Risk Explanation:** ${clause.risk_explanation}`,
      `- **Potential Risk Reason:** ${clause.potential_risk_reason}`,
      `- **Suggested Improvement:** ${clause.suggested_improvement}`
    );
    if (clause.retrieved_references.length > 0) {
      const refs = clause.retrieved_references
        .map(
          (r) =>
            `${r.id} (${r.title}${
              r.similarity_score !== undefined
                ? `, sim=${r.similarity_score.toFixed(3)}`
                : ""
            })`
        )
        .join(", ");
      lines.push(`- **Retrieved References:** ${refs}`);
    }
    lines.push(`- **Caution Note:** ${clause.caution_note}`, "");
  }

  return lines.join("\n").trim() + "\n";
}

export function downloadBlob(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}
