export type RiskLevel = "LOW" | "MEDIUM" | "HIGH";

export interface ReferenceClause {
  id: string;
  category: string;
  title: string;
  risk_profile: string;
  text: string;
  guidance: string;
  similarity_score?: number;
}

export interface ClauseAnalysis {
  clause_number: string;
  heading: string;
  category: string;
  clause_text: string;
  risk_level: RiskLevel;
  confidence: number;
  signal_terms: string[];
  risk_explanation: string;
  potential_risk_reason: string;
  suggested_improvement: string;
  retrieved_references: ReferenceClause[];
  cited_reference_ids: string[];
  caution_note: string;
}

export interface ContractAnalysisResult {
  analysis_id: string;
  filename: string;
  created_at: string;
  overall_risk_score: number;
  overall_risk_level: RiskLevel;
  total_clauses: number;
  risk_distribution: Record<RiskLevel, number>;
  clauses: ClauseAnalysis[];
  disclaimer: string;
}

export interface DatasetClauseRow {
  clause_id: string;
  category: string;
  clause_text: string;
  risk_level: RiskLevel;
  label_rationale: string;
}

export interface DatasetPayload {
  training_clauses: DatasetClauseRow[];
  reference_clauses: ReferenceClause[];
  class_distribution: Record<RiskLevel, number>;
}

export interface RepoFileEntry {
  path: string;
  name: string;
  size: number;
  group: string;
}
