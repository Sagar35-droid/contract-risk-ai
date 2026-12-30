import { useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Download,
  FileJson,
  FileText,
  Search,
} from "lucide-react";
import type { ContractAnalysisResult, RiskLevel } from "../types";
import { downloadBlob, renderMarkdownReport } from "../utils/sampleContract";

interface AnalysisViewProps {
  analysis: ContractAnalysisResult;
}

const RISK_TEXT_STYLE: Record<RiskLevel, string> = {
  HIGH: "text-[#B91C1C]",
  MEDIUM: "text-[#B45309]",
  LOW: "text-[#15803D]",
};

const RISK_BAR_BG: Record<RiskLevel, string> = {
  HIGH: "bg-[#B91C1C]",
  MEDIUM: "bg-[#D97706]",
  LOW: "bg-[#15803D]",
};

const RISK_SURFACE_TINT: Record<RiskLevel, string> = {
  HIGH: "bg-[#FEF2F2]",
  MEDIUM: "bg-[#FFFBEB]",
  LOW: "bg-[#F0FDF4]",
};

export function AnalysisView({ analysis }: AnalysisViewProps) {
  const [riskFilter, setRiskFilter] = useState<"ALL" | RiskLevel>("ALL");
  const [searchQuery, setSearchQuery] = useState("");
  const [expandedIds, setExpandedIds] = useState<Set<string>>(() => {
    const initial = new Set<string>();
    for (const clause of analysis.clauses) {
      if (clause.risk_level === "HIGH") {
        initial.add(clause.clause_number);
      }
    }
    if (initial.size === 0 && analysis.clauses[0]) {
      initial.add(analysis.clauses[0].clause_number);
    }
    return initial;
  });

  const filteredClauses = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return analysis.clauses.filter((c) => {
      if (riskFilter !== "ALL" && c.risk_level !== riskFilter) return false;
      if (!q) return true;
      return (
        c.heading.toLowerCase().includes(q) ||
        c.category.toLowerCase().includes(q) ||
        c.clause_text.toLowerCase().includes(q) ||
        c.risk_explanation.toLowerCase().includes(q)
      );
    });
  }, [analysis.clauses, riskFilter, searchQuery]);

  const toggleClause = (clauseNumber: string) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(clauseNumber)) {
        next.delete(clauseNumber);
      } else {
        next.add(clauseNumber);
      }
      return next;
    });
  };

  const expandAll = () => {
    setExpandedIds(new Set(analysis.clauses.map((c) => c.clause_number)));
  };

  const collapseAll = () => {
    setExpandedIds(new Set());
  };

  const total = Math.max(analysis.total_clauses, 1);
  const highPct = Math.round((analysis.risk_distribution.HIGH / total) * 100);
  const medPct = Math.round((analysis.risk_distribution.MEDIUM / total) * 100);
  const lowPct = Math.max(0, 100 - highPct - medPct);

  const handleDownloadJson = () => {
    downloadBlob(
      `contract_risk_${analysis.analysis_id}.json`,
      JSON.stringify(analysis, null, 2),
      "application/json"
    );
  };

  const handleDownloadMarkdown = () => {
    downloadBlob(
      `contract_risk_${analysis.analysis_id}.md`,
      renderMarkdownReport(analysis),
      "text/markdown"
    );
  };

  return (
    <section className="space-y-8" aria-label="Contract risk assessment results">
      {/* Summary Header & Actions */}
      <div className="flex flex-col gap-4 border-b border-slate-200 pb-6 md:flex-row md:items-end md:justify-between">
        <div className="space-y-1.5">
          <p className="text-xs font-medium text-slate-500">
            Risk Assessment Report · {analysis.filename} · ID{" "}
            <span className="font-mono">{analysis.analysis_id}</span>
          </p>
          <h2 className="text-2xl font-semibold tracking-tight text-slate-900">
            Overall Assessment:{" "}
            <span className={RISK_TEXT_STYLE[analysis.overall_risk_level]}>
              {analysis.overall_risk_level} Risk
            </span>
          </h2>
          <p className="text-sm text-slate-600">
            Analyzed {new Date(analysis.created_at).toLocaleString()} · Educational
            risk-screening only, not legal advice.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={handleDownloadMarkdown}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-800 transition-colors hover:bg-slate-50 whitespace-nowrap shrink-0"
          >
            <FileText className="h-4 w-4 text-slate-600" aria-hidden="true" />
            Download Markdown
          </button>
          <button
            type="button"
            onClick={handleDownloadJson}
            className="inline-flex items-center gap-2 rounded-lg bg-[#1E3A5F] px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-[#162C49] whitespace-nowrap shrink-0"
          >
            <FileJson className="h-4 w-4" aria-hidden="true" />
            Download JSON
          </button>
        </div>
      </div>

      {/* 4-column KPI strip + stacked distribution */}
      <div className="rounded-xl border border-slate-200 bg-white">
        <div className="grid grid-cols-2 divide-y divide-slate-200 md:grid-cols-4 md:divide-x md:divide-y-0">
          <div className="p-6">
            <p className="text-xs font-medium text-slate-500">Overall Risk Score</p>
            <p className="mt-2 font-mono text-3xl font-semibold text-slate-900 tabular-nums">
              {analysis.overall_risk_score.toFixed(1)}
              <span className="ml-1 text-base font-normal text-slate-400">/100</span>
            </p>
          </div>
          <div className="p-6">
            <p className="text-xs font-medium text-slate-500">Clauses Analyzed</p>
            <p className="mt-2 font-mono text-3xl font-semibold text-slate-900 tabular-nums">
              {analysis.total_clauses}
            </p>
          </div>
          <div className="p-6">
            <p className="text-xs font-medium text-slate-500">High Risk Clauses</p>
            <p className="mt-2 font-mono text-3xl font-semibold text-[#B91C1C] tabular-nums">
              {analysis.risk_distribution.HIGH}
            </p>
          </div>
          <div className="p-6">
            <p className="text-xs font-medium text-slate-500">Medium / Low Clauses</p>
            <p className="mt-2 font-mono text-3xl font-semibold text-slate-900 tabular-nums">
              <span className="text-[#B45309]">{analysis.risk_distribution.MEDIUM}</span>
              <span className="mx-1.5 text-slate-300">/</span>
              <span className="text-[#15803D]">{analysis.risk_distribution.LOW}</span>
            </p>
          </div>
        </div>

        {/* Distribution Bar */}
        <div className="border-t border-slate-200 px-6 py-5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
            <span className="font-medium text-slate-800">Risk Distribution</span>
            <div className="flex flex-wrap items-center gap-4 tabular-nums">
              <span>
                <span className="font-semibold text-[#B91C1C]">High</span>:{" "}
                {analysis.risk_distribution.HIGH} ({highPct}%)
              </span>
              <span>
                <span className="font-semibold text-[#B45309]">Medium</span>:{" "}
                {analysis.risk_distribution.MEDIUM} ({medPct}%)
              </span>
              <span>
                <span className="font-semibold text-[#15803D]">Low</span>:{" "}
                {analysis.risk_distribution.LOW} ({lowPct}%)
              </span>
            </div>
          </div>
          <div
            className="mt-3 flex h-3 w-full overflow-hidden rounded-full bg-slate-100"
            role="img"
            aria-label={`Risk distribution: ${highPct}% High, ${medPct}% Medium, ${lowPct}% Low`}
          >
            {analysis.risk_distribution.HIGH > 0 && (
              <div
                className={`${RISK_BAR_BG.HIGH} transition-all duration-300`}
                style={{ width: `${(analysis.risk_distribution.HIGH / total) * 100}%` }}
              />
            )}
            {analysis.risk_distribution.MEDIUM > 0 && (
              <div
                className={`${RISK_BAR_BG.MEDIUM} transition-all duration-300`}
                style={{ width: `${(analysis.risk_distribution.MEDIUM / total) * 100}%` }}
              />
            )}
            {analysis.risk_distribution.LOW > 0 && (
              <div
                className={`${RISK_BAR_BG.LOW} transition-all duration-300`}
                style={{ width: `${(analysis.risk_distribution.LOW / total) * 100}%` }}
              />
            )}
          </div>
        </div>
      </div>

      {/* Filter & Search Toolbar */}
      <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
        <div className="flex flex-wrap items-center gap-1 rounded-lg bg-slate-100 p-1" role="tablist" aria-label="Filter clauses by risk level">
          {(["ALL", "HIGH", "MEDIUM", "LOW"] as const).map((option) => {
            const count =
              option === "ALL"
                ? analysis.total_clauses
                : analysis.risk_distribution[option];
            const active = riskFilter === option;
            return (
              <button
                key={option}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setRiskFilter(option)}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 tabular-nums ${
                  active
                    ? "bg-white text-slate-900 shadow-sm"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {option === "ALL" ? "All Clauses" : `${option[0]}${option.slice(1).toLowerCase()}`}{" "}
                ({count})
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search
              className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400"
              aria-hidden="true"
            />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search clauses or categories..."
              className="w-full rounded-lg border border-slate-300 bg-white py-2 pl-9 pr-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#1E3A5F] focus:outline-none focus:ring-2 focus:ring-[#1E3A5F]/15 md:w-64"
            />
          </div>
          <button
            type="button"
            onClick={expandAll}
            className="text-xs font-medium text-slate-600 hover:text-slate-900 whitespace-nowrap shrink-0"
          >
            Expand all
          </button>
          <span className="text-slate-300" aria-hidden="true">
            /
          </span>
          <button
            type="button"
            onClick={collapseAll}
            className="text-xs font-medium text-slate-600 hover:text-slate-900 whitespace-nowrap shrink-0"
          >
            Collapse all
          </button>
        </div>
      </div>

      {/* Clause-by-Clause Table/List */}
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white divide-y divide-slate-200">
        {filteredClauses.length === 0 ? (
          <div className="px-6 py-12 text-center text-sm text-slate-500">
            No clauses match the current filter. Clear your search or switch to All Clauses.
          </div>
        ) : (
          filteredClauses.map((clause) => {
            const isOpen = expandedIds.has(clause.clause_number);
            return (
              <div key={`${clause.clause_number}-${clause.heading}`}>
                <button
                  type="button"
                  onClick={() => toggleClause(clause.clause_number)}
                  aria-expanded={isOpen}
                  className="flex w-full items-center justify-between gap-4 px-6 py-4 text-left transition-colors hover:bg-slate-50"
                >
                  <div className="flex min-w-0 items-start gap-3">
                    {isOpen ? (
                      <ChevronDown className="mt-1 h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
                    ) : (
                      <ChevronRight className="mt-1 h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
                    )}
                    <div className="min-w-0">
                      <p className="text-sm font-semibold text-slate-900">
                        <span className="font-mono text-slate-400 mr-2 tabular-nums">
                          {clause.clause_number}.
                        </span>
                        {clause.heading}
                      </p>
                      <p className="mt-0.5 text-xs text-slate-500">
                        {clause.category}
                        <span className="mx-1.5" aria-hidden="true">·</span>
                        Confidence{" "}
                        <span className="font-mono tabular-nums">
                          {(clause.confidence * 100).toFixed(0)}%
                        </span>
                        {clause.signal_terms.length > 0 && (
                          <>
                            <span className="mx-1.5" aria-hidden="true">·</span>
                            Key terms: {clause.signal_terms.slice(0, 3).join(", ")}
                          </>
                        )}
                      </p>
                    </div>
                  </div>

                  <span
                    className={`shrink-0 font-mono text-xs font-semibold tracking-wide whitespace-nowrap ${
                      RISK_TEXT_STYLE[clause.risk_level]
                    }`}
                  >
                    {clause.risk_level} RISK
                  </span>
                </button>

                {isOpen && (
                  <div className="border-t border-slate-100 bg-slate-50/50 px-6 py-6 space-y-6">
                    {/* Original Clause Excerpt */}
                    <div className="space-y-1.5">
                      <h3 className="text-xs font-semibold text-slate-500">
                        Extracted Clause Text
                      </h3>
                      <p className="max-w-4xl text-sm leading-relaxed text-slate-800">
                        {clause.clause_text}
                      </p>
                    </div>

                    {/* Explanations grid separated cleanly */}
                    <div className="grid grid-cols-1 gap-6 border-t border-slate-200/80 pt-5 lg:grid-cols-3">
                      <div className="space-y-1.5">
                        <h4 className={`text-xs font-semibold ${RISK_TEXT_STYLE[clause.risk_level]}`}>
                          Risk Explanation
                        </h4>
                        <p className="text-sm leading-relaxed text-slate-700">
                          {clause.risk_explanation}
                        </p>
                      </div>
                      <div className="space-y-1.5">
                        <h4 className="text-xs font-semibold text-slate-700">
                          Potential Risk Reason
                        </h4>
                        <p className="text-sm leading-relaxed text-slate-700">
                          {clause.potential_risk_reason}
                        </p>
                      </div>
                      <div className={`space-y-1.5 rounded-lg p-4 ${RISK_SURFACE_TINT[clause.risk_level]}`}>
                        <h4 className="text-xs font-semibold text-slate-900">
                          Suggested Improvement
                        </h4>
                        <p className="text-sm leading-relaxed text-slate-800">
                          {clause.suggested_improvement}
                        </p>
                      </div>
                    </div>

                    {/* Retrieved Reference Clauses (RAG) */}
                    {clause.retrieved_references.length > 0 && (
                      <div className="space-y-3 border-t border-slate-200/80 pt-5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h4 className="text-xs font-semibold text-slate-700">
                            Retrieved Reference Clauses (RAG Grounding)
                          </h4>
                          {clause.cited_reference_ids.length > 0 && (
                            <span className="text-xs text-slate-500">
                              Cited:{" "}
                              <span className="font-mono text-slate-800">
                                {clause.cited_reference_ids.join(", ")}
                              </span>
                            </span>
                          )}
                        </div>
                        <div className="divide-y divide-slate-200 rounded-lg border border-slate-200 bg-white">
                          {clause.retrieved_references.map((ref) => {
                            const isCited = clause.cited_reference_ids.includes(ref.id);
                            return (
                              <div key={ref.id} className="px-4 py-3 text-sm">
                                <div className="flex flex-wrap items-baseline justify-between gap-2">
                                  <p className="font-medium text-slate-900">
                                    <span className="font-mono text-xs text-slate-500 mr-2">
                                      {ref.id}
                                    </span>
                                    {ref.title}
                                    {isCited && (
                                      <span className="ml-2 text-xs font-medium text-[#1E3A5F]">
                                        · Cited in explanation
                                      </span>
                                    )}
                                  </p>
                                  <span className="font-mono text-xs text-slate-500 tabular-nums">
                                    {ref.category}
                                    {ref.similarity_score !== undefined
                                      ? ` · sim ${ref.similarity_score.toFixed(3)}`
                                      : ""}
                                  </span>
                                </div>
                                <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                                  {ref.text}
                                </p>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    <p className="text-xs text-slate-500">
                      <Download className="mr-1.5 inline h-3.5 w-3.5 align-text-bottom text-slate-400" aria-hidden="true" />
                      {clause.caution_note}
                    </p>
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </section>
  );
}
