import { useEffect, useMemo, useState } from "react";
import { Search } from "lucide-react";
import type { DatasetPayload, RiskLevel } from "../types";

const RISK_LABEL_COLOR: Record<RiskLevel, string> = {
  HIGH: "text-[#B91C1C]",
  MEDIUM: "text-[#B45309]",
  LOW: "text-[#15803D]",
};

export function DatasetView() {
  const [data, setData] = useState<DatasetPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeSection, setActiveSection] = useState<"training" | "reference">("training");
  const [riskFilter, setRiskFilter] = useState<"ALL" | RiskLevel>("ALL");
  const [query, setQuery] = useState("");

  useEffect(() => {
    fetch("/api/dataset")
      .then(async (res) => {
        if (!res.ok) throw new Error("Could not load dataset files.");
        return (await res.json()) as DatasetPayload;
      })
      .then(setData)
      .catch((err: unknown) =>
        setError(err instanceof Error ? err.message : "Failed to load dataset.")
      );
  }, []);

  const filteredTraining = useMemo(() => {
    if (!data) return [];
    const q = query.trim().toLowerCase();
    return data.training_clauses.filter((row) => {
      if (riskFilter !== "ALL" && row.risk_level !== riskFilter) return false;
      if (!q) return true;
      return (
        row.category.toLowerCase().includes(q) ||
        row.clause_text.toLowerCase().includes(q) ||
        row.label_rationale.toLowerCase().includes(q)
      );
    });
  }, [data, riskFilter, query]);

  const filteredRefs = useMemo(() => {
    if (!data) return [];
    const q = query.trim().toLowerCase();
    return data.reference_clauses.filter((ref) => {
      if (!q) return true;
      return (
        ref.category.toLowerCase().includes(q) ||
        ref.title.toLowerCase().includes(q) ||
        ref.text.toLowerCase().includes(q)
      );
    });
  }, [data, query]);

  if (error) {
    return (
      <div className="rounded-xl border border-red-200 bg-red-50 p-6 text-sm text-[#B91C1C]">
        {error}
      </div>
    );
  }

  if (!data) {
    return (
      <div className="space-y-4">
        <div className="h-24 animate-pulse rounded-xl bg-slate-200/70" />
        <div className="h-64 animate-pulse rounded-xl bg-slate-200/70" />
      </div>
    );
  }

  return (
    <section className="space-y-8">
      <div className="space-y-2 border-b border-slate-200 pb-6">
        <p className="text-xs font-medium text-slate-500">
          Educational Corpus · contract-risk-ai/data/raw
        </p>
        <h2 className="text-2xl font-semibold tracking-tight text-slate-900">
          Training Dataset & Reference Clause Library
        </h2>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-600">
          Browse the labeled educational clauses used to train the scikit-learn models
          (<span className="font-mono">contract_clauses.csv</span>) and the curated
          standard clauses indexed for RAG retrieval (
          <span className="font-mono">reference_clauses.json</span>). Small synthetic
          corpora are useful for demonstrating pipeline mechanics and should not be
          treated as production legal benchmarks.
        </p>
      </div>

      {/* Summary Metrics */}
      <div className="grid grid-cols-2 divide-y divide-slate-200 rounded-xl border border-slate-200 bg-white md:grid-cols-4 md:divide-x md:divide-y-0">
        <div className="p-5">
          <p className="text-xs font-medium text-slate-500">Labeled ML Clauses</p>
          <p className="mt-1.5 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {data.training_clauses.length}
          </p>
        </div>
        <div className="p-5">
          <p className="text-xs font-medium text-slate-500">Low / Medium / High</p>
          <p className="mt-1.5 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            <span className="text-[#15803D]">{data.class_distribution.LOW}</span>
            <span className="mx-1 text-slate-300">/</span>
            <span className="text-[#B45309]">{data.class_distribution.MEDIUM}</span>
            <span className="mx-1 text-slate-300">/</span>
            <span className="text-[#B91C1C]">{data.class_distribution.HIGH}</span>
          </p>
        </div>
        <div className="p-5">
          <p className="text-xs font-medium text-slate-500">RAG Reference Clauses</p>
          <p className="mt-1.5 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {data.reference_clauses.length}
          </p>
        </div>
        <div className="p-5">
          <p className="text-xs font-medium text-slate-500">ML Models Compared</p>
          <p className="mt-1.5 text-sm font-semibold text-slate-900">
            Logistic Regression & Random Forest
          </p>
        </div>
      </div>

      {/* Controls */}
      <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1">
            <button
              type="button"
              onClick={() => setActiveSection("training")}
              className={`rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                activeSection === "training"
                  ? "bg-white text-slate-900 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Training CSV ({data.training_clauses.length})
            </button>
            <button
              type="button"
              onClick={() => setActiveSection("reference")}
              className={`rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                activeSection === "reference"
                  ? "bg-white text-slate-900 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Reference JSON ({data.reference_clauses.length})
            </button>
          </div>

          {activeSection === "training" && (
            <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1">
              {(["ALL", "HIGH", "MEDIUM", "LOW"] as const).map((level) => (
                <button
                  key={level}
                  type="button"
                  onClick={() => setRiskFilter(level)}
                  className={`rounded-md px-2.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                    riskFilter === level
                      ? "bg-white text-slate-900 shadow-sm"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {level === "ALL" ? "All" : `${level[0]}${level.slice(1).toLowerCase()}`}
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" aria-hidden="true" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by category or text..."
            className="w-full rounded-lg border border-slate-300 bg-white py-2 pl-9 pr-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#1E3A5F] focus:outline-none md:w-64"
          />
        </div>
      </div>

      {/* Data Table / Reference Cards */}
      {activeSection === "training" ? (
        <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white">
          <table className="w-full min-w-[720px] text-left text-sm">
            <thead className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-600">
              <tr>
                <th className="px-4 py-3">ID</th>
                <th className="px-4 py-3">Category</th>
                <th className="px-4 py-3">Clause Text & Label Rationale</th>
                <th className="px-4 py-3 text-right">Risk Label</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {filteredTraining.map((row) => (
                <tr key={row.clause_id} className="align-top hover:bg-slate-50/70">
                  <td className="px-4 py-3 font-mono text-xs text-slate-500 whitespace-nowrap">
                    {row.clause_id}
                  </td>
                  <td className="px-4 py-3 text-xs font-medium text-slate-800 whitespace-nowrap">
                    {row.category}
                  </td>
                  <td className="px-4 py-3 space-y-1">
                    <p className="text-sm leading-relaxed text-slate-900">{row.clause_text}</p>
                    <p className="text-xs text-slate-500">Rationale: {row.label_rationale}</p>
                  </td>
                  <td
                    className={`px-4 py-3 text-right font-mono text-xs font-semibold whitespace-nowrap ${RISK_LABEL_COLOR[row.risk_level]}`}
                  >
                    {row.risk_level}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="divide-y divide-slate-200 rounded-xl border border-slate-200 bg-white">
          {filteredRefs.map((ref) => (
            <div key={ref.id} className="space-y-2 p-6">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">
                  <span className="mr-2 font-mono text-xs text-slate-500">{ref.id}</span>
                  {ref.title}
                </h3>
                <span className="text-xs text-slate-500">
                  {ref.category} · {ref.risk_profile}
                </span>
              </div>
              <p className="text-sm leading-relaxed text-slate-700">{ref.text}</p>
              <p className="text-xs text-slate-500">Guidance: {ref.guidance}</p>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
