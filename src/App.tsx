import { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, Clock, FileUp, Loader2, Trash2 } from "lucide-react";
import { AnalysisView } from "./components/AnalysisView";
import { DatasetView } from "./components/DatasetView";
import { RepoExplorerView } from "./components/RepoExplorerView";
import type { ContractAnalysisResult } from "./types";
import { SAMPLE_CONTRACT_TEXT } from "./utils/sampleContract";

type ActiveTab = "workbench" | "dataset" | "repo";

const HISTORY_STORAGE_KEY = "contract_risk_ai_history_v1";

function loadHistory(): ContractAnalysisResult[] {
  try {
    const raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(0, 10) : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("workbench");
  const [contractText, setContractText] = useState("");
  const [filename, setFilename] = useState("contract_draft.txt");
  const [topK, setTopK] = useState(3);
  const [extractingPdf, setExtractingPdf] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [currentAnalysis, setCurrentAnalysis] = useState<ContractAnalysisResult | null>(null);
  const [history, setHistory] = useState<ContractAnalysisResult[]>(() => loadHistory());
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    try {
      window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(history.slice(0, 10)));
    } catch {
      // Ignore storage quota restrictions.
    }
  }, [history]);

  const handleLoadSample = () => {
    setError(null);
    setFilename("sample_vendor_msa.txt");
    setContractText(SAMPLE_CONTRACT_TEXT);
  };

  const handleNewAnalysis = () => {
    setActiveTab("workbench");
    setCurrentAnalysis(null);
    setError(null);
  };

  const handleFileUpload = useCallback(async (file: File | undefined) => {
    if (!file) return;
    setError(null);
    setFilename(file.name);

    const lower = file.name.toLowerCase();
    if (lower.endsWith(".txt") || lower.endsWith(".md")) {
      const text = await file.text();
      setContractText(text);
      return;
    }

    if (!lower.endsWith(".pdf")) {
      setError("Unsupported file type. Upload a PDF, TXT, or Markdown contract file.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("PDF file exceeds the 10 MB upload limit.");
      return;
    }

    setExtractingPdf(true);
    try {
      const arrayBuffer = await file.arrayBuffer();
      const bytes = new Uint8Array(arrayBuffer);
      let binary = "";
      for (let i = 0; i < bytes.byteLength; i += 1) {
        binary += String.fromCharCode(bytes[i]);
      }
      const base64 = window.btoa(binary);

      const response = await fetch("/api/extract-pdf", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: file.name, base64 }),
      });
      const payload = (await response.json()) as { text?: string; error?: string };
      if (!response.ok || !payload.text) {
        throw new Error(payload.error || "Failed to extract text from PDF.");
      }
      setContractText(payload.text);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "PDF extraction failed.");
    } finally {
      setExtractingPdf(false);
    }
  }, []);

  const handleAnalyze = async () => {
    const trimmed = contractText.trim();
    if (trimmed.length < 40) {
      setError("Please upload a contract or paste at least 40 characters before analyzing.");
      return;
    }

    setError(null);
    setAnalyzing(true);
    try {
      const response = await fetch("/api/analyze-contract", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename,
          contract_text: trimmed,
          top_k: topK,
        }),
      });
      const payload = (await response.json()) as ContractAnalysisResult & { error?: string };
      if (!response.ok || !payload.analysis_id) {
        throw new Error(payload.error || "Contract analysis failed.");
      }
      setCurrentAnalysis(payload);
      setHistory((prev) => [payload, ...prev.filter((item) => item.analysis_id !== payload.analysis_id)].slice(0, 10));
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Unexpected error analyzing contract.");
    } finally {
      setAnalyzing(false);
    }
  };

  const handleDeleteHistoryItem = (analysisId: string) => {
    setHistory((prev) => prev.filter((item) => item.analysis_id !== analysisId));
    if (currentAnalysis?.analysis_id === analysisId) {
      setCurrentAnalysis(null);
    }
  };

  return (
    <div className="min-h-screen bg-[#F8F9FB] text-[#0F172A] flex flex-col">
      {/* Top Bar Contract: exactly 3 zones separated by gap-8 */}
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-8 px-6 py-4">
          <button
            type="button"
            onClick={() => setActiveTab("workbench")}
            className="font-display text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            Contract Risk AI
          </button>

          <nav className="flex items-center gap-6 text-sm font-medium text-slate-600" aria-label="Primary navigation">
            <button
              type="button"
              onClick={() => setActiveTab("workbench")}
              className={`whitespace-nowrap shrink-0 border-b-2 py-1 transition-colors ${
                activeTab === "workbench"
                  ? "border-[#1E3A5F] text-slate-900"
                  : "border-transparent hover:text-slate-900"
              }`}
            >
              Workbench
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("dataset")}
              className={`whitespace-nowrap shrink-0 border-b-2 py-1 transition-colors ${
                activeTab === "dataset"
                  ? "border-[#1E3A5F] text-slate-900"
                  : "border-transparent hover:text-slate-900"
              }`}
            >
              Dataset &amp; RAG
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("repo")}
              className={`whitespace-nowrap shrink-0 border-b-2 py-1 transition-colors ${
                activeTab === "repo"
                  ? "border-[#1E3A5F] text-slate-900"
                  : "border-transparent hover:text-slate-900"
              }`}
            >
              Python Project
            </button>
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={handleNewAnalysis}
              className="rounded-lg bg-[#1E3A5F] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#162C49] whitespace-nowrap shrink-0"
            >
              New Analysis
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-6 py-10">
        {activeTab === "workbench" && (
          <div className="space-y-10">
            {/* Hero Intro */}
            <section className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
              <div className="max-w-3xl space-y-2">
                <p className="text-xs font-medium text-slate-500">
                  Educational risk screening · Clause segmentation, reference RAG, and structured review
                </p>
                <h1 className="text-3xl font-bold tracking-tight text-slate-900 md:text-4xl">
                  Intelligent Contract Analysis &amp; Risk Detection
                </h1>
                <p className="text-base leading-relaxed text-slate-600">
                  Upload a PDF contract or paste agreement text to segment clauses, classify
                  commercial exposure (Low, Medium, or High), retrieve balanced reference clauses,
                  and export a grounded assessment report. Not legal advice.
                </p>
              </div>
              <button
                type="button"
                onClick={handleLoadSample}
                className="self-start rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-800 transition-colors hover:bg-slate-50 whitespace-nowrap shrink-0 md:self-auto"
              >
                Load Sample Contract
              </button>
            </section>

            {/* Input Panel */}
            <section className="grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1fr)_320px]">
              <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-6">
                {/* Upload Dropzone */}
                <div
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault();
                    const file = e.dataTransfer.files?.[0];
                    void handleFileUpload(file);
                  }}
                  className="flex flex-col items-center justify-between gap-4 rounded-lg border border-dashed border-slate-300 bg-slate-50/70 px-6 py-5 sm:flex-row"
                >
                  <div className="flex items-center gap-3">
                    <FileUp className="h-5 w-5 shrink-0 text-[#1E3A5F]" aria-hidden="true" />
                    <div>
                      <p className="text-sm font-medium text-slate-900">
                        {extractingPdf
                          ? "Extracting PDF text..."
                          : "Drop a PDF, TXT, or Markdown contract"}
                      </p>
                      <p className="text-xs text-slate-500">
                        Current file: <span className="font-mono text-slate-700">{filename}</span> · Max 10 MB
                      </p>
                    </div>
                  </div>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".pdf,.txt,.md,application/pdf,text/plain"
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      void handleFileUpload(file);
                      e.target.value = "";
                    }}
                  />
                  <button
                    type="button"
                    disabled={extractingPdf}
                    onClick={() => fileInputRef.current?.click()}
                    className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-medium text-slate-800 transition-colors hover:bg-slate-50 disabled:opacity-60 whitespace-nowrap shrink-0"
                  >
                    {extractingPdf ? "Reading PDF..." : "Choose File"}
                  </button>
                </div>

                {/* Textarea */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <label
                      htmlFor="contract-text-input"
                      className="text-xs font-semibold text-slate-700"
                    >
                      Contract Text
                    </label>
                    <span className="font-mono text-xs text-slate-400 tabular-nums">
                      {contractText.length.toLocaleString()} chars
                    </span>
                  </div>
                  <textarea
                    id="contract-text-input"
                    rows={11}
                    value={contractText}
                    onChange={(e) => setContractText(e.target.value)}
                    placeholder="Paste numbered contract clauses here, upload a PDF above, or click Load Sample Contract..."
                    className="w-full rounded-lg border border-slate-300 bg-white p-4 font-sans text-sm leading-relaxed text-slate-900 placeholder:text-slate-400 focus:border-[#1E3A5F] focus:outline-none focus:ring-2 focus:ring-[#1E3A5F]/15"
                  />
                </div>

                {error && (
                  <div
                    role="alert"
                    className="flex items-start gap-2.5 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-[#B91C1C]"
                  >
                    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>{error}</span>
                  </div>
                )}

                <div className="flex flex-col gap-3 border-t border-slate-100 pt-4 sm:flex-row sm:items-center sm:justify-between">
                  <label className="flex items-center gap-3 text-xs font-medium text-slate-600">
                    Reference clauses per clause
                    <select
                      value={topK}
                      onChange={(e) => setTopK(Number(e.target.value))}
                      className="rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-800 focus:border-[#1E3A5F] focus:outline-none"
                    >
                      {[1, 2, 3, 4, 5].map((n) => (
                        <option key={n} value={n}>
                          {n}
                        </option>
                      ))}
                    </select>
                  </label>

                  <div className="flex items-center gap-3">
                    {contractText && (
                      <button
                        type="button"
                        onClick={() => {
                          setContractText("");
                          setFilename("contract_draft.txt");
                          setError(null);
                        }}
                        className="rounded-lg px-3 py-2 text-xs font-medium text-slate-600 hover:bg-slate-100 hover:text-slate-900 whitespace-nowrap"
                      >
                        Clear Text
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={analyzing || extractingPdf || contractText.trim().length < 40}
                      onClick={() => void handleAnalyze()}
                      className="inline-flex items-center gap-2 rounded-lg bg-[#1E3A5F] px-5 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#162C49] disabled:cursor-not-allowed disabled:opacity-55 whitespace-nowrap"
                    >
                      {analyzing && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
                      {analyzing ? "Analyzing Contract..." : "Analyze Contract"}
                    </button>
                  </div>
                </div>
              </div>

              {/* Right rail: Recent analyses + Pipeline summary */}
              <aside className="space-y-6">
                <div className="rounded-xl border border-slate-200 bg-white p-5">
                  <div className="flex items-center gap-2 text-xs font-semibold text-slate-800">
                    <Clock className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
                    Recent Analyses
                  </div>
                  {history.length === 0 ? (
                    <p className="mt-3 text-xs leading-relaxed text-slate-500">
                      Completed contract reviews will appear here so you can reopen or export them later.
                    </p>
                  ) : (
                    <ul className="mt-3 divide-y divide-slate-100">
                      {history.map((item) => (
                        <li
                          key={item.analysis_id}
                          className="flex items-center justify-between gap-2 py-2.5"
                        >
                          <button
                            type="button"
                            onClick={() => setCurrentAnalysis(item)}
                            className="min-w-0 flex-1 text-left"
                          >
                            <p className="truncate text-xs font-medium text-slate-900 hover:text-[#1E3A5F]">
                              {item.filename}
                            </p>
                            <p className="mt-0.5 font-mono text-[11px] text-slate-500 tabular-nums">
                              {item.overall_risk_level} · {item.overall_risk_score.toFixed(1)}/100 ·{" "}
                              {item.total_clauses} clauses
                            </p>
                          </button>
                          <button
                            type="button"
                            onClick={() => handleDeleteHistoryItem(item.analysis_id)}
                            aria-label={`Remove ${item.filename} from history`}
                            className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                          >
                            <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-3">
                  <h2 className="text-xs font-semibold text-slate-800">
                    Analysis Pipeline Steps
                  </h2>
                  <ol className="space-y-2 text-xs leading-relaxed text-slate-600">
                    <li>01. PDF or plain-text validation and extraction</li>
                    <li>02. Legal section &amp; category segmentation</li>
                    <li>03. Reference clause retrieval (TF-IDF / FAISS RAG)</li>
                    <li>04. Grounded LOW / MEDIUM / HIGH risk explanation</li>
                    <li>05. Exportable Markdown and JSON report generation</li>
                  </ol>
                  <button
                    type="button"
                    onClick={() => setActiveTab("repo")}
                    className="text-xs font-medium text-[#1E3A5F] hover:underline"
                  >
                    Inspect Python source project →
                  </button>
                </div>
              </aside>
            </section>

            {/* Results Area */}
            {analyzing && (
              <div className="rounded-xl border border-slate-200 bg-white p-10 text-center space-y-2">
                <Loader2 className="mx-auto h-6 w-6 animate-spin text-[#1E3A5F]" aria-hidden="true" />
                <p className="text-sm font-medium text-slate-900">
                  Segmenting clauses and grounding risk explanations...
                </p>
                <p className="text-xs text-slate-500">
                  Retrieving matching reference clauses from the 16-clause library.
                </p>
              </div>
            )}

            {!analyzing && currentAnalysis && <AnalysisView analysis={currentAnalysis} />}
          </div>
        )}

        {activeTab === "dataset" && <DatasetView />}
        {activeTab === "repo" && <RepoExplorerView />}
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-col gap-2 px-6 py-5 text-xs text-slate-500 sm:flex-row sm:items-center sm:justify-between">
          <p>Contract Risk AI · Educational contract risk-screening system (Master Prompt 1/2).</p>
          <p>Not legal advice. Consult a qualified attorney before signing agreements.</p>
        </div>
      </footer>
    </div>
  );
}
