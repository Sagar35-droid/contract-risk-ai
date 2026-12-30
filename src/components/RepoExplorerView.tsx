import { useEffect, useMemo, useState } from "react";
import { Check, Copy, FileCode2, Folder } from "lucide-react";
import type { RepoFileEntry } from "../types";

const POWERSHELL_COMMANDS = [
  {
    label: "1. Setup virtual environment & install dependencies",
    code: `cd contract-risk-ai\npython -m venv .venv\n.\\.venv\\Scripts\\Activate.ps1\npython -m pip install --upgrade pip\npip install -r requirements.txt\nCopy-Item .env.example .env`,
  },
  {
    label: "2. Train & evaluate ML models (Logistic Regression vs Random Forest)",
    code: `python -m ml.train\npython -m ml.evaluate`,
  },
  {
    label: "3. Build FAISS vector index for RAG",
    code: `python -m rag.retriever`,
  },
  {
    label: "4. Start FastAPI backend",
    code: `uvicorn main:app --reload --host 127.0.0.1 --port 8000`,
  },
  {
    label: "5. Start Streamlit frontend (in a second terminal)",
    code: `.\\.venv\\Scripts\\Activate.ps1\nstreamlit run frontend/app.py`,
  },
  {
    label: "6. Run Pytest suite",
    code: `pytest -v`,
  },
];

export function RepoExplorerView() {
  const [files, setFiles] = useState<RepoFileEntry[]>([]);
  const [selectedPath, setSelectedPath] = useState<string>("main.py");
  const [fileContent, setFileContent] = useState<string>("");
  const [loadingFile, setLoadingFile] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/repo/tree")
      .then(async (res) => {
        if (!res.ok) throw new Error("Failed to read project tree.");
        return (await res.json()) as { files: RepoFileEntry[] };
      })
      .then((payload) => {
        setFiles(payload.files);
        if (payload.files.length > 0 && !payload.files.some((f) => f.path === "main.py")) {
          setSelectedPath(payload.files[0].path);
        }
      })
      .catch((err: unknown) =>
        setError(err instanceof Error ? err.message : "Failed to load Python repo tree.")
      );
  }, []);

  useEffect(() => {
    if (!selectedPath) return;
    setLoadingFile(true);
    fetch(`/api/repo/file?path=${encodeURIComponent(selectedPath)}`)
      .then(async (res) => {
        if (!res.ok) throw new Error("Unable to load file.");
        return (await res.json()) as { path: string; content: string };
      })
      .then((payload) => setFileContent(payload.content))
      .catch(() => setFileContent("// Failed to load file contents."))
      .finally(() => setLoadingFile(false));
  }, [selectedPath]);

  const groupedFiles = useMemo(() => {
    const map = new Map<string, RepoFileEntry[]>();
    for (const file of files) {
      const list = map.get(file.group) ?? [];
      list.push(file);
      map.set(file.group, list);
    }
    return Array.from(map.entries()).sort(([a], [b]) => {
      if (a === "root") return -1;
      if (b === "root") return 1;
      return a.localeCompare(b);
    });
  }, [files]);

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((curr) => (curr === id ? null : curr)), 1600);
    } catch {
      // Clipboard API unavailable in restricted iframe.
    }
  };

  return (
    <section className="space-y-8">
      <div className="space-y-2 border-b border-slate-200 pb-6">
        <p className="text-xs font-medium text-slate-500">
          Master Prompt 1/2 Deliverable · {files.length} files in /contract-risk-ai/
        </p>
        <h2 className="text-2xl font-semibold tracking-tight text-slate-900">
          Python Project Architecture & Setup
        </h2>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-600">
          Every module requested for the Python portfolio architecture (FastAPI,
          Streamlit, scikit-learn, NLTK/regex NLP, Sentence Transformers, FAISS,
          SQLite/SQLAlchemy, Gemini API, and Pytest) is saved inside{" "}
          <span className="font-mono">contract-risk-ai/</span> and preserved cleanly
          for Master Prompt 2/2.
        </p>
      </div>

      {/* PowerShell Commands */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
        {POWERSHELL_COMMANDS.map((cmd) => (
          <div
            key={cmd.label}
            className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-4"
          >
            <div className="flex items-start justify-between gap-2">
              <p className="text-xs font-semibold text-slate-800">{cmd.label}</p>
              <button
                type="button"
                onClick={() => handleCopy(cmd.label, cmd.code)}
                className="inline-flex shrink-0 items-center gap-1 rounded px-2 py-1 text-xs font-medium text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
                aria-label={`Copy command: ${cmd.label}`}
              >
                {copiedId === cmd.label ? (
                  <Check className="h-3.5 w-3.5 text-[#15803D]" aria-hidden="true" />
                ) : (
                  <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                )}
              </button>
            </div>
            <pre className="mt-3 overflow-x-auto rounded-lg bg-slate-900 p-3 font-mono text-[11px] leading-relaxed text-slate-100">
              <code>{cmd.code}</code>
            </pre>
          </div>
        ))}
      </div>

      {error && (
        <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-[#B91C1C]">
          {error}
        </div>
      )}

      {/* Split Repo Browser */}
      <div className="grid grid-cols-1 overflow-hidden rounded-xl border border-slate-200 bg-white lg:grid-cols-[280px_minmax(0,1fr)]">
        <aside className="max-h-[600px] overflow-y-auto border-b border-slate-200 bg-slate-50/70 p-4 lg:border-b-0 lg:border-r">
          <p className="mb-3 text-xs font-semibold text-slate-500">
            contract-risk-ai/
          </p>
          <div className="space-y-4">
            {groupedFiles.map(([group, groupItems]) => (
              <div key={group} className="space-y-1">
                {group !== "root" && (
                  <p className="flex items-center gap-1.5 px-2 py-0.5 text-xs font-semibold text-slate-700">
                    <Folder className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                    {group}/
                  </p>
                )}
                {groupItems.map((file) => {
                  const active = file.path === selectedPath;
                  return (
                    <button
                      key={file.path}
                      type="button"
                      onClick={() => setSelectedPath(file.path)}
                      className={`flex w-full items-center justify-between gap-2 rounded-md px-2.5 py-1.5 text-left text-xs transition-colors ${
                        active
                          ? "bg-[#1E3A5F] font-medium text-white"
                          : "text-slate-700 hover:bg-slate-200/70"
                      }`}
                    >
                      <span className="flex min-w-0 items-center gap-1.5">
                        <FileCode2
                          className={`h-3.5 w-3.5 shrink-0 ${
                            active ? "text-slate-200" : "text-slate-400"
                          }`}
                          aria-hidden="true"
                        />
                        <span className="truncate font-mono">{file.name}</span>
                      </span>
                      <span
                        className={`shrink-0 font-mono text-[10px] tabular-nums ${
                          active ? "text-slate-300" : "text-slate-400"
                        }`}
                      >
                        {(file.size / 1024).toFixed(1)}k
                      </span>
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
        </aside>

        <div className="flex min-w-0 flex-col">
          <div className="flex items-center justify-between gap-4 border-b border-slate-200 px-4 py-3">
            <p className="truncate font-mono text-xs font-medium text-slate-800">
              contract-risk-ai/{selectedPath}
            </p>
            <button
              type="button"
              onClick={() => handleCopy("active-file", fileContent)}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 whitespace-nowrap"
            >
              {copiedId === "active-file" ? (
                <>
                  <Check className="h-3.5 w-3.5 text-[#15803D]" aria-hidden="true" />
                  Copied
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                  Copy file
                </>
              )}
            </button>
          </div>
          <div className="max-h-[552px] overflow-auto bg-[#0F172A] p-4">
            {loadingFile ? (
              <p className="font-mono text-xs text-slate-400">Loading file...</p>
            ) : (
              <pre className="font-mono text-xs leading-relaxed text-slate-100">
                <code>{fileContent}</code>
              </pre>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
