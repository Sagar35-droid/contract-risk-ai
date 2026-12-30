import "dotenv/config";
import express from "express";
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";
import { GoogleGenAI } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PYTHON_REPO_DIR = path.resolve(__dirname, "contract-risk-ai");
const REFERENCE_PATH = path.join(PYTHON_REPO_DIR, "data", "raw", "reference_clauses.json");
const DATASET_PATH = path.join(PYTHON_REPO_DIR, "data", "raw", "contract_clauses.csv");
const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === "production";

interface ReferenceClause {
  id: string;
  category: string;
  title: string;
  risk_profile: string;
  text: string;
  guidance: string;
  similarity_score?: number;
}

interface SegmentedClause {
  clause_number: string;
  heading: string;
  category: string;
  clause_text: string;
}

type RiskLevel = "LOW" | "MEDIUM" | "HIGH";

const CATEGORY_KEYWORDS: Record<string, string[]> = {
  "Limitation of Liability": [
    "liability",
    "consequential damages",
    "indirect damages",
    "cap",
    "aggregate liability",
    "disclaims all liability",
  ],
  Indemnification: ["indemnify", "indemnification", "hold harmless", "defend", "third-party claim"],
  Termination: ["terminate", "termination", "material breach", "cure period", "suspend", "exit fee", "cancel"],
  "Auto-Renewal": ["auto-renew", "automatically renew", "renewal", "non-renewal", "evergreen", "successive"],
  Confidentiality: ["confidential", "non-disclosure", "trade secret", "proprietary information"],
  "Intellectual Property": ["intellectual property", "copyright", "patent", "trademark", "deliverables", "royalty-free", "license"],
  "Payment Terms": ["invoice", "payment", "net 30", "net 60", "late fee", "interest", "non-refundable", "fees", "retainer"],
  "Data Privacy & Security": ["personal data", "breach", "soc 2", "iso 27001", "gdpr", "encryption", "sub-processor", "security incident", "ransomware", "stored data"],
  "Governing Law & Dispute": ["governing law", "jurisdiction", "arbitration", "jury", "venue", "dispute", "delaware", "statute of limitations"],
  "Warranties & SLA": ["warranty", "warranties", "uptime", "service level", "sla", "as is", "merchantability", "downtime"],
  "Non-Compete & Exclusivity": ["non-compete", "non-solicitation", "exclusive", "exclusivity", "competing"],
  "Assignment & Modification": ["assign", "assignment", "amend", "amendment", "modify", "modification", "entire agreement"],
  "Force Majeure": ["force majeure", "beyond reasonable control", "act of god", "natural disaster"],
};

const RISK_SIGNAL_TERMS = [
  "unlimited",
  "own negligence",
  "gross negligence",
  "without notice",
  "non-refundable",
  "perpetual",
  "irrevocable",
  "unilateral",
  "sell, rent",
  "waives the right",
  "permanently barred",
  "no obligation to notify",
  "modify any term",
  "disclaims all liability",
  "as is",
  "sole and exclusive remedy",
  "exit fee",
  "120 days",
  "certified mail",
  "accelerate",
  "ten percent",
  "mutual",
  "thirty (30) days",
  "reasonable care",
  "good faith",
  "soc 2",
  "72 hours",
];

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || !apiKey.trim()) {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { "User-Agent": "aistudio-build" } },
  });
}

function loadReferenceClauses(): ReferenceClause[] {
  if (!fs.existsSync(REFERENCE_PATH)) return [];
  const raw = fs.readFileSync(REFERENCE_PATH, "utf-8");
  const parsed = JSON.parse(raw);
  return Array.isArray(parsed) ? parsed : [];
}

function parseCsvLine(line: string): string[] {
  const cols: string[] = [];
  let current = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"' && line[i + 1] === '"' && inQuotes) {
      current += '"';
      i += 1;
    } else if (ch === '"') {
      inQuotes = !inQuotes;
    } else if (ch === "," && !inQuotes) {
      cols.push(current);
      current = "";
    } else {
      current += ch;
    }
  }
  cols.push(current);
  return cols;
}

function loadDatasetRows() {
  if (!fs.existsSync(DATASET_PATH)) return [];
  const lines = fs
    .readFileSync(DATASET_PATH, "utf-8")
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0);
  if (lines.length < 2) return [];
  return lines.slice(1).map((line) => {
    const [clause_id = "", category = "", clause_text = "", risk_level = "LOW", label_rationale = ""] =
      parseCsvLine(line);
    const normalizedRisk: RiskLevel =
      risk_level === "HIGH" || risk_level === "MEDIUM" ? risk_level : "LOW";
    return { clause_id, category, clause_text, risk_level: normalizedRisk, label_rationale };
  });
}

function identifyCategory(text: string, heading = ""): string {
  const haystack = `${heading} ${text}`.toLowerCase();
  let best = "General Provisions";
  let bestScore = 0;
  for (const [category, keywords] of Object.entries(CATEGORY_KEYWORDS)) {
    const score = keywords.reduce((acc, kw) => acc + (haystack.includes(kw) ? 1 : 0), 0);
    if (score > bestScore) {
      bestScore = score;
      best = category;
    }
  }
  return best;
}

function segmentClauses(rawText: string): SegmentedClause[] {
  const normalized = rawText.replace(/\r\n/g, "\n").replace(/\r/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
  if (!normalized) return [];

  const sectionSplitter = /(?=(?:^|\n)(?:(?:SECTION|Section|ARTICLE|Article|CLAUSE|Clause)\s+\d+(?:\.\d+)*[:.\-\s]+|\d+(?:\.\d+)*\.\s+[A-Z][A-Za-z0-9,&/\-\s]{2,60}(?:[:.]|\n)|[A-Z][A-Z\s,&/\-]{4,50}(?:\n|$)))/;
  let blocks = normalized
    .split(sectionSplitter)
    .map((b) => b.trim())
    .filter((b) => b.length >= 35);

  if (blocks.length <= 1) {
    blocks = normalized
      .split(/\n\s*\n/)
      .map((b) => b.trim())
      .filter((b) => b.length >= 35);
  }

  return blocks.slice(0, 24).map((block, index) => {
    const lines = block.split("\n").map((l) => l.trim()).filter(Boolean);
    const first = lines[0] ?? "";
    const match = first.match(/^(?:(?:SECTION|Section|ARTICLE|Article|CLAUSE|Clause)\s+)?(\d+(?:\.\d+)*)[.)\s:\-]*(.+)?$/);
    let clause_number = String(index + 1);
    let heading = `Clause ${index + 1}`;
    let clause_text = block;

    if (match) {
      clause_number = match[1];
      const remainder = (match[2] ?? "").replace(/^[ :.-]+|[ :.-]+$/g, "");
      if (lines.length > 1 && remainder.length <= 65) {
        heading = remainder || `Section ${clause_number}`;
        clause_text = lines.slice(1).join(" ").trim();
      } else {
        const inline = remainder.match(/^([A-Za-z][A-Za-z0-9,&/\-\s]{2,55})[:.]\s+(.*)$/);
        if (inline) {
          heading = inline[1].trim();
          clause_text = [inline[2].trim(), ...lines.slice(1)].join(" ").trim();
        } else {
          heading = `Section ${clause_number}`;
          clause_text = [remainder, ...lines.slice(1)].join(" ").trim();
        }
      }
    } else if (lines.length > 1 && first.length <= 60 && (first === first.toUpperCase() || first.endsWith(":"))) {
      heading = first.replace(/:$/, "");
      clause_text = lines.slice(1).join(" ").trim();
    }

    const category = identifyCategory(clause_text, heading);
    if (heading.startsWith("Clause ") || heading.startsWith("Section ")) {
      heading = category !== "General Provisions" ? category : heading;
    }

    return { clause_number, heading, category, clause_text };
  });
}

function tokenize(text: string): string[] {
  return (text.toLowerCase().match(/[a-z0-9]+/g) ?? []).filter((t) => t.length > 1);
}

function retrieveReferences(
  queryText: string,
  categoryHint: string,
  refs: ReferenceClause[],
  topK: number
): ReferenceClause[] {
  if (refs.length === 0) return [];
  const docs = refs.map((r) => tokenize(`${r.category} ${r.title} ${r.text} ${r.guidance}`));
  const df = new Map<string, number>();
  for (const tokens of docs) {
    for (const token of new Set(tokens)) {
      df.set(token, (df.get(token) ?? 0) + 1);
    }
  }
  const N = docs.length;
  const toVec = (tokens: string[]) => {
    const tf = new Map<string, number>();
    for (const t of tokens) tf.set(t, (tf.get(t) ?? 0) + 1);
    const vec = new Map<string, number>();
    let normSq = 0;
    for (const [term, count] of tf.entries()) {
      const idf = Math.log((N + 1) / ((df.get(term) ?? 0) + 1)) + 1;
      const w = (1 + Math.log(count)) * idf;
      vec.set(term, w);
      normSq += w * w;
    }
    const norm = Math.sqrt(normSq) || 1;
    for (const [k, v] of vec.entries()) vec.set(k, v / norm);
    return vec;
  };

  const qVec = toVec(tokenize(`${categoryHint} ${categoryHint} ${queryText}`));
  const scored = refs.map((ref, idx) => {
    const dVec = toVec(docs[idx]);
    let dot = 0;
    for (const [term, w] of qVec.entries()) {
      const dw = dVec.get(term);
      if (dw) dot += w * dw;
    }
    return { ...ref, similarity_score: Math.round(dot * 10000) / 10000 };
  });

  scored.sort((a, b) => (b.similarity_score ?? 0) - (a.similarity_score ?? 0));
  return scored.slice(0, Math.min(Math.max(1, topK), refs.length));
}

function extractSignalTerms(text: string): string[] {
  const lowered = text.toLowerCase();
  return RISK_SIGNAL_TERMS.filter((term) => lowered.includes(term)).slice(0, 6);
}

function walkRepoFiles(dir: string, root: string, out: Array<{ path: string; name: string; size: number; group: string }> = []) {
  if (!fs.existsSync(dir)) return out;
  const skip = new Set(["__pycache__", ".venv", "venv", ".pytest_cache"]);
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (skip.has(entry.name)) continue;
    const full = path.join(dir, entry.name);
    const rel = path.relative(root, full).split(path.sep).join("/");
    if (entry.isDirectory()) {
      walkRepoFiles(full, root, out);
    } else if (entry.name !== ".gitkeep") {
      const parts = rel.split("/");
      const group = parts.length > 1 ? parts[0] : "root";
      out.push({ path: rel, name: entry.name, size: fs.statSync(full).size, group });
    }
  }
  return out;
}

const app = express();
app.use(express.json({ limit: "15mb" }));

app.get("/api/health", (_req, res) => {
  res.json({
    status: "ok",
    gemini_configured: Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim()),
    reference_clause_count: loadReferenceClauses().length,
    training_clause_count: loadDatasetRows().length,
  });
});

app.get("/api/dataset", (_req, res) => {
  try {
    const training_clauses = loadDatasetRows();
    const reference_clauses = loadReferenceClauses();
    const class_distribution: Record<RiskLevel, number> = { LOW: 0, MEDIUM: 0, HIGH: 0 };
    for (const row of training_clauses) {
      class_distribution[row.risk_level] += 1;
    }
    res.json({ training_clauses, reference_clauses, class_distribution });
  } catch (err) {
    console.error("Dataset load error:", err);
    res.status(500).json({ error: "Failed to load educational dataset files." });
  }
});

app.get("/api/repo/tree", (_req, res) => {
  try {
    const files = walkRepoFiles(PYTHON_REPO_DIR, PYTHON_REPO_DIR).sort((a, b) =>
      a.path.localeCompare(b.path)
    );
    res.json({ files });
  } catch (err) {
    console.error("Repo tree error:", err);
    res.status(500).json({ error: "Failed to inspect contract-risk-ai directory." });
  }
});

app.get("/api/repo/file", (req, res) => {
  const relPath = String(req.query.path ?? "").trim();
  if (!relPath || relPath.includes("..") || path.isAbsolute(relPath)) {
    res.status(400).json({ error: "Invalid file path." });
    return;
  }
  const resolved = path.resolve(PYTHON_REPO_DIR, relPath);
  if (!resolved.startsWith(PYTHON_REPO_DIR + path.sep) || !fs.existsSync(resolved) || fs.statSync(resolved).isDirectory()) {
    res.status(404).json({ error: "File not found." });
    return;
  }
  const content = fs.readFileSync(resolved, "utf-8");
  res.json({ path: relPath, content });
});

app.post("/api/extract-pdf", async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({
      error: "GEMINI_API_KEY is not configured in the server environment. Check Settings > Secrets.",
    });
    return;
  }

  const base64Data = String(req.body?.base64 ?? "").trim();
  const filename = String(req.body?.filename ?? "contract.pdf").trim();
  if (!base64Data) {
    res.status(400).json({ error: "Missing base64 PDF payload." });
    return;
  }

  try {
    const buffer = Buffer.from(base64Data, "base64");
    if (buffer.length > 10 * 1024 * 1024) {
      res.status(413).json({ error: "PDF file exceeds the 10 MB upload limit." });
      return;
    }
    if (!buffer.subarray(0, 5).toString("ascii").startsWith("%PDF-")) {
      res.status(400).json({ error: `File '${filename}' is not a valid PDF document.` });
      return;
    }

    const interaction = await ai.interactions.create({
      model: "gemini-helium",
      input: [
        {
          type: "document",
          mime_type: "application/pdf",
          data: base64Data,
        },
        {
          type: "text",
          text: "Extract the full contract text verbatim, preserving section numbers, headings, and paragraph breaks. Do not summarize or add commentary. Output only the extracted contract text.",
        },
      ],
      store: false,
    });

    const extractedText = (interaction.output_text ?? "").trim();
    if (extractedText.length < 40) {
      res.status(422).json({
        error: "Could not extract meaningful text from this PDF. It may be blank or unreadable.",
      });
      return;
    }
    res.json({ filename, text: extractedText, char_count: extractedText.length });
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : "PDF extraction failed.";
    console.error("PDF extract error:", err);
    res.status(502).json({ error: `PDF text extraction failed: ${message}` });
  }
});

app.post("/api/analyze-contract", async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({
      error: "GEMINI_API_KEY is not configured in the server environment. Check Settings > Secrets.",
    });
    return;
  }

  const contractText = String(req.body?.contract_text ?? "").trim();
  const filename = String(req.body?.filename ?? "contract.txt").trim() || "contract.txt";
  const topK = Math.min(Math.max(Number(req.body?.top_k) || 3, 1), 5);

  if (contractText.length < 40) {
    res.status(400).json({
      error: "Please provide at least 40 characters of contract text or upload a valid PDF.",
    });
    return;
  }

  const clauses = segmentClauses(contractText);
  if (clauses.length === 0) {
    res.status(422).json({ error: "No analyzable contract clauses were detected." });
    return;
  }

  const referenceCorpus = loadReferenceClauses();
  const enrichedClauses = clauses.map((c) => ({
    ...c,
    signal_terms: extractSignalTerms(c.clause_text),
    retrieved_references: retrieveReferences(c.clause_text, c.category, referenceCorpus, topK),
  }));

  const promptPayload = enrichedClauses.map((c) => ({
    clause_number: c.clause_number,
    heading: c.heading,
    category: c.category,
    clause_text: c.clause_text.slice(0, 1500),
    retrieved_reference_ids: c.retrieved_references.map((r) => ({
      id: r.id,
      title: r.title,
      guidance: r.guidance,
      text: r.text,
    })),
  }));

  try {
    const interaction = await ai.interactions.create({
      model: "gemini-helium",
      system_instruction:
        "You are an educational contract risk-screening engine. For each supplied clause, classify its commercial risk as LOW, MEDIUM, or HIGH, provide a confidence score between 0.50 and 0.98, explain why it poses potential risk, suggest balanced negotiation wording, and cite ONLY exact reference IDs present in that clause's retrieved_reference_ids list. Never invent reference clauses and never claim a clause is legally invalid or illegal without sufficient context. Return valid JSON matching the schema.",
      input: JSON.stringify({ clauses: promptPayload }),
      store: false,
      response_format: {
        type: "text",
        mime_type: "application/json",
        schema: {
          type: "object",
          properties: {
            evaluations: {
              type: "array",
              items: {
                type: "object",
                properties: {
                  clause_number: { type: "string" },
                  risk_level: { type: "string", enum: ["LOW", "MEDIUM", "HIGH"] },
                  confidence: { type: "number" },
                  risk_explanation: { type: "string" },
                  potential_risk_reason: { type: "string" },
                  suggested_improvement: { type: "string" },
                  cited_reference_ids: {
                    type: "array",
                    items: { type: "string" },
                  },
                  caution_note: { type: "string" },
                },
                required: [
                  "clause_number",
                  "risk_level",
                  "confidence",
                  "risk_explanation",
                  "potential_risk_reason",
                  "suggested_improvement",
                  "cited_reference_ids",
                  "caution_note",
                ],
              },
            },
          },
          required: ["evaluations"],
        },
      },
    });

    const jsonText = (interaction.output_text ?? "").trim();
    if (!jsonText) {
      throw new Error("Gemini returned an empty response.");
    }
    const parsed = JSON.parse(jsonText) as {
      evaluations?: Array<{
        clause_number: string;
        risk_level: RiskLevel;
        confidence: number;
        risk_explanation: string;
        potential_risk_reason: string;
        suggested_improvement: string;
        cited_reference_ids: string[];
        caution_note: string;
      }>;
    };

    const evalMap = new Map(
      (parsed.evaluations ?? []).map((ev) => [String(ev.clause_number), ev])
    );

    const distribution: Record<RiskLevel, number> = { LOW: 0, MEDIUM: 0, HIGH: 0 };
    const finalClauses = enrichedClauses.map((clause, idx) => {
      const ev = evalMap.get(String(clause.clause_number)) ?? parsed.evaluations?.[idx];
      if (!ev) {
        throw new Error(`Missing model evaluation for clause ${clause.clause_number}.`);
      }
      const allowedIds = new Set(clause.retrieved_references.map((r) => r.id));
      const riskLevel: RiskLevel =
        ev.risk_level === "HIGH" || ev.risk_level === "MEDIUM" ? ev.risk_level : "LOW";
      distribution[riskLevel] += 1;
      const confidence = Math.min(0.99, Math.max(0.35, Number(ev.confidence) || 0.75));
      return {
        clause_number: clause.clause_number,
        heading: clause.heading,
        category: clause.category,
        clause_text: clause.clause_text,
        risk_level: riskLevel,
        confidence,
        signal_terms: clause.signal_terms,
        risk_explanation: ev.risk_explanation,
        potential_risk_reason: ev.potential_risk_reason,
        suggested_improvement: ev.suggested_improvement,
        retrieved_references: clause.retrieved_references,
        cited_reference_ids: (ev.cited_reference_ids ?? []).filter((id) => allowedIds.has(id)),
        caution_note: ev.caution_note,
      };
    });

    const total = finalClauses.length;
    const score =
      Math.round(
        ((distribution.LOW * 15 + distribution.MEDIUM * 55 + distribution.HIGH * 95) / total) * 10
      ) / 10;
    const overall_risk_level: RiskLevel =
      distribution.HIGH >= Math.max(2, Math.floor(total * 0.25)) || score >= 65
        ? "HIGH"
        : distribution.HIGH >= 1 || distribution.MEDIUM >= 1 || score >= 35
          ? "MEDIUM"
          : "LOW";

    res.json({
      analysis_id: crypto.randomBytes(8).toString("hex"),
      filename,
      created_at: new Date().toISOString(),
      overall_risk_score: score,
      overall_risk_level,
      total_clauses: total,
      risk_distribution: distribution,
      clauses: finalClauses,
      disclaimer:
        "Educational risk-screening tool only. Not legal advice and not a replacement for review by a qualified attorney.",
    });
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : "Analysis failed.";
    console.error("Analyze contract error:", err);
    res.status(502).json({ error: `Contract analysis failed: ${message}` });
  }
});

async function startServer() {
  if (!IS_PROD) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, "dist");
    app.use(express.static(distDir));
    app.get("/{*splat}", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Contract Risk AI server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Server failed to start:", err);
  process.exit(1);
});
