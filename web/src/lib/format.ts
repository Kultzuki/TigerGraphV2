import type { AnswerLine, RunMeta, Status, TraceStep } from "./types";

export const STATUS_LABEL: Record<Status, string> = {
  answered: "Answered",
  partial: "Partial",
  not_in_corpus: "Not in corpus",
};

const PRICING = { input: 0.3, cache_hit: 0.006, output: 1.2 };

export const int = (n: number | null | undefined) =>
  n === null || n === undefined || Number.isNaN(n) ? "—" : Math.round(n).toLocaleString("en-US");

export const compact = (n: number) =>
  n >= 10_000 ? `${(n / 1000).toFixed(1)}k` : n >= 1000 ? `${(n / 1000).toFixed(2)}k` : `${Math.round(n)}`;

export const seconds = (ms: number | null | undefined) =>
  ms === null || ms === undefined ? "—" : ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)} s`;

export const usd = (n: number | null | undefined) =>
  n === null || n === undefined ? "—" : n < 0.01 ? `$${n.toFixed(4)}` : `$${n.toFixed(3)}`;

export const pct = (n: number | null | undefined, digits = 1) =>
  n === null || n === undefined ? "—" : `${n.toFixed(digits)}%`;

export function normalizeQuestion(text: string): string {
  return text
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
}

export function similarity(a: string, b: string): number {
  const left = new Set(normalizeQuestion(a).split(" ").filter((w) => w.length > 2));
  const right = new Set(normalizeQuestion(b).split(" ").filter((w) => w.length > 2));
  if (!left.size || !right.size) return 0;
  let shared = 0;
  for (const word of left) if (right.has(word)) shared += 1;
  return shared / (left.size + right.size - shared);
}

export interface TraceSummary {
  llmCalls: number;
  graphQueries: number;
  steps: number;
  llmMs: number;
  graphMs: number;
  localMs: number;
  cacheHitTokens: number;
  retrieved: Set<string>;
  directView: string | null;
  groundingRuns: number;
  groundingPassed: boolean;
  rejections: number;
  verifiedFacts: number;
  factCitations: Set<string>;
}

export const isLLM = (s: TraceStep) => typeof s.input_tokens === "number";

export function summarize(row: AnswerLine): TraceSummary {
  const out: TraceSummary = {
    llmCalls: 0,
    graphQueries: 0,
    steps: row.trace.length,
    llmMs: 0,
    graphMs: 0,
    localMs: 0,
    cacheHitTokens: 0,
    retrieved: new Set(),
    directView: null,
    groundingRuns: 0,
    groundingPassed: true,
    rejections: 0,
    verifiedFacts: 0,
    factCitations: new Set(),
  };
  for (const step of row.trace) {
    if (isLLM(step)) {
      out.llmCalls += 1;
      out.llmMs += step.ms;
      out.cacheHitTokens += Number(step.cache_hit_tokens ?? 0);
    } else if (step.tigergraph) {
      out.graphQueries += 1;
      out.graphMs += step.ms;
    } else {
      out.localMs += step.ms;
    }
    for (const doc of step.evidence_doc_ids ?? []) out.retrieved.add(doc);
    if (step.tool === "direct_projection" && step.passed) out.directView = String(step.view ?? "direct");
    if (step.tool === "grounding_check") {
      out.groundingRuns += 1;
      if (!step.passed) out.groundingPassed = false;
    }
    if (step.tool === "submit_rejected") out.rejections += 1;
    if (step.tool === "verified_fact") {
      out.verifiedFacts += 1;
      if (Array.isArray(step.citations)) for (const doc of step.citations) out.factCitations.add(doc);
    }
  }
  return out;
}

export function costOf(row: AnswerLine, meta?: RunMeta): number {
  if (typeof row.estimated_cost_usd === "number") return row.estimated_cost_usd;
  const price = meta?.pricing_usd_per_m ?? PRICING;
  const cached = row.trace.reduce((n, s) => n + Number(s.cache_hit_tokens ?? 0), 0);
  const miss = Math.max(0, row.input_tokens - cached);
  return (miss * price.input + cached * price.cache_hit + row.output_tokens * price.output) / 1_000_000;
}

export function stepTitle(step: TraceStep): string {
  if (isLLM(step)) return step.tool.replace(/_/g, " ").replace("agent turn", "Agent turn");
  const names: Record<string, string> = {
    select_tool: "Tool call",
    run_gsql: "TigerGraph query",
    inspect_coverage: "Coverage",
    direct_projection: "Direct view",
    grounding_check: "Grounding gate",
    submit_rejected: "Submission rejected",
    verified_fact: "Verified fact",
    verify_answer: "Answer verified",
    embed_query: "Embed query",
    rerank_passages: "Rerank passages",
    rerank_skipped: "Rerank skipped",
    hipporag_lexical_seeds: "Lexical seeds",
    resolve_claim_ledger: "Resolve claim ledger",
    search_passage_index: "Lexical index",
    inspect_tables: "Inspect tables",
    tool_error: "Tool error",
  };
  return names[step.tool] ?? step.tool.replace(/_/g, " ");
}

export function shortJSON(value: unknown, max = 140): string {
  if (value === undefined || value === null) return "";
  const text = typeof value === "string" ? value : JSON.stringify(value);
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

export function compactArgs(args: Record<string, unknown> | undefined): string {
  if (!args) return "";
  return Object.entries(args)
    .filter(([, v]) => v !== "" && v !== null && v !== undefined && !(Array.isArray(v) && v.length === 0))
    .map(([k, v]) => `${k}: ${typeof v === "string" ? v : JSON.stringify(v)}`)
    .join(" · ");
}

export function timeLabel(iso: string | null | undefined): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    timeZone: "UTC",
    timeZoneName: "short",
  });
}

export function percentile(sorted: number[], p: number): number {
  if (!sorted.length) return 0;
  return sorted[Math.min(sorted.length - 1, Math.ceil(p * sorted.length) - 1)] ?? 0;
}
