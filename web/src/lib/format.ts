import type { AnswerLine, RunMeta, Status, TraceStep } from "./types";

export const STATUS_LABEL: Record<Status, string> = {
  answered: "Answered",
  partial: "Partial",
  not_in_corpus: "Not in corpus",
};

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
  timePolicy: TimePolicy | null;
  validations: number;
  validatorDrops: string[];
  coverage: { passed: boolean; outputs: string[] } | null;
  /** The turn-1 fast path: whether code answered, why it declined, and whether a model review ran. */
  fastPath: { passed: boolean; declined: string | null; reviewed: boolean } | null;
  graphCacheHits: number;
  /** v4 composer: rejected compose attempts and hand-backs to the agent loop. */
  composeRejections: number;
  escalations: string[];
  servedModels: Set<string>;
}

export interface TimePolicy {
  mode: string;
  at: string;
  implicit: boolean;
}

export const isLLM = (s: TraceStep) => typeof s.input_tokens === "number";

// ---- v3.7 and v4 step helpers. Every field is optional: older runs lack these steps entirely and newer
// ones may add fields, so each reader falls back instead of assuming a shape.

const strings = (value: unknown): string[] =>
  Array.isArray(value)
    ? value
        .map((v) => (typeof v === "string" ? v : v && typeof v === "object" && "item" in v ? String((v as { item: unknown }).item) : String(v)))
        .filter(Boolean)
    : [];

const firstList = (step: TraceStep, keys: string[]): string[] | null => {
  for (const key of keys) if (Array.isArray(step[key])) return strings(step[key]);
  return null;
};

const countOf = (step: TraceStep, listKeys: string[], numberKeys: string[]): number | null => {
  const list = firstList(step, listKeys);
  if (list) return list.length;
  for (const key of numberKeys) if (typeof step[key] === "number") return step[key] as number;
  return null;
};

export interface ValidationItem {
  item: string;
  kind?: string;
  ok: boolean;
  reasons: string[];
  /** v4: index of the asked item this context item qualifies, and whether its computation was ignored. */
  qualifies?: number;
  computationIgnored?: boolean;
}

export function validationItems(step: TraceStep): ValidationItem[] {
  if (!Array.isArray(step.items)) return [];
  return (step.items as unknown[]).filter((i): i is Record<string, unknown> => !!i && typeof i === "object").map((i) => ({
    item: String(i.item ?? ""),
    kind: typeof i.kind === "string" ? i.kind : undefined,
    ok: i.ok === true,
    reasons: strings(i.reasons),
    qualifies: typeof i.qualifies === "number" ? i.qualifies : undefined,
    computationIgnored: i.computation_ignored === true,
  }));
}

/** Items the validator removed from an accepted answer (explicit list, else the failing items of a rebuild). */
export function droppedItems(step: TraceStep): string[] {
  const explicit = firstList(step, ["dropped_items", "dropped"]);
  if (explicit) return explicit;
  return step.rebuilt === true ? validationItems(step).filter((i) => !i.ok).map((i) => i.item) : [];
}

/** Explanation sentences the validator removed (field names vary across builds). */
export function droppedSentences(step: TraceStep): string[] {
  return firstList(step, ["explanation_dropped", "dropped_sentences", "dropped_explanation_sentences", "dropped_explanation"]) ?? [];
}

/** v4 validate_answer notes: premises demoted to context, ignored qualifier links, dropped context items. */
export function validatorNotes(step: TraceStep): { label: string; items: string[] }[] {
  const withReason = (value: unknown): string[] =>
    Array.isArray(value)
      ? value.map((v) => {
          if (!v || typeof v !== "object") return String(v);
          const o = v as Record<string, unknown>;
          const why = typeof o.reason === "string" ? o.reason : strings(o.reasons).join("; ");
          return `${String(o.item ?? "")}${why ? ` (${why})` : ""}`;
        })
      : [];
  const notes = [
    { label: "Treated as a premise of the question, not an asked item", items: strings(step.demoted_premise) },
    { label: "Qualifier link ignored", items: withReason(step.qualifies_ignored) },
    { label: "Unsupported context dropped", items: withReason(step.context_dropped) },
    { label: "Computation ignored, value checked against the rows", items: validationItems(step).filter((i) => i.computationIgnored).map((i) => i.item) },
  ];
  if (step.computation_ignored === true) notes[3]!.items.push("submitted computation");
  return notes.filter((n) => n.items.length);
}

/** v4 escalate_react: what the composer still needs from retrieval. */
export function escalationNeeds(step: TraceStep): { what: string; why?: string }[] {
  if (!Array.isArray(step.needs)) return [];
  return (step.needs as unknown[]).map((n) => {
    if (n && typeof n === "object") {
      const o = n as Record<string, unknown>;
      return { what: String(o.what ?? o.item ?? JSON.stringify(o)), why: typeof o.why === "string" ? o.why : undefined };
    }
    return { what: String(n) };
  });
}

const bulletsOf = (reason: string) => reason.split("\n").filter((l) => l.trim().startsWith("- ")).map((l) => l.trim().slice(2));

export function timePolicyOf(step: TraceStep): TimePolicy | null {
  // verify_answer carries the policy as "known_by 2028-07-25T06:59:59+00:00"; set_time_policy as fields.
  if (typeof step.time_policy === "string" && step.time_policy.trim()) {
    const [mode = "", at = ""] = step.time_policy.trim().split(/\s+/, 2);
    return { mode, at, implicit: /implicit/.test(step.time_policy) || step.implicit === true };
  }
  const nested = step.time_policy && typeof step.time_policy === "object" ? (step.time_policy as Record<string, unknown>) : null;
  const mode = step.mode ?? nested?.mode;
  if (typeof mode !== "string" || !mode) return null;
  return { mode, at: String(step.at ?? nested?.at ?? ""), implicit: step.implicit === true || nested?.implicit === true };
}

export function coveragePassed(step: TraceStep): boolean {
  if (typeof step.passed === "boolean") return step.passed;
  if (typeof step.complete === "boolean") return step.complete;
  return strings(step.gaps).length === 0;
}

/** "2028-07-25T06:59:59+00:00" -> "2028-07-25 06:59 UTC"; midnight keeps the date only. */
export function instant(iso: string): string {
  const m = /^(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2})(?::\d{2}(?:\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$/.exec(iso.trim());
  if (!m) return iso;
  const [, date, time, zone] = m;
  if (!time || time === "00:00") return date!;
  return `${date} ${time} ${!zone || zone === "Z" || zone === "+00:00" ? "UTC" : zone}`;
}

export const policyLabel = (p: TimePolicy) => `${p.mode}${p.at ? ` ${instant(p.at)}` : ""}${p.implicit ? " (implicit)" : ""}`;

/** Pass/fail state of a check step, or null for steps that are not checks. */
export function stepState(step: TraceStep): "ok" | "warn" | "fail" | null {
  switch (step.tool) {
    case "validate_answer":
      if (step.passed === true) return "ok";
      return step.rebuilt === true ? "warn" : "fail";
    case "submit_rejected":
    case "compose_rejected":
    case "tool_error":
      return "fail";
    case "escalate_react":
    case "model_backoff":
      return "warn";
    case "absence_check":
      return typeof step.error === "string" ? "fail" : "ok";
    case "coverage_check":
      return coveragePassed(step) ? "ok" : "warn";
    case "grounding_check":
    case "direct_projection":
      return typeof step.passed === "boolean" ? (step.passed ? "ok" : "warn") : null;
    case "set_time_policy":
    case "apply_time_policy":
    case "graph_cache_hit":
      return "ok";
    default:
      return null;
  }
}

/** Short display name of a model id: "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast" -> "DeepSeek-V4.1-Flash-1017-Fast". */
export const modelName = (id: string) => id.split("/").pop() || id;

/** One-line summary for the v3.7 and v4 steps; null for steps the trace renders its own way. */
export function stepSummary(step: TraceStep): string | null {
  switch (step.tool) {
    case "validate_answer": {
      const items = validationItems(step);
      const ok = items.filter((i) => i.ok).length;
      const count = items.length ? `${ok}/${items.length} items supported` : "no items";
      const dropped = droppedItems(step);
      const sentences = droppedSentences(step);
      const parts: string[] = [];
      if (step.passed === true) parts.push(`Answer validated — ${count}`);
      else if (step.rebuilt === true) parts.push(`Answer rebuilt — ${count}`);
      else parts.push(`Validation failed — ${count}`);
      if (dropped.length) parts.push(`dropped ${dropped.join("; ")}`);
      if (sentences.length) parts.push(`dropped ${sentences.length} explanation sentence${sentences.length === 1 ? "" : "s"}`);
      if (typeof step.claimed_status === "string" && step.claimed_status !== step.status)
        parts.push(`claimed ${step.claimed_status}, items support ${String(step.status ?? "?")}`);
      const ignored = strings(step.answer_text_ignored);
      if (ignored.length) parts.push(`model wording not used (${ignored.join(", ")} not in the cited rows)`);
      const problems = strings(step.answer_problems);
      if (problems.length) parts.push(problems.join("; "));
      for (const note of validatorNotes(step)) parts.push(`${note.label.toLowerCase()}: ${note.items.length}`);
      if (step.passed !== true && !dropped.length) {
        const failing = items.find((i) => !i.ok);
        if (failing) parts.push(`${failing.item}: ${failing.reasons[0] ?? "not supported"}`);
      }
      return parts.join(" · ");
    }
    case "submit_rejected": {
      const reason = String(step.reason ?? "").trim();
      if (!reason) return "Rejected";
      const bullets = bulletsOf(reason);
      return `Rejected — ${bullets.length ? bullets.join("; ") : reason.split("\n")[0]}`;
    }
    case "compose_rejected": {
      const reason = String(step.reason ?? "").trim();
      const attempt = typeof step.attempt === "number" ? `Attempt ${step.attempt} rejected` : "Composition rejected";
      if (!reason) return attempt;
      const bullets = bulletsOf(reason);
      return `${attempt} — ${bullets.length ? bullets.join("; ") : reason.split("\n")[0]}`;
    }
    case "escalate_react": {
      const needs = escalationNeeds(step);
      const reason = String(step.reason ?? "").trim();
      const why = reason && reason !== "needs" ? reason : "";
      const asked = needs.length ? `composer needs ${needs.map((n) => n.what).join("; ")}` : "";
      return `Back to the agent loop${[why, asked].filter(Boolean).length ? ` — ${[why, asked].filter(Boolean).join(" · ")}` : ""}`;
    }
    case "absence_check": {
      if (typeof step.error === "string") return `Corpus-wide search failed: ${step.error}`;
      const rows = typeof step.rows === "number" ? `${int(step.rows)} rows` : "searched";
      return `Corpus-wide search for the question text before answering not in corpus · ${rows}${typeof step.ref_prefix === "string" ? ` · ${step.ref_prefix}` : ""}`;
    }
    case "rate_limit_wait": {
      const wait = typeof step.wait_ms === "number" ? step.wait_ms : step.ms;
      return `Paced ${seconds(wait)} to stay inside the provider's rate limit`;
    }
    case "model_backoff":
      return `Model call retried${typeof step.error === "string" ? ` after ${step.error}` : ""}`;
    case "set_time_policy": {
      const policy = timePolicyOf(step);
      const withheld = countOf(step, ["withheld_docs", "excluded_docs", "excluded_doc_ids"], ["withheld", "excluded", "excluded_count"]);
      return `Time policy: ${policy ? policyLabel(policy) : "set"}${withheld ? ` · ${withheld} doc${withheld === 1 ? "" : "s"} withheld` : ""}`;
    }
    case "apply_time_policy": {
      const withheld = countOf(step, ["withheld_docs", "excluded_docs", "excluded_doc_ids"], ["withheld", "excluded", "excluded_count"]);
      const parsed = typeof step.policy === "string" ? timePolicyOf({ ...step, time_policy: step.policy }) : timePolicyOf(step);
      const policy = parsed ? policyLabel(parsed) : typeof step.policy === "string" ? step.policy : "";
      const target = step.tool_name ? ` to ${step.tool_name}` : "";
      return `Policy applied${target}: ${withheld === null ? "evidence filtered" : `${withheld} doc${withheld === 1 ? "" : "s"} withheld`}${policy ? ` (${policy})` : ""}`;
    }
    case "coverage_check": {
      const outputs = strings(step.outputs);
      const asks = strings(step.asks);
      const gaps = strings(step.gaps);
      const missing = strings(step.editions_missing);
      const declared = [...outputs, ...asks.filter((a) => !outputs.includes(a))].join(", ");
      if (coveragePassed(step)) return `Coverage check passed${declared ? `: ${declared}` : ""}`;
      return `Coverage gaps: ${gaps.join(", ") || "incomplete"}${missing.length ? ` (missing ${missing.join(", ")})` : ""}${declared ? ` · declared ${declared}` : ""}`;
    }
    case "graph_cache_hit": {
      const query = step.query ?? step.tool_name;
      return `Reused earlier TigerGraph response${query ? ` · ${query}` : ""}${typeof step.rows === "number" ? ` · ${int(step.rows)} rows` : ""}`;
    }
    default:
      return null;
  }
}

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
    timePolicy: null,
    validations: 0,
    validatorDrops: [],
    coverage: null,
    fastPath: null,
    graphCacheHits: 0,
    composeRejections: 0,
    escalations: [],
    servedModels: new Set(),
  };
  for (const step of row.trace) {
    if (isLLM(step)) {
      out.llmCalls += 1;
      out.llmMs += step.ms;
      out.cacheHitTokens += Number(step.cache_hit_tokens ?? 0);
      if (typeof step.served_model === "string" && step.served_model) out.servedModels.add(step.served_model);
    } else if (step.tigergraph && step.tool !== "graph_cache_hit") {
      out.graphQueries += 1;
      out.graphMs += step.ms;
    } else {
      out.localMs += step.ms;
    }
    for (const doc of step.evidence_doc_ids ?? []) out.retrieved.add(doc);
    if (step.tool === "direct_projection") {
      if (step.passed) out.directView = String(step.view ?? "direct");
      const review = step.review && typeof step.review === "object" ? (step.review as Record<string, unknown>) : null;
      out.fastPath = {
        passed: step.passed === true,
        declined: typeof step.declined === "string" ? step.declined : null,
        reviewed: !!review && Array.isArray(review.requirements),
      };
    }
    if (step.tool === "grounding_check") {
      out.groundingRuns += 1;
      if (!step.passed) out.groundingPassed = false;
    }
    if (step.tool === "submit_rejected") out.rejections += 1;
    if (step.tool === "set_time_policy") out.timePolicy = timePolicyOf(step) ?? out.timePolicy;
    if (step.tool === "verify_answer" && !out.timePolicy) out.timePolicy = timePolicyOf(step);
    if (step.tool === "validate_answer") {
      out.validations += 1;
      for (const item of [...droppedItems(step), ...droppedSentences(step)])
        if (!out.validatorDrops.includes(item)) out.validatorDrops.push(item);
    }
    if (step.tool === "coverage_check") {
      const passed = coveragePassed(step);
      const outputs = [...strings(step.outputs), ...strings(step.asks)];
      out.coverage = { passed: (out.coverage?.passed ?? true) && passed, outputs: [...new Set([...(out.coverage?.outputs ?? []), ...outputs])] };
    }
    if (step.tool === "graph_cache_hit") out.graphCacheHits += 1;
    if (step.tool === "compose_rejected") out.composeRejections += 1;
    if (step.tool === "escalate_react") {
      const needs = escalationNeeds(step).map((n) => n.what);
      const reason = String(step.reason ?? "").trim();
      out.escalations.push(needs.length ? needs.join("; ") : reason || "composer handed back");
    }
    if (step.tool === "verified_fact") {
      out.verifiedFacts += 1;
      if (Array.isArray(step.citations)) for (const doc of step.citations) out.factCitations.add(doc);
    }
  }
  return out;
}

/** Estimated cost from the run's own token prices; null when neither the row nor its run states them. */
export function costOf(row: AnswerLine, meta?: RunMeta): number | null {
  if (typeof row.estimated_cost_usd === "number") return row.estimated_cost_usd;
  const price = meta?.pricing_usd_per_m;
  if (!price) return null;
  const cached = row.trace.reduce((n, s) => n + Number(s.cache_hit_tokens ?? 0), 0);
  const miss = Math.max(0, row.input_tokens - cached);
  return (miss * price.input + cached * price.cache_hit + row.output_tokens * price.output) / 1_000_000;
}

export function stepTitle(step: TraceStep): string {
  if (isLLM(step)) {
    if (step.tool === "review_projection") return "Coverage review (independent model call)";
    if (step.tool === "compose") return "Compose answer";
    return step.tool.replace(/_/g, " ").replace("agent turn", "Agent turn");
  }
  const names: Record<string, string> = {
    select_tool: "Tool call",
    run_gsql: "TigerGraph query",
    inspect_coverage: "Coverage",
    direct_projection: "Direct view",
    grounding_check: "Grounding gate",
    submit_rejected: "Submission rejected",
    validate_answer: "Validator",
    set_time_policy: "Time policy",
    apply_time_policy: "Time filter",
    coverage_check: "Coverage check",
    graph_cache_hit: "Graph cache",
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
    broaden_search: "Search broadened",
    model_backoff: "Model retry",
    compose_rejected: "Composition rejected",
    escalate_react: "Back to agent loop",
    absence_check: "Absence check",
    rate_limit_wait: "Rate-limit wait",
    // An LLM step recorded without token counts still gets its label.
    compose: "Compose answer",
    review_projection: "Coverage review (independent model call)",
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
