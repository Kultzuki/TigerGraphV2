// Shapes of the exported data (scripts/export_web_data.py) and of the live API responses.

export type Status = "answered" | "partial" | "not_in_corpus";
export type Split = "public" | "dev";

export interface TraceStep {
  step: number;
  tool: string;
  tigergraph: boolean;
  ms: number;
  query?: string;
  params?: Record<string, unknown>;
  rows?: number;
  timestamp?: string;
  invocation_id?: string;
  input_tokens?: number;
  output_tokens?: number;
  cache_hit_tokens?: number;
  /** v4 LLM steps: the model id the provider reports, reasoning tokens and rate-limit headers. */
  served_model?: string;
  reasoning_tokens?: number;
  ratelimit?: Record<string, number>;
  tool_name?: string;
  arguments?: Record<string, unknown>;
  cached?: boolean;
  evidence_doc_ids?: string[];
  matched?: number;
  scanned?: number;
  view?: string;
  passed?: boolean;
  ungrounded_numbers?: string[];
  ungrounded_names?: string[];
  reason?: string;
  error?: string;
  status?: string;
  request?: string;
  kind?: string;
  supported?: boolean;
  complete?: boolean;
  citations?: string[] | number;
  /** v4 verified_fact: context items attached to the fact they qualify. */
  qualifiers?: Qualifier[];
  [key: string]: unknown;
}

export interface Qualifier {
  item: string;
  value?: unknown;
  citations?: string[];
}

export interface Gold {
  status: Status | null;
  answer: unknown;
  note?: string | null;
  gold_doc_ids?: string[] | null;
}

export interface Judge {
  score: number;
  method: string;
  facts?: { fact: string; present: boolean }[];
  extra_items?: string[];
}

export interface ProofAudit {
  direct_projection_hit?: boolean;
  grounding_all_passed?: boolean;
  citation_union_match?: boolean;
  request_log_1to1_match?: boolean | null;
  tg_query_count?: number;
  llm_call_count?: number;
  latency_breakdown_ms?: Record<string, number>;
}

export interface AnswerLine {
  qid: string;
  status: Status;
  answer: unknown;
  explanation: string;
  citations: string[];
  input_tokens: number;
  output_tokens: number;
  latency_ms: number;
  trace: TraceStep[];
  question?: string;
  gold?: Gold;
  judge?: Judge;
  proof_audit?: ProofAudit;
  estimated_cost_usd?: number;
  cache_hit_rate_pct?: number;
  model?: string;
  graph?: string;
}

export interface RunMeta {
  model?: string;
  /** Display name, e.g. "DeepSeek V4.1 Flash 1017 Fast on Baseten". */
  model_label?: string | null;
  model_host?: string;
  agent?: string;
  /** Display name of the split, e.g. "Dev holdout (40)". */
  label?: string;
  session_affinity?: string;
  rate_limits?: Record<string, number>;
  served_models?: Record<string, number>;
  pacing_wait_ms?: number;
  rate_limit_wait_ms?: number;
  cache_hit_tokens?: number;
  graph?: string;
  seed?: number;
  source_commit?: string;
  source_sha256?: string;
  started_at?: string;
  elapsed_ms?: number;
  model_calls?: number;
  graph_calls?: number;
  estimated_cost_usd?: number;
  cache_hit_rate_pct?: number;
  statuses?: Record<string, number>;
  pricing_usd_per_m?: { input: number; cache_hit: number; output: number };
  limits?: Partial<Record<"agent_turns" | "model_calls" | "tool_calls" | "graph_calls" | "model_retries" | "timeout_s", number>>;
}

export interface RunFile {
  split: Split;
  meta: RunMeta;
  rows: AnswerLine[];
}

export interface SplitMetrics {
  questions: number;
  accuracy_pct: number | null;
  accuracy_method?: string;
  not_in_corpus_answers: number;
  input_tokens_total: number;
  output_tokens_total: number;
  tokens_per_question_avg: number;
  latency_ms_avg: number;
  latency_ms_p50: number;
  latency_ms_p95: number;
  llm_calls_per_question_avg: number;
  tigergraph_queries_per_question_avg: number;
  trace_steps_per_question_avg: number;
  answers_with_tigergraph_step: number;
  total_run_time_s: number;
  cost_usd_total: number;
}

/** One pipeline of submission/round2/pipelines/summary.json (same keys). */
export interface PipelineMetrics {
  questions: number;
  accuracy_pct: number;
  status_correct: number;
  citation_precision: number;
  citation_recall: number;
  tokens_per_question_avg: number;
  llm_calls_per_question_avg: number;
  latency_ms_p50: number;
  latency_ms_p95: number;
  cost_usd_total: number;
  /** "baseline_rag", "baseline_graphrag" or the submitted agent, e.g. "v4_react_composer". */
  agent: string;
  source_sha256?: string;
}

/** RAG, GraphRAG and Agentic GraphRAG on the public 50, keyed by the summary.json names, in file order. */
export interface Pipelines {
  source: string;
  /** summary.json's `_method`. */
  note: string | null;
  results: Record<string, PipelineMetrics>;
}

export interface Example {
  qid: string;
  split: Split;
  question: string;
}

export interface Site {
  generated_at: string;
  name: string;
  repo: string;
  tag: string;
  version?: string;
  commit: string | null;
  model: string | null;
  model_label?: string | null;
  model_host?: string | null;
  agent?: string | null;
  judge_model?: string | null;
  graph: {
    name: string;
    engine: string;
    vertices: Record<string, number>;
    edges: Record<string, number>;
    total_vertices: number;
    total_edges: number;
    verified_relationships: number;
    corpus_sha256: string;
  };
  metrics: { public: SplitMetrics };
  public_quality: {
    accuracy_pct: number;
    status_correct: number;
    fully_correct: number;
    citation_precision: number;
    citation_recall: number;
  };
  dev: {
    label?: string;
    questions: number;
    fully_correct?: number;
    accuracy_pct: number;
    status_correct: number;
    citation_recall_pct: number;
    tokens_per_question_avg: number;
    latency_ms_p50: number;
    latency_ms_p95: number;
    cost_usd_total: number;
  };
  accuracy_method: string;
  /** Absent in exports made before the baselines existed. */
  pipelines?: Pipelines | null;
  runs: Partial<Record<Split, number>>;
  examples: { label: string; items: Example[] }[];
}

export interface GraphGroup {
  key: string;
  label: string;
  kind: string;
  x: number;
  y: number;
  r: number;
}

export interface GraphData {
  kinds: string[];
  edge_kinds: string[];
  groups: GraphGroup[];
  nodes: {
    key: string[];
    k: number[];
    x: number[];
    y: number[];
    r: number[];
    label: string[];
    sub: string[];
    doc: string[];
    g: number[];
  };
  edges: { s: number[]; t: number[]; k: number[] };
}

export interface Claim {
  claim_id: string;
  doc_id: string;
  topic_key: string;
  claim_summary: string;
  population_scope: string;
  value_text: string;
  source_name: string;
  source_class: string;
  modality: string;
  published_at: string;
  effective_from: string;
  effective_until: string;
  tier: number;
  disposition: string;
  exact_quote: string;
  event_docs: string[];
}

export interface Verdict {
  topic_key: string;
  population_scope: string;
  state: string;
  value_text: string | null;
  highest_tier: number;
  supporting_doc_ids: string[];
}

export interface LedgerSnapshot {
  at: string | null;
  dispositions: Record<string, string>;
  verdicts: Verdict[];
  notes: string[];
  ms?: number;
  live?: boolean;
}

export interface ClaimsData {
  events: { doc: string; label: string; title: string; claim_ids: string[] }[];
  claims: Claim[];
  edges: { source: string; target: string; relation: string }[];
  current: { verdicts: Verdict[]; notes: string[] };
  snapshots: LedgerSnapshot[];
  titles: Record<string, string>;
}

export interface Health {
  live: boolean;
  graph?: string;
  model?: string;
}

export interface ReproduceDiff {
  status_match: boolean;
  citation_match: boolean;
  citation_jaccard: number;
  tg_query_sequence_match: boolean;
  answer_match: boolean;
  citations_only_in_submitted: string[];
  citations_only_in_live: string[];
  latency_ms: { submitted: number; live: number; delta: number };
  total_tokens: { submitted: number; live: number; delta: number };
}

export interface ReproduceResult {
  qid: string;
  question: string;
  submitted: AnswerLine;
  live: AnswerLine;
  diff: ReproduceDiff;
}

export interface SearchPassage {
  passage_id: string;
  doc_id: string;
  title: string;
  section: string;
  document_kind: string;
  scores: { ppr?: number; vec_sim?: number; rrf?: number; rerank?: number; rerank_score?: number };
  text: string;
}

export interface SearchResult {
  query: string;
  passages: SearchPassage[];
  bridge_entities: { label: string; entity_type: string; score: number }[];
  rerank_status: Record<string, boolean | number>;
  linked_claim_events: { event_id: string; label: string; year: number; sport: string }[];
  event_series_suggestions: SeriesHit[];
  tg_steps: { query: string; rows: number; ms: number; timestamp?: string }[];
}

export interface SeriesHit {
  series_id: string;
  sport: string;
  gender: string;
  event_name: string;
  season: string;
  sim: number;
}
