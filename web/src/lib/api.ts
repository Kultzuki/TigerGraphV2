// Data access. Recorded data is static JSON under /data; the live agent answers under /api when
// ./serve.sh is running (Vite proxies /api in development).
import type {
  AnswerLine,
  ClaimsData,
  GraphData,
  Health,
  LedgerSnapshot,
  ReproduceResult,
  RunFile,
  SearchResult,
  SeriesHit,
  Site,
  Split,
} from "./types";

const BASE = (import.meta.env.VITE_API_BASE ?? "").replace(/\/$/, "");
const cache = new Map<string, Promise<unknown>>();

async function getJSON<T>(path: string): Promise<T> {
  const response = await fetch(path, { headers: { Accept: "application/json" } });
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return (await response.json()) as T;
}

function once<T>(path: string): Promise<T> {
  if (!cache.has(path)) {
    const pending = getJSON<T>(import.meta.env.BASE_URL + path).catch((error: unknown) => {
      cache.delete(path);
      throw error;
    });
    cache.set(path, pending);
  }
  return cache.get(path) as Promise<T>;
}

export const loadSite = () => once<Site>("data/site.json");
export const loadGraph = () => once<GraphData>("data/graph.json");
export const loadClaims = () => once<ClaimsData>("data/claims.json");
export const loadRun = (split: Split) => once<RunFile>(`data/runs/${split}.json`);

async function api<T>(path: string, init?: RequestInit, timeoutMs = 180_000): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${BASE}${path}`, {
      ...init,
      signal: controller.signal,
      headers: { "Content-Type": "application/json", Accept: "application/json", ...(init?.headers ?? {}) },
    });
    const body = (await response.json().catch(() => ({}))) as { error?: string };
    if (!response.ok) throw new Error(body.error ?? `HTTP ${response.status}`);
    return body as T;
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw new Error("The live agent timed out.");
    throw error;
  } finally {
    window.clearTimeout(timer);
  }
}

export async function checkHealth(): Promise<Health> {
  try {
    return await api<Health>("/api/health", undefined, 2500);
  } catch {
    return { live: false };
  }
}

export const askLive = (question: string) =>
  api<AnswerLine>("/api/ask", { method: "POST", body: JSON.stringify({ question }) });

export const reproduceLive = (row: AnswerLine) =>
  api<ReproduceResult>("/api/reproduce", {
    method: "POST",
    body: JSON.stringify({ qid: row.qid, question: row.question, submitted: row }),
  });

export const ledgerLive = (at: string | null) =>
  api<LedgerSnapshot>(`/api/ledger${at ? `?at=${encodeURIComponent(at)}` : ""}`, undefined, 30_000);

export const searchLive = (query: string, opts: { document_kind?: string; lexical_only?: boolean; limit?: number }) =>
  api<SearchResult>("/api/explore/hipporag", { method: "POST", body: JSON.stringify({ query, ...opts }) }, 60_000);

export const seriesLive = (query: string) =>
  api<{ query: string; suggestions: SeriesHit[] }>(
    "/api/explore/event_series",
    { method: "POST", body: JSON.stringify({ query, top_k: 8 }) },
    30_000,
  );
