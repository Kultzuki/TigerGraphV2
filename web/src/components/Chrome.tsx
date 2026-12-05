// Top bar, metrics strip, legend and the selected-node card.
import type { GraphData, Health, Site } from "../lib/types";
import { compact, int, seconds, usd } from "../lib/format";

export type Page = "ask" | "results" | "ledger" | "explore" | "docs";
export const PAGES: { id: Page; label: string }[] = [
  { id: "ask", label: "Ask" },
  { id: "results", label: "Results" },
  { id: "ledger", label: "Ledger" },
  { id: "explore", label: "Explore" },
  { id: "docs", label: "Docs" },
];
export const THEMES = [
  { id: "meridian", label: "Meridian" },
  { id: "aurora", label: "Aurora" },
  { id: "daylight", label: "Daylight" },
] as const;

export function Wordmark({ name }: { name: string }) {
  return (
    <a className="wordmark" href="?" aria-label={`${name} home`}>
      <svg viewBox="0 0 32 32" aria-hidden>
        <circle cx="16" cy="16" r="11" fill="none" stroke="currentColor" strokeOpacity="0.45" />
        <path d="M16 3v26M3 16h26" stroke="currentColor" strokeOpacity="0.3" />
        <circle cx="16" cy="16" r="3.2" fill="var(--accent)" />
        <circle cx="23.5" cy="9" r="1.6" fill="var(--node-source)" />
      </svg>
      <span className="wordmark-text">{name.toUpperCase()}</span>
    </a>
  );
}

interface TopBarProps {
  site: Site | null;
  page: Page;
  onPage: (p: Page) => void;
  health: Health | null;
  theme: string;
  onTheme: (t: string) => void;
}

export function TopBar({ site, page, onPage, health, theme, onTheme }: TopBarProps) {
  const live = !!health?.live;
  return (
    <header className="topbar">
      <Wordmark name={site?.name ?? "Meridian"} />
      <nav className="nav" aria-label="Pages">
        {PAGES.map((p) => (
          <button key={p.id} type="button" className={page === p.id ? "is-on" : ""} aria-current={page === p.id ? "page" : undefined} onClick={() => onPage(p.id)}>
            {p.label}
          </button>
        ))}
      </nav>
      <div className="topbar-right">
        <span className={`health ${health === null ? "is-checking" : live ? "is-live" : "is-replay"}`} title={live ? "The agent answers new questions on TigerGraph" : "Showing recorded runs. Start ./serve.sh to ask live."}>
          <span className="live-dot is-live" aria-hidden />
          <span className="health-long">
            {health === null ? "Checking…" : live ? `Live · ${health.model ?? "agent"}${health.graph ? ` · ${health.graph}` : ""}` : "Replay · recorded runs"}
          </span>
          <span className="health-short">{health === null ? "…" : live ? "Live" : "Replay"}</span>
        </span>
        <div className="theme-pick" role="radiogroup" aria-label="Theme">
          {THEMES.map((t) => (
            <button
              key={t.id}
              type="button"
              role="radio"
              aria-checked={theme === t.id}
              className={`swatch swatch-${t.id}${theme === t.id ? " is-on" : ""}`}
              aria-label={`${t.label} theme`}
              title={`${t.label} theme`}
              onClick={() => onTheme(t.id)}
            />
          ))}
        </div>
        {site && (
          <a className="gh" href={site.repo} target="_blank" rel="noreferrer" aria-label="Repository on GitHub">
            <svg viewBox="0 0 16 16" aria-hidden>
              <path
                fill="currentColor"
                d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"
              />
            </svg>
          </a>
        )}
      </div>
    </header>
  );
}

const num = (n: unknown): n is number => typeof n === "number" && Number.isFinite(n);
const fixed = (n: unknown, digits: number) => (num(n) ? n.toFixed(digits) : "—");

// Every figure comes from site.json (written by scripts/export_web_data.py); a missing one shows "—".
export function MetricsStrip({ site }: { site: Site }) {
  const pub = site.metrics?.public;
  const quality = site.public_quality;
  const total = pub?.questions ?? site.runs?.public;
  const of = num(total) ? `/${total}` : undefined;
  const latency = pub?.latency_ms_p50;
  const items: { label: string; value: string; unit?: string; tone?: string; hint: string }[] = [
    { label: "Public F1", value: fixed(quality?.accuracy_pct, 1), unit: num(quality?.accuracy_pct) ? "%" : undefined, tone: "accent", hint: site.accuracy_method ?? "" },
    { label: "Status correct", value: num(quality?.status_correct) ? `${quality.status_correct}` : "—", unit: of, hint: "answered · partial · not_in_corpus, public set" },
    { label: "Citation recall", value: fixed(quality?.citation_recall, 2), hint: `precision ${fixed(quality?.citation_precision, 2)} against the gold documents, public set` },
    {
      label: site.dev?.label ? `${site.dev.label.replace(/\s*\(\d+\)$/, "")} F1` : "Dev accuracy",
      value: fixed(site.dev?.accuracy_pct, 1),
      unit: num(site.dev?.accuracy_pct) ? "%" : undefined,
      hint: `${site.dev?.label ?? "Dev"}: ${num(site.dev?.questions) ? `${site.dev.questions} questions` : "questions"} written from the corpus, none from the public set${num(site.dev?.status_correct) ? ` · status correct ${site.dev.status_correct}` : ""}`,
    },
    { label: "Used TigerGraph", value: num(pub?.answers_with_tigergraph_step) ? `${pub.answers_with_tigergraph_step}` : "—", unit: of, hint: "public answers with at least one installed-query step" },
    { label: "Tokens / q", value: num(pub?.tokens_per_question_avg) ? compact(pub.tokens_per_question_avg) : "—", hint: `${int(pub?.tokens_per_question_avg)} input + output, public set` },
    { label: "Latency p50", value: num(latency) ? seconds(latency).replace(/ (s|ms)$/, "") : "—", unit: num(latency) ? (latency < 1000 ? " ms" : " s") : undefined, hint: `p95 ${seconds(pub?.latency_ms_p95)}, public set` },
    { label: num(total) ? `Cost / ${total} q` : "Cost", value: usd(pub?.cost_usd_total), tone: "warm", hint: "public set, estimated from the run's token prices with prompt caching" },
  ];
  return (
    <div className="metrics-strip" role="list" aria-label="Headline numbers, public set">
      {items.map((m) => (
        <div key={m.label} role="listitem" className={`metric${m.tone ? ` metric-${m.tone}` : ""}`} title={m.hint}>
          <span className="metric-label">{m.label}</span>
          <span className="metric-value">
            {m.value}
            {m.unit && <small>{m.unit}</small>}
          </span>
        </div>
      ))}
    </div>
  );
}

const LEGEND: { key: string; label: string }[] = [
  { key: "summer", label: "Summer events" },
  { key: "winter", label: "Winter events" },
  { key: "la28", label: "LA 2028 (fictional)" },
  { key: "source", label: "Source records" },
  { key: "claim", label: "Claims" },
  { key: "film", label: "Films" },
  { key: "person", label: "Officeholders" },
];

export function Legend({ graph, onReset }: { graph: GraphData; onReset: () => void }) {
  return (
    <div className="legend">
      {LEGEND.map((l) => (
        <span key={l.key} className="legend-item">
          <span className={`legend-dot dot-${l.key}`} aria-hidden />
          {l.label}
        </span>
      ))}
      <button type="button" className="legend-reset" onClick={onReset} title="Fit the whole graph (double-click the map)">
        {int(graph.nodes.key.length)} nodes · reset view
      </button>
    </div>
  );
}

interface NodeCardProps {
  graph: GraphData;
  index: number;
  answersFor: { qid: string; split: string; question: string }[];
  onOpen: (qid: string, split: string) => void;
  onClose: () => void;
}

export function NodeCard({ graph, index, answersFor, onOpen, onClose }: NodeCardProps) {
  const kind = graph.kinds[graph.nodes.k[index] ?? 0] ?? "node";
  const doc = graph.nodes.doc[index] ?? "";
  return (
    <div className="panel node-card">
      <button type="button" className="close" onClick={onClose} aria-label="Close node card">
        ×
      </button>
      <div className="eyebrow">{kind === "la28" ? "LA 2028 event" : kind}</div>
      <h3>{graph.nodes.label[index]}</h3>
      <div className="dim">{graph.nodes.sub[index]}</div>
      {doc && <div className="mono node-doc">{doc}</div>}
      {answersFor.length > 0 && (
        <div className="node-answers">
          <div className="dim">Cited by {answersFor.length} recorded answer{answersFor.length > 1 ? "s" : ""}</div>
          {answersFor.slice(0, 5).map((a) => (
            <button key={`${a.split}:${a.qid}`} type="button" className="example" onClick={() => onOpen(a.qid, a.split)}>
              <span className="example-split">{a.split}</span>
              <span className="example-text">{a.question}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
