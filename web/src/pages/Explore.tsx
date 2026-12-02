// Retrieval explorer: run the agent's hybrid search (HNSW vector seeds + lexical seeds ->
// Personalized PageRank in GSQL -> Qwen3 rerank) or the EventSeries.emb vector search directly,
// and light up the documents it returns on the graph.
import { useState } from "react";
import { searchLive, seriesLive } from "../lib/api";
import { seconds } from "../lib/format";
import type { SearchResult, SeriesHit } from "../lib/types";
import { CopyButton, Spinner } from "../components/Bits";

const KINDS = ["", "event", "film", "person", "source_record", "other"];

function Score({ label, value, max = 1 }: { label: string; value: number | undefined; max?: number }) {
  if (value === undefined || value === null) return null;
  return (
    <span className="score-bar" title={`${label} ${value.toFixed(4)}`}>
      <span className="score-bar-label">{label}</span>
      <span className="score-bar-track">
        <span style={{ width: `${Math.min(100, (value / max) * 100)}%` }} />
      </span>
    </span>
  );
}

interface Props {
  live: boolean;
  onResults: (docs: string[]) => void;
  onCitation: (doc: string) => void;
}

export function ExplorePage({ live, onResults, onCitation }: Props) {
  const [query, setQuery] = useState("");
  const [kind, setKind] = useState("");
  const [lexical, setLexical] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SearchResult | null>(null);
  const [took, setTook] = useState(0);
  const [seriesQuery, setSeriesQuery] = useState("");
  const [series, setSeries] = useState<SeriesHit[] | null>(null);
  const [seriesBusy, setSeriesBusy] = useState(false);

  if (!live) {
    return (
      <div className="page">
        <div className="panel offline">
          <div className="eyebrow">Needs the live agent</div>
          <h2>Explore runs retrieval on TigerGraph</h2>
          <p>
            Start the graph and the agent, then reload. The explorer calls the same installed queries the agent uses: <code>tg_hipporag_ppr</code> over{" "}
            <code>Passage.emb</code> and the mention graph, and <code>tg_event_series_search</code> over <code>EventSeries.emb</code>.
          </p>
          <div className="code-line">
            <code>./serve.sh</code>
            <CopyButton text="./serve.sh" />
          </div>
        </div>
      </div>
    );
  }

  const run = () => {
    if (!query.trim()) return;
    setBusy(true);
    setError(null);
    const started = performance.now();
    searchLive(query.trim(), { document_kind: kind || undefined, lexical_only: lexical, limit: 10 })
      .then((r) => {
        setResult(r);
        setTook(performance.now() - started);
        onResults([...new Set(r.passages.map((p) => p.doc_id))]);
      })
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setBusy(false));
  };

  const maxRrf = Math.max(0.0001, ...(result?.passages.map((p) => p.scores.rrf ?? 0) ?? [0]));
  const maxPpr = Math.max(0.0001, ...(result?.passages.map((p) => p.scores.ppr ?? 0) ?? [0]));

  return (
    <div className="page explore-page">
      <div className="page-head">
        <div>
          <div className="eyebrow">Live retrieval · installed GSQL queries</div>
          <h1>Explore retrieval</h1>
          <p className="lede">The documents a search returns glow on the graph behind this page.</p>
        </div>
      </div>
      <div className="explore-grid">
        <section className="panel">
          <form
            className="search-form"
            onSubmit={(e) => {
              e.preventDefault();
              run();
            }}
          >
            <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="e.g. photo finish thousandths of a second 100 metres" />
            <select value={kind} onChange={(e) => setKind(e.target.value)} aria-label="Document kind">
              {KINDS.map((k) => (
                <option key={k} value={k}>
                  {k ? k.replace("_", " ") : "all kinds"}
                </option>
              ))}
            </select>
            <label className="toggle">
              <input type="checkbox" checked={lexical} onChange={(e) => setLexical(e.target.checked)} /> lexical only
            </label>
            <button type="submit" className="btn btn-primary" disabled={busy || !query.trim()}>
              {busy ? <Spinner /> : "Search"}
            </button>
          </form>
          {error && <div className="ask-error">{error}</div>}
          {result && (
            <>
              <div className="search-meta">
                <span>{result.passages.length} passages</span>
                <span>{seconds(took)}</span>
                <span>{result.tg_steps.length} TigerGraph calls</span>
                {Object.entries(result.rerank_status)
                  .filter(([, v]) => v === true)
                  .map(([k]) => (
                    <span key={k} className="chip chip-muted">
                      {k.replace(/_/g, " ")}
                    </span>
                  ))}
              </div>
              {result.bridge_entities.length > 0 && (
                <div className="bridges">
                  <span className="dim">PPR bridge entities</span>
                  {result.bridge_entities.slice(0, 10).map((b) => (
                    <span key={b.label} className={`chip chip-${b.entity_type.toLowerCase()}`} title={`${b.entity_type} · ${b.score.toFixed(4)}`}>
                      {b.label}
                    </span>
                  ))}
                </div>
              )}
              <ol className="passages">
                {result.passages.map((p) => (
                  <li key={p.passage_id} className="passage">
                    <div className="passage-head">
                      <button type="button" className="link" onClick={() => onCitation(p.doc_id)}>
                        {p.title}
                      </button>
                      <span className="dim">
                        {p.section} · <span className="mono">{p.doc_id}</span>
                      </span>
                    </div>
                    <p>{p.text}</p>
                    <div className="passage-scores">
                      <Score label="rrf" value={p.scores.rrf} max={maxRrf} />
                      <Score label="ppr" value={p.scores.ppr} max={maxPpr} />
                      <Score label="cos" value={p.scores.vec_sim} />
                      <Score label="rerank" value={p.scores.rerank_score ?? p.scores.rerank} />
                    </div>
                  </li>
                ))}
              </ol>
              <details className="tg-steps">
                <summary>TigerGraph calls</summary>
                <ul>
                  {result.tg_steps.map((s, i) => (
                    <li key={i} className="mono">
                      {s.query} · {s.rows} rows · {s.ms} ms
                    </li>
                  ))}
                </ul>
              </details>
            </>
          )}
        </section>
        <section className="panel">
          <div className="panel-head">
            <h3>Event series vector search</h3>
          </div>
          <p className="dim">Paraphrased events resolve to the graph's own series, e.g. "single-seat 1000m flatwater kayak".</p>
          <form
            className="search-form"
            onSubmit={(e) => {
              e.preventDefault();
              if (!seriesQuery.trim()) return;
              setSeriesBusy(true);
              seriesLive(seriesQuery.trim())
                .then((r) => setSeries(r.suggestions))
                .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
                .finally(() => setSeriesBusy(false));
            }}
          >
            <input type="search" value={seriesQuery} onChange={(e) => setSeriesQuery(e.target.value)} placeholder="two-man 1000 m kayak sprint" />
            <button type="submit" className="btn" disabled={seriesBusy || !seriesQuery.trim()}>
              {seriesBusy ? <Spinner /> : "Match"}
            </button>
          </form>
          {series && (
            <ol className="series">
              {series.map((s) => (
                <li key={s.series_id}>
                  <span>
                    {s.sport} · {s.gender} {s.event_name} <span className="dim">({s.season})</span>
                  </span>
                  <Score label="cos" value={s.sim} />
                </li>
              ))}
            </ol>
          )}
        </section>
      </div>
    </div>
  );
}
