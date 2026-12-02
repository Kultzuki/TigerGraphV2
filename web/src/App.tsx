// Meridian: the graph full bleed, a question plate on the left, the answer and its trace on the
// right, headline numbers along the bottom; results, the claim ledger, retrieval and docs one
// tab away. Recorded runs replay anywhere; with ./serve.sh running every question goes live.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { askLive, checkHealth, loadClaims, loadGraph, loadRun, loadSite } from "./lib/api";
import { normalizeQuestion, similarity, summarize } from "./lib/format";
import type { AnswerLine, ClaimsData, Example, GraphData, Health, RunFile, RunMeta, Site, Split } from "./lib/types";
import { Constellation, type ConstellationHandle, type Highlight, type Insets } from "./graph/Constellation";
import { AnswerCard } from "./components/AnswerCard";
import { AskPanel } from "./components/AskPanel";
import { Spinner } from "./components/Bits";
import { Legend, MetricsStrip, NodeCard, PAGES, TopBar, type Page } from "./components/Chrome";
import { DocsPage } from "./pages/Docs";
import { ExplorePage } from "./pages/Explore";
import { LedgerPage } from "./pages/Ledger";
import { ResultsPage } from "./pages/Results";

const PARAMS = new URLSearchParams(window.location.search);
const SPLITS: Split[] = ["public", "hidden", "dev"];

interface Shown {
  row: AnswerLine;
  source: "live" | "recorded";
  meta?: RunMeta;
}

function useWide() {
  const [wide, setWide] = useState(() => window.matchMedia("(min-width: 1100px)").matches);
  useEffect(() => {
    const list = window.matchMedia("(min-width: 1100px)");
    const update = () => setWide(list.matches);
    list.addEventListener("change", update);
    return () => list.removeEventListener("change", update);
  }, []);
  return wide;
}

export function App() {
  const [site, setSite] = useState<Site | null>(null);
  const [graph, setGraph] = useState<GraphData | null>(null);
  const [claims, setClaims] = useState<ClaimsData | null>(null);
  const [runs, setRuns] = useState<Partial<Record<Split, RunFile>>>({});
  const [loadError, setLoadError] = useState<string | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [page, setPageState] = useState<Page>(() => PAGES.find((p) => p.id === PARAMS.get("tab"))?.id ?? "ask");
  const [theme, setTheme] = useState(() => PARAMS.get("theme") ?? localStorage.getItem("meridian-theme") ?? "meridian");
  const [question, setQuestion] = useState(() => PARAMS.get("q") ?? "");
  const [source, setSource] = useState<"live" | "recorded">("recorded");
  const [busy, setBusy] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [suggestions, setSuggestions] = useState<Example[]>([]);
  const [shown, setShown] = useState<Shown | null>(null);
  const [extraHighlight, setExtraHighlight] = useState<Highlight | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [openResult, setOpenResult] = useState<{ split: Split; qid: string } | null>(null);
  const graphRef = useRef<ConstellationHandle | null>(null);
  const wide = useWide();
  const live = !!health?.live;

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("meridian-theme", theme);
  }, [theme]);

  useEffect(() => {
    Promise.all([loadSite(), loadGraph()])
      .then(([s, g]) => {
        setSite(s);
        setGraph(g);
      })
      .catch((e: unknown) => setLoadError(e instanceof Error ? e.message : String(e)));
    checkHealth().then((h) => {
      setHealth(h);
      if (h.live) setSource("live");
    });
  }, []);

  const fetchRun = useCallback((split: Split) => {
    loadRun(split)
      .then((r) => setRuns((prev) => (prev[split] ? prev : { ...prev, [split]: r })))
      .catch(() => undefined);
  }, []);
  // Recorded runs load in the background: they back replay, node cards and the results page.
  useEffect(() => {
    if (graph) SPLITS.forEach(fetchRun);
  }, [graph, fetchRun]);
  useEffect(() => {
    if (page === "ledger" && !claims) loadClaims().then(setClaims).catch(() => undefined);
  }, [page, claims]);

  const setPage = useCallback((next: Page) => {
    const doc = document as Document & { startViewTransition?: (cb: () => void) => unknown };
    const apply = () => setPageState(next);
    if (doc.startViewTransition && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) doc.startViewTransition(apply);
    else apply();
    const url = new URL(window.location.href);
    if (next === "ask") url.searchParams.delete("tab");
    else url.searchParams.set("tab", next);
    window.history.replaceState(null, "", url);
    setExtraHighlight(null);
  }, []);

  const docTitle = useMemo(() => {
    const map = new Map<string, string>();
    if (graph) graph.nodes.doc.forEach((doc, i) => doc && !map.has(doc) && graph.kinds[graph.nodes.k[i] ?? 0] !== "claim" && map.set(doc, graph.nodes.label[i] ?? doc));
    return map;
  }, [graph]);
  const titleOf = useCallback((doc: string) => docTitle.get(doc) ?? doc, [docTitle]);

  const recorded = useMemo(() => {
    const byQuestion = new Map<string, { split: Split; row: AnswerLine }>();
    const byDoc = new Map<string, { qid: string; split: Split; question: string }[]>();
    for (const split of SPLITS) {
      for (const row of runs[split]?.rows ?? []) {
        if (!row.question) continue;
        const key = normalizeQuestion(row.question);
        if (!byQuestion.has(key)) byQuestion.set(key, { split, row });
        for (const doc of row.citations) {
          const list = byDoc.get(doc) ?? [];
          list.push({ qid: row.qid, split, question: row.question });
          byDoc.set(doc, list);
        }
      }
    }
    return { byQuestion, byDoc };
  }, [runs]);

  const show = useCallback((next: Shown) => {
    setShown(next);
    setSelected(null);
    const docs = next.row.citations.length ? next.row.citations : [...summarize(next.row).retrieved];
    window.setTimeout(() => graphRef.current?.focusDocs(docs), 60);
  }, []);

  const ask = useCallback(
    async (q: string) => {
      setQuestion(q);
      setError(null);
      setSuggestions([]);
      const url = new URL(window.location.href);
      url.searchParams.set("q", q);
      window.history.replaceState(null, "", url);
      if (source === "live" && live) {
        setBusy(true);
        setElapsed(0);
        const started = performance.now();
        const tick = window.setInterval(() => setElapsed(performance.now() - started), 100);
        try {
          const row = await askLive(q);
          show({ row: { ...row, question: q }, source: "live" });
        } catch (e) {
          setError(e instanceof Error ? e.message : String(e));
        } finally {
          window.clearInterval(tick);
          setBusy(false);
        }
        return;
      }
      const hit = recorded.byQuestion.get(normalizeQuestion(q));
      if (hit) {
        show({ row: hit.row, source: "recorded", meta: runs[hit.split]?.meta });
        return;
      }
      const all = SPLITS.flatMap((split) => (runs[split]?.rows ?? []).map((r) => ({ split, qid: r.qid, question: r.question ?? "" })));
      const ranked = all
        .map((e) => ({ e, s: similarity(q, e.question) }))
        .filter((x) => x.s > 0.12)
        .sort((a, b) => b.s - a.s)
        .slice(0, 3)
        .map((x) => x.e);
      setSuggestions(ranked);
      setError(live ? "Not a recorded question. Switch to Live to ask the agent." : "Not a recorded question. Start ./serve.sh to ask the agent live.");
    },
    [source, live, recorded, runs, show],
  );

  // A ?q= link answers on load once the recorded runs (or the live agent) are ready.
  const asked = useRef(false);
  useEffect(() => {
    if (asked.current || !PARAMS.get("q") || health === null) return;
    if (!live && !runs.public) return;
    asked.current = true;
    void ask(PARAMS.get("q") ?? "");
  }, [health, live, runs, ask]);

  const highlight: Highlight | null = useMemo(() => {
    if (extraHighlight) return extraHighlight;
    if (page !== "ask" || !shown) return null;
    return { cited: new Set(shown.row.citations), retrieved: summarize(shown.row).retrieved };
  }, [extraHighlight, page, shown]);

  const insets: Insets = useMemo(() => {
    if (page !== "ask" || !wide) return { left: 0, right: 0, top: 64, bottom: 40 };
    return { left: 440, right: shown ? 500 : 0, top: 72, bottom: 96 };
  }, [page, wide, shown]);

  const openFromNode = (qid: string, split: string) => {
    const row = runs[split as Split]?.rows.find((r) => r.qid === qid);
    if (row) show({ row, source: "recorded", meta: runs[split as Split]?.meta });
    setPage("ask");
  };

  const citationFromPage = (doc: string, row?: AnswerLine, split?: Split) => {
    if (row && split) setShown({ row, source: "recorded", meta: runs[split]?.meta });
    setOpenResult(null);
    setPage("ask");
    window.setTimeout(() => graphRef.current?.focusDoc(doc), 120);
  };

  if (loadError) {
    return (
      <div className="boot">
        <div className="panel">
          <h2>Could not load the app data</h2>
          <p className="dim">{loadError}</p>
          <p>
            Run <code>uv run --locked python scripts/export_web_data.py</code> to write <code>web/public/data</code>.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className={`app page-${page}`}>
      <div className="sky" aria-hidden />
      {graph ? (
        <Constellation
          ref={graphRef}
          data={graph}
          highlight={highlight}
          insets={insets}
          theme={theme}
          dimmed={page !== "ask" && page !== "explore" && page !== "ledger"}
          selected={selected}
          onSelect={setSelected}
        />
      ) : (
        <div className="boot">
          <Spinner label="Drawing the graph…" />
        </div>
      )}
      <TopBar site={site} page={page} onPage={setPage} health={health} theme={theme} onTheme={setTheme} />

      {page === "ask" && site && (
        <main className="ask-layout">
          <div className="ask-left">
            <AskPanel
              groups={site.examples}
              live={live}
              source={source}
              onSource={setSource}
              busy={busy}
              elapsed={elapsed}
              error={error}
              suggestions={suggestions}
              question={question}
              onQuestion={setQuestion}
              onAsk={(q) => void ask(q)}
            />
            {graph && selected !== null && (
              <NodeCard
                graph={graph}
                index={selected}
                answersFor={recorded.byDoc.get(graph.nodes.doc[selected] ?? "") ?? []}
                onOpen={openFromNode}
                onClose={() => setSelected(null)}
              />
            )}
          </div>
          {shown && (
            <div className="ask-right">
              <button type="button" className="close floating" onClick={() => setShown(null)} aria-label="Close answer">
                ×
              </button>
              <AnswerCard row={shown.row} meta={shown.meta} source={shown.source} titleOf={titleOf} onCitation={(doc) => graphRef.current?.focusDoc(doc)} />
            </div>
          )}
          {graph && !shown && wide && (
            <div className="hero-copy">
              <div className="eyebrow">Agentic GraphRAG on TigerGraph</div>
              <h1>Every answer, traced to its sources.</h1>
              <p>
                {graph.nodes.key.length.toLocaleString()} stars, one per document, event series and claim. Ask a question and watch the agent's citations light
                up; weigh disagreeing LA 2028 records in the Ledger.
              </p>
            </div>
          )}
          {graph && <Legend graph={graph} onReset={() => graphRef.current?.reset()} />}
          <MetricsStrip site={site} />
        </main>
      )}

      {page === "results" && site && (
        <ResultsPage
          site={site}
          runs={runs}
          loadRun={fetchRun}
          live={live}
          titleOf={titleOf}
          open={openResult}
          onOpen={setOpenResult}
          onCitation={(doc) => {
            const split = openResult?.split;
            const row = split ? runs[split]?.rows.find((r) => r.qid === openResult?.qid) : undefined;
            citationFromPage(doc, row, split);
          }}
        />
      )}
      {page === "ledger" && (
        <LedgerPage
          data={claims}
          live={live}
          onFocusDocs={(docs) => {
            setExtraHighlight({ cited: new Set(docs.slice(0, 1)), retrieved: new Set(docs) });
            window.setTimeout(() => graphRef.current?.focusDocs(docs, { maxZoom: 5 }), 60);
          }}
        />
      )}
      {page === "explore" && (
        <ExplorePage
          live={live}
          onResults={(docs) => {
            setExtraHighlight({ cited: new Set(docs.slice(0, 3)), retrieved: new Set(docs) });
            graphRef.current?.focusDocs(docs, { maxZoom: 4 });
          }}
          onCitation={(doc) => citationFromPage(doc)}
        />
      )}
      {page === "docs" && site && <DocsPage site={site} />}

      <footer className="footer">
        {site && (
          <span>
            {site.tag} · {site.commit?.slice(0, 7)} · {site.model} · data exported {new Date(site.generated_at).toLocaleDateString("en-GB")}
          </span>
        )}
      </footer>
    </div>
  );
}
