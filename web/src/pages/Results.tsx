// Recorded runs: headline numbers per set, distributions, every question with its score, and a
// drawer with the full answer line, the published answer, the judge's facts and a live re-run.
import { useEffect, useMemo, useState } from "react";
import { reproduceLive } from "../lib/api";
import { costOf, int, percentile, seconds, STATUS_LABEL, summarize, usd } from "../lib/format";
import type { AnswerLine, ReproduceResult, RunFile, Site, Split, Status } from "../lib/types";
import { AnswerBody } from "../components/AnswerBody";
import { AnswerCard } from "../components/AnswerCard";
import { Check, Spinner, Stat, StatusBadge } from "../components/Bits";

const SPLITS: { id: Split; label: string; note: string }[] = [
  { id: "public", label: "Public", note: "published answers · scored by our judge" },
  { id: "dev", label: "Dev", note: "written from the corpus · no public overlap" },
];
const STATUS_ORDER: Status[] = ["answered", "partial", "not_in_corpus"];

function Donut({ counts }: { counts: Record<Status, number> }) {
  const total = Math.max(1, STATUS_ORDER.reduce((n, s) => n + (counts[s] ?? 0), 0));
  let angle = -Math.PI / 2;
  const arcs = STATUS_ORDER.map((s) => {
    const share = (counts[s] ?? 0) / total;
    const start = angle;
    angle += share * Math.PI * 2;
    const large = share > 0.5 ? 1 : 0;
    const r = 34;
    const p = (a: number) => `${50 + r * Math.cos(a)} ${50 + r * Math.sin(a)}`;
    return share > 0 ? <path key={s} className={`donut-${s}`} d={share >= 0.999 ? `M 50 16 A 34 34 0 1 1 49.99 16` : `M ${p(start)} A ${r} ${r} 0 ${large} 1 ${p(angle - 0.015)}`} /> : null;
  });
  return (
    <div className="donut">
      <svg viewBox="0 0 100 100" aria-hidden>
        <circle cx="50" cy="50" r="34" className="donut-track" />
        {arcs}
      </svg>
      <ul>
        {STATUS_ORDER.map((s) => (
          <li key={s}>
            <span className={`status-dot dot-${s}`} />
            {STATUS_LABEL[s]} <b>{counts[s] ?? 0}</b>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Bars({ rows, value, format, label }: { rows: AnswerLine[]; value: (r: AnswerLine) => number; format: (n: number) => string; label: string }) {
  const sorted = [...rows].sort((a, b) => value(a) - value(b));
  const max = Math.max(1, ...sorted.map(value));
  const values = sorted.map(value);
  return (
    <figure className="bars">
      <figcaption>
        <span>{label}</span>
        <span className="dim">
          p50 {format(percentile(values, 0.5))} · p95 {format(percentile(values, 0.95))} · max {format(max)}
        </span>
      </figcaption>
      <div className="bars-track">
        {sorted.map((r) => (
          <span key={r.qid} className={`bar bar-${r.status}`} style={{ height: `${Math.max(2, (value(r) / max) * 100)}%` }} title={`${r.qid} · ${format(value(r))}`} />
        ))}
      </div>
    </figure>
  );
}

type SortKey = "qid" | "status" | "score" | "latency" | "tokens" | "llm" | "tg";

interface Props {
  site: Site;
  runs: Partial<Record<Split, RunFile>>;
  runErrors?: Partial<Record<Split, string>>;
  loadRun: (s: Split) => void;
  live: boolean;
  titleOf: (doc: string) => string;
  onCitation: (doc: string) => void;
  open: { split: Split; qid: string } | null;
  onOpen: (o: { split: Split; qid: string } | null) => void;
}

export function ResultsPage({ site, runs, runErrors, loadRun, live, titleOf, onCitation, open, onOpen }: Props) {
  const [split, setSplit] = useState<Split>(open?.split ?? "public");
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState<Status | "all">("all");
  const [sort, setSort] = useState<{ key: SortKey; dir: 1 | -1 }>({ key: "qid", dir: 1 });
  useEffect(() => {
    if (open?.split) setSplit(open.split);
  }, [open]);
  useEffect(() => loadRun(split), [split, loadRun]);
  const run = runs[split];
  const rows = run?.rows ?? [];
  const metrics = split === "dev" ? null : site.metrics[split];

  const stats = useMemo(() => {
    const counts = { answered: 0, partial: 0, not_in_corpus: 0 } as Record<Status, number>;
    let tokens = 0;
    let cost: number | null = 0;
    let judged = 0;
    let score = 0;
    for (const r of rows) {
      counts[r.status] += 1;
      tokens += r.input_tokens + r.output_tokens;
      const c = costOf(r, run?.meta);
      cost = cost === null || c === null ? null : cost + c;
      if (r.judge) {
        judged += 1;
        score += r.judge.score;
      }
    }
    const latency = rows.map((r) => r.latency_ms).sort((a, b) => a - b);
    const statusOk = rows.filter((r) => r.gold?.status && r.gold.status === r.status).length;
    return { counts, tokens: rows.length ? tokens / rows.length : 0, cost, accuracy: judged ? (100 * score) / judged : null, latency, statusOk, judged };
  }, [rows, run]);

  const view = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const out = rows.filter((r) => (status === "all" || r.status === status) && (!needle || r.qid.includes(needle) || (r.question ?? "").toLowerCase().includes(needle)));
    const key = (r: AnswerLine): number | string => {
      switch (sort.key) {
        case "status":
          return STATUS_ORDER.indexOf(r.status);
        case "score":
          return r.judge?.score ?? -1;
        case "latency":
          return r.latency_ms;
        case "tokens":
          return r.input_tokens + r.output_tokens;
        case "llm":
          return summarize(r).llmCalls;
        case "tg":
          return summarize(r).graphQueries;
        default:
          return r.qid;
      }
    };
    return out.sort((a, b) => {
      const x = key(a);
      const y = key(b);
      return (x < y ? -1 : x > y ? 1 : 0) * sort.dir;
    });
  }, [rows, query, status, sort]);

  const selected = open && open.split === split ? rows.find((r) => r.qid === open.qid) ?? null : null;
  const head = (key: SortKey, label: string) => (
    <th>
      <button type="button" className={sort.key === key ? "is-sorted" : ""} onClick={() => setSort({ key, dir: sort.key === key ? (-sort.dir as 1 | -1) : 1 })}>
        {label}
        {sort.key === key ? (sort.dir === 1 ? " ↑" : " ↓") : ""}
      </button>
    </th>
  );

  return (
    <div className="page results-page">
      <div className="page-head">
        <div>
          <div className="eyebrow">Recorded runs · tag {site.tag} · commit {site.commit?.slice(0, 7)}</div>
          <h1>Results</h1>
          <p className="lede">Every number here is recomputed from the answer files that were submitted. Open a question to see its full trace, or re-run it live.</p>
        </div>
        <div className="seg seg-lg" role="tablist" aria-label="Question set">
          {SPLITS.map((s) => (
            <button key={s.id} type="button" role="tab" aria-selected={split === s.id} className={split === s.id ? "is-on" : ""} onClick={() => setSplit(s.id)}>
              {s.label} {site.runs[s.id] ?? runs[s.id]?.rows.length ?? ""}
              <small>{s.note}</small>
            </button>
          ))}
        </div>
      </div>

      {!run && runErrors?.[split] ? (
        <div className="panel center-pad" role="alert">
          <h3>Could not load the {split} run</h3>
          <p className="dim">{runErrors[split]}</p>
          <button type="button" className="btn" onClick={() => loadRun(split)}>
            Try again
          </button>
        </div>
      ) : !run ? (
        <div className="panel center-pad">
          <Spinner label="Loading recorded run…" />
        </div>
      ) : (
        <>
          <section className="summary-grid">
            <div className="panel summary-card">
              <Donut counts={stats.counts} />
            </div>
            <div className="panel summary-card stats-grid">
              <Stat
                label="Accuracy"
                value={stats.accuracy !== null ? stats.accuracy.toFixed(1) : "—"}
                unit="%"
                tone="accent"
                hint={site.accuracy_method}
              />
              <Stat label="Status vs key" value={`${stats.statusOk}`} unit={`/${rows.length}`} />
              <Stat label="Tokens / q" value={int(metrics?.tokens_per_question_avg ?? stats.tokens)} />
              <Stat label="LLM calls / q" value={(metrics?.llm_calls_per_question_avg ?? rows.reduce((n, r) => n + summarize(r).llmCalls, 0) / Math.max(1, rows.length)).toFixed(2)} />
              <Stat label="TigerGraph / q" value={(metrics?.tigergraph_queries_per_question_avg ?? rows.reduce((n, r) => n + summarize(r).graphQueries, 0) / Math.max(1, rows.length)).toFixed(2)} />
              <Stat label="Latency p50" value={seconds(metrics?.latency_ms_p50 ?? percentile(stats.latency, 0.5))} />
              <Stat label="Latency p95" value={seconds(metrics?.latency_ms_p95 ?? percentile(stats.latency, 0.95))} />
              <Stat label="Cost" value={usd(metrics?.cost_usd_total ?? (split === "dev" ? site.dev?.cost_usd_total : undefined) ?? stats.cost)} tone="warm" hint="Estimated from the run's token prices" />
            </div>
            <div className="panel summary-card charts">
              <Bars rows={rows} value={(r) => r.latency_ms} format={seconds} label="Latency per question" />
              <Bars rows={rows} value={(r) => r.input_tokens + r.output_tokens} format={(n) => int(n)} label="Tokens per question" />
            </div>
          </section>

          <section className="panel table-panel">
            <div className="table-tools">
              <input type="search" aria-label="Filter questions by id or text" placeholder="Filter by id or question…" value={query} onChange={(e) => setQuery(e.target.value)} />
              <div className="seg seg-sm" role="group" aria-label="Filter by status">
                {(["all", ...STATUS_ORDER] as const).map((s) => (
                  <button key={s} type="button" aria-pressed={status === s} className={status === s ? "is-on" : ""} onClick={() => setStatus(s)}>
                    {s === "all" ? "All" : STATUS_LABEL[s]}
                  </button>
                ))}
              </div>
              <span className="dim" aria-live="polite">
                {view.length} question{view.length === 1 ? "" : "s"}
              </span>
            </div>
            <div className="table-scroll">
              <table className="runs-table">
                <thead>
                  <tr>
                    {head("qid", "Id")}
                    <th>Question</th>
                    {head("status", "Status")}
                    {head("score", "Score")}
                    {head("latency", "Latency")}
                    {head("tokens", "Tokens")}
                    {head("llm", "LLM")}
                    {head("tg", "TG")}
                  </tr>
                </thead>
                <tbody>
                  {view.length === 0 && (
                    <tr>
                      <td colSpan={8} className="dim empty-row">
                        No questions match this filter.
                      </td>
                    </tr>
                  )}
                  {view.map((r) => {
                    const s = summarize(r);
                    const mismatch = r.gold?.status && r.gold.status !== r.status;
                    return (
                      <tr key={r.qid} className={selected?.qid === r.qid ? "is-on" : ""} onClick={() => onOpen({ split, qid: r.qid })}>
                        <td className="mono dim">
                          <button type="button" className="row-open" onClick={(e) => { e.stopPropagation(); onOpen({ split, qid: r.qid }); }} aria-label={`Open ${r.qid}: ${r.question ?? ""}`}>
                            {r.qid}
                          </button>
                        </td>
                        <td className="q-cell">{r.question}</td>
                        <td>
                          <StatusBadge status={r.status} size="sm" />
                          {mismatch && <span className="warn-text small"> key: {STATUS_LABEL[r.gold!.status!]}</span>}
                        </td>
                        <td className="num">{r.judge ? <ScorePill score={r.judge.score} /> : "—"}</td>
                        <td className="num">{seconds(r.latency_ms)}</td>
                        <td className="num">{int(r.input_tokens + r.output_tokens)}</td>
                        <td className="num">{s.llmCalls}</td>
                        <td className="num">{s.graphQueries}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      {selected && run && (
        <Drawer onClose={() => onOpen(null)}>
          <AnswerCard
            row={selected}
            meta={run.meta}
            source="recorded"
            split={split}
            titleOf={titleOf}
            onCitation={onCitation}
            actions={<Reproduce row={selected} live={live} />}
          />
          {selected.gold && <GoldCompare row={selected} split={split} />}
        </Drawer>
      )}
    </div>
  );
}

function ScorePill({ score }: { score: number }) {
  const tone = score >= 0.999 ? "ok" : score >= 0.75 ? "mid" : "low";
  return <span className={`score score-${tone}`}>{(score * 100).toFixed(0)}</span>;
}

function Drawer({ children, onClose }: { children: React.ReactNode; onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="drawer-wrap">
      <button type="button" className="drawer-scrim" aria-label="Close answer detail" tabIndex={-1} onClick={onClose} />
      <aside className="drawer" aria-label="Answer detail">
        <button type="button" className="close" onClick={onClose} aria-label="Close answer detail" autoFocus>
          ×
        </button>
        {children}
      </aside>
    </div>
  );
}

function GoldCompare({ row, split }: { row: AnswerLine; split: Split }) {
  const gold = row.gold!;
  return (
    <section className="panel gold">
      <div className="panel-head">
        <h3>{split === "dev" ? "Expected facts (dev fixture)" : "Published answer"}</h3>
        {gold.status && <StatusBadge status={gold.status} size="sm" />}
      </div>
      <div className="answer-body">
        <AnswerBody value={gold.answer} />
      </div>
      {gold.note && split === "public" && <p className="dim">{gold.note}</p>}
      {row.judge?.facts && (
        <div className="facts">
          <div className="dim">Judge: {(row.judge.score * 100).toFixed(0)} / 100</div>
          {row.judge.facts.map((f, i) => (
            <Check key={i} ok={f.present} label={f.fact} />
          ))}
          {(row.judge.extra_items ?? []).map((x, i) => (
            <Check key={`x${i}`} ok={false} label={`Extra: ${x}`} />
          ))}
        </div>
      )}
    </section>
  );
}

function Reproduce({ row, live }: { row: AnswerLine; live: boolean }) {
  const [state, setState] = useState<{ busy: boolean; result: ReproduceResult | null; error: string | null }>({ busy: false, result: null, error: null });
  useEffect(() => setState({ busy: false, result: null, error: null }), [row.qid]);
  if (!row.question) return null;
  const d = state.result?.diff;
  return (
    <div className="reproduce">
      <button
        type="button"
        className="btn"
        disabled={!live || state.busy}
        title={live ? "Run this question again now and compare with the submitted line" : "Start ./serve.sh to re-run live"}
        onClick={() => {
          setState({ busy: true, result: null, error: null });
          reproduceLive(row)
            .then((result) => setState({ busy: false, result, error: null }))
            .catch((e: unknown) => setState({ busy: false, result: null, error: e instanceof Error ? e.message : String(e) }));
        }}
      >
        {state.busy ? <Spinner label="Re-running on TigerGraph…" /> : live ? "Reproduce live" : "Reproduce (needs ./serve.sh)"}
      </button>
      {state.error && <div className="ask-error">{state.error}</div>}
      {d && (
        <div className="diff">
          <Check ok={d.status_match} label="Status" detail={`${row.status} → ${state.result!.live.status}`} />
          <Check ok={d.citation_match} label="Citations" detail={`Jaccard ${d.citation_jaccard.toFixed(2)}`} />
          <Check ok={d.tg_query_sequence_match} label="TigerGraph query sequence" detail="names and parameters, in order" />
          <Check ok={d.answer_match} label="Answer text" detail={d.answer_match ? "identical" : "reworded"} />
          <div className="dim">
            latency {seconds(d.latency_ms.submitted)} → {seconds(d.latency_ms.live)} · tokens {int(d.total_tokens.submitted)} → {int(d.total_tokens.live)}
          </div>
        </div>
      )}
    </div>
  );
}
