// How it works: the pipeline, how documents become graph data, the tools, how the agent decides,
// the live graph counts, the rules we hold ourselves to, and the commands to reproduce.
import { int } from "../lib/format";
import type { Site } from "../lib/types";
import { CopyButton, SectionTitle } from "../components/Bits";

function Pipeline() {
  const box = (x: number, y: number, w: number, title: string, sub: string, tone = "") => (
    <g className={`pipe-box ${tone}`} transform={`translate(${x} ${y})`}>
      <rect width={w} height={62} rx={14} />
      <text x={16} y={26} className="pipe-title">
        {title}
      </text>
      <text x={16} y={45} className="pipe-sub">
        {sub}
      </text>
    </g>
  );
  const arrow = (d: string) => <path className="pipe-arrow" d={d} markerEnd="url(#pipe-head)" />;
  return (
    <svg className="pipeline" viewBox="0 0 980 300" role="img" aria-label="Pipeline from corpus to answer">
      <defs>
        <marker id="pipe-head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
          <path d="M0 0L10 5L0 10z" />
        </marker>
      </defs>
      {box(10, 20, 170, "corpus.jsonl", "3,530 documents")}
      {box(230, 0, 210, "Parsers (code)", "events · medals · films · terms")}
      {box(230, 76, 210, "Claim extractor + linker", "LLM at build · cached in git", "warm")}
      {box(230, 152, 210, "Mentions + Qwen3 vectors", "Aho-Corasick · 512-d HNSW")}
      {box(490, 76, 190, "TigerGraph 4.2.6", "133k vertices · 299k edges", "accent")}
      {box(730, 0, 240, "ReAct agent", "DeepSeek tool calling · ≤7 turns")}
      {box(730, 92, 240, "9 TigerGraph tools", "installed GSQL + code")}
      {box(730, 184, 240, "submit_answer validator", "citations · status · grounding", "warm")}
      {box(490, 220, 190, "Answer line + trace", "every step, timed, logged")}
      {arrow("M180 51 C205 51 205 31 228 31")}
      {arrow("M180 51 C205 51 205 107 228 107")}
      {arrow("M180 51 C205 51 205 183 228 183")}
      {arrow("M440 31 C465 31 465 100 488 100")}
      {arrow("M440 107 L488 107")}
      {arrow("M440 183 C465 183 465 114 488 114")}
      {arrow("M850 62 L850 90")}
      {arrow("M850 154 L850 182")}
      {arrow("M728 123 L682 112")}
      {arrow("M682 100 L728 120")}
      {arrow("M728 215 C700 240 700 251 682 251")}
    </svg>
  );
}

const DOCS_TABLE = [
  ["Olympic event articles (2,749)", "infobox podiums (shared bronzes, team fields, vacant slots), participation counts, venue and dates", "Event, EventSeries, GamesEdition, EventRecord, MedalAward → MedalClaim → MedalRecipient → Person, NOC"],
  ["Films (549)", "credits; release; budget and gross as exact ranges with currency", "Film, FilmCredit → Person, FilmMoney"],
  ["Person pages (155)", "officeholder term groups with predecessor and successor fields", "Person, Office, OfficeTerm, TermHasPredecessor / TermHasSuccessor"],
  ["LA 2028 source records (39)", "one LLM call per record: atomic claims with an exact quote span, source class, modality, publish / observe / effective times; a second pass links claims", "EvidenceClaim (146) + supersedes, repeats, corroborates, contradicts, clarifies"],
  ["Every document (3,530)", "ordered passages with Unicode offsets; infobox field spans; name mentions", "Document, Passage (18,971), InfoboxField, PassageMentions{Person,Film,Office,Event}"],
];

const TOOLS = [
  ["olympic_events", "round2_events, tg_event_series_search", "lists, counts, extremes with ties, per-edition trends; vector fallback for paraphrased events"],
  ["olympic_medals", "round2_events, round2_medal_results", "winners per edition, NOC counts with ties, distinct nations, repeat winners"],
  ["athlete_results", "round2_athlete_results", "an athlete's medals; ambiguous names come back as candidates"],
  ["films", "round2_film_relationships, round2_passages_by_id", "credits, release and money filters, exact gross / budget ratios"],
  ["office_succession", "round2_office_succession", "predecessors and successors one or two hops away, holders by year, service duration"],
  ["hipporag_search", "tg_hipporag_ppr, round2_claim_events, tg_claim_ledger, round2_film_credits_batch", "HNSW + lexical seeds, Personalized PageRank over mentions, Qwen3 rerank; attaches linked claim ledgers and film credits"],
  ["get_claim_ledger", "tg_claim_ledger", "claims as current, known by a time, or valid at a time, with resolution notes"],
  ["inspect_tables", "round2_document_passages", "parse article tables; filter, deduplicate, aggregate"],
  ["document_passages", "round2_document_passages", "read a document's passages in order"],
];

const STEPS: [string, string][] = [
  ["Turn 1", "The model sees the question, the tool schemas and the catalog of Games and sports in the graph. If one structured view answers everything (winners, maximum, series, predecessors…) it calls only that tool and code renders the answer: one LLM call, no model wording."],
  ["More turns", "Otherwise observations go back to the model, which can search text, read a document, inspect a table, or pull the claim ledger at a cut-off. Identical repeated calls get a short note instead of the same rows."],
  ["Submit", "submit_answer carries status, answer, citations and the requested items, each marked established or not. Code sends it back when a citation was never returned, the status disagrees with the items, not_in_corpus follows only narrow lookups, or a number or name appears in no observation."],
  ["Limits", "At most 7 turns, 20 model calls, 20 tool calls and 40 TigerGraph queries per question. The last turn may only submit."],
];

const RULES = [
  "No rule reads the question: only the model sees it. Regexes parse corpus text, normalise tool arguments, or check a draft answer against the observations.",
  "No question ids, benchmark file names or answers in runtime code; tests/test_boundaries.py fails the suite if any appear.",
  "The dev set was written from the corpus and shares no question with the public set; the hidden set is only run, never read for development.",
  "Both submitted runs use the same commit and settings, checked by evaluation/check_submission.py --tag.",
  "A fresh clone builds with no model call: claim extractions and vectors are committed in data/round2.",
];

const COMMANDS: [string, string][] = [
  ["Build the graph", "./build.sh hackathon-resources-round2/corpus.jsonl"],
  ["Answer a question file", "./run.sh questions_public.jsonl answers_public.jsonl > public.run.json"],
  ["Ask one question", './ask.sh "Which nation won the most fencing golds at the 2024 Summer Olympics?"'],
  ["Serve this app with the live agent", "./serve.sh"],
  ["Check the submission bundle", "uv run --locked python evaluation/check_submission.py submission/round2 --tag round2-submission-v3.7"],
];

export function DocsPage({ site }: { site: Site }) {
  const vertices = Object.entries(site.graph.vertices).sort((a, b) => b[1] - a[1]);
  const edges = Object.entries(site.graph.edges).sort((a, b) => b[1] - a[1]);
  const vMax = Math.max(...vertices.map(([, n]) => n));
  const eMax = Math.max(...edges.map(([, n]) => n));
  return (
    <div className="page docs-page">
      <div className="page-head">
        <div>
          <div className="eyebrow">Architecture</div>
          <h1>Every answer, traced to the graph</h1>
          <p className="lede">
            {site.name} turns the corpus into a typed TigerGraph graph, lets a tool-calling agent plan its own lookups over installed GSQL queries, and only
            accepts an answer whose citations, status and values the code can check against what the graph returned.
          </p>
        </div>
      </div>

      <section className="panel">
        <Pipeline />
      </section>

      <section className="doc-section">
        <SectionTitle eyebrow="Build" title="How documents become graph data">
          <code>./build.sh</code> parses the corpus in memory, loads it, installs 18 queries, reads every relationship back and writes the graph counts.
        </SectionTitle>
        <div className="panel table-scroll">
          <table className="doc-table">
            <thead>
              <tr>
                <th>Documents</th>
                <th>How they are read</th>
                <th>Becomes</th>
              </tr>
            </thead>
            <tbody>
              {DOCS_TABLE.map((r) => (
                <tr key={r[0]}>
                  {r.map((c, i) => (
                    <td key={i}>{c}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="doc-section">
        <SectionTitle eyebrow="Answer" title="The tools" />
        <div className="panel table-scroll">
          <table className="doc-table">
            <thead>
              <tr>
                <th>Tool</th>
                <th>Installed queries</th>
                <th>What code does with the rows</th>
              </tr>
            </thead>
            <tbody>
              {TOOLS.map((r) => (
                <tr key={r[0]}>
                  <td className="mono">{r[0]}</td>
                  <td className="mono dim">{r[1]}</td>
                  <td>{r[2]}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="doc-section">
        <SectionTitle eyebrow="Decide" title="How the agent decides what to do next" />
        <div className="steps-grid">
          {STEPS.map(([title, text], i) => (
            <div key={title} className="panel step-card">
              <div className="step-num">{i + 1}</div>
              <h3>{title}</h3>
              <p>{text}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="doc-section">
        <SectionTitle eyebrow="Graph" title={`${int(site.graph.total_vertices)} vertices · ${int(site.graph.total_edges)} edges`}>
          {site.graph.name} on TigerGraph {site.graph.engine}. {int(site.graph.verified_relationships)} relationships verified by readback after loading.
        </SectionTitle>
        <div className="counts-grid">
          <div className="panel counts">
            <h3>Vertex types</h3>
            {vertices.map(([name, n]) => (
              <div key={name} className="count-row">
                <span className="mono">{name}</span>
                <span className="count-bar">
                  <span style={{ width: `${(Math.log(n + 1) / Math.log(vMax + 1)) * 100}%` }} />
                </span>
                <span className="num">{int(n)}</span>
              </div>
            ))}
          </div>
          <div className="panel counts">
            <h3>Edge types</h3>
            {edges.map(([name, n]) => (
              <div key={name} className="count-row">
                <span className="mono">{name}</span>
                <span className="count-bar">
                  <span style={{ width: `${(Math.log(n + 1) / Math.log(eMax + 1)) * 100}%` }} />
                </span>
                <span className="num">{int(n)}</span>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="doc-section two-col">
        <div>
          <SectionTitle eyebrow="Rules" title="What we hold ourselves to" />
          <ul className="rules">
            {RULES.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        </div>
        <div>
          <SectionTitle eyebrow="Reproduce" title="Commands" />
          <div className="commands">
            {COMMANDS.map(([label, cmd]) => (
              <div key={label} className="command">
                <div className="dim">{label}</div>
                <div className="code-line">
                  <code>{cmd}</code>
                  <CopyButton text={cmd} />
                </div>
              </div>
            ))}
          </div>
          <p className="dim small">Accuracy method: {site.accuracy_method}</p>
        </div>
      </section>
    </div>
  );
}
