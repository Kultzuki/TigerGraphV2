// How it works: the pipeline, how documents become graph data, the tools, how the agent decides
// (turn 1, fast path, composer, ReAct turns, per-fact validation; README "How the agent decides what
// to do next" is the source), how code resolves disagreeing sources, the live graph counts, the rules
// we hold ourselves to, and the commands to reproduce. Counts, the model name and the agent's limits
// are read from the exported data (site.json, the run meta); a missing value shows "—".
import { int } from "../lib/format";
import type { GraphData, RunMeta, Site } from "../lib/types";
import { CopyButton, SectionTitle } from "../components/Bits";

const kilo = (n: number | undefined) => (typeof n === "number" ? (n >= 10_000 ? `${Math.round(n / 1000)}k` : int(n)) : "—");

function Pipeline({ site, tools }: { site: Site; tools: number }) {
  const g = site.graph;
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
  // The display label without its host ("DeepSeek V4.1 Flash 1017 Fast"), else the model id.
  const name = site.model_label?.replace(/ on .*$/, "") || site.model;
  const model = name ? (name.length > 22 ? `${name.slice(0, 21)}…` : name) : "configurable model";
  return (
    <svg
      className="pipeline"
      viewBox="0 0 980 320"
      role="img"
      aria-label="Pipeline: the corpus is parsed by code, claim extraction and mention linking into TigerGraph. On turn 1 the model calls tools, which query TigerGraph, with claims resolved and the time policy applied by code. Code then answers from a structured tool's computed outputs after a review call (the fast path), or one composer call writes the answer, or more agent turns call the tools again. Code checks each fact against its cited rows and writes the answer line with its trace."
    >
      <defs>
        <marker id="pipe-head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
          <path d="M0 0L10 5L0 10z" />
        </marker>
      </defs>
      {box(10, 20, 170, "corpus.jsonl", `${int(g?.vertices?.Document)} documents`)}
      {box(230, 0, 210, "Parsers (code)", "events · medals · films · terms")}
      {box(230, 76, 210, "Claim extractor + linker", "LLM at build · cached in git", "warm")}
      {box(230, 152, 210, "Mentions + vectors", "Aho-Corasick · HNSW index")}
      {box(490, 76, 190, `TigerGraph ${g?.engine ?? ""}`.trim(), `${kilo(g?.total_vertices)} vertices · ${kilo(g?.total_edges)} edges`, "accent")}
      {box(722, 0, 236, model, "turn 1: tool call, asks + outputs")}
      {box(722, 86, 236, `${tools} tools + 2 control tools`, "claim resolver, time policy: code")}
      {box(722, 172, 236, "Fast path, composer, ReAct", "code + review, 1 call, turns 2–7")}
      {box(722, 258, 236, "Checks + finalize (code)", "each fact vs. its cited rows", "warm")}
      {box(490, 258, 190, "Answer line + trace", "every step, timed, logged")}
      {arrow("M180 51 C205 51 205 31 228 31")}
      {arrow("M180 51 C205 51 205 107 228 107")}
      {arrow("M180 51 C205 51 205 183 228 183")}
      {arrow("M440 31 C465 31 465 100 488 100")}
      {arrow("M440 107 L488 107")}
      {arrow("M440 183 C465 183 465 114 488 114")}
      {arrow("M840 62 L840 84")}
      {arrow("M840 148 L840 170")}
      {arrow("M840 234 L840 256")}
      {arrow("M682 104 L720 104")}
      {arrow("M720 122 L682 122")}
      {/* ReAct turns call the tools again. */}
      {arrow("M958 203 C976 203 976 117 960 117")}
      {arrow("M720 289 L682 289")}
    </svg>
  );
}

const TOOLS = [
  ["olympic_events", "round2_events, tg_event_series_search", "lists, counts, extremes with ties, per-edition trends; vector fallback for paraphrased events"],
  ["olympic_medals", "round2_events, round2_medal_results", "winners per edition, NOC counts with ties, distinct nations, repeat winners"],
  ["athlete_results", "round2_athlete_results", "an athlete's medals; ambiguous names come back as candidates"],
  ["films", "round2_film_relationships, round2_passages_by_id", "credits, release and money filters, exact gross / budget ratios"],
  ["office_succession", "round2_office_succession", "predecessors and successors one or two hops away, holders by year, service duration"],
  ["hipporag_search", "tg_hipporag_ppr, round2_claim_events, tg_claim_ledger, round2_film_credits_batch", "HNSW + lexical seeds, Personalized PageRank over mentions, rerank; attaches linked claim ledgers and film credits"],
  ["get_claim_ledger", "tg_claim_ledger", "claims as current, known by a time, or valid at a time, resolved by code with resolution notes; once a time policy is set, it resolves under that policy"],
  ["inspect_tables", "round2_document_passages", "parse article tables; filter, deduplicate, aggregate"],
  ["document_passages", "round2_document_passages", "read a document's passages in order"],
];

const RESOLUTION: [string, string][] = [
  ["Source authority", "Each claim gets a tier from its source class (official decision 5, official record 4, official schedule 3, provisional display, draft or legacy feed 2, secondary media 1, informal or model output 0), adjusted by modality: estimated, speculative and incomplete claims establish nothing."],
  ["Valid-time window", "A claim applies only inside its validity window at the requested instant."],
  ["Supersession", "An explicit supersedes link from a source of equal or higher authority retires the claim it supersedes."],
  ["Stale repetition", "A low-authority source that repeats superseded, provisional or legacy data is marked a stale repetition and adds no support. Recency is not authority."],
  ["Grouping", "Claims resolve in groups of the same topic, population scope and linked event, so claims about different events never pool into one conflict or one winner. Two different numbers for one scalar topic in one document are reported as a conflict."],
  ["Announced, not yet effective", "A notice already published at the policy instant that takes effect later resolves as announced for the future; the value in force still stands."],
];

export function DocsPage({ site, graph, meta }: { site: Site; graph?: GraphData | null; meta?: RunMeta }) {
  const g = site.graph;
  const vertices = Object.entries(g?.vertices ?? {}).sort((a, b) => b[1] - a[1]);
  const edges = Object.entries(g?.edges ?? {}).sort((a, b) => b[1] - a[1]);
  const vMax = Math.max(1, ...vertices.map(([, n]) => n));
  const eMax = Math.max(1, ...edges.map(([, n]) => n));
  const v = (key: string) => int(g?.vertices?.[key]);
  const e = (key: string) => int(g?.edges?.[key]);
  const sourceKind = graph ? graph.kinds.indexOf("source") : -1;
  const sources = graph && sourceKind >= 0 ? int(graph.nodes.k.filter((k) => k === sourceKind).length) : "—";
  const lim = meta?.limits;
  const limit = (n: number | undefined, label: string) => `${typeof n === "number" ? n : "—"} ${label}`;
  const limits = [limit(lim?.agent_turns, "turns"), limit(lim?.model_calls, "model calls"), limit(lim?.tool_calls, "tool calls"), limit(lim?.graph_calls, "TigerGraph queries")].join(", ");

  const docsTable = [
    [`Olympic event articles (${v("Event")})`, "infobox podiums (shared bronzes, team fields, vacant slots), participation counts, venue and dates", "Event, EventSeries, GamesEdition, EventRecord, MedalAward → MedalClaim → MedalRecipient → Person, NOC"],
    [`Films (${v("Film")})`, "credits; release; budget and gross as exact ranges with currency", "Film, FilmCredit → Person, FilmMoney"],
    [`Person pages (${e("DocumentHasPerson")})`, "officeholder term groups with predecessor and successor fields", "Person, Office, OfficeTerm, TermHasPredecessor / TermHasSuccessor"],
    [
      `LA 2028 source records (${sources})`,
      "one LLM call per record at build time: atomic claims with an exact quote span, source class, modality, publish / observe / effective times; a second pass links claims",
      `EvidenceClaim (${v("EvidenceClaim")}) + supersedes, repeats, corroborates, contradicts, clarifies`,
    ],
    [`Every document (${v("Document")})`, "ordered passages with Unicode offsets; infobox field spans; name mentions", `Document, Passage (${v("Passage")}), InfoboxField, PassageMentions{Person,Film,Office,Event}`],
    ["Passages and event series", "Qwen3-Embedding-0.6B, 512-d prefix", "HNSW vector attributes Passage.emb and EventSeries.emb"],
  ];

  // Follows "How the agent decides what to do next" in the README, step for step.
  const steps: [string, string][] = [
    [
      "Turn 1",
      `The model sees the system prompt, a catalog of the Games editions and sports in the graph, the question and ${TOOLS.length + 2} tool schemas: ${TOOLS.length} TigerGraph tools, set_time_policy and submit_answer. It must call at least one tool. If one structured tool answers every result the question asks for, the model calls only that tool with asks (each requested result, in order) and outputs (outputs[i] computes asks[i]).`,
    ],
    [
      "Fast path",
      "Code computes the outputs only when this is the question's first and only retrieval call, every ask has an output, coverage is complete (all editions, ties kept, no truncation, no linked claim) and the time policy hides no cited source. A separate model call, review_projection, then sees the question and the computed outputs, not the asks. For each request it names the output, the attribute asked about each item (a time, a score, a reason) and the field that states it. Code checks that the output was declared and that the field exists, so a list of names never answers a request for scores. If anything is unmapped, the agent goes on with the rows already fetched and the graph is not queried again.",
    ],
    [
      "Time policy",
      "When the question fixes an instant and asks what was known or in force then, the model calls set_time_policy (known_by or valid_at). Code applies it before any other call in the same turn. Sources published after the instant, or not in force at it, are hidden from every observation, earlier ones included, and can neither support the answer nor be cited. The instant's year must be grounded in the question or in dated evidence already shown.",
    ],
    [
      "Composer",
      "If turn 1 fetched evidence and the fast path did not answer, one composer call writes the answer instead of a second turn. It gets no retrieval tool schemas, only a forced submit_answer with an optional needs list. Its one message is compact: the question, the turn-1 asks, the time policy, the observations as shown (at most 48,000 characters) and code notes. Code validates the submission like any other, with one retry. The composer settles only fully established answers. It runs only when a tool call succeeded, no time-policy call failed, graph budget is left and at least 4 model calls remain.",
    ],
    [
      "ReAct turns",
      "If the composer derives partial or not_in_corpus, asks for more rows, is rejected twice or fails, the trace shows \"Back to agent loop\" and the ReAct loop continues at turn 2 with the same messages. The composer's calls are not added to them. Every row has a ref (o2.3 = row 3 of observation 2, o2.s = its code-computed summary). The model can search text, read a document, inspect a table, pull the claim ledger or retry a structured tool. An empty filtered search is repeated once over the whole corpus. An identical TigerGraph request within one question comes from a per-question cache, logged as a cache hit, not a query.",
    ],
    [
      "Submit and validate",
      "submit_answer carries one item per asked fact, plus context items. Each item has a value, the refs that state it, established true or false, an optional computation (count, sum, min, max, mean, difference, ratio) and, for a context item, an optional qualifies index. Code checks each item against its own cited rows: numbers, names and content words must be stated there, a number must be stated about the same subject, and code repeats every computation. Clock times such as 1:43.14 or \"11 minutes 15 seconds\" are read as seconds, so a difference, min, max, sum or mean of times is a time; a ratio of two times is a plain number. A value whose own claim is typed unavailable or unconfirmed cannot be established.",
    ],
    [
      "Qualifiers and premises",
      "An asked fact whose value is only a number the question states (2 for \"which two\") becomes context, so it cannot make the answer partial. A validated context item with a valid qualifies index is attached to that asked item; a bad index is ignored and recorded. A failing context item that qualifies nothing is dropped; a failing qualifier still rejects. Refs, long hex ids and tool or field names are stripped from the explanation before its sentences are checked. Failing items go back to the model with reasons. After 2 rejections, on the last turn or on an identical resubmission, they are dropped.",
    ],
    [
      "Answer, status, abstention",
      "Code writes the answer from the validated asked items: one \"item: value\" line each, or the value itself when one item is asked. Qualifiers follow their value in parentheses, or go into the explanation for a list or table. Asked items that are not established are stated as missing. The explanation keeps only the model's sentences that the evidence states. Citations are the union of the item and qualifier documents. The status is the more conservative of the model's claim and the one the items support: all established is answered, some is partial, none is not_in_corpus. not_in_corpus also needs a corpus-wide search or an authoritative record that the value is unavailable.",
    ],
    [
      "Limits",
      `At most ${limits} per question. The fast-path review and the composer count as model calls. The last turn may only call submit_answer, and so may any turn once a budget is nearly spent. A tool that runs out of graph budget returns an error with nothing shown (event scans return the pages read, marked truncated), and the next turn must submit.`,
    ],
  ];

  const rules = [
    "Conflicts between sources are settled by deterministic code, not by the model: the claim resolver applies the rules above and the model reads its verdicts and resolution notes.",
    "A time policy (known_by or valid_at an instant) hides every source not yet published, or not in force, at that instant: in later and earlier observations alike, and in the citations.",
    "The model's own answer text is not emitted: code writes the answer and explanation from the items that pass validation.",
    "Every LLM call is counted, including the fast-path review, the composer calls and retries.",
    "not_in_corpus is accepted only after a corpus-wide search or an authoritative record that the value is unavailable; a narrow lookup that finds nothing is not enough. Absence of a record never proves a negative.",
    "No question-specific rules: code runs no regex on the question's wording, and no question ids, benchmark file names or answers appear in runtime code; tests/test_boundaries.py checks both. The question grounds no value; code reads it only as a literal string.",
    "The dev set was written from the corpus and shares no question with the public set.",
    "A fresh clone builds with no model call: claim extractions and vectors are committed in data/round2.",
  ];

  const commands: [string, string][] = [
    ["Build the graph", "./build.sh hackathon-resources-round2/corpus.jsonl"],
    ["Answer a question file", "./run.sh hackathon-resources-round2/questions_public.jsonl answers_public.jsonl"],
    ["Ask one question", './ask.sh "Which nation won the most fencing golds at the 2024 Summer Olympics?"'],
    ["Serve this app with the live agent", "./serve.sh"],
    ["Check the submission bundle", `uv run --locked python evaluation/check_submission.py submission/round2${site.tag ? ` --tag ${site.tag}` : ""}`],
  ];

  return (
    <div className="page docs-page">
      <div className="page-head">
        <div>
          <div className="eyebrow">Architecture</div>
          <h1>Every answer, traced to the graph</h1>
          <p className="lede">
            {site.name} turns the corpus into a typed TigerGraph graph. On the first turn a tool-calling model looks up what the question needs through
            installed GSQL queries. Code then answers from the computed outputs, or one composer call writes the answer from the rows already fetched, or
            the agent takes more turns. Code resolves disagreeing sources, applies any time cut-off, and accepts only the facts it can check against the
            rows they cite.
          </p>
          <p className="dim small">
            Model in the exported runs: <span className="mono">{site.model_label ?? site.model ?? meta?.model_label ?? meta?.model ?? "—"}</span>
            {site.model && site.model_label ? <> (<span className="mono">{site.model}</span>)</> : null} (configurable).{site.judge_model ? <> Judge <span className="mono">{site.judge_model}</span>.</> : null} Graph <span className="mono">{g?.name ?? "—"}</span>.
            {site.repo && (
              <>
                {" "}
                Source:{" "}
                <a href={site.repo} target="_blank" rel="noreferrer">
                  {site.repo.replace(/^https?:\/\//, "")}
                </a>
                .
              </>
            )}
          </p>
        </div>
      </div>
      <section className="panel pipeline-panel">
        <Pipeline site={site} tools={TOOLS.length} />
      </section>
      <section className="doc-section">
        <SectionTitle eyebrow="Build" title="How documents become graph data">
          <code>./build.sh</code> parses the corpus in memory, loads it, installs the GSQL queries, reads every relationship back and writes the graph counts.
        </SectionTitle>
        <div className="panel table-scroll">
          <table className="doc-table">
            <thead>
              <tr>
                <th scope="col">Documents</th>
                <th scope="col">How they are read</th>
                <th scope="col">Becomes</th>
              </tr>
            </thead>
            <tbody>
              {docsTable.map((r) => (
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
        <SectionTitle eyebrow="Answer" title="The tools">
          {TOOLS.length} tools read TigerGraph through installed queries. The five structured tools (olympic_events, olympic_medals, athlete_results, films,
          office_succession) also take asks and outputs for the turn-1 fast path. Two more are control tools: set_time_policy fixes the instant the question asks about, and submit_answer hands
          the answer to the validator.
        </SectionTitle>
        <div className="panel table-scroll">
          <table className="doc-table">
            <thead>
              <tr>
                <th scope="col">Tool</th>
                <th scope="col">Installed queries</th>
                <th scope="col">What code does with the rows</th>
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
        <SectionTitle eyebrow="Decide" title="How the agent decides what to do next">
          After turn 1, code answers from a structured tool's computed outputs when it can (the fast path). Otherwise one composer call writes the answer
          from the rows already fetched. Only when that answer is not fully established does the agent take more turns.
        </SectionTitle>
        <div className="steps-grid decide-grid">
          {steps.map(([title, text], i) => (
            <div key={title} className="panel step-card">
              <div className="step-num">{i + 1}</div>
              <h3>{title}</h3>
              <p>{text}</p>
            </div>
          ))}
        </div>
      </section>
      <section className="doc-section">
        <SectionTitle eyebrow="Resolve" title="When sources disagree">
          The LA 2028 records contradict each other on purpose. A deterministic resolver in code decides which claim holds, under the question's time policy, and
          attaches resolution notes the model must follow.
        </SectionTitle>
        <div className="steps-grid resolution-grid">
          {RESOLUTION.map(([title, text]) => (
            <div key={title} className="panel step-card">
              <h3>{title}</h3>
              <p>{text}</p>
            </div>
          ))}
        </div>
      </section>
      <section className="doc-section">
        <SectionTitle eyebrow="Graph" title={`${int(g?.total_vertices)} vertices · ${int(g?.total_edges)} edges`}>
          {g?.name ?? "The graph"} on TigerGraph {g?.engine ?? ""}. {int(g?.verified_relationships)} relationships verified by readback after loading.
        </SectionTitle>
        <div className="counts-grid">
          <div className="panel counts">
            <h3>Vertex types</h3>
            {vertices.map(([name, n]) => (
              <div key={name} className="count-row">
                <span className="mono">{name}</span>
                <span className="count-bar" aria-hidden>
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
                <span className="count-bar" aria-hidden>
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
            {rules.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        </div>
        <div>
          <SectionTitle eyebrow="Reproduce" title="Commands" />
          <div className="commands">
            {commands.map(([label, cmd]) => (
              <div key={label} className="command">
                <div className="dim">{label}</div>
                <div className="code-line">
                  <code>{cmd}</code>
                  <CopyButton text={cmd} />
                </div>
              </div>
            ))}
          </div>
          {site.accuracy_method && <p className="dim small">Accuracy method: {site.accuracy_method}</p>}
        </div>
      </section>
    </div>
  );
}
