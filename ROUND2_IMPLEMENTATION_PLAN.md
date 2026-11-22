# TigerGraph Round 2 Implementation Plan

Build a corpus-only question answering system that uses TigerGraph to traverse evidence, compute complete lists and counts, and resolve facts that change over time. Ship the command-line workflow first. The finalist packet gives **29 November 2026 at 11:59 p.m. IST** as the deadline. Aim to freeze the candidate on November 28.

## How to use this plan across chats

1. Open each new chat in the **same repository checkout**, or switch to the branch with the previous phase's changes. Paste the prompt under the phase you want to implement.
2. Have the chat read this file, the [technical brief](hackathon-resources-round2/README.md), the current code, and the handoff table below. The prompts are scoped so each phase ends with a result the next chat can verify.
3. At the end of each phase, update its handoff row with the files or interfaces that matter, the exact checks and their results, and any open dependency. Keep credentials and raw provider logs out of the handoff.

## Architecture and shared contracts

```text
Build  corpus → parsers and evidence extraction → TigerGraph
                           └→ SQLite FTS5 passage index
Run    question → typed plan → installed GSQL tools → evidence checks → answer
                                    ↑                         │
                                    └── targeted follow-up ──┘
```

- **Runtime.** Use Python, pyTigerGraph, installed GSQL queries, SQLite FTS5, and one model API with structured output. Put graph schema and queries under `graph/`, Python code under `src/round2/`, tests under `tests/`, and `build.sh` and `run.sh` at the root. Lock dependency versions and list the real configuration keys in `.env.example`.
- **Evidence.** Use `doc_id` for source identity. A passage carries its document ID, offsets into the decoded corpus text, and original text. Every extracted fact or claim points back to a passage or an infobox span. SQLite returns candidate IDs. TigerGraph supplies the relevant rows, evidence, and relationships at runtime.
- **Plan and tool results.** A plan identifies the requested facts, entities, filters, operations, and optional time modes. Each graph tool returns rows, source references, and the limits of what it searched. For lists or extrema include matched scope, missing fields, and a truncation indicator. Carry each requested fact through to a supported value or an explicit unresolved outcome.
- **Input isolation.** Build from `corpus.jsonl`. Give the live agent the question text and graph or corpus evidence. The runner uses `qid` for output and log correlation. The evaluator alone uses public gold answers, statuses, notes, and reference IDs. Run the hidden set with the frozen submission candidate in Phase 7. The corpus governs fictional and real events alike.
- **Output and trace.** Emit the README fields `qid`, `status`, `answer`, `explanation`, `citations`, `input_tokens`, `output_tokens`, `latency_ms`, and `trace`. A common recorder writes steps as they happen. Each TigerGraph invocation shares an ID and UTC timestamp between the answer trace and the client request log. Record query name, parameters, returned row count, and elapsed time. Record provider-reported tokens on each LLM call, including retries when usage is reported. Keep operational errors visible in the trace.

## Phase 1 Foundation and live TigerGraph connection

**Implement**

1. Set up the Python project, dependency lock, `.env.example`, and local output and credential ignores. Create `build.sh <corpus>` and `run.sh <questions> <answers>` entry points with clear argument and configuration errors.
2. Build the shared configuration, TigerGraph client, and trace recorder. Add a small corpus-derived smoke fixture. In a dedicated development graph, install a read query, load the fixture, and call the installed query through the Python client.
3. Exercise the answer serializer and request logger with the live round trip. Record the TigerGraph deployment and engine version in the handoff because later GSQL needs to match it.

**Done when** a single command shows a real installed query returning a known fixture row and its source ID, with the same timestamp and invocation ID in its trace and request log. The handoff says whether the live check had working credentials and gives the exact rerun command.

**Paste into chat**

> Read `ROUND2_IMPLEMENTATION_PLAN.md` and the Round 2 technical brief. Implement Phase 1 in this workspace. Build the project scaffold, configuration, live TigerGraph round trip, and shared trace recorder. Run the acceptance checks and update the Phase 1 handoff row. Keep the smoke fixture small so we can build the full loader in Phase 2.

## Phase 2 Corpus ingestion and graph schema

**Implement**

1. Ingest all 3,530 documents and store passages with stable IDs and offsets. Parse infobox fields by template and preserve the original value and span. Retain body text and report unsupported templates or fields that could affect coverage.
2. Model Games editions, event series, events, medal awards, people, NOCs, films, offices, and office terms. Seed event-series identity from corpus titles and validate aliases using sport, discipline, gender, format, and class. Link claims to unique sources even when several records describe the same event.
3. Handle team and individual awards, additional podium slots, missing numeric fields, money ranges and currencies, and suffix-indexed office terms. Link individual team members only when a source supports the link. Keep missing values explicit.
4. Make `build.sh` create or refresh the graph safely, load the data, install available queries, and export counts by vertex and edge type from the live graph. Use stable IDs and verify that a repeat load of the same corpus preserves counts and relationships. Record the corpus checksum.

**Done when** `./build.sh hackathon-resources-round2/corpus.jsonl` loads 3,530 `Document` vertices, exports live counts, and validates evidence links. Spot-check one cross-edition alias, a team award, a missing count, and an officeholder with multiple offices.

**Paste into chat**

> Read `ROUND2_IMPLEMENTATION_PLAN.md`, the technical brief, and the Phase 1 handoff. Implement Phase 2 using the existing client and build entry point. Load and verify the complete corpus, export live graph counts, and document the command and representative parsing checks in the handoff.

## Phase 3 Structured GSQL tools

**Implement**

1. Install parameterized read queries for event lookup and enumeration, medal and athlete results, grouped comparisons, event-series trends, film relationships, and office succession. Expose them through typed Python tools and the shared recorder.
2. Let the graph enumerate the full matching scope before counting or finding extrema. Define the grouping key for the requested unit, such as distinct awards for medal counts and distinct events for event lists. Keep ties, report missing inputs, and preserve source IDs for each result. Paginate exhaustive outputs when needed and carry coverage metadata across pages.
3. Return structured values in a stable order. Exercise the tools with representative inputs and prove that `run.sh` can serialize a completed structured answer. Phase 5 will provide the general question-to-tool controller.

**Done when** live fixtures cover a complete list, a count with a tie, a cross-edition trend, an athlete career, and a multi-hop relationship. Each fixture checks factual rows, coverage, and references. Include a case where a missing input could change an extremum.

**Paste into chat**

> Read `ROUND2_IMPLEMENTATION_PLAN.md`, the technical brief, and the completed handoffs. Implement Phase 3. Write and validate the installed GSQL tools on the loaded corpus, with coverage and source references on each result. Exercise the answer and trace output and update the Phase 3 handoff.

## Phase 4 Passage retrieval and time-sensitive evidence

**Implement**

1. Build a title-aware FTS5 passage index in `build.sh`. Return stable candidate IDs and fetch or expand the candidates through TigerGraph. Use passage search for aliases, explanations, evidence found in a different article, and follow-ups on missing fields.
2. Extract source-backed claims from the 39 LA 2028 source records and link them to their event or entity in TigerGraph. Preserve the predicate, value, source type, status, exact evidence span, and any publication, observation, or effective time. Validate spans against the corpus and audit event links, timestamps, and the highest-impact claims. Cache extraction by source hash, schema, and model settings so it can be regenerated from the corpus.
3. Expose claim history through GSQL. Resolve authority for the particular predicate and time mode. A registration record supports entries. A certified participation record can support actual starters. A known-by question filters on when evidence became available. A valid-at question can use later evidence that establishes what applied at the requested time. Preserve dated revisions, provisional observations, and dependencies between reports.

**Done when** the live graph can return the original passages for a narrative answer, a provisional-to-official change, and an unresolved claim. Verify the resolver on fixture claims with a late stale report, a time cutoff, and a missing official value.

**Paste into chat**

> Read `ROUND2_IMPLEMENTATION_PLAN.md`, the technical brief, and the completed handoffs. Implement Phase 4. Add FTS5 passage discovery and corpus-derived claim history with source and time checks. Verify the live TigerGraph evidence path and update the Phase 4 handoff with the statuses and cutoff rules the agent should use.

## Phase 5 Agent planning and answer verification

**Implement**

1. Use schema-constrained model output to select typed tools, validate arguments, and track the answerable parts of each question. Run an initial graph query and inspect coverage. Let missing evidence, unresolved entities, or conflicts trigger a targeted next step. Set a configurable limit on calls and retries.
2. Verify structured rows in code. For narrative and disputed facts, check each proposed claim against its retrieved passages. Use `answered` for fully supported answers, `partial` when some requested facts are supported, and `not_in_corpus` when a targeted corpus search cannot establish the requested facts. Timeouts and other execution errors follow an error or retry path. An empty result supports a negative only when the relevant evidence establishes that negative or the checked scope is exhaustive for the question.
3. Derive citations from the evidence actually used. Finish `run.sh` so it reads the given JSONL, passes the question text to the agent, writes one result per row, and saves the query log and run metadata.

**Done when** a direct query, complete list, conflict, partial answer, and unsupported question all run through the same CLI. Inspect at least one follow-up whose tool choice depended on evidence it found. Validate the output schema, token sums, and reconciliation of TigerGraph trace steps with log entries.

**Paste into chat**

> Read `ROUND2_IMPLEMENTATION_PLAN.md`, the technical brief, and the completed handoffs. Implement Phase 5 using the existing graph and retrieval tools. Build the bounded planning and verification loop, then verify all three answer statuses through `run.sh`. Update the Phase 5 handoff with the commands and any remaining failure modes.

## Phase 6 Public evaluation and targeted improvements

**Implement**

1. Build the evaluator and run the public set. Measure fully correct answers for the reported public accuracy and document how structured and prose answers are judged. Use per-fact accuracy, exact list completeness, extra incorrect items, correct abstention, and citation coverage to diagnose errors. A top-20 passage BM25 probe retrieved all labeled sources for only 21 of 32 public multi-document questions, so track complete evidence retrieval alongside average recall.
2. Label failures by ingestion, entity resolution, scope, retrieval, authority, verification, or formatting. Fix the highest-impact general failures and check them on fresh questions or fixtures. Include tests with an absent edition, a close event name, a changed time cutoff, a stale report, and a false premise.
3. Compare the same questions with and without evidence-triggered follow-ups. If failures involve missing paraphrased passages, test dense retrieval or reranking against the simpler search at a comparable evidence budget. Choose the runtime model and reasoning configuration from measured accuracy, honesty, tokens, and p95 latency.

**Done when** all 50 public rows have been generated, scored, and checked by the validator. The handoff records the baseline, the highest-impact fixes and their measured effects, the chosen configuration, and remaining weaknesses. Keep the public scoring code outside the runtime path.

**Paste into chat**

> Read `ROUND2_IMPLEMENTATION_PLAN.md`, the technical brief, and the completed handoffs. Use Phase 6 to run and score the public set, diagnose errors, and make measured general improvements. Keep gold data in the evaluator. Recommend the configuration to freeze and record the results in the Phase 6 handoff.

## Phase 7 Reproduction and submission

**Implement**

1. Freeze the commit, corpus checksum, dependencies, installed queries, prompts, model settings, and runtime configuration. Verify the build on a clean checkout and dedicated judge-ready graph. Document required access, the architecture, the tools, and the agent's stopping and follow-up decisions in the project README.
2. Run both sets with that configuration. Generate `metrics.json` from the final answer files and run metadata. Reconcile question counts, tokens, latency percentiles, model calls, graph queries, trace steps, cost, and elapsed time. Describe public accuracy and set hidden accuracy to `null`.
3. Validate all 100 rows, citations against the corpus, every TigerGraph step against its timestamped log entry, and graph counts against the loaded graph. Tag the exact commit that produced the outputs. Rehearse a fresh question and a rerun of a submitted question with the same answer facts, citations, and comparable trace.

```bash
./build.sh hackathon-resources-round2/corpus.jsonl
./run.sh hackathon-resources-round2/questions_public.jsonl answers_public.jsonl
./run.sh hackathon-resources-round2/questions_hidden.jsonl answers_hidden.jsonl
```

**Done when** the seven submission items are ready. They are the GitHub repo link with its architecture README, `answers_public.jsonl`, `answers_hidden.jsonl`, `metrics.json`, the Git tag, TigerGraph query logs for both runs, and vertex and edge counts by type. The clean setup, locked dependencies, and `.env.example` are part of the repo.

**Paste into chat**

> Read `ROUND2_IMPLEMENTATION_PLAN.md`, the technical brief, and the completed handoffs. Carry out Phase 7 using the frozen candidate. Reproduce the clean build, generate and validate both runs and their metrics and logs, and identify the exact submission artifacts. Update the final handoff with the build, run, and rehearsal results.

## Handoff status

| Phase | State | Key files, verification, and open dependencies |
|---|---|---|
| 1 Foundation | Complete | `./build.sh tests/fixtures/smoke_corpus.jsonl` passed with working credentials on Savanna Database-1 / Workspace-1, graph `Round2Dev`, engine **4.2.6**. The installed `round2_smoke_lookup` returned one row for `Q303623` with the expected title “Canoeing at the 2012 Summer Olympics – Men's K-2 1000 metres”. The [answer trace](outputs/phase1-sb8w_3ad/answers_smoke.jsonl) and [request log](outputs/phase1-sb8w_3ad/tigergraph.requests.jsonl) matched on every query field, including invocation `7e292d0c-1ed0-4c7a-84ec-8f0e4685a396` at `2026-11-22T09:24:38.879877+00:00`. Local outputs are gitignored and the build regenerates them. `.venv/bin/python -m unittest discover -s tests -v` passed all 7 tests. `uv lock --check --offline --cache-dir .uv-cache` passed. Both root scripts exit 2 with usage when called without arguments. Phase 2 can extend `build.sh` using `src/round2/graph.py`, `src/round2/trace.py` and the workspace configuration. The Phase 1 loader reads one document. |
| 2 Ingestion | Complete | The [reviewed build](#reviewed-build-for-phase-4) on `Round2DevV2` contains all 3,530 documents and 220,605 verified relationships. |
| 3 GSQL tools | Complete | All 26 live acceptance cases passed at both page sizes on `Round2DevV2`. The validator reconciled 42 initial and 31 repeat TigerGraph calls. Use the [reviewed build](#reviewed-build-for-phase-4) for Phase 4. |
| 4 Passage and claim evidence | Pending | |
| 5 Agent | Pending | |
| 6 Public evaluation | Pending | |
| 7 Submission | Pending | |

## Reviewed build for Phase 4

Use `TG_GRAPH=Round2DevV2` on the development deployment running TigerGraph 4.2.6. The [reviewed graph counts](outputs/phase2-hpsyuzi7/graph_counts.json) cover 133,283 vertices, 220,605 verified relationships, and four passage readbacks. The corpus SHA-256 remains `904476101022d8090f430d844eb11e5ddab76c3e26662c5c7f60fa01e4206250`. The parsed dataset SHA-256 is `aa640a3f6b24a9400017e753cb6a4a459ac6d960560e36598112c27fe1d24728`.

The repeat build returned `previous_verified_build: true` and a byte-identical [count export](outputs/phase2-86oh1hjr/graph_counts.json), including the full relationship digest. Its [coverage report](outputs/phase2-86oh1hjr/coverage.json) records 384 team-event competitor counts with unconfirmed units, 507 unresolved team rosters, and two partially parsed rosters. A clean copy of the staged source installed its locked dependencies offline and passed the unit suite.

Run the build and the structured checks using the commands in the project README. The suite now includes the 11 original cases and 15 regressions. Both live runs produced 19 answered, six partial, and one empty-scope result, with identical ordered rows, coverage, explanations, and citations. All 23 unit tests and the offline lock check passed. [Run manifest](outputs/phase3-v2/run.json), [page-size 128 repeat](outputs/phase3-v2/run_repeat.json).

The revised graph links individual crew members and footnoted relay medalists, combines the two swimming relay title spellings, and uses explicit event descriptions to supplement missing title genders. A supported passage can establish whether a bare team-event participation count represents people or entries. Unknown units prevent a confirmed extremum. Source-backed names retain suffixes and office qualifiers. Office headings supply context for dated terms. Partially parsed lists and empty lookups with evidence gaps identify source documents for Phase 4 follow-up.

## Phase 2 handoff

The following records describe the original `Round2Dev` build.

### Live build and repeat load

Run from the workspace root.

```sh
./build.sh hackathon-resources-round2/corpus.jsonl
```

The build passed on Savanna `Round2Dev` with TigerGraph 4.2.6. The [first live count export](outputs/phase2-4g4z802w/graph_counts.json) reports 3,530 documents, 18,971 passages, 55,794 infobox fields, 131,529 total vertices, and 217,568 edges. The build compared every managed edge's live endpoints with the parsed graph and read back the original text and offsets for four documents. Edge totals come from the installed `round2_edge_counts` traversal. The built-in edge statistics reported lower totals after acknowledged writes.

Running the same command again on the same graph produced a [byte-identical count export](outputs/phase2-9mmvvv6b/graph_counts.json) and the same coverage report. The relationship SHA-256 was `971cdaef87b5369482f393be1a4238c09cc02b9e652d4225625bf4a66ad33436` for both builds.

Corpus SHA-256 is `904476101022d8090f430d844eb11e5ddab76c3e26662c5c7f60fa01e4206250`.

### Representative parsing checks

The live spot checks covered the alias, team award, missing counts, office terms, and film budget below. `.venv/bin/python -m unittest discover -s tests -v` passed all 15 tests. `uv lock --check --offline --cache-dir .uv-cache` passed.

- The 1996 men's cycling time trial (`Q275887`) and the 2024 men's road time trial (`Q117156494`) share a road cycling series. The 1996 track time trial (`Q17018014`) has a separate series. The 1996 road article's `event` field establishes the discipline.
- The 2012 men's K-2 1000 metres gold (`Q303623`) is one Hungarian team award with separate evidence spans for Rudolf Dombi and Roland Kökény. The article's prose confirms the split of the flattened infobox roster.
- The 2016 women's keirin (`Q26263572`) has `missing` states for competitors and nations. Its numeric fields store `-1`.
- Vladimir Putin's article (`Q7747`) has six office terms. Suffix 1 inherits President of Russia and suffix 3 inherits Prime Minister of Russia. The terms retain their own dates and source field links.
- The budget of *Munna Bhai M.B.B.S.* (`Q262778`) parses to INR 100–120 million. The original `₹10-12 crores` and its offsets are retained. The parsing suite also checks two bronze slots for `Q370708` and the independent film and album producer fields for `Q1520721`.

### Interfaces and coverage

`graph/corpus_schema.gsql` defines the graph. Use `EventRecord` for an event article's reported values and `MedalAward` for distinct podium awards. `AwardHasClaim` leads to the source-specific `MedalClaim` rows and their fields, NOC and documented recipients. Check each numeric state before using its value.

`round2_document_passages` returns the passages for a `Document` primary ID in source order. Pass `{"source_doc": (doc_id,)}` to the shared Python client. `start_offset` and `end_offset` index the decoded corpus text with an exclusive end. All 39 LA 2028 source records are available through this interface for Phase 4.

The [coverage export](outputs/phase2-9mmvvv6b/coverage.json) identifies 795 team medal claims with unresolved rosters, six events with results in the body alone, and infobox templates and fields kept as raw evidence. Currency marks such as `$` stay available when the source leaves the currency code ambiguous. A different corpus or parsed dataset uses an empty `TG_GRAPH` so the graph keeps a single build fingerprint.

## Phase 3 handoff

### Installation and structured answer run

`./build.sh --install-tools` installed the five Phase 3 queries on the verified `Round2Dev` corpus (3,530 documents, engine 4.2.6, SHA-256 `904476101022d8090f430d844eb11e5ddab76c3e26662c5c7f60fa01e4206250`). The full corpus build also installs these queries. Run the following from the workspace root with access to the verified graph.

```sh
./build.sh --install-tools
mkdir -p outputs/phase3
./run.sh --structured tests/fixtures/phase3_requests.jsonl outputs/phase3/answers_structured.jsonl > outputs/phase3/run.json
.venv/bin/python tests/validate_phase3.py outputs/phase3/run.json
.venv/bin/python -m unittest discover -s tests -v
uv lock --check --offline --cache-dir .uv-cache
```

The live run produced eight `answered`, two `partial`, and one `not_in_corpus` result. The validator checked the factual rows, coverage, and each cited document, field span, and recipient passage against the corpus. All 24 TigerGraph trace steps matched their log entries on invocation ID, UTC timestamp, query, parameters, row count, and elapsed time. The same 11 fixtures at page size 128 returned identical rows, coverage, and citations in the same order and reconciled all 13 repeat calls. The unit suite passed all 18 tests and the offline lock check passed. [Answers](outputs/phase3-LcaL6f/answers_structured.jsonl), [request log](outputs/phase3-LcaL6f/answers_structured.lbanc39p.tigergraph.requests.jsonl), [run manifest](outputs/phase3-LcaL6f/run.json), [repeat run manifest](outputs/phase3-LcaL6f/repeat_run.json).

### Live corpus checks

| Check | Verified result |
|---|---|
| Complete list and event grouping | Five Paris 2024 archery events covered across three pages of 2, 2, and 1. Grouping by gender yielded two men's, two women's, and one mixed event, with both tied groups retained. Sources `Q117156624` through `Q117156628`. |
| Medal count and ties | Four distinct Paris 2024 skateboarding gold awards grouped as AUS 2 and JPN 2, with both countries at the maximum. Sources `Q117156611` through `Q117156614`. |
| Cross-edition trend | The men's cycling road time trial series returned 1996 (23 nations), 2000 (26), 2008 (29), 2012 (30), and 2024 (27). The spans for the low and peak came from `Q275887` and `Q916174`. |
| Missing input for an extremum | The women's keirin series reported 18 competitors in 2012 (`Q2329168`). The 2016 and 2024 counts (`Q26263572`, `Q117156663`) were missing. The observed extrema are marked with `established: false`. |
| Athlete career | Yelena Isinbayeva's three linked pole-vault medals were 2004 gold, 2008 gold, and 2012 bronze. The evidence includes name spans in `Q2557677`, `Q847592`, and `Q1798873`. |
| Film path and budget | *Swades* and *Lagaan* link through director Ashutosh Gowariker, with credits in `Q1759650` and `Q843949`. The *Munna Bhai M.B.B.S.* budget matched INR 100–120 million and retained the original field from `Q262778`. |
| Office succession | Two prime ministerial terms in `Q7747` preserved their own dates and succession fields. The earlier term links Sergei Stepashin and Mikhail Kasyanov, and the later successor field is preserved as unresolved raw text. |
| Team award and empty scope | One Hungarian gold award in `Q303623` retains separate source spans for both crew members. The scan for 2025 archery events returned zero matched events and `not_in_corpus`. |

### Runtime interfaces and open dependencies

`src/round2/tools.py` exposes `StructuredTools`, `EventScope`, and `PersonSelector`. `round2_events` supplies distinct event lookups, lists, comparison groups, and series observations. `round2_medal_results` traverses awards and claims and groups their distinct award IDs by NOC. The other endpoints are `round2_athlete_results`, `round2_film_relationships`, and `round2_office_succession`. `ToolResult` carries `rows` with `references`, `coverage` for the scoped enumeration and evidence gaps, and a `summary` for derived values. Count and trend tools consume every page before computing extrema. An explicit `events` offset returns one page with a continuation offset when more rows remain.

The structured runner accepts JSONL with `qid`, `tool`, and `arguments`. It emits the submission answer schema and a per-run request log. The graph tools read Phase 2's parsed infobox evidence. Body-only facts, incompletely parsed team rosters, and time-sensitive LA 2028 claims require passage or claim evidence in Phase 4. Phase 5 will choose tools from question text and use coverage to decide whether to follow up or return a partial answer.
