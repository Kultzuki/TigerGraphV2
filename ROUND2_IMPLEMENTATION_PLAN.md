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
| 4 Passage and claim evidence | Complete | On `Round2DevV2`, the build indexed 18,971 passages and verified 108 claims from all 39 source records. All 16 live evidence cases and the Phase 1–3 regressions passed. See the [Phase 4 handoff](#phase-4-handoff). |
| 5 Agent | Complete | On `Round2DevV2`, eight natural-language CLI fixtures produced six `answered`, one `partial`, and one `not_in_corpus`. The validator reconciled 32 model calls and 21 TigerGraph invocations. See the [Phase 5 handoff](#phase-5-handoff). |
| 6 Public evaluation | Complete | All 50 rows passed the validator. The recommended configuration scored 37/50 fully correct, up from 16/50. See the [Phase 6 handoff](#phase-6-handoff). |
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

## Phase 4 handoff

### Live build and extraction audit

Run from the workspace root with the verified Savanna deployment configured in `.env`.

```sh
mkdir -p outputs/phase4-verification
TG_GRAPH=Round2DevV2 ./build.sh hackathon-resources-round2/corpus.jsonl > outputs/phase4-verification/build.json
shasum -a 256 outputs/passages.sqlite3 > outputs/phase4-verification/passage_index.sha256
TG_GRAPH=Round2DevV2 ./build.sh hackathon-resources-round2/corpus.jsonl > outputs/phase4-verification/build_repeat.json
shasum -a 256 -c outputs/phase4-verification/passage_index.sha256
```

The initial build passed on TigerGraph 4.2.6. It indexed 18,971 original passages from 3,530 documents and read back 108 claims across all 39 LA 2028 source records. The audit checked every claim attribute and its original passage, four additional corpus passage samples, 108 source-to-claim edges, 112 subject links, 22 underlying claim links, and 10 supersession links. The link audit had zero unmatched dependencies. All preexisting vertex and edge type counts matched the reviewed export. The combined graph has 133,392 vertices and 220,965 verified relationships. [Build manifest](outputs/phase4-verification/build.json), [live counts](outputs/phase4-taipgitr/graph_counts.json), [claim audit](outputs/phase4-taipgitr/claim_audit.json).

The repeat passed with `previous_verified_build: true`, `previous_verified_claims: true`, and all 39 extraction cache hits. `cmp outputs/phase4-taipgitr/graph_counts.json outputs/phase4-pu5wxegf/graph_counts.json` confirmed byte-identical count exports. The FTS5 file passed its saved SHA-256 check. [Repeat manifest](outputs/phase4-verification/build_repeat.json), [repeat audit](outputs/phase4-pu5wxegf/claim_audit.json).

The corpus and base dataset retain the checksums in the reviewed build. The claim dataset SHA-256 is `97ce5fe7c9beee6e62d9030e92e84b83207acca92dcfa59a6782dd0256d6561b`. The combined relationship SHA-256 is `17270b8a9a387db39d383faa299815a1ab3050d0f660fcda6f7b5a85a5e7eeed`. The local deterministic extraction model recognizes the supplied source formats. Its cache key includes source ID, title and text digest, the schema version and DDL digest, model settings and implementation digest, and the synthetic event catalog digest. The graph records a separate verified marker for the claim dataset, so a Phase 3 graph can be upgraded with its base fingerprint intact.

### Live evidence checks

```sh
TG_GRAPH=Round2DevV2 ./run.sh --structured tests/fixtures/phase4_requests.jsonl outputs/phase4-verification/evidence.jsonl > outputs/phase4-verification/evidence_run.json
.venv/bin/python tests/validate_phase4.py outputs/phase4-verification/evidence_run.json
```

The validator checked 16 live cases with 12 `answered` and four `not_in_corpus`. It reconciled all 21 TigerGraph invocations with the trace and checked the original citation spans against the decoded corpus. [Evidence run manifest](outputs/phase4-verification/evidence_run.json).

| Check | Live result |
|---|---|
| Narrative body evidence | Title-weighted FTS5 identified a passage from `SYN-LA28-076`. The TigerGraph read returned the source sentence explaining that coastal fog reduced visibility below the required minimum and delayed the opening round by ninety minutes. |
| Revised podium and stale report | The 21:07 PDT scoreboard showed Aurélien Bouchardy third (`S011`). The photo-finish jury placed Sipho Asante-Mensah third, effective at 22:15 PDT (`S031`). The later blog (`S016`) repeated the earlier board and was classified `stale`. |
| Publication cutoff and valid time | At 21:08 PDT the board observation was `provisional` in `valid_at` and still unpublished in `known_by`. It entered `known_by` at the inclusive 21:09 publication cutoff. A later signed table-tennis log also established an earlier actual start of 18:32 PDT. |
| Missing official values | The timing jury left the 9,000 m split unresolved (`S019`). The pacing projection (`S018`) stayed in context. The archery incident audit (`S028`) left the pause duration unresolved despite two estimates. |
| Predicate authority and other effective dates | The entry snapshot supported 42 registered slots, and the participation certificate supported 40 starters. The binding heat bulletin superseded the stale triathlon ticket time. The transfer notice kept Denmark in effect before 1 February 2029 and Norway from that date. |

### Phase 1–3 regression checks

```sh
TG_GRAPH=Round2Dev ./build.sh --smoke tests/fixtures/smoke_corpus.jsonl > outputs/phase4-verification/smoke.json
.venv/bin/python - <<'PY'
import json
from pathlib import Path
source = Path('tests/fixtures/phase3_requests.jsonl')
repeat = Path('outputs/phase4-verification/phase3_repeat_requests.jsonl')
with repeat.open('w', encoding='utf-8') as stream:
    for line in source.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        row['arguments']['page_size'] = 128
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
PY
TG_GRAPH=Round2DevV2 ./run.sh --structured tests/fixtures/phase3_requests.jsonl outputs/phase4-verification/phase3.jsonl > outputs/phase4-verification/phase3_run.json
.venv/bin/python tests/validate_phase3.py outputs/phase4-verification/phase3_run.json
TG_GRAPH=Round2DevV2 ./run.sh --structured outputs/phase4-verification/phase3_repeat_requests.jsonl outputs/phase4-verification/phase3_repeat.jsonl > outputs/phase4-verification/phase3_repeat_run.json
.venv/bin/python tests/validate_phase3.py outputs/phase4-verification/phase3_repeat_run.json
.venv/bin/python -m unittest discover -s tests -v
uv lock --check --offline --cache-dir .uv-cache
git diff --check
```

The Phase 1 smoke query returned `Q303623` on `Round2Dev` and reconciled invocation `540e3559-90ab-423f-a10d-77bc4ee8ad0e` with the saved request record. The full build and its repeat checked Phase 2 counts, relationships, and passage spans. Both Phase 3 runs passed 26 cases, with 19 `answered`, six `partial`, and one `not_in_corpus` each. Answer rows, explanations, coverage, and citations matched the reviewed baseline. The validator reconciled 42 and 31 TigerGraph invocations. All 30 unit tests passed, including the 23 baseline tests and an audit of the event and person links and publication times for all 39 source records. The offline lock and diff checks passed. A fresh copy of the source, tests, and corpus also passed `uv sync --locked --offline --cache-dir /Users/gifty/Coding/TigerGraph/.uv-cache` and the same 30 tests. [Smoke manifest](outputs/phase4-verification/smoke.json), [Phase 3 run](outputs/phase4-verification/phase3_run.json), [page-size 128 run](outputs/phase4-verification/phase3_repeat_run.json).

### Interfaces and remaining gaps

`EvidenceTools` exposes `search_passages` and `passages_by_id` for lexical discovery, scoped follow-ups, and original passages. Candidates carry stable IDs. `round2_passages_by_id` returns the graph's passage, title, and build checksum. `claim_history` uses the installed `round2_claim_history` query by event, person, or source document. `resolve_claim` evaluates the requested predicate and qualifier in `current`, `known_by`, or `valid_at` mode. Its summary identifies the chosen or limiting claims. Keep `provisional` distinct from a confirmed value, and use the limiting passages to explain `unresolved`. Use source-status and disposition fields when explaining conflicting reports.

Date-only observations have day precision. A cutoff inside that day may remain unresolved until the observation can be placed before it. Undated claims can appear in current and known-by evidence and may leave a valid-at lookup unresolved. Extraction covers the 39 supplied source records. The other corpus documents supply event identity, structured results, or retrieved narrative context. Phase 5 still needs question planning, selection of the supporting passages, and the general answer loop. Phase 6 will measure lexical retrieval coverage and evaluate targeted follow-ups.

## Phase 5 handoff

### Phase 4 review

Two resolver corrections preceded the agent implementation. The late-report check now recognizes agreement when a report names the same athlete and the jury adds an NOC. It still classifies a repeated, superseded placing as stale. Cutoff validation now checks the UTC instant. A local date near 1 January 1970 can otherwise reach TigerGraph as a negative timestamp, which the history query reserves for an open cutoff. The regressions cover same-name agreement in both individual placings and medal lists, and offsets on either side of the epoch.

```sh
mkdir -p outputs/phase5-review
./run.sh --structured tests/fixtures/phase4_requests.jsonl outputs/phase5-review/reviewed-evidence.jsonl > outputs/phase5-review/reviewed-run.json
.venv/bin/python tests/validate_phase4.py outputs/phase5-review/reviewed-run.json
./run.sh --structured tests/fixtures/phase3_requests.jsonl outputs/phase5-review/structured.jsonl > outputs/phase5-review/structured-run.json
.venv/bin/python tests/validate_phase3.py outputs/phase5-review/structured-run.json
```

All 16 live evidence cases passed, including the original passage spans and all 21 TigerGraph invocations. The shared tool dispatch also passed the 26 Phase 3 regression cases and reconciled their 42 graph calls. The graph schema, stored claims, and extraction fingerprint are compatible with the Phase 4 build. Passage reads now expose the source document kind so the agent can distinguish an article from a source record. [Phase 4 regression manifest](outputs/phase5-review/reviewed-run.json), [Phase 3 regression manifest](outputs/phase5-review/structured-run.json)

### Natural-language acceptance run

Use the verified corpus graph and local FTS5 index. Configure the model keys listed in `.env.example`. The acceptance run used Gödel Machines' `deepseek/deepseek-v4.1-flash` with forced, schema-constrained function calls, temperature zero, and thinking disabled. The publicly distributed question sets remain reserved for their evaluation phases.

```sh
mkdir -p outputs/phase5-verification
TG_GRAPH=Round2DevV2 ./run.sh tests/fixtures/phase5_questions.jsonl outputs/phase5-verification/acceptance.jsonl > outputs/phase5-verification/acceptance-run.json
.venv/bin/python tests/validate_phase5.py outputs/phase5-verification/acceptance-run.json
.venv/bin/python -m unittest discover -s tests -v
uv lock --check --offline --cache-dir .uv-cache
git diff --check
```

| CLI check | Verified outcome |
|---|---|
| Direct value and complete list | *Swades* runs 195 minutes (`Q1759650`). The Paris archery list contains five distinct events and cites all five event articles. |
| Disputed placing | The event lookup identified the men's 100 m final. Its history returned 20 claims. The controller used the returned predicate and qualifier to resolve third place across three claims. The photo-finish jury confirmed Sipho Asante-Mensah. The explanation identifies the superseded scoreboard and the stale spectator report. |
| Partly answerable | The timing jury confirmed Caleb Tolliver's 26:28.42 finish. Its missing 9,000 m split stayed unresolved. Both findings cite `SYN-LA28-S019`. |
| Unsupported | Three searches for the camera serial number in *Swades* yielded no supporting passage. The result was `not_in_corpus` with empty citations. |
| Narrative follow-up | The initial all-terms query returned zero passages. Retaining the entity words and relaxing to an any-term ranking returned the article. The code matched the coastal-fog explanation at offsets 827–941 in `SYN-LA28-076` and the verifier checked the quote in context. |
| Publication cutoff | At the inclusive 21:09 PDT cutoff, the available scoreboard placed Aurélien Bouchardy third. The answer is marked provisional and cites only `SYN-LA28-S011`. |
| Explicit negative | The shooting jury explicitly recorded no equipment penalties. The answer is JSON `false` with `SYN-LA28-S009` as evidence. |

The eight rows produced six `answered`, one `partial`, and one `not_in_corpus`. The validator checked the answer schema, facts, citations, quote offsets and per-question token sums. All 21 TigerGraph steps matched the request log, including invocation IDs, UTC timestamps, query parameters, row counts and timings. The 32 model calls used 25,225 input and 2,150 output tokens. The run took 46.546 seconds. All 36 unit tests and the offline lock and diff checks passed. [Run metadata](outputs/phase5-verification/acceptance-run-smqh2mpd/run.json), [archived answers](outputs/phase5-verification/acceptance-run-smqh2mpd/answers.jsonl), [TigerGraph log](outputs/phase5-verification/acceptance-run-smqh2mpd/tigergraph.requests.jsonl)

### Interfaces and remaining failure modes

`runner.py` isolates question text from IDs and evaluator fields, publishes completed JSONL atomically, and saves a separate run directory. `model.py` validates the forced function response and records usage for every attempt. `agent.py` tracks requested facts, reads coverage, and dispatches the existing graph and retrieval tools. `answer_views.py` builds citable values from graph rows and complete groupings. Model selections index these values or original passage excerpts. The run manifest records the model, limits, counts, and paths. Operational failures exit nonzero and preserve the failing trace.

- Lexical follow-ups inspect a bounded set of passages. Paraphrases, an unresolved alias, or evidence spread across several passages can still lead to an abstention. A narrative fact currently needs one independently sufficient passage.
- Planning and semantic verification depend on the model. A missed subquestion, wrong time mode, or overly narrow graph filter can miss supported facts. When an entity lookup is broad, the chooser sees at most 32 claim subjects. Film detail choices cover the first 12 matching films. The complete film-title and event lists use the full graph result.
- The resolver covers the predicates, qualifiers and source records extracted in Phase 4. Unavailable official values and equally ranked disagreements remain unresolved. Counts and extrema depend on the underlying graph coverage and units.

## Phase 6 handoff

### Scoring and input isolation

`evaluation/public_eval.py` projects the distributed public file to question text and IDs for the runner. The IDs correlate output and traces. The evaluator reads the published statuses, answers, notes, and reference IDs. It prepares a fact checklist and scores a human review tied to the answer by a fingerprint of its status, answer, explanation, and citations. The hidden set was reserved for Phase 7.

A fully correct answer matches the published status and all facts in the checklist, with complete lists and no extra items in the strict key comparison. Review accepts equivalent wording, title variants, case, units and timezone conversions. It checks ordering where position has meaning, such as succession. A list record is one fact. Each edition observation and each trend endpoint are separate facts. Prose is assessed clause by clause against the published key with its source and time qualifications. A correct abstention gives the appropriate status and avoids asserting an unsupported fact. Source-verified list items absent from the published key are counted separately from incorrect or out-of-scope items.

The validator checks question text and order, all output fields, citations and quoted offsets against the corpus, timestamped graph invocation IDs, per-attempt token sums, and timings. All generated rows require a TigerGraph call. The strict public score counts execution failures in the 50-question denominator. Citation recall measures labeled documents cited. Retrieval recall measures labeled documents returned in the agent's evidence tools before citation selection. Full multi-document coverage counts questions where every labeled document is present.

### Baseline and measured fixes

The Phase 5 CLI stopped on the first question because it selected an athlete lookup without a named athlete. The baseline was then run one question per invocation. Savanna initially redirected the installed endpoints to its workspace-status page. After Workspace-1 resumed, a read-only query confirmed readiness. Throttled baseline requests were retried serially. The 47 generated rows and three failed traces were independently validated. Baseline p95 covers the generated rows and reflects mixed isolated-run concurrency and retries.

| Public run | Generated | Fully correct | Fact units | Exact lists | Correct abstentions | Incorrect or out-of-scope items | Total model tokens | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 5 baseline | 47/50 | 16/50 (32%) | 56/167 | 3/20 | 3/4 | 25 | 250,751 | 45.804 s |
| Structured projections and typed source authority | 50/50 | 29/50 (58%) | 106/167 | 12/20 | 4/4 | 124 | 188,237 | 32.474 s |
| Series recovery, source traversal, multi-passage verification and reranking | 50/50 | 34/50 (68%) | 145/167 | 16/20 | 3/4 | 4 | 171,992 | 16.557 s |
| Recommended configuration with projection and alias safeguards | 50/50 | 37/50 (74%) | 150/167 | 17/20 | 4/4 | 0 | 186,801 | 19.877 s |

The first changes compute repeated winners from linked recipients and event-series IDs, filter awards by delegation and color, compute distinct delegation counts, and retain structured lists when a passage supports only one item. The second changes preserve the requested series and metric, traverse the same office for succession, check contiguous excerpts together, and follow source records to their events through the installed `round2_claim_events` query. The new query uses the verified Phase 4 corpus graph and ships with both a full build and `./build.sh --install-tools`. The final changes apply release filters to the film projection, check whether direct event fields answer the requested fact, and recover aliases for gender-only event labels. The final run restored all four correct abstentions and recovered the release shortlist, the requested winner identity, and both venue assignments.

The same top-20 lexical probe returned every labeled source for 21/32 multi-document questions with BM25 and 23/32 with the document-diversity reranker. Mean multi-document recall increased from 83.00% to 85.15% at the same evidence budget. The reranker is used for broad follow-up searches. Exact and document-scoped searches retain the BM25 ordering. [Retrieval probe](outputs/phase6/retrieval-probe.json).

Two career answers include additional team medals supported by the corpus. The published lists omit Simone Biles's Paris team gold and Teddy Riner's Tokyo mixed-team gold. Strict list scores record these differences. The corpus-grounded runtime keeps the linked awards. [Public baseline score](outputs/phase6/baseline.score.json), [first candidate score](outputs/phase6/candidate-v1.score.json), [second candidate score](outputs/phase6/candidate-v2.score.json), [recommended run score](outputs/phase6/freeze-candidate.score.json).

### Matched configuration checks

Ten public questions covered a series, a film comparison, succession, narrative quotes, an absent event, indirect evidence, and source conflicts. The three configurations used the same question file, DeepSeek V4.1 Flash, and the same code from the second candidate. Recovery changes the response to evidence gaps. Required graph traversals, including claim resolution and succession, run in both modes.

| Configuration | Fully correct | Fact units | Correct abstentions | Complete multi-document retrieval | Model tokens | p95 |
|---|---:|---:|---:|---:|---:|---:|
| Follow-ups off, thinking off | 5/10 | 20/26 | 1/2 | 5/7 | 26,229 | 16.360 s |
| Follow-ups on, thinking off | 6/10 | 18/26 | 1/2 | 6/7 | 42,972 | 19.627 s |
| Follow-ups on, thinking on | 5/10 | 22/26 | 1/2 | 7/7 | 97,934 | 348.444 s |

Follow-ups recovered an indirect film credit that the initial read missed. This trial gained one fully correct answer and complete retrieval on one more multi-document question at higher token cost. Fact counts favored the single-pass run because it captured the conflicting incident estimates. Thinking on yielded more fact units and retrieved more evidence, with fewer fully correct rows, more than twice the tokens, and a much higher p95. Small paired runs also showed plan variation at temperature zero. Treat the differences as measurements on this cohort. [Follow-ups off](outputs/phase6/cohort-single.score.json), [follow-ups on](outputs/phase6/cohort-followups.score.json), [thinking on](outputs/phase6/cohort-thinking.score.json).

### Fresh questions and regressions

The six new CLI cases checked an absent edition, bronze medalists in two similarly named events, publication cutoffs on either side of a schedule revision, a stale ticket, and a penalty assumed by the question. The first run passed four cases and exposed a label mismatch in the two time lookups. The corpus represents some events by gender alone in the title suffix. Alias recovery now accepts the explicit sport as that label when the other scope filters still apply. Both cutoff rechecks passed after the fix. The earlier cutoff returned the published evening schedule. The later cutoff returned the binding morning reschedule. The ticket carried the superseded time, and the shooting jury confirmed no penalty.

The six fresh questions and the two focused rechecks reconciled 37 and 10 TigerGraph invocations. The structured and evidence regression suites passed 26 and 16 live cases, reconciling 42 and 21 invocations. All 43 unit tests passed. The offline lock check and `git diff --check` passed. [Fresh question manifest](outputs/phase6/fresh-fixtures.run.json), [cutoff recheck manifest](outputs/phase6/cutoff-recheck.run.json), [structured regression](outputs/phase6/structured-regression.run.json), [evidence regression](outputs/phase6/evidence-regression.run.json).

### Recommended configuration

Use Gödel Machines `deepseek/deepseek-v4.1-flash` at temperature zero, with thinking off, evidence-triggered follow-ups on, and the document-diversity reranker for broad search. Keep the 36-model-attempt, 20-tool-call, and 80-graph-call limits, three provider retries, and the 90-second model timeout. Use the verified `Round2DevV2` graph on TigerGraph 4.2.6 and the corpus checksum recorded above. Reinstall `round2_claim_events` alongside the other installed queries in the judge-ready build. [Provider model settings](https://inference.goedelmachines.com/docs).

```sh
TG_GRAPH=Round2DevV2 ROUND2_MODEL=deepseek/deepseek-v4.1-flash \
  ROUND2_THINKING=false ROUND2_FOLLOWUPS=true ROUND2_PASSAGE_RANK=diverse \
  ROUND2_RETRIES=3 ROUND2_MODEL_TIMEOUT=90 ROUND2_MAX_MODEL_CALLS=36 \
  ROUND2_MAX_TOOL_CALLS=20 ROUND2_MAX_GRAPH_CALLS=80 \
  ./run.sh outputs/phase6/public_questions.jsonl outputs/phase6/public-recheck.jsonl > outputs/phase6/public-recheck.run.json
```

The recommended run validated 37 `answered`, six `partial`, and seven `not_in_corpus` responses. It reconciled 172 model attempts and 138 TigerGraph invocations. It used 170,425 input and 16,376 output tokens and took 495.569 seconds. The tools returned every labeled document on 29/32 multi-document questions, with 94.01% mean recall. The final citations covered every labeled document on 22/32, with 77.40% mean recall. [Public answers](outputs/phase6/freeze-candidate.jsonl), [run manifest](outputs/phase6/freeze-candidate.run.json), [request log](outputs/phase6/freeze-candidate-run-1_ramf81/tigergraph.requests.jsonl), [fact adjudication](outputs/phase6/freeze-candidate.adjudication.jsonl).

A separate valid-time guard for preliminary claims was added after the measured run started and passed a focused unit test at the validity boundary. The 50 public plans used current and publication-cutoff modes. The source manifests allow the public run and the current freeze recommendation to be checked independently. [Public-run source hashes](outputs/phase6/public-run-source.sha256), [recommended source hashes](outputs/phase6/freeze-source.sha256).

### Remaining weaknesses

The 13 strict misses cover four scope errors, three ingestion gaps, three entity-resolution errors, and one each in verification, formatting, and authority. The scope tally includes both source-supported medals omitted from the public key. Some participation extrema remain partial because coverage gaps could change the result. Questions that refer to a source without naming its event can still select the wrong edition or miss the linked authority. The financial comparison and an ambiguous succession chain also remain unreliable. Use these cases in the Phase 7 rehearsal alongside the normal clean-build and trace checks.
- Questions exceeding a call limit, repeated model failures, and unavailable graph endpoints take the execution-error path. The run directory keeps completed rows and the failure trace for diagnosis. Public-set accuracy, follow-up ablations, and model-cost tuning belong to Phase 6.
