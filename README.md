# Round 2 TigerGraph QA

## Architecture Overview

```text
corpus.jsonl -> parser/extractor -> TigerGraph + SQLite FTS5
question -> plan -> GSQL/evidence tools -> coverage & follow-ups -> verification -> cited answer + trace
```

### How documents become graph data

The build parses articles into events, medal awards, people, film credits, and office terms. It extracts dated claims from source records and links revisions to their underlying evidence. TigerGraph stores these relationships and the original text spans. SQLite FTS5 indexes the passage IDs for keyword retrieval.

### What tools the agent has

Installed GSQL queries return scoped event, medal, athlete, film, and office results. The evidence tools search for passages, read the original text from TigerGraph, and follow reports to the events and people they describe. Claim history and resolution queries support source comparisons and time cutoffs.

### How the agent decides what to do next

The planner assigns a tool and scope to each requested fact. A later fact can use an entity established by an earlier finding. The agent inspects coverage and can expand up to two matched articles before rewriting a narrative search. Linked source records can trigger claim resolution across the event and person by authority and time. Verification checks resolved values alongside exact source quotes. The agent returns supported portions as `partial` and abstains with `not_in_corpus` when the evidence establishes none of the request.

## Build the corpus graph

Place the original Round 2 corpus and question files in `hackathon-resources-round2/` when setting up a fresh checkout. The technical brief is included in that directory.

Install `uv`, then copy `.env.example` to `.env`. Set `TG_HOST` and credentials for a development deployment. Use the gateway origin, e.g. `http://localhost:14240` for a local 4.x gateway or the supplied HTTPS origin for a hosted workspace. Environment variables take precedence over the file.

The example environment selects `Round2DevV4`. Set `TG_GRAPH` explicitly when upgrading an older checkout. For a new deployment, choose an empty graph for the first build. The account needs access to the graph list, schema changes, query installation, vertex and edge upserts, and graph reads. The build creates the named graph if it is absent. For a graph-scoped account, provision the graph first.

```sh
./build.sh hackathon-resources-round2/corpus.jsonl
```

The command parses and validates the corpus before uploading it. It adds missing graph types, installs the repository's GSQL queries, and upserts stable IDs in acknowledged batches through pyTigerGraph. It compares the live relationship endpoints with the parsed graph, reads back sample passages and every source claim, and checks live counts by type. The `round2_edge_counts` query counts edges by traversing the loaded graph. Rerun the same command to refresh the same build or recover from an interrupted load. The graph stores the corpus checksum and separate fingerprints for the base corpus and source claims. Use an empty `TG_GRAPH` for a different corpus or a change to either dataset fingerprint.

Each build prints its artifact directory under `outputs/`.

| File | Contents |
|---|---|
| `graph_counts.json` | Live vertex and edge counts by type, corpus SHA-256, relationship SHA-256, and passage checks |
| `coverage.json` | Counts and example source IDs for raw-only templates and fields, missing values, and unresolved parsing |
| `claim_audit.json` | Source-record coverage, validated claim spans, subject IDs, timestamps, lineage counts, and cache results |
| `tigergraph.requests.jsonl` | Installed verification calls with timestamps, parameters, row counts, and elapsed milliseconds |

The verified build publishes `outputs/passages.sqlite3` for the current corpus. Python's SQLite build must include FTS5. Extraction is deterministic for the supplied LA 2028 source formats and caches under `outputs/claim-cache/` by source content, schema, extraction model settings, and the event catalog. The build manifest records the index path, passage count, and source corpus checksum.

## Answer questions

Set `ROUND2_MODEL_API_KEY` in the ignored `.env` or in the environment. The default endpoint serves DeepSeek V4.1 Flash through Gödel Machines. Each request uses a forced function, a JSON schema, temperature zero, and thinking disabled. The client sends seed 42 by default and records provider-reported token usage, including reasoning tokens when available. [Provider API documentation](https://inference.goedelmachines.com/docs)

```sh
mkdir -p outputs/phase5-verification
./run.sh tests/fixtures/phase5_questions.jsonl outputs/phase5-verification/acceptance.jsonl > outputs/phase5-verification/acceptance-run.json
.venv/bin/python tests/validate_phase5.py outputs/phase5-verification/acceptance-run.json
```

Use the same two positional arguments for any question JSONL. Every input object needs a unique `qid` and a nonempty `question`. Only question text enters planning. The CLI writes one answer per input row, in order, and prints a manifest. Each invocation also saves its own answer copy, timestamped TigerGraph request log, and run metadata beside the requested output. A failed run exits nonzero, preserves the previous answer file, and records the failed line and its available trace in the run directory.

The planner splits the question into requested facts and selects a tool for each. For structured questions, Python projects the selected answer from the matching graph rows, assembling complete lists and tied extrema. The verifier checks ambiguous projections and tests whether direct event fields answer the request. Gaps can trigger a search in the affected documents. Narrative answers use up to three contiguous graph excerpts and a second check against the question and the surrounding text. An empty keyword conjunction triggers a broader ranked search using the same entity words. A keyword rewrite can follow if the retrieved passages still lack support.

For disputed facts, the controller follows source records to linked events and people, then reads their claim history together. The resolver applies the requested time mode and source authority to the selected predicates. The answer labels provisional values, cites revisions it discusses, and preserves explicit missing values. A structured event with linked claims can trigger this path. Explanations cite the records that establish an evidence gap and can add event article excerpts to corroborate resolved values.

The status follows the verified facts. Full support yields `answered`, some support yields `partial`, and a targeted search or claim check that establishes none yields `not_in_corpus`. Empty lookups alone cannot prove a negative. The defaults allow 36 model attempts, 20 distinct tool calls, and 80 installed graph calls per question, including pagination. Model requests allow three retries and a 35-second timeout. Retries on a throttled endpoint record their backoff in the trace. The `ROUND2_*` settings in `.env.example` control these bounds. A budget or execution failure ends the run with a diagnostic.

`ROUND2_FOLLOWUPS` controls recovery from retrieval and scope gaps. Required traversals for a multi-hop answer still run when recovery is off. `ROUND2_PASSAGE_RANK=diverse` reranks broad keyword matches to cover more distinct documents at the same passage budget. `ROUND2_THINKING` sets the provider's reasoning toggle. The run manifest records all three settings.

## Public evaluation

The evaluator projects public questions to a runtime input with only `qid` and `question`. It validates the published and archived answers, exact passage spans, per-question token and latency accounting, and every installed TigerGraph invocation against the request log.

```sh
mkdir -p outputs/phase6
.venv/bin/python evaluation/public_eval.py prepare hackathon-resources-round2/questions_public.jsonl outputs/phase6/public_questions.jsonl
TG_GRAPH=Round2DevV4 ROUND2_RETRIES=3 ROUND2_FOLLOWUPS=true ROUND2_THINKING=false ROUND2_PASSAGE_RANK=diverse \
  ./run.sh outputs/phase6/public_questions.jsonl outputs/phase6/public.jsonl > outputs/phase6/public.run.json
.venv/bin/python evaluation/public_eval.py validate hackathon-resources-round2/questions_public.jsonl hackathon-resources-round2/corpus.jsonl outputs/phase6/public.run.json
.venv/bin/python evaluation/public_eval.py review hackathon-resources-round2/questions_public.jsonl hackathon-resources-round2/corpus.jsonl outputs/phase6/public.run.json > outputs/phase6/public.review.jsonl
.venv/bin/python evaluation/public_eval.py probe hackathon-resources-round2/questions_public.jsonl outputs/passages.sqlite3 --budget 20
```

Review the emitted fact checklist against each answer and its explanation. Record one JSONL adjudication per generated answer with its `qid`, `fingerprint`, and the `hits` list of correct one-based fact numbers. Use `extras` for incorrect or out-of-scope list items and `supported_extras` for source-verified list items omitted from the key. Record a `category` and optional `note` for errors. Use `evaluation/public_eval.py score GOLD CORPUS RUN ADJUDICATION` to calculate strict public-key accuracy, fact coverage, list completeness, abstentions, citation coverage, retrieval, and efficiency. See the Phase 6 handoff for the reviewed results.

## Submission runs

Create an annotated tag on the clean commit, then run both splits from that commit with the same graph and model settings. Keep each run manifest and TigerGraph request log along with the build's `graph_counts.json`. Use `evaluation/submission_metrics.py` with the public adjudication, both manifests, the measured costs, and `--tag <tag>` to check provenance and generate `metrics.json`. Hidden accuracy stays null.

The submission's `cost_usd_total: 0.0` for each split reflects the configured Gödel Machines Student tier's $0.00 pricing for DeepSeek V4.1 Flash. [Gödel Machines pricing](https://inference.goedelmachines.com/pricing)

## Corpus model

`Document` uses the corpus `doc_id` as its primary ID. Its ordered `Passage` vertices reconstruct the decoded text, including infoboxes and body. Offsets are zero-based Unicode character indices with an exclusive end. `InfoboxField` stores each original field value and span with its template and box index.

`GamesEdition` and `EventSeries` group `Event` vertices. Each event article has its own `EventRecord` with labeled counts and links to the original fields. Alias resolution uses title attributes and corroborating infobox or body text for known title variants. `MedalAward` represents a podium award, and `MedalClaim` represents the slot reported by one source. Each `MedalRecipient` carries the evidence span for an identified athlete or crew member. Films link to source-specific credits and money values. People link to `OfficeTerm` vertices with suffix-matched start dates, end dates, predecessors, and successors.

Check the state field before using a parsed number. For event counts and film runtimes, a value of `-1` represents a missing or unparsed count. `FilmMoney` preserves reported ranges and currency marks. A source that gives only `$` leaves the currency code unresolved. Coverage gaps remain available in their source passages and fields.

For team events, a bare competitor count can describe people or entries. A trend uses a supported unit and includes its source span when a passage establishes the unit. An ambiguous count stays in the observations and leaves the extremum unresolved. Medal results flag partial rosters and retain individual name spans. NOC counts use the distinct award even when its roster has gaps.

## Interfaces for subsequent phases

The schema and installed queries are under `graph/`. The installed `round2_document_passages` query accepts a document ID and returns its passages in source order. `round2.graph.installed_result` returns query rows and their accompanying evidence and coverage fields. `TraceRecorder` records each call at execution time and builds an answer from its trace. Wrap each model attempt in `llm_call` and call `usage.report(input_tokens, output_tokens)` when the provider supplies usage. Usage reported before a failed attempt counts toward the question total.

### Structured tools

Use `StructuredTools` in `src/round2/tools.py` with a TigerGraph connection and a per-answer recorder.

| Tool | Scope and result |
|---|---|
| `events`, `event_counts` | Distinct events, optionally grouped by an edition or series attribute. Filter by event, series, source, edition set, adjacent edition, year range, season, sport, discipline, gender, format, class, or label. |
| `medal_results`, `medal_counts` | Source-specific podium claims and recipients, distinct awards grouped by NOC, and answer views for per-athlete medal totals and thresholds. |
| `series_trend` | Competitor, nation, or team counts by edition. Compares reported values within the same unit and marks extrema that gaps could change. |
| `event_extrema` | Compare one participation measure across events in a sport or discipline. Nation-count extrema specify how many events reported the measure. Conflicting data and missing requested editions affect completeness. |
| `athlete_results` | Medal awards linked to the selected athlete, with the original name spans. Athlete IDs disambiguate same-name candidates. |
| `films`, `related_films` | Film credits, published money values, exact gross-to-budget ratios for comparable amounts, or films linked through a shared credited person and role filters. |
| `office_succession` | Officeholder terms with linked predecessors and successors, dates, source fields, and elapsed days across documented terms. |

The tools return rows with `references`, a coverage block with the matched scope, counts and evidence gaps, and summaries such as tied extrema. Exhaustive calls consume all pages before grouping. For one page of `events`, pass `offset` and use the returned `next_offset`.

Install the tools on an existing verified corpus graph and run the acceptance fixtures with the same answer and trace format planned for the question runner.

```sh
./build.sh --install-tools
mkdir -p outputs/phase3
./run.sh --structured tests/fixtures/phase3_requests.jsonl outputs/phase3/answers_structured.jsonl > outputs/phase3/run.json
.venv/bin/python tests/validate_phase3.py outputs/phase3/run.json
```

The structured input supplies one JSON object per line with `qid`, `tool`, and `arguments`. The run manifest locates the answer file and the request log for that invocation. A structured diagnostic with zero rows and known evidence gaps returns `partial` and identifies the sources for follow-up. The natural-language runner verifies support for each requested fact before assigning the answer status.

### Passage and claim tools

`EvidenceTools` in `src/round2/evidence_tools.py` is available from the same structured runner. Run the full corpus build to install its queries and populate its evidence.

| Tool | Scope and result |
|---|---|
| `search_passages` | Rank stable passage IDs using title-weighted FTS5 over `terms`. Use `match` to require all or any terms and `doc_ids` to search specific sources. The trace records the local search and the installed `round2_passages_by_id` read. TigerGraph supplies the original text, document title, and offsets. |
| `passages_by_id` | Read original passages and titles from TigerGraph in the requested ID order. |
| `document_passages` | Read every original passage of a known document in source order. |
| `claim_history` | Page through `round2_claim_history` by event, person, or document ID. Supply a `predicate` and `qualifier` to focus on one fact. Claims include the exact source span, publication and available observation or effective times, and links to underlying or revised claims. |
| `claim_events` | Follow source documents through their claims to linked events and people in TigerGraph. This supports follow-ups when a question names a report and leaves the event implicit. |
| `resolve_claim` | Resolve one event or person predicate and qualifier. The summary gives `resolved`, `provisional`, or `unresolved`, the selected value or `null`, and the evidence claim IDs. Rows retain their source status and show their role in the resolution. |

`known_by` limits the evidence to publications available at the inclusive cutoff and evaluates the applicable state. `valid_at` can use later reports of earlier observations and applies effective intervals from their inclusive start to their exclusive end. Both modes take a timezone-aware ISO 8601 `at` timestamp in `resolve_claim`. `current` uses the latest applicable state represented by the corpus. `claim_history` also accepts an optional `known_by` timestamp. Use `claim_history` to discover predicate and qualifier keys, such as `finishing_place` with qualifier `3` or `split_time` with `caleb tolliver|9000`.

A shooting-jury participation record supports `starter_count`. A registration snapshot supports `entry_count`. Estimates and speculations remain available as context. An authoritative missing value or an unresolved conflict yields `null`. Date-only observations have day precision. Within that day, publication can establish that the observation had already happened. A record with no established valid time can appear in current or known-by history and remains unconfirmed for a valid-at lookup.

```sh
mkdir -p outputs/phase4-verification
TG_GRAPH=Round2DevV4 ./run.sh --structured tests/fixtures/phase4_requests.jsonl outputs/phase4-verification/evidence.jsonl > outputs/phase4-verification/evidence_run.json
.venv/bin/python tests/validate_phase4.py outputs/phase4-verification/evidence_run.json
```

## Smoke check and tests

```sh
uv sync --locked --cache-dir .uv-cache
.venv/bin/python -m unittest discover -s tests -v
./build.sh --smoke tests/fixtures/smoke_corpus.jsonl
```

The tests cover source offsets, event aliases, team awards, missing counts, office terms, and the Phase 1 trace contract. The live smoke command checks one title through `round2_smoke_lookup` and reconciles the answer trace with its query log.
