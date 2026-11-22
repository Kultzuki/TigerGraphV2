# Round 2 TigerGraph QA

## Build the corpus graph

Place the original Round 2 corpus and question files in `hackathon-resources-round2/` when setting up a fresh checkout. The technical brief is included in that directory.

Install `uv`, then copy `.env.example` to `.env`. Set `TG_HOST` and credentials for a development deployment. Use the gateway origin, e.g. `http://localhost:14240` for a local 4.x gateway or the supplied HTTPS origin for a hosted workspace. Environment variables take precedence over the file.

The reviewed corpus graph is `Round2DevV2`, as selected in `.env.example`. Set `TG_GRAPH` explicitly when upgrading an older checkout. For a new deployment, choose an empty graph for the first build. The account needs access to the graph list, schema changes, query installation, vertex and edge upserts, and graph reads. The build creates the named graph if it is absent. For a graph-scoped account, provision the graph first.

```sh
./build.sh hackathon-resources-round2/corpus.jsonl
```

The command parses and validates the corpus before uploading it. It adds missing graph types, installs the repository's GSQL queries, and upserts stable IDs in acknowledged batches through pyTigerGraph. It compares the live relationship endpoints with the parsed graph, reads back sample passages, and checks live counts by type. The `round2_edge_counts` query counts edges by traversing the loaded graph. Rerun the same command to refresh the same build or recover from an interrupted load. The graph stores the corpus checksum and parsed dataset fingerprint. Use an empty `TG_GRAPH` for a different corpus or a change to the parsed data model.

Each build prints its artifact directory under `outputs/`.

| File | Contents |
|---|---|
| `graph_counts.json` | Live vertex and edge counts by type, corpus SHA-256, relationship SHA-256, and passage checks |
| `coverage.json` | Counts and example source IDs for raw-only templates and fields, missing values, and unresolved parsing |
| `tigergraph.requests.jsonl` | Installed verification calls with timestamps, parameters, row counts, and elapsed milliseconds |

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
| `events`, `event_counts` | Distinct events, optionally grouped by an edition or series attribute. Filter by event, series, source document, year range, season, sport, discipline, gender, format, class, or label. |
| `medal_results`, `medal_counts` | Source-specific podium claims and recipients, or distinct awards grouped by NOC. |
| `series_trend` | Competitor, nation, or team counts by edition. Compares reported values within the same unit and marks extrema that gaps could change. |
| `athlete_results` | Medal awards linked to the selected athlete, with the original name spans. Athlete IDs disambiguate same-name candidates. |
| `films`, `related_films` | Film credits and published money values, or films linked through a shared credited person and role filters. |
| `office_succession` | Officeholder terms with linked predecessors and successors, dates, and source fields. |

The tools return rows with `references`, a coverage block with the matched scope, counts and evidence gaps, and summaries such as tied extrema. Exhaustive calls consume all pages before grouping. For one page of `events`, pass `offset` and use the returned `next_offset`. Coverage describes the structured evidence in the corpus graph. Phase 4 adds passage retrieval and time-sensitive claims.

Install the tools on an existing verified corpus graph and run the acceptance fixtures with the same answer and trace format planned for the question runner.

```sh
./build.sh --install-tools
mkdir -p outputs/phase3
./run.sh --structured tests/fixtures/phase3_requests.jsonl outputs/phase3/answers_structured.jsonl > outputs/phase3/run.json
.venv/bin/python tests/validate_phase3.py outputs/phase3/run.json
```

The structured input supplies one JSON object per line with `qid`, `tool`, and `arguments`. The run manifest locates the answer file and the request log for that invocation. A lookup with zero rows and known evidence gaps returns `partial` and identifies the sources for follow-up. Phase 5 adds natural-language planning to `./run.sh <questions> <answers>`.

## Smoke check and tests

```sh
uv sync --locked --cache-dir .uv-cache
.venv/bin/python -m unittest discover -s tests -v
./build.sh --smoke tests/fixtures/smoke_corpus.jsonl
```

The tests cover source offsets, event aliases, team awards, missing counts, office terms, and the Phase 1 trace contract. The live smoke command checks one title through `round2_smoke_lookup` and reconciles the answer trace with its query log.
