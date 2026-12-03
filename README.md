# Round 2 Agentic GraphRAG on TigerGraph

An agent that answers questions about a 3,530-document corpus (Olympic events, films,
officeholders, and fictional LA 2028 source records) by querying a TigerGraph graph built from
that corpus. It plans its own steps with native tool calling (Google Gemini 4 Neon from v3.8,
DeepSeek up to v3.7), weighs sources that disagree with a bi-temporal claim ledger stored in the
graph, and says `not_in_corpus` when the graph holds no answer. Code checks every value the model
submits against the rows it cites, then writes the answer itself from the values that pass. Every
answer line carries its citations, token counts, latency and a live trace whose TigerGraph steps
match the client query log one to one.

## Results

### Results (v3.7, DeepSeek)

Measured with `deepseek-flash` (thinking off). Tag `round2-submission-v3.7`; both sets from the
same commit and settings:

| | Public (50) | Hidden (50) | Dev (55, own) |
|---|---:|---:|---:|
| Accuracy, fact-level F1 ([method](#how-accuracy-is-measured)) | **99.58%** | scored by the organisers | 99.39% |
| Status correct (`answered` / `partial` / `not_in_corpus`) | **50 / 50** | | 55 / 55 |
| Citation precision vs gold documents | 0.970 | | 0.963 |
| Citation recall vs gold documents | 0.957 | | 0.925 |
| Tokens per question (input + output) | 14,727 | 20,292 | 20,149 |
| Latency p50 (s) | 3.7 | 4.9 | 5.2 |
| Cost for the set (USD, DeepSeek prices) | **0.061** | **0.115** | |

These v3.7 numbers come from [`submission/round2/metrics.json`](submission/round2/metrics.json),
recomputed from the answer files by `evaluation/submission_metrics.py`; that file also holds LLM
calls and TigerGraph queries per question, latency average and p95, and the count of answers with
a TigerGraph step. Citation precision comes from `evaluation/citation_score.py`. The v3.7 cost is
low because DeepSeek bills cached prompt tokens at 2% of the normal input price, and the system
prompt and tool schemas, which repeat on every turn, were served from that cache.

### Results (v3.8, Gemini 4 Neon)

> **TODO:** to be filled after the final runs (accuracy, status, citation precision and recall,
> tokens per question, latency, cost for the public, hidden and dev sets).

v3.8 runs at Google standard-tier prices ($3.00 input, $0.15 cached input, $15.00 output per
million tokens, output including thinking), so cost per question will not be comparable to the
DeepSeek numbers above.

**Repeatability.** `evaluation/repeatability.py` compares two runs on statuses, citation sets,
TigerGraph query sequences (names and parameters, in order) and answer wording.
`evaluation/reproduce.py` re-runs chosen questions and diffs status, citations, query sequence
and answer against the submitted lines; it is the check for the live call. Runs use temperature 0,
but the model is not byte-deterministic (Gemini also receives no seed), so the tools called and
the explanation wording can differ between runs. The answer text itself is rendered by code from
the validated items.

## Architecture

```mermaid
flowchart LR
  C[corpus.jsonl] --> P["Parsers (code)<br/>events, medals, athletes,<br/>films, office terms, passages"]
  C --> X["Claim extractor + linker<br/>(LLM at build, cached in data/round2)"]
  C --> M["Mention graph (Aho-Corasick)<br/>+ Qwen3 512-d vectors<br/>(cached in data/round2)"]
  P --> TG[(TigerGraph 4.2.6<br/>Round2V3)]
  X --> TG
  M --> TG
  Q[question] --> A["ReAct agent<br/>Gemini tool calling"]
  A -->|9 retrieval tools| TG
  TG --> O["Observation formatter<br/>(code: rows with refs, coverage,<br/>resolution notes, time policy filter)"]
  A -->|set_time_policy| O
  O --> A
  O -->|"turn 1: declared asks,<br/>complete coverage"| D["Fast path<br/>(code projects the rows)"]
  D --> RV["review_projection<br/>(separate model call:<br/>question vs computed outputs)"]
  RV -->|all results mapped| R[answer line + live trace]
  RV -->|something missing| A
  A --> V["submit_answer validator<br/>(code: each item vs its refs,<br/>computations re-run, status)"]
  V -->|rejected, with reasons| A
  V --> W["Answer and citations<br/>rendered by code"]
  W --> R
```

### How documents become graph data

`./build.sh corpus.jsonl` parses the corpus in memory, loads it, installs 18 GSQL queries, reads
the live graph back and writes `graph_counts.json`. The schema is in `graph/corpus_schema.gsql`,
`graph/evidence_schema.gsql` and `graph/hipporag_schema.gsql`. The build needs no model call on a
fresh clone: the claim extractions and the vectors are committed in `data/round2/`, keyed by
hashes of the text, prompt and build model. The claim cache was extracted with `deepseek-flash`,
so `ROUND2_BUILD_MODEL=deepseek-flash` must stay set when the runtime model is Gemini (see
[Reproduce](#reproduce)); `scripts/verify_build_cache.py` proves the caches cover the corpus.

| Documents | How they are read | Becomes |
|---|---|---|
| Olympic event articles (2,749) | infobox podium fields (shared bronzes, team fields, vacant slots), lead-sentence participation counts, venue and dates | `Event`, `EventSeries`, `GamesEdition` (+ `NextGamesEdition`), `EventRecord`, `MedalAward` → `MedalClaim` → `MedalRecipient` → `Person`, `NOC` |
| Films (549) | infobox credits, release, budget and gross as exact ranges with currency | `Film`, `FilmCredit` → `Person`, `FilmMoney` |
| Person pages (155) | officeholder infobox term groups with predecessor and successor fields | `Person`, `Office`, `OfficeTerm` (240), `TermHasPredecessor` / `TermHasSuccessor` |
| LA 2028 source records (39) | one LLM call per record extracts atomic claims with an exact quote span, `source_class`, modality, and publish / observe / effective times; a second pass links claims across records | `EvidenceClaim` (146) with `ClaimSupersedes`, `ClaimRepeats`, `ClaimCorroborates`, `ClaimContradicts`, `ClaimClarifies` |
| Every document (3,530) | split into ordered passages with Unicode offsets; infobox fields keep their spans | `Document`, `Passage` (18,971), `InfoboxField`, plus `PassageMentions{Person,Film,Office,Event}` edges from an Aho-Corasick pass over names the parsers found |
| Passages and event series | Qwen3-Embedding-0.6B, 512-d Matryoshka prefix | TigerGraph HNSW vector attributes `Passage.emb` and `EventSeries.emb` |

Totals after loading: 133,555 vertices and 298,665 edges, every relationship verified by readback
([`submission/round2/graph_counts.json`](submission/round2/graph_counts.json)). The graph data is
the same in v3.7 and v3.8.

The claims' publication and validity times also feed the time policy: the `round2_catalog` query
returns them as `claim_times` once per run, and the agent uses them to decide which source
documents existed, or were in force, at an instant.

### The tools

The agent has 11 tools: 9 that query TigerGraph, `set_time_policy` and `submit_answer`
(`src/round2/tool_schemas.py`, `ALL_TOOLS`). The five structured tools (`olympic_events`,
`olympic_medals`, `athlete_results`, `films`, `office_succession`) also take `asks` and `outputs`
for the turn-1 fast path (below).

| Tool | Installed queries | What code does with the rows |
|---|---|---|
| `olympic_events` | `round2_events`, `tg_event_series_search` | lists, counts, extremes with ties, per-edition trends; an event name that matches nothing falls back to vector search over `EventSeries.emb`; large scans continue in 128-row pages and stop at the graph budget with the pages already read, reported as truncated with `next_offset`; extremes and trend bounds are not marked established when the scan is truncated or values are missing (`extrema_population: "reported rows only"`) |
| `olympic_medals` | `round2_events`, `round2_medal_results` | winners per edition, NOC medal counts with ties, distinct nations, repeat winners of one event series; athlete medal counts keep every athlete tied with the last one shown |
| `athlete_results` | `round2_athlete_results` | an athlete's medals, each row with its `person_ids`; ambiguous names are reported as candidates |
| `films` | `round2_film_relationships`, `round2_passages_by_id` | credits, release-year and money filters, exact gross/budget ratios; a title with no film article falls back to passage search |
| `office_succession` | `round2_office_succession` | predecessors and successors one or two hops away, holders in a year, service duration |
| `hipporag_search` | `tg_hipporag_ppr`, `round2_claim_events`, `tg_claim_ledger`, `round2_film_credits_batch` | HNSW vector seeds plus lexical seeds, Personalized PageRank over the mention graph, Qwen3 reranking (skipped when the top hit is already confident); attaches the claim ledger of linked LA 2028 events and the credits of film hits |
| `get_claim_ledger` | `tg_claim_ledger` | resolves claims as `current`, `known_by` a time, or `valid_at` a time, and writes resolution notes; once a time policy is set, it resolves under that policy |
| `inspect_tables` | `round2_document_passages` | parses article tables; filters rows (numbers match exactly, text on word boundaries), deduplicates and aggregates them; extremes report the true tie count, and tied rows beyond the cap get an exact-filter continuation; rows cut from an observation get a continuation offset; the table overview reports `rows_with_leading_integer` and `leading_integer_range`, so the model can see which table carries explicit ranks |
| `document_passages` | `round2_document_passages` | reads a document's passages in order |
| `set_time_policy` | `round2_catalog` (`claim_times`, read once per run) | hides every source not available at an instant, in new and earlier observations (below) |
| `submit_answer` | — | the only way to finish; validated in code (below) |

### How the agent decides what to do next

The agent is a ReAct loop (`src/round2/react_agent.py`): each turn the model reads the
observations so far and either calls tools or calls `submit_answer`.

1. **Turn 1 fast path.** The model sees the question, the tool schemas and a catalog of the Games
   editions and sports in the graph. If one structured tool answers every result the question
   asks for, the model calls only that tool with `asks` (each distinct result requested, in
   order) and `outputs` (`outputs[i]` computes `asks[i]`; a trend with its highest and lowest
   editions is `["series","maximum","minimum"]`). Code computes the declared outputs only when
   every ask has an output, coverage is complete (all relevant editions covered, ties included,
   no truncation, no linked claim on the rows) and no cited source is hidden by the time policy.
   A separate model call, `review_projection`, then sees the original question and the computed
   results (not the planner's `asks`) and maps every requested result to an output. If the review
   leaves any request unmapped, or fails, the agent continues the ReAct loop with the rows it
   already fetched; the graph is not queried again. The review call counts toward tokens, the
   model-call budget and the trace. The `coverage_check` and `direct_projection` trace steps
   record the declaration, the review and the outcome.
2. **Time policy.** When the question fixes an instant and asks what was known or in force then,
   the model calls `set_time_policy` (`known_by` or `valid_at`, `at` in ISO-8601). Code applies it
   before any other call in the same turn. Sources published after the instant (`known_by`), or
   not in force at it (`valid_at`), are hidden from every observation; earlier observations are
   re-rendered without them, and those sources can neither support the answer nor be cited
   (hidden citations are also removed from every submitted fact). The instant's year must be
   grounded: either the question states it literally, or typed evidence already shown dates it
   (publication or validity times of the shown sources, or a full calendar date in a row). A row
   that merely contains the year's digits does not count. A dated `get_claim_ledger` call
   (`mode` + `at`) with no policy set installs the same policy; an ungrounded one is refused
   before it runs.
3. **Further turns.** Every row the model sees has a ref: `o2.3` (row 3 of observation 2), `o2.s`
   (the observation's code-computed summary), `o2.c1` (a linked claim), `o2.m1` (a film mention),
   `o2.x4` (an entry of a code-computed list). The model can search text, read a document,
   inspect a table, or pull the claim ledger. An empty `hipporag_search` restricted by
   `document_kind` or `doc_ids` is repeated once over the whole corpus before its result can
   count as absence (trace step `broaden_search`). An identical repeated tool call gets a short
   note instead of the same observation again, and an identical TigerGraph request within one
   question is served from a per-question cache.
4. **Submit and validate.** `submit_answer` carries the status, answer, explanation and
   `requested_items`: one item per asked fact or verdict, plus optional `context` items. Each
   item has a `value`, the `support` refs that state it, `established` true or false, and an
   optional `computation` (`count`, `sum`, `min`, `max`, `mean`, `difference` or `ratio` over a
   `field` or `operands`). Code checks each item against its own cited rows
   (`src/round2/evidence_refs.py`, `src/round2/grounding.py`):
   - numbers, multi-word names, proper words and ordinary content words of the value must be
     stated by the support, so a number-free invented claim ("was disqualified") is rejected;
   - a number must be stated about the same named subject, so values swapped between two people
     are rejected; coordinated clauses ("A ran 17 and B ran 29") bind each number to its own
     subject;
   - code re-runs any computation (`count` counts the cited rows or list entries);
   - numbers in the question, document ids, offsets and other locator fields ground nothing;
   - a claim row supports only its own `value_text`, not other figures its quote mentions;
   - award rows pooled from different people with the same name are rejected;
   - a value whose own supporting claim or verdict is typed unavailable or unconfirmed (modality
     or resolved state) cannot be submitted as established; on the final attempt it is reported
     as not established.

   When a check fails, code sends the reasons back (`submit_rejected`) and the model may fix and
   resubmit. After 2 rejections, on the final turn, or on an identical resubmission, the
   submission is final and the items that fail are dropped.
5. **Answer, explanation, citations.** Code renders the answer from the validated asked items:
   one `item: value` line each, or the native value (a list stays a list) when one item is asked.
   Asked items that are not established are stated as missing, so a partial answer says what is
   missing. The model's own answer text is not emitted. The explanation keeps only the model's
   sentences that the cited evidence states; code then adds which documents each item came from
   and the time policy used. Citations are the union of the per-fact documents. Context items
   are validated but neither rendered nor cited.
6. **Status and abstention.** The status is the more conservative of the model's claim and the
   status derived from the validated asked items (all established → `answered`, some →
   `partial`, none → `not_in_corpus`). `not_in_corpus` also needs a corpus-wide
   `hipporag_search` (no `document_kind`, no `doc_ids`) or a claim-ledger verdict that the value
   is authoritatively unavailable. An item that is not established cites only rows or verdicts
   that themselves say the value is unavailable or unconfirmed, never a listing that shows
   absence by omission.
7. **Limits.** At most 7 turns, 20 model calls, 20 tool calls and 40 TigerGraph queries per
   question (`.env.example`). The last turn may only call `submit_answer`. A tool that reaches
   the graph budget mid-call returns an error observation (event scans return the pages read,
   marked truncated), and the next turn must submit.

Every step is written to the trace as it runs. TigerGraph steps carry the query name,
parameters, row count, an invocation id and the timestamp that the request log records. A
request served from the per-question cache is a `graph_cache_hit` step, not a TigerGraph query,
so the trace and the request log still match one to one. The decisions above appear as
`coverage_check`, `direct_projection`, `set_time_policy`, `apply_time_policy` (sources hidden from
an observation), `broaden_search`, `graph_budget_partial`, `validate_answer` and
`submit_rejected` steps.

### How conflicting, provisional and dated sources are resolved

`src/round2/claim_resolution.py` resolves the LA 2028 claims with five general rules and no
per-event tables:

1. **Source-class prior, adjusted by modality:** `official_decision` 5 > `official_record` 4 >
   `official_schedule` 3 > provisional display, draft or legacy feed 2 > secondary media 1 >
   informal or model output 0.
2. **Valid time:** a claim applies only inside its validity window at the requested instant.
3. **Supersession:** an explicit `ClaimSupersedes` link from a source of equal or higher
   authority retires the claim it supersedes.
4. **Stale repetition is not confirmation:** a low-authority source that repeats superseded,
   provisional or legacy data is marked `stale_repetition` and adds no support.
5. **Grouped resolution:** claims resolve in groups of the same topic, population scope and
   linked event, so claims about different events never pool into one conflict or one winner. A
   claim with no event link joins the only event group, or the group its claim links connect it
   to; claims that fit neither resolve as a group of their own. Two different numbers for one
   scalar topic in one document are reported as a conflict.

Absence of a record never proves a negative; the resolution notes say so. Publication time and
effective time are kept apart: a notice already published at the policy instant that takes
effect later resolves as `announced_future` (a known announcement), while the value in force
still stands. This works under both `known_by` and `valid_at`, and the resolution notes state it.

## Reproduce

Needs Docker (or a TigerGraph Savanna workspace) and [uv](https://docs.astral.sh/uv/).

```sh
cp .env.example .env                       # add ROUND2_MODEL_API_KEY (Google AI Studio key)
uv run --locked python scripts/verify_build_cache.py  # expect: OK: build caches cover the corpus; no model call needed.
./build.sh hackathon-resources-round2/corpus.jsonl    # starts the pinned TG 4.2.6 container, ~5 min
./run.sh questions_public.jsonl answers_public.jsonl > public.run.json
./run.sh questions_hidden.jsonl answers_hidden.jsonl > hidden.run.json
./ask.sh "Which nation won the most fencing golds at the 2024 Summer Olympics, and how many?"
./serve.sh                                 # web app + live agent at http://127.0.0.1:8710
```

Model settings in `.env.example` (v3.8):

```sh
ROUND2_MODEL_URL=https://generativelanguage.googleapis.com/v1beta/openai/chat/completions
ROUND2_MODEL=gemini-4-neon
ROUND2_MODEL_API_KEY=<your Google AI Studio key>
ROUND2_BUILD_MODEL=deepseek-flash   # claim-cache key only; no DeepSeek call is made
ROUND2_THINKING=true                # both needed: with false, any reasoning tokens are rejected
ROUND2_REASONING_EFFORT=medium
ROUND2_MODEL_TIMEOUT=180
ROUND2_TEMPERATURE=0
ROUND2_SEED=2028                    # not sent to Gemini
ROUND2_MAX_AGENT_TURNS=7
ROUND2_MAX_MODEL_CALLS=20
ROUND2_MAX_TOOL_CALLS=20
ROUND2_MAX_GRAPH_CALLS=40
ROUND2_INPUT_PRICE_PER_M=3.00       # Google standard tier
ROUND2_CACHE_HIT_PRICE_PER_M=0.15
ROUND2_OUTPUT_PRICE_PER_M=15.00     # output includes thinking tokens
```

`ROUND2_BUILD_MODEL` is only the key of the claim-extraction cache. The committed cache in
`data/round2/claim-cache` was extracted with `deepseek-flash`; with that value `./build.sh`
reuses it and calls no model. If it is left blank it defaults to the runtime model, the cache
misses, and claims would be re-extracted, which changes the graph. Gemini's OpenAI endpoint
reports thinking tokens only in `total_tokens`; the code adds `total - prompt - completion` to the
output tokens and records it as `reasoning_tokens`, so per-question output tokens and cost
include thinking (`_record_usage` in `src/round2/model.py`). The DeepSeek URL stays in
`.env.example` as a commented alternative.

The web app ([`web/`](web/README.md)) draws the graph as a star map, answers live, replays the
public and dev runs with their traces, shows the per-fact validation of each answer, re-runs a
submitted question and diffs it, and scrubs the LA 2028 claim ledger through time. The browsing
API and the static site serve public and dev runs only; hidden-set answers stay in the submission
bundle. The static site uses relative URLs, so it also works under a project subpath. `web/dist`
is committed, so `./serve.sh` needs no Node toolchain; `ROUND2_LEGACY_CONSOLE=1 ./serve.sh` opens
the older single-page console.

Each run writes its TigerGraph request log next to the answer file. Dependencies are locked in
`uv.lock` and every script runs `uv run --locked`.

Checks:

```sh
./scripts/check.sh                                        # lock check + offline tests (192)
.venv/bin/python -m unittest discover -s tests            # the same tests, without uv
uv run --locked python scripts/verify_build_cache.py      # build caches cover the corpus
uv run --locked python evaluation/check_submission.py submission/round2 --tag round2-submission-v3.7
uv run --locked python evaluation/judge_public.py hackathon-resources-round2/questions_public.jsonl submission/round2/answers_public.jsonl
uv run --locked python evaluation/reproduce.py submission/round2/answers_public.jsonl hackathon-resources-round2/questions_public.jsonl --sample 5
python3 evaluation/repeatability.py first_answers.jsonl second_answers.jsonl   # diff two runs
```

## Submission

| Item | Where |
|---|---|
| Answers | [`submission/round2/answers_public.jsonl`](submission/round2/answers_public.jsonl), [`submission/round2/answers_hidden.jsonl`](submission/round2/answers_hidden.jsonl) |
| Metrics | [`submission/round2/metrics.json`](submission/round2/metrics.json) |
| TigerGraph query logs | `submission/round2/tigergraph_public.requests.jsonl`, `submission/round2/tigergraph_hidden.requests.jsonl` |
| Run manifests (commit, settings, totals) | `submission/round2/public.run.json`, `submission/round2/hidden.run.json` |
| Graph counts | [`submission/round2/graph_counts.json`](submission/round2/graph_counts.json) |
| Public accuracy detail | `submission/round2/public.judge.json` |
| Code | the tag named in the run manifests (`round2-submission-v3.7` for the v3.7 bundle) |

### How accuracy is measured

`evaluation/judge_public.py` scores each public answer against the published answer:
`not_in_corpus` questions score on status; a `not_in_corpus` reply to an answerable question
scores 0; otherwise an LLM judge (the run's model, temperature 0) splits the published answer
into atomic facts, marks each present or absent, and counts wrong extra items (contradictions,
or list members the published list does not contain). The question scores the F1 of fact recall
and precision; `accuracy_pct` is the mean. It is re-runnable and sees no corpus text.

## Rules we hold ourselves to

- No question-specific rules: only the model plans from the question text. Code runs no regex on
  the question's wording. Regexes in `src/round2/` are used only to parse corpus text and values:
  evidence rows, the model's tool arguments and submitted values.
- The question text grounds no value. Code reads it only as a literal string: an item label may
  restate a number the question states, a time-policy year the question states counts as
  grounded, and the `review_projection` call receives the question.
- No question ids, benchmark file names or answers in runtime code; `tests/test_boundaries.py`
  fails the suite if any appear, if runtime code imports `evaluation/`, or if `.env.example`
  misses a key the code reads.
- The dev set (`tests/fixtures/dev_generalization.jsonl`) was written from the corpus and shares
  no question with the public set; the hidden set is only run, never read for development.
- Both submitted runs use the same commit and settings (checked by `check_submission.py`).

## Limitations

- The model's tool choices and explanation wording vary between runs (see Repeatability).
- Athlete careers include team medals the corpus attributes to the athlete; the public key lists
  individual medals only, so an athlete answer can carry a correct but unlisted extra item.
- The validator checks that each value is stated by the rows it cites, with the right subject
  for numbers. It cannot tell whether those rows are the ones the question meant. Dropping an
  unsupported asked item lowers the status (`partial`, or `not_in_corpus` when no asked item
  survives); it does not find the missing value.
- The content-word check compares word prefixes, so a value may restate its source in other
  inflections but not with synonyms the source does not use.
- The time policy hides sources by the publication and validity times of their claims. Reference
  articles have no publication time and stay visible under any policy.
- Tokens per question are higher than a single-call planner would use, because each turn re-sends
  the prompt and tool schemas, and the fast path adds a review call. We trade tokens for a loop
  that can chain tools on unseen questions.
- Local models run on Apple Silicon MPS (bfloat16) or CPU (float32). Build vectors are committed,
  but query vectors are computed at run time, so another device can rank a near-tie differently.

## Repository layout

| Path | What it is |
|---|---|
| `build.sh`, `run.sh`, `ask.sh`, `serve.sh` | build the graph, answer a question file, ask one question, web app with the live agent |
| `web/` | the Meridian web app (React + TypeScript + Vite); data exported by `scripts/export_web_data.py` |
| `src/round2/` | parsers, schema loader, tools, ReAct agent, evidence refs and answer validator (`evidence_refs.py`), time policy, claim resolver, grounding checks, traces |
| `graph/` | GSQL schema and the 18 installed queries |
| `data/round2/` | committed build caches: claim extractions and links, passage and event-series vectors |
| `evaluation/` | judge, submission checker, metrics, reproduce, dev benchmark (never imported at runtime) |
| `tests/` | offline unit, boundary, schema-integrity and v3.8 acceptance tests; live phase validators |
| `submission/round2/` | the submitted bundle |
| `CHANGELOG.md` | what changed in each tagged version |
