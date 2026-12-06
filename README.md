# Round 2 Agentic GraphRAG on TigerGraph (Meridian v5.0 / R11)

An agent that answers questions about a 3,530-document corpus (Olympic events, films,
officeholders, and fictional LA 2028 source records) by querying a TigerGraph graph built from
that corpus. The frozen v5.0 runtime (`ROUND2_AGENT=v5`, `v5_plan_expand_compose`) uses
`gemini-3.8-flash` (`ROUND2_REASONING_EFFORT=low`, `temperature=0`, `seed=2028`) over 9
TigerGraph tools, a time-policy tool, and `submit_answer`. In Turn 1, the planner issues
retrievals in parallel; code canonicalizes typed structured arguments against the loaded graph
catalog (binding unique `EventSeries` IDs and coalescing compatible sibling reads), answers
complete structured lookups directly in code (1-call fast path), or expands top excerpts /
linked claim ledgers and invokes one composer call validated item-by-item against the cited
rows. Every answer line carries its citations, token counts, latency, and a live trace whose
TigerGraph steps match the client query log one to one.

**Live demo:** [kultzuki.github.io/TigerGraphV2](https://kultzuki.github.io/TigerGraphV2/) replays the
submitted v5.0 public run with its full traces, per-fact validation, the three-pipeline comparison,
and the LA 2028 claim ledger. Hidden-set answers are never published there. `./serve.sh` runs the
same site locally with the live agent answering new questions.

## Results

Final v5.0 runs (tag `round2-submission-v5.0`, commit `a62f3eb`, source digest `a232883bb31e`,
bundle in `submission/round2/`, public and hidden run sequentially from the same clean commit and
settings on `gemini-3.8-flash` with `ROUND2_REASONING_EFFORT=low`):

| | Public (50) | Hidden (50) |
|---|---:|---:|
| Accuracy, fact-level F1 (`gemini-4-neon` judge) | **97.02%** (`42 / 50` exact) | scored by the organisers |
| Status correct (`answered` / `partial` / `not_in_corpus`) | **48 / 50** (`0` false abstentions) | scored by the organisers |
| Citation precision / recall vs gold documents | **0.935 / 0.954** | scored by the organisers |
| Answers with a live TigerGraph step | **50 / 50** | **50 / 50** |
| Tokens per question (input + output) | **11,385** | **13,342** |
| LLM calls / TigerGraph queries per question | **2.24 / 3.42** | **2.52 / 3.54** |
| Latency avg / p50 / p95 (s) | **8.83 / 7.15 / 20.54** | **9.90 / 8.24 / 20.98** |
| Cost for the set (USD) | **$0.458** | **$0.540** |

### RAG, GraphRAG and Agentic GraphRAG on the public 50

All three pipelines use the **same LLM model** (`gemini-3.8-flash`, `ROUND2_REASONING_EFFORT=low`,
`temperature=0`, `seed=2028`), the same TigerGraph `Round2V3` graph, and the same independent
`gemini-4-neon` judge (`src/round2/baselines.py`, `./run_baseline.sh rag|graphrag <questions> <answers>`):

- **RAG:** TigerGraph HNSW vector search over passages only (`hipporag_search` with no lexical seeds,
  no PageRank iterations, no reranking, no claim or film enrichment, top 16 passages), then one answer call.
- **GraphRAG:** the full `hipporag_search` (vector + lexical seeds, Personalized PageRank over the
  mention graph, cross-encoder reranking, linked claim ledger and film credits), then one answer call.
- **Agentic GraphRAG:** the submitted v5.0 plan-expand-compose agent with typed structured tools,
  canonicalization/coalescing, bi-temporal claim ledger, time policy, and per-fact validation.

| Pipeline | Accuracy (F1) | Status correct | Citation P / R | Tokens / q | LLM calls / TG queries | Avg latency (p50 / p95) | Cost for 50 |
|---|---:|---:|---|---:|---:|---|---:|
| RAG | 59.28% | 25 / 50 | 0.878 / 0.595 | 3,803 | 1.00 / 1.00 | 3.12 s (3.02 / 4.25) | $0.165 |
| GraphRAG | 68.91% | 31 / 50 | 0.900 / 0.650 | 3,476 | 1.00 / 1.60 | 3.86 s (3.90 / 5.22) | $0.154 |
| **Agentic GraphRAG** | **97.02%** | **48 / 50** | **0.935 / 0.954** | **11,385** | **2.24 / 3.42** | **8.83 s (7.15 / 20.54)** | **$0.458** |

The graph adds +9.63 points over vector RAG; the agent adds another +28.11 (+37.74 points over RAG
in total). Full answers, run manifests, TigerGraph request logs, and scorecards for all three
pipelines are in `submission/round2/pipelines/` (`submission/round2/pipelines/summary.json`).

### How accuracy is measured

`evaluation/judge_public.py` scores each answer against the published answer. A question whose
published status is `not_in_corpus` scores on status alone, and a `not_in_corpus` reply to an
answerable question scores 0. Otherwise an independent LLM judge (`ROUND2_JUDGE_MODEL`, Gemini 4
Neon by default, temperature 0) receives the question, the published answer and its note, and
the system's answer and explanation. It splits the published answer into atomic facts, marks each
one present or absent, and counts wrong extra items (contradictions, or list members the
published list does not contain). The question scores the F1 of fact recall and precision, and
`accuracy_pct` is the mean. The judge runs on a different provider from the runtime model and
sees no corpus text. Verdicts are cached in `evaluation/.judge_cache.jsonl` (git-ignored), keyed
by judge model, prompt version, gold record, status, answer and explanation, so an unchanged
answer is never re-judged. The dev holdout uses the same grader over its `expected_facts`
(`evaluation/scorecard.py`). The organisers score the hidden set.

### Development history

All rows are public-50 or dev v2 runs judged by the same Gemini 4 Neon judge. Each run is one
pass over the set; two public-50 runs of the same code differ by about 2.5 points.

| Run | Code | Provider | Public F1 | Public status | Holdout F1 (status) | dev_quick F1 (41) | Tokens/q, public (holdout) |
|---|---|---|---:|---:|---:|---:|---:|
| v3.7 submitted | tag `round2-submission-v3.7` | official DeepSeek `deepseek-flash` | 99.18 | 50/50 | not measured | not measured | 14,727 |
| v3.7 code on Baseten | v3.7 tag + reasoning fix | Baseten Fast | 94.80 | 48/50 | 82.9 (37/40) | not measured | 13,223 |
| v4 start (two runs) | v3.8 agent on the v4 branch | Baseten Fast | 89.89 / 92.36 | 48 / 47 | 87.5 (34/40) | 93.3 | 17,855 / 18,744 (24,771) |
| Phase 3 | `371e66d` (composer) | Baseten Fast | 95.1 | 47/50 | 91.7 (37/40) | 97.8 | 15.1k (25.8k) |
| Phase 5 run A | `1218a6e` | Baseten Fast | 98.3 | 49/50 | not measured | 93.8 | 14.4k |
| Phase 5 final | `989e727` | Baseten Fast | 95.9 | 49/50 | 92.1 (37/40) | 97.0 | 16.3k (24.5k) |

The v3.7 submission scored 99.58% under its own judge (the run's model); the 99.18 above is the
same answers re-judged by Gemini 4 Neon. The two Phase 5 public runs (98.3 and 95.9) bracket the
run-to-run noise. Details are in `docs/V4_PROGRESS.md`.

**Repeatability.** `evaluation/repeatability.py` compares two runs on statuses, citation sets,
TigerGraph query sequences (names and parameters, in order) and answer wording.
`evaluation/reproduce.py` re-runs chosen questions and diffs status, citations, query sequence and
answer against the submitted lines; it is the check for the live call. Runs use temperature 0 and
seed 2028, but Baseten does not guarantee determinism, so the tools called and the explanation
wording can differ between runs. The answer text itself is rendered by code from the validated
items.

## Model and provider

| Setting | Value |
|---|---|
| Endpoint | `https://inference.baseten.co/v1/chat/completions` (OpenAI-compatible) |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast` |
| Reasoning | off: `ROUND2_THINKING=false`, and the request carries `reasoning_effort: "none"` |
| Prompt caching | one `x-session-affinity` value per run (`ROUND2_SESSION_AFFINITY=run`) |
| Rate limits | client-side 110 requests and 2,000,000 tokens per minute (`ROUND2_RPM`, `ROUND2_TPM`) |
| Temperature, seed | 0, 2028 |
| Prices (USD per million tokens) | $0.60 input, $0.014 cached input, $2.40 output |

**Reasoning.** Baseten reasons by default for this model. With `ROUND2_THINKING=false`, the code
sends `reasoning_effort: "none"` to Baseten hosts, whatever `ROUND2_REASONING_EFFORT` says
(`_reasoning_effort` in `src/round2/model.py`), and rejects any response that still carries
reasoning tokens or reasoning text.

**Session affinity.** Baseten reuses a cached prompt prefix only when related requests carry the
same `x-session-affinity` header. The runner creates one UUID per run, the web server one per
start, and `ask` one per question; the header is sent only to `inference.baseten.co`. In our
probes caching on the Fast slug worked on some sessions and not others, so each run manifest
reports `cache_hit_rate_pct` instead of assuming hits.

**Rate limiter** (`src/round2/ratelimit.py`). Two continuously refilled buckets, requests and
tokens per minute. Before each model request the client takes one request and an estimated token
count (payload characters / 3.5, plus `max_tokens`). Every response's `x-ratelimit-remaining-*`
headers lower the local levels to the server's counts. Before each question, the runner waits
until 3 requests and 12,000 tokens are free; that wait happens before the question's latency
clock starts and is reported as `pacing_wait_ms` in the manifest. A wait inside a question is a
`rate_limit_wait` trace step and counts toward that question's latency (`rate_limit_wait_ms` in
the manifest). HTTP 429 and 5xx are retried with backoff; HTTP 402 (credits spent) stops the run
without retrying, and answers are published only for a complete run.

**Provenance.** Every LLM trace step records `served_model` (the `model` field of the response),
`system_fingerprint` when present, and the rate-limit headers. If Fast capacity is unavailable,
Baseten serves the base model and bills base prices ($0.30 / $0.007 / $1.20); `served_model`
shows which one answered, and the manifest counts `served_models` per run.

**Same weights as v3.7.** Official DeepSeek serves the same checkpoint as `deepseek-flash`, which
produced the v3.7 submission. The code supports both providers; only `.env` changes:

| Key | Baseten (default) | Official DeepSeek |
|---|---|---|
| `ROUND2_MODEL_URL` | `https://inference.baseten.co/v1/chat/completions` | `https://api.deepseek.com/v1/chat/completions` |
| `ROUND2_MODEL` | `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast` | `deepseek-flash` |
| `ROUND2_THINKING_PARAM` | `reasoning_effort` | `thinking` (or `auto`, which picks `thinking` for `api.deepseek.com`); the request carries `{"thinking": {"type": "disabled"}}` |
| `ROUND2_REASONING_EFFORT` | `none` | unused |
| `ROUND2_SESSION_AFFINITY` | `run` | no effect (the header is Baseten-only) |
| `ROUND2_RPM`, `ROUND2_TPM` | 110, 2000000 | your account's limits, or 0 (off) |
| Prices in / cached / out | 0.60 / 0.014 / 2.40 | 0.30 / 0.006 / 1.20 (the code defaults) |

Run cost is `cache_miss_tokens × input + cache_hit_tokens × cached + output_tokens × output`,
written to each run manifest as `estimated_cost_usd`. Google Gemini 4 Neon (the v3.8 runtime)
also still works through Google's OpenAI-compatible endpoint; `.env.example` lists its settings
as a commented alternative.

**The build needs no model call.** `ROUND2_BUILD_MODEL=deepseek-flash` is only the key of the
committed claim-extraction cache in `data/round2/claim-cache`, which was extracted with
`deepseek-flash`. With that value `./build.sh` reuses the cache and calls no model. Left blank, it
defaults to the runtime model, the cache misses, and claims would be re-extracted, which changes
the graph. `scripts/verify_build_cache.py` checks that the caches cover the corpus.

## Architecture

```mermaid
flowchart TD
  subgraph Build["./build.sh (no model call)"]
    C[corpus.jsonl] --> P["Parsers (code): events, medals,<br/>films, office terms, passages"]
    C --> X["Claim extractions and links<br/>(committed LLM cache)"]
    C --> M["Mention edges (Aho-Corasick)<br/>+ Qwen3 512-d vectors (committed)"]
    P --> TG[(TigerGraph 4.2.6<br/>Round2V3, 18 queries)]
    X --> TG
    M --> TG
  end
  Q[question] --> T1["Turn 1: model call with system prompt,<br/>catalog and 11 tool schemas"]
  T1 <-->|tool calls| TG
  T1 -->|"one structured call<br/>with asks + outputs"| FP{"Coverage complete?<br/>(code)"}
  FP -->|yes| PR["Code computes the outputs"]
  PR --> RV["review_projection (model call):<br/>each request mapped to an output,<br/>attribute to a field; code checks the field"]
  RV -->|every request mapped| OUT
  FP -->|no| OBS
  RV -->|something missing| OBS
  T1 -->|other tool calls| OBS["Observations with refs<br/>(time policy applied)"]
  OBS --> CO["Composer: one forced submit_answer call,<br/>no retrieval tool schemas"]
  CO --> V1["Validator (code)"]
  V1 -->|"answered: every asked item established"| OUT
  V1 -->|"partial, not_in_corpus, needs,<br/>or rejected twice"| RA
  OBS -->|"composer off or<br/>model budget low"| RA["ReAct turns 2 to 7:<br/>same messages, all tools"]
  RA <-->|9 retrieval tools| TG
  RA -->|submit_answer| V2["Validator (code)"]
  V2 -->|rejected, with reasons| RA
  V2 -->|accepted, or final attempt| OUT["Finalize: answer, explanation and<br/>citations rendered by code; trace"]
```

### How documents become graph data

`./build.sh corpus.jsonl` parses the corpus in memory, loads it, installs 18 GSQL queries, reads
the live graph back and writes `graph_counts.json`. The schema is in `graph/corpus_schema.gsql`,
`graph/evidence_schema.gsql` and `graph/hipporag_schema.gsql`. The claim extractions and the
vectors are committed in `data/round2/`, keyed by hashes of the text, prompt and build model, so a
fresh clone builds with no model call.

| Documents | How they are read | Becomes |
|---|---|---|
| Olympic event articles (2,749) | infobox podium fields (shared bronzes, team fields, vacant slots), lead-sentence participation counts, venue, dates and winning mark | `Event`, `EventSeries` (661), `GamesEdition` (23, + `NextGamesEdition`), `EventRecord`, `MedalAward` (8,599) → `MedalClaim` → `MedalRecipient` → `Person`, `NOC` (146) |
| Films (549) | infobox credits, release, budget and gross as exact ranges with currency | `Film`, `FilmCredit` (7,465) → `Person`, `FilmMoney` (1,098) |
| Person pages (155) | officeholder infobox term groups with predecessor and successor fields | `Person`, `Office` (192), `OfficeTerm` (240), `TermHasPredecessor` / `TermHasSuccessor` |
| LA 2028 source records (39) | one LLM call per record extracted atomic claims with an exact quote span, `source_class`, modality, and publish / observe / effective times; a second pass linked claims across records (both cached) | `EvidenceClaim` (146) with `ClaimSupersedes`, `ClaimRepeats`, `ClaimCorroborates`, `ClaimContradicts`, `ClaimClarifies` |
| Every document (3,530) | split into ordered passages with Unicode offsets; infobox fields keep their spans | `Document`, `Passage` (18,971), `InfoboxField` (55,830), plus `PassageMentions{Person,Film,Office,Event}` edges from an Aho-Corasick pass over names the parsers found |
| Passages and event series | Qwen3-Embedding-0.6B, 512-d Matryoshka prefix | TigerGraph HNSW vector attributes `Passage.emb` and `EventSeries.emb` |

Totals after loading: 133,555 vertices and 298,665 edges, every relationship verified by readback
([`submission/round2/graph_counts.json`](submission/round2/graph_counts.json)). The graph is
unchanged since v3.7: no schema, query, parser, build script or build cache has changed since the
`round2-submission-v3.7` tag.

The claims' publication and validity times also feed the time policy: the `round2_catalog` query
returns them as `claim_times` once per run, and the agent uses them to decide which source
documents existed, or were in force, at an instant.

### The tools

The agent has 11 tools: 9 that query TigerGraph, `set_time_policy` and `submit_answer`
(`ALL_TOOLS` in `src/round2/tool_schemas.py`). The five structured tools (`olympic_events`,
`olympic_medals`, `athlete_results`, `films`, `office_succession`) also take `asks` and
`outputs` for the turn-1 fast path. An output may be repeated when it answers several asks: a
nation and its medal count both come from `maximum`, so `outputs` is `["maximum","maximum"]`, and
code computes it once.

| Tool | Installed queries | What code does with the rows |
|---|---|---|
| `olympic_events` | `round2_events`, `tg_event_series_search` | lists, counts, extremes with ties, per-edition trends of `competitors`, `nations`, `teams` or `winning_mark`; an event name that matches nothing falls back to vector search over `EventSeries.emb`; large scans continue in 128-row pages and stop at the graph budget with the pages already read, reported as truncated with `next_offset`; extremes and trend bounds are not marked established when the scan is truncated or values are missing |
| `olympic_medals` | `round2_events`, `round2_medal_results` | `winners` (gold per event), `medallists` (every podium place per event, or one colour), `repeat_winners` (one event series won at 2+ Games), `athlete_counts`; NOC counts with ties (`maximum`, `minimum`, `nations`, `count`); the outputs' meanings are in the schema |
| `athlete_results` | `round2_athlete_results` | an athlete's medals, each row with its `person_ids`; ambiguous names are reported as candidates |
| `films` | `round2_film_relationships`, `round2_passages_by_id` | credits, release-year and money filters (matches show their figures), exact gross/budget ratios; a title with no film article falls back to passage search |
| `office_succession` | `round2_office_succession` | predecessors and successors one or two hops away, holders in a year, service duration |
| `hipporag_search` | `tg_hipporag_ppr`, `round2_claim_events`, `tg_claim_ledger`, `round2_film_credits_batch` | HNSW vector seeds plus lexical seeds, Personalized PageRank over the mention graph, Qwen3 reranking (skipped when the top hit is already confident); attaches the claim ledger of linked LA 2028 events and the credits of film hits |
| `get_claim_ledger` | `tg_claim_ledger` | resolves claims as `current`, `known_by` a time, or `valid_at` a time, and writes resolution notes; once a time policy is set, it resolves under that policy |
| `inspect_tables` | `round2_document_passages` | parses article tables; filters rows (numbers match exactly, text on word boundaries), deduplicates and aggregates them; extremes report the true tie count, and tied rows beyond the cap get an exact-filter continuation; rows cut from an observation get a continuation offset; the overview reports `rows_with_leading_integer` and `leading_integer_range` |
| `document_passages` | `round2_document_passages` | reads a document's passages in order |
| `set_time_policy` | `round2_catalog` (`claim_times`, read once per run) | hides every source not available at an instant, in new and earlier observations (below) |
| `submit_answer` | none | the only way to finish; validated in code (below) |

**Winning marks.** `metric: "winning_mark"` reads each edition's infobox winning mark as the
source writes it ("1:43.14") and compares marks by number (clock values in seconds). A missing or
unparseable mark, or two records of one event that disagree, is a gap; marks are compared only
within one unit; ties are kept.

**Unadvertised arguments.** Some arguments that no model call used across about 2,100 v4 answers
are left out of the schemas the model sees, to shorten every request that carries them
(`UNADVERTISED_ARGS` in `tool_schemas.py`). Code still accepts them. They are `year_from`,
`year_to`, `event_id`, `source_doc_id`, `discipline`, `event_class` and `synthetic` on the Olympic
tools, `person_id` on `films`, `office_id` on `office_succession`, `expand_cluster` on
`get_claim_ledger`, `match` and `rerank` on `hipporag_search`, and `exclude_contains` on
`inspect_tables`. The 11 schemas are 8,257 characters as compact JSON (8,867 before).

### How the agent decides what to do next

The loop is in `src/round2/react_agent.py`; tool execution is in `executor.py`, the fast path in
`projection.py`, the composer in `composer.py`, validation and finalizing in `validator.py`, and
the prompts in `prompts.py`.

1. **Turn 1.** The model sees the system prompt, a catalog of the Games editions and sports in the
   graph, the question and the 11 tool schemas, and must call at least one tool.
2. **Fast path.** If one structured tool answers every result the question asks for, the model
   calls only that tool with `asks` (each distinct result requested, in order) and `outputs`
   (`outputs[i]` computes `asks[i]`; a trend with its highest and lowest editions is
   `["series","maximum","minimum"]`). Code computes the outputs only when this is the question's
   first retrieval and the turn's only retrieval call, every ask has an output, coverage is
   complete (all relevant editions covered, ties included, no truncation, no linked claim on the
   rows), the asks are not narrower than the rows' scope, and no cited source is hidden by the time
   policy. A separate model call, `review_projection`, then sees the original question and the
   computed outputs (each output's name, its meaning, and its entries: whole when there are at
   most 5, otherwise the count and the first two), not the model's `asks`. For every result the
   question requests, it names the output that answers it, the `attribute` asked about each item
   (a time, a score, a reason) and the `field` of the output's entries that states it. Code then
   checks that each named output was declared and that the named field exists in that output's
   entries, so a list of names never answers a request for scores or reasons. The review needs
   enough model-call budget left and computed outputs under 12,000 characters. If anything is
   unmapped, or the review fails, the observation gets a `fast_path_note` and the agent continues
   with the rows already fetched; the graph is not queried again. The `coverage_check` and
   `direct_projection` trace steps record the declaration, the review and the outcome.
3. **Time policy.** When the question fixes an instant and asks what was known or in force then,
   the model calls `set_time_policy` (`known_by` or `valid_at`, `at` in ISO-8601). Code applies it
   before any other call in the same turn. Sources published after the instant (`known_by`), or
   not in force at it (`valid_at`), are hidden from every observation; earlier observations are
   re-rendered without them, and those sources can neither support the answer nor be cited. The
   instant's year must be grounded: either the question states it literally, or typed evidence
   already shown dates it (publication or validity times of the shown sources, or a full calendar
   date in a row). A row that merely contains the year's digits does not count. A dated
   `get_claim_ledger` call (`mode` + `at`) with no policy set installs the same policy; an
   ungrounded one is refused before it runs.
4. **Composer.** If turn 1 retrieved evidence without submitting and the fast path did not answer,
   one composer call writes the answer instead of a second ReAct turn (`ROUND2_COMPOSER=true`). It
   runs only when at least one tool call succeeded, no time-policy call failed, the graph budget is
   not exhausted, and at least 4 model calls remain. The request has a short static prompt
   (`COMPOSER_PROMPT`) and one JSON message: the question, the `asks` declared in turn 1, the time
   policy, the observations as currently shown, and code notes (`fast_path_note`, `catalog_note`,
   `scope_note`, `policy_note`). The observations are capped at 48,000 characters: the first is
   always whole, a later one that crosses the cap is clipped to the leading entries that fit
   (marked `*_truncated`, refs unchanged), and the rest are marked omitted. The only tool is
   `submit_answer` plus an optional `needs` list, forced, with `max_tokens` 1200. The submission
   is validated like any other (step 6) and retried once with the validator's reasons. The
   composer settles only a fully established answer (derived status `answered`). If it derives
   `partial` or `not_in_corpus`, returns `needs`, is rejected twice, or fails, an `escalate_react`
   step records why and the ReAct loop continues at turn 2 with its own messages unchanged; the
   composer's calls are not added to the conversation, and its rejections do not count against
   the loop's retries. Retrieval repair rounds and a code-run absence check are implemented but
   switched off (`MAX_REPAIRS = 0`, `ABSENCE_CHECK_ENABLED = False`) because they measured no gain.
5. **ReAct turns.** Every row the model sees has a ref: `o2.3` (row 3 of observation 2), `o2.s`
   (the observation's code-computed summary), `o2.c1` (a linked claim), `o2.m1` (a film mention),
   `o2.x4` (an entry of a code-computed list). The model can search text, read a document,
   inspect a table, pull the claim ledger, or retry a structured tool. An empty `hipporag_search`
   restricted by `document_kind` or `doc_ids` is repeated once over the whole corpus before its
   result can count as absence (trace step `broaden_search`). A structured Olympic query for an
   edition the catalog lacks gets a `catalog_note` saying so. An identical repeated tool call gets
   a short note instead of the same observation again, and an identical TigerGraph request within
   one question is served from a per-question cache.
6. **Submit and validate.** `submit_answer` carries the status, answer, explanation and
   `requested_items`: one item per asked fact or verdict, plus `context` items. Each item has a
   `value`, the `support` refs that state it, `established` true or false, an optional
   `computation` (`count`, `sum`, `min`, `max`, `mean`, `difference` or `ratio` over a `field` or
   `operands`), and, for a context item, an optional `qualifies` (the index of the asked item it
   qualifies). Code checks each item against its own cited rows (`src/round2/evidence_refs.py`,
   `src/round2/grounding.py`):
   - numbers, multi-word names, proper words and ordinary content words of the value must be
     stated by the support, so a number-free invented claim ("was disqualified") is rejected;
   - a number must be stated about the same named subject, so values swapped between two people
     are rejected; coordinated clauses ("A ran 17 and B ran 29") bind each number to its own
     subject;
   - code re-runs any computation (`count` counts the cited rows or list entries); a computation
     on a list or object value is ignored and the value is checked against its support;
   - clock times are numbers in computations: `h:mm:ss`, `m:ss.ff` and unit forms ("11 minutes 15
     seconds") are read as seconds, `difference`, `min`, `max`, `sum` and `mean` over times give a
     time, and only a computed time may spell out unit words; a ratio of two times is a plain
     number;
   - numbers in the question, document ids, offsets and other locator fields ground nothing;
   - a claim row supports only its own `value_text`, not other figures its quote mentions;
   - award rows pooled from different people with the same name are rejected;
   - a value whose own supporting claim or verdict is typed unavailable or unconfirmed (modality
     or resolved state) cannot be submitted as established; on the final attempt it is reported
     as not established.

   Then, before the status is derived:
   - **Premise demotion.** An established asked fact whose value is only a number the question
     itself states ("which two ..." answered with 2) becomes a context item, so it cannot make the
     answer partial. Code never demotes every asked item.
   - **Qualifiers.** A validated, established context item with a valid `qualifies` index is
     attached to that asked item. A bad `qualifies` is ignored and recorded, never a rejection.
   - **Unattached failing context is dropped.** A context item that fails its check and
     qualifies nothing would never be rendered or cited, so it is removed instead of rejecting the
     submission. A failing qualifier still rejects, so the model can fix it.
   - **Explanation locators.** Refs (`o2.3`), long hex ids and snake_case tool or field names are
     stripped from the model's explanation before its sentences are checked.
   - **Time policy.** Documents hidden by the time policy are removed from every item's
     citations; an established item left with none fails.

   When a check fails, code sends the reasons back (`submit_rejected`) and the model may fix and
   resubmit. After 2 rejections, on the final turn, or on an identical resubmission, the
   submission is final: failing items are dropped, a verdict keeps the sentences its support
   states, and an unavailable value becomes not established.
7. **Answer, explanation, citations.** Code renders the answer from the validated asked items:
   one `item: value` line each, or the native value when one item is asked (a list stays a list).
   An item's rendered qualifiers follow its value in parentheses; for a list or table answer they
   go into the explanation instead. Asked items that are not established are stated as missing,
   so a partial answer says what is missing. The model's own answer text is not emitted. The
   explanation keeps only the model's sentences that the shown evidence states, then code adds
   which documents each item came from and the time policy used. Citations are the union of the
   per-item documents, the documents of rendered qualifiers, and the documents behind figures or
   names the kept explanation sentences use.
8. **Status and abstention.** The status is the more conservative of the model's claim and the
   status derived from the validated asked items (all established → `answered`, some →
   `partial`, none → `not_in_corpus`). `not_in_corpus` also needs a corpus-wide `hipporag_search`
   (no `document_kind`, no `doc_ids`) or a claim-ledger verdict that the value is authoritatively
   unavailable. An item that is not established cites only rows or verdicts that themselves say
   the value is unavailable or unconfirmed, never a listing that shows absence by omission.
9. **Limits.** At most 7 turns, 20 model calls, 20 tool calls and 40 TigerGraph queries per
   question (`.env.example`). The fast-path review and the composer count toward the model-call
   budget. The last turn may only call `submit_answer`, and so may any turn once a budget is
   nearly spent. A tool that runs out of graph budget mid-call returns an error observation with
   nothing shown (event scans instead return the pages read, marked truncated), and the next turn
   must submit.

Every step is written to the trace as it runs. TigerGraph steps carry the query name,
parameters, row count, an invocation id and the timestamp that the request log records. A
request served from the per-question cache is a `graph_cache_hit` step, not a TigerGraph query,
so the trace and the request log still match one to one. LLM steps (`agent_turn_N`,
`review_projection`, `compose`) carry tokens, cache-hit tokens and `served_model`. The decisions
above appear as `coverage_check`, `direct_projection`, `escalate_react`, `compose_rejected`,
`set_time_policy`, `apply_time_policy`, `broaden_search`, `graph_budget_partial`,
`validate_answer`, `submit_rejected`, `verified_fact`, `verify_answer` and `rate_limit_wait`
steps.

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
The prompts tell the model to give the value the most authoritative evidence supports for the
asked time, when it took effect and why other sources differ, and to file those details as
qualifiers of the asked value. The resolver is unchanged since v3.8.

## Reproduce

Needs Git, [uv](https://docs.astral.sh/uv/), Python 3.11 to 3.13, and Docker with Compose (or a
TigerGraph Savanna workspace). The first setup needs internet access for the pinned packages, the
container image, the local Qwen model weights and the model API.

```sh
cp .env.example .env                                  # add ROUND2_MODEL_API_KEY (Baseten key)
uv run --locked python scripts/verify_build_cache.py  # expect: OK: build caches cover the corpus; no model call needed.
./build.sh hackathon-resources-round2/corpus.jsonl    # starts the pinned TG 4.2.6 container, about 5 min
./run.sh hackathon-resources-round2/questions_public.jsonl answers_public.jsonl > public.run.json
./run.sh hackathon-resources-round2/questions_hidden.jsonl answers_hidden.jsonl > hidden.run.json
./ask.sh "Which nation won the most fencing golds at the 2024 Summer Olympics, and how many?"
./serve.sh                                            # web app + live agent at http://127.0.0.1:8710
```

Model settings in `.env.example`:

```sh
ROUND2_MODEL_URL=https://inference.baseten.co/v1/chat/completions
ROUND2_MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast
ROUND2_MODEL_API_KEY=<your Baseten key>
ROUND2_BUILD_MODEL=deepseek-flash      # claim-cache key only; the build calls no model
ROUND2_THINKING=false                  # any reasoning in a response is rejected
ROUND2_THINKING_PARAM=reasoning_effort
ROUND2_REASONING_EFFORT=none
ROUND2_SESSION_AFFINITY=run
ROUND2_RPM=110
ROUND2_TPM=2000000
ROUND2_MODEL_TIMEOUT=60
ROUND2_TEMPERATURE=0
ROUND2_SEED=2028                       # sent; Baseten does not guarantee determinism
ROUND2_MAX_AGENT_TURNS=7
ROUND2_MAX_MODEL_CALLS=20
ROUND2_MAX_TOOL_CALLS=20
ROUND2_MAX_GRAPH_CALLS=40
ROUND2_COMPOSER=true
ROUND2_INPUT_PRICE_PER_M=0.60          # Baseten Fast
ROUND2_CACHE_HIT_PRICE_PER_M=0.014
ROUND2_OUTPUT_PRICE_PER_M=2.40

# Official DeepSeek, same weights (used up to v3.7):
# ROUND2_MODEL_URL=https://api.deepseek.com/v1/chat/completions
# ROUND2_MODEL=deepseek-flash
# ROUND2_MODEL_API_KEY=<your DeepSeek key>
# ROUND2_THINKING_PARAM=thinking       # or auto
# ROUND2_REASONING_EFFORT=
# ROUND2_RPM=0
# ROUND2_TPM=0
# ROUND2_INPUT_PRICE_PER_M=0.30
# ROUND2_CACHE_HIT_PRICE_PER_M=0.006
# ROUND2_OUTPUT_PRICE_PER_M=1.20

# Evaluation only (evaluation/, never read at runtime):
ROUND2_JUDGE_MODEL_URL=https://generativelanguage.googleapis.com/v1beta/openai/chat/completions
ROUND2_JUDGE_MODEL=gemini-4-neon
ROUND2_JUDGE_API_KEY=<your Google AI Studio key>
ROUND2_JUDGE_REASONING_EFFORT=low
```

Environment variables already exported in the shell take precedence over `.env`. Keep the
remaining settings from `.env.example` (`ROUND2_FOLLOWUPS=true`, `ROUND2_PASSAGE_RANK=diverse`,
the pinned local-model revisions). The local embedding and reranker models run on Apple Silicon
MPS or CPU and use no API tokens.

Checks:

```sh
./scripts/check.sh                                        # lock check + offline tests (371)
uv run --locked python scripts/verify_build_cache.py      # build caches cover the corpus
uv run --locked python evaluation/check_submission.py submission/round2 --tag round2-submission-v4.0
uv run --locked python evaluation/judge_public.py hackathon-resources-round2/questions_public.jsonl \
  submission/round2/answers_public.jsonl --out submission/round2/public.judge.json
uv run --locked python evaluation/reproduce.py submission/round2/answers_public.jsonl \
  hackathon-resources-round2/questions_public.jsonl --sample 5
uv run --locked python evaluation/repeatability.py first_answers.jsonl second_answers.jsonl
uv run --locked python evaluation/replay.py record --questions Q.jsonl --out outputs/rec
uv run --locked python evaluation/replay.py replay --questions Q.jsonl --recording outputs/rec --out outputs/rep
uv run --locked python evaluation/replay.py compare outputs/rec/answers.jsonl outputs/rep/answers.jsonl
uv run --locked python evaluation/scorecard.py tests/fixtures/dev_v2_holdout.jsonl ANSWERS.jsonl \
  --judge --manifest RUN.json
```

`check_submission.py` checks that both runs come from the tagged commit with the same settings,
that step tokens add up to the answer totals, and that TigerGraph steps match the request logs.
`judge_public.py` and `scorecard.py --judge` call the judge model only for verdicts not in the
cache. `replay.py` records every model response of a live run by request hash and replays them
through changed code; a request that was never recorded is a behaviour change. TigerGraph and the
local models run live in both modes. `scorecard.py --compare A.json B.json` diffs two
scorecards.

### Live reproduction (judging call)

1. **Check out the submitted runtime.** The answer files, metrics and query logs are in
   `submission/round2/`. The runtime tag `round2-submission-v4.0` resolves to the source commit
   recorded in both run manifests. Use a worktree of the tag for live runs:

   ```sh
   git clone https://github.com/Kultzuki/TigerGraphV2.git
   cd TigerGraphV2
   bundle_root="$(pwd)"
   git worktree add --detach ../TigerGraphV2-v4.0 round2-submission-v4.0
   cd ../TigerGraphV2-v4.0
   cp .env.example .env
   ```

   Copy `corpus.jsonl`, `questions_public.jsonl` and `questions_hidden.jsonl` from the organisers'
   folder into `hackathon-resources-round2/`. Git tracks only the brief.
2. **Configure credentials and build.** Put your own Baseten key in `ROUND2_MODEL_API_KEY` and keep
   the model settings above, which match the recorded runs. A second Baseten account works with
   the same slug and settings; check its Fast rate limits first, since a new account may start on
   lower limits. For local Docker, keep the example TigerGraph settings; `build.sh` starts the
   pinned TigerGraph 4.2.6 container on localhost ports 9000 and 14240, graph `Round2V3`. For
   Savanna, set `TG_HOST` to the workspace's HTTPS origin and `TG_GRAPH` to a dedicated graph,
   clear `TG_GSQL_PORT` and `TG_RESTPP_PORT`, and set `TG_API_TOKEN` or `TG_SECRET` (clear the
   example username and password) or supply `TG_USERNAME` and `TG_PASSWORD`, with permission to
   load the graph and install queries. Then run
   `./build.sh hackathon-resources-round2/corpus.jsonl`; it prints the path of the generated
   `graph_counts.json`.
3. **Answer new questions and reproduce submitted ones.** `./ask.sh "<question>"` answers one
   question; `./serve.sh` opens the live console at http://127.0.0.1:8710, which shows the trace,
   the per-fact validation and a re-run diff of any submitted public or dev question. The hosted
   [Meridian demo](https://kultzuki.github.io/TigerGraphV2/) replays recorded runs without
   credentials. In another terminal, reproduce a sample, or pass `--qids` with comma-separated
   question ids:

   ```sh
   uv run --locked python evaluation/reproduce.py \
     "$bundle_root/submission/round2/answers_hidden.jsonl" \
     hackathon-resources-round2/questions_hidden.jsonl --sample 5
   ```

   The script writes a scorecard under `outputs/reproduce/` comparing answer text, status,
   citations and the ordered TigerGraph query names and parameters. Explanation wording and,
   sometimes, the tools chosen can differ between calls (see Repeatability).
4. **Re-run both sets and check the bundle:**

   ```sh
   mkdir -p outputs/judging
   ./run.sh hackathon-resources-round2/questions_public.jsonl outputs/judging/answers_public.jsonl \
     > outputs/judging/public.run.json
   ./run.sh hackathon-resources-round2/questions_hidden.jsonl outputs/judging/answers_hidden.jsonl \
     > outputs/judging/hidden.run.json
   uv run --locked python evaluation/check_submission.py "$bundle_root/submission/round2" \
     --tag round2-submission-v4.0
   ```

Each run writes its TigerGraph request log and manifest (`run.json`) next to the answer file.
Dependencies are locked in `uv.lock` and every script runs `uv run --locked`.

The web app ([`web/`](web/README.md)) draws the graph as a star map, answers live, replays the
public and dev runs with their traces, shows the per-fact validation of each answer, re-runs a
submitted question and diffs it, and scrubs the LA 2028 claim ledger through time. The browsing
API and the static site serve public and dev runs only; hidden-set answers stay in the submission
bundle. `web/dist` is committed, so `./serve.sh` needs no Node toolchain;
`ROUND2_LEGACY_CONSOLE=1 ./serve.sh` opens the older single-page console.

## Submission

| Item | Where |
|---|---|
| Answers | [`submission/round2/answers_public.jsonl`](submission/round2/answers_public.jsonl), [`submission/round2/answers_hidden.jsonl`](submission/round2/answers_hidden.jsonl) |
| Metrics | [`submission/round2/metrics.json`](submission/round2/metrics.json) |
| TigerGraph query logs | `submission/round2/tigergraph_public.requests.jsonl`, `submission/round2/tigergraph_hidden.requests.jsonl` |
| Run manifests (commit, settings, totals, cache-hit rate, served models, pacing) | `submission/round2/public.run.json`, `submission/round2/hidden.run.json` |
| Graph counts | [`submission/round2/graph_counts.json`](submission/round2/graph_counts.json) |
| Public accuracy detail | `submission/round2/public.judge.json` |
| RAG, GraphRAG and Agentic GraphRAG on the public 50 | [`submission/round2/pipelines/summary.json`](submission/round2/pipelines/summary.json), with each baseline's answers, judge file, run manifest and TigerGraph request log |
| Code | tag `round2-submission-v4.0` (the commit that produced both answer files). The baseline pipelines were added after the tag, on the same agent code; their manifests record the source digest. |

`metrics.json` is recomputed from the answer files by `evaluation/submission_metrics.py`.

## Rules we hold ourselves to

- No question-specific rules: only the model plans from the question text. Code runs no regex on
  the question's wording. Regexes in `src/round2/` parse corpus text and values: evidence rows,
  the model's tool arguments, submitted values and explanations.
- The question text grounds no value. Code reads it only as literal text: an item label may
  restate a number the question states, a bare-number value equal to a number the question
  states is demoted to a premise, a time-policy year the question states counts as grounded, a
  denial or explanation may use the question's own words, and the `review_projection` and
  composer calls receive the question.
- No question ids, benchmark file names or answers in runtime code. `tests/test_boundaries.py`
  fails the suite if any appear, if runtime code imports `evaluation/`, or if `.env.example`
  misses a key the code reads.
- Compliance tests in the same file fail if any 6-word span of a public question, or any
  multi-word name from the public gold answers, appears in a runtime source, if a dev fixture
  overlaps the public questions, or if any runtime module applies a regex to the question.
  Prompt examples use placeholders only.
- Dev set v2 (`tests/fixtures/dev_v2*.jsonl`, 120 questions) keeps the 55 v3 dev questions and
  adds 65 new ones written from corpus documents. Every fact of a new question has a verbatim
  quote that code found in its document, and no new question shares an exact text or a 6-word
  span with a public question. 15 of the old 55 share 6-word spans with public questions; they
  are listed in the tests and stay in the tune split. The 40-question holdout is all new and runs
  only at gates.
- The hidden set is only run: once for the submission and for reproduction checks. It is never
  read for development.
- Both submitted runs use the same commit and settings (checked by `check_submission.py`). Every
  LLM call is counted, including the review, composer calls and retries. No server-side tools
  are sent to the provider.

## Limitations

- Tokens per question are still well above the leanest entries: about 14 to 16 thousand on
  public and about 25 thousand on the dev holdout in the Phase 5 runs, against about 3.8
  thousand for the leanest entry we know of. Questions that leave the composer for the ReAct loop
  use 31 to 38 thousand tokens each, and they are also the most accurate ones, so cutting turns
  costs accuracy. The typed multi-step planner in `docs/ROUND2_V4_PLAN.md` was not built.
- The model is not deterministic on Baseten, even at temperature 0 with a seed, so the tools
  chosen, the fast-path output choice and the explanation wording vary between runs. On public
  50 this alone moves the score by about 2.5 points.
- Question types that still pass in some runs and fail in others: an answer resting on indirect
  evidence that ends `not_in_corpus` (dev2-055), dates of the second hop in a two-step office
  chain (dev2-042), and answers missing a detail or qualifier (public 024, 038, 039, 043).
- Athlete careers: the prompt asks for individual-event medals unless the question asks about
  team events, but the model does not always follow it, and team members written without a
  separator in an infobox field are not linked to their athletes (the parser is unchanged since
  v3.7). An athlete answer can therefore carry a correct but unlisted team medal, or miss one.
- The validator checks that each value is stated by the rows it cites, with the right subject
  for numbers. It cannot tell whether those rows are the ones the question meant. Dropping an
  unsupported asked item lowers the status; it does not find the missing value.
- The content-word check compares word prefixes, so a value may restate its source in other
  inflections but not with synonyms the source does not use.
- The time policy hides sources by the publication and validity times of their claims. Reference
  articles have no publication time and stay visible under any policy.
- Baseten's prompt cache on the Fast slug hits on some sessions and not others, so cost per run
  varies with the cache-hit rate.
- Local models run on Apple Silicon MPS (bfloat16) or CPU (float32). Build vectors are committed,
  but query vectors and reranker scores are computed at run time with small float jitter, so
  another device can rank a near-tie differently.

## Repository layout

| Path | What it is |
|---|---|
| `build.sh`, `run.sh`, `ask.sh`, `serve.sh` | build the graph, answer a question file, ask one question, web app with the live agent |
| `run_baseline.sh`, `src/round2/baselines.py` | the RAG and GraphRAG baseline pipelines |
| `src/round2/react_agent.py` | the turn loop |
| `src/round2/executor.py`, `ledger.py` | tool execution, time policy, per-question cache and budgets; the evidence ledger |
| `src/round2/projection.py`, `answer_views.py` | the turn-1 fast path, `review_projection`, and the computed outputs |
| `src/round2/composer.py`, `prompts.py` | the composer; the system and composer prompts |
| `src/round2/validator.py`, `evidence_refs.py`, `grounding.py` | submission validation, evidence refs, answer and explanation rendering |
| `src/round2/model.py`, `ratelimit.py`, `trace.py`, `runner.py` | model client, rate limiter, traces, run manifests |
| `src/round2/tool_schemas.py`, `tools.py`, `evidence_tools.py`, `tables.py` | tool schemas and argument checks; structured, search, ledger and table tools |
| `src/round2/claim_resolution.py` and the build modules | claim resolver; parsers, claim extraction and linking, HippoRAG build, loader |
| `graph/` | GSQL schema and the 18 installed queries |
| `data/round2/` | committed build caches: claim extractions and links, passage and event-series vectors |
| `evaluation/` | judge, scorecard, dev-set authoring, replay, submission checker, metrics, reproduce (never imported at runtime) |
| `tests/` | offline unit, boundary, compliance and acceptance tests; `tests/fixtures/dev_v2*.jsonl` (dev v2 and its splits) |
| `web/` | the Meridian web app (React + TypeScript + Vite); data exported by `scripts/export_web_data.py` |
| `scripts/` | `check.sh`, `verify_build_cache.py`, `probe_provider.py`, web server and export |
| `submission/round2/` | the submitted bundle; `pipelines/` holds the RAG and GraphRAG runs |
| `docs/` | `V4_PROGRESS.md` (v4 measurements per phase) and `ROUND2_V4_PLAN.md` (the v4 plan) |
| `CHANGELOG.md` | what changed in each tagged version |
