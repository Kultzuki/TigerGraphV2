# Round 2 Agentic GraphRAG on TigerGraph

An agent that answers questions about a 3,530-document corpus (Olympic events, films,
officeholders, and fictional LA 2028 source records) by querying a TigerGraph graph built from
that corpus. It plans its own steps with native tool calling, weighs sources that disagree with a
bi-temporal claim ledger stored in the graph, and says `not_in_corpus` when the graph holds no
answer. Every answer line carries its citations, token counts, latency and a live trace whose
TigerGraph steps match the client query log one to one.

## Results

Submitted runs (tag `round2-submission-v3.6`, both sets from the same commit and settings):

| | Public (50) | Hidden (50) | Dev (55, own) |
|---|---:|---:|---:|
| Accuracy, fact-level F1 ([method](#how-accuracy-is-measured)) | **99.6%** | scored by the organisers | 98.7% |
| Status correct (`answered` / `partial` / `not_in_corpus`) | **50 / 50** | | 55 / 55 |
| Citation precision / recall vs gold documents | 0.95 / **1.00** | | recall 0.99 |
| Answers with a TigerGraph step | 50 / 50 | 50 / 50 | 55 / 55 |
| LLM calls per question | 2.30 | 3.00 | 3.09 |
| TigerGraph queries per question | 2.58 | 3.76 | 3.47 |
| Tokens per question (input + output) | 14,055 | 21,290 | 22,945 |
| Latency avg / p50 / p95 | 3.9 s / 3.6 s / 8.4 s | 5.0 s / 4.7 s / 11.8 s | 4.9 s / 5.4 s / 11.7 s |
| Cost for the set | **$0.037** | **$0.076** | $0.082 |

Numbers come from [`submission/round2/metrics.json`](submission/round2/metrics.json), recomputed
from the answer files by `evaluation/submission_metrics.py`. Cost is low because DeepSeek bills
cached prompt tokens at 2% of the normal input price, and 88–90% of our input tokens are cache
hits (the system prompt and tool schemas repeat on every turn). Raw token counts are higher than a
single-call planner would use; we trade tokens for a loop that can chain tools on unseen questions.

**Repeatability.** Two public runs of the final code agreed on 50/50 statuses, 47/50 citation
sets, 41/50 TigerGraph query sequences (names and parameters, in order) and 26/50 answers word
for word (`evaluation/repeatability.py`). Answer wording differs between runs on prose answers:
DeepSeek at temperature 0 with a fixed seed is not byte-deterministic.
`evaluation/reproduce.py` re-runs chosen questions and diffs status, citations, query sequence
and answer against the submitted lines; it is the check for the live call.

## Architecture

```mermaid
flowchart LR
  C[corpus.jsonl] --> P["Parsers (code)<br/>events, medals, athletes,<br/>films, office terms, passages"]
  C --> X["Claim extractor + linker<br/>(LLM at build, cached in data/round2)"]
  C --> M["Mention graph (Aho-Corasick)<br/>+ Qwen3 512-d vectors<br/>(cached in data/round2)"]
  P --> TG[(TigerGraph 4.2.6<br/>Round2V3)]
  X --> TG
  M --> TG
  Q[question] --> A["ReAct agent<br/>DeepSeek tool calling"]
  A -->|9 tools| TG
  TG --> O["Observation formatter<br/>(code: compact rows,<br/>coverage, resolution notes)"]
  O --> A
  A --> V["submit_answer validator<br/>(code: citations seen, status vs items,<br/>numbers and names grounded)"]
  V --> R[answer line + live trace]
```

### How documents become graph data

`./build.sh corpus.jsonl` parses the corpus in memory, loads it, installs 18 GSQL queries, reads
the live graph back and writes `graph_counts.json`. The build needs no model call on a fresh
clone: the claim extractions and the vectors are committed in `data/round2/`, keyed by hashes of
the text, prompt and model (`scripts/verify_build_cache.py` checks this).

| Documents | How they are read | Becomes |
|---|---|---|
| Olympic event articles (2,749) | infobox podium fields (shared bronzes, team fields, vacant slots), lead-sentence participation counts, venue and dates | `Event`, `EventSeries`, `GamesEdition` (+ `NextGamesEdition`), `EventRecord`, `MedalAward` → `MedalClaim` → `MedalRecipient` → `Person`, `NOC` |
| Films (549) | infobox credits, release, budget and gross as exact ranges with currency | `Film`, `FilmCredit` → `Person`, `FilmMoney` |
| Person pages (155) | officeholder infobox term groups with predecessor and successor fields | `Person`, `Office`, `OfficeTerm` (240), `TermHasPredecessor` / `TermHasSuccessor` |
| LA 2028 source records (39) | one LLM call per record extracts atomic claims with an exact quote span, `source_class`, modality, and publish / observe / effective times; a second pass links claims across records | `EvidenceClaim` (146) with `ClaimSupersedes`, `ClaimRepeats`, `ClaimCorroborates`, `ClaimContradicts`, `ClaimClarifies` |
| Every document (3,530) | split into ordered passages with Unicode offsets; infobox fields keep their spans | `Document`, `Passage` (18,971), `InfoboxField`, plus `PassageMentions{Person,Film,Office,Event}` edges from an Aho-Corasick pass over names the parsers found |
| Passages and event series | Qwen3-Embedding-0.6B, 512-d Matryoshka prefix | TigerGraph HNSW vector attributes `Passage.emb` and `EventSeries.emb` |

Totals after loading: 133,555 vertices and 298,665 edges, every relationship verified by readback
([`submission/round2/graph_counts.json`](submission/round2/graph_counts.json)).

### The tools

| Tool | Installed queries | What code does with the rows |
|---|---|---|
| `olympic_events` | `round2_events`, `tg_event_series_search` | lists, counts, extremes with ties, per-edition trends; an event name that matches nothing falls back to vector search over `EventSeries.emb` |
| `olympic_medals` | `round2_events`, `round2_medal_results` | winners per edition, NOC medal counts with ties, distinct nations, repeat winners of one event series |
| `athlete_results` | `round2_athlete_results` | an athlete's medals, with ambiguous names reported as candidates |
| `films` | `round2_film_relationships`, `round2_passages_by_id` | credits, release-year and money filters, exact gross/budget ratios; a title with no film article falls back to passage search |
| `office_succession` | `round2_office_succession` | predecessors and successors one or two hops away, holders in a year, service duration |
| `hipporag_search` | `tg_hipporag_ppr`, `round2_claim_events`, `tg_claim_ledger`, `round2_film_credits_batch` | HNSW vector seeds plus lexical seeds, Personalized PageRank over the mention graph, Qwen3 reranking (skipped when the top hit is already confident); attaches the claim ledger of linked LA 2028 events and the credits of film hits |
| `get_claim_ledger` | `tg_claim_ledger` | resolves claims as `current`, `known_by` a time, or `valid_at` a time, and writes resolution notes |
| `inspect_tables` | `round2_document_passages` | parses article tables; filters, deduplicates and aggregates rows |
| `document_passages` | `round2_document_passages` | reads a document's passages in order |
| `submit_answer` | — | the only way to finish; validated in code (below) |

The claim resolver uses five rules with no per-event tables: a source-class prior
(`official_decision` 5 > `official_record` 4 > `official_schedule` 3 > provisional display, draft
or legacy feed 2 > secondary media 1 > informal or model output 0) adjusted by modality; explicit
supersession; repetition of stale data is not confirmation; time cut-offs; and absence of a
record never proves a negative.

### How the agent decides what to do next

1. **Turn 1.** The model sees the question, the tool schemas and a catalog of the Games editions
   and sports in the graph. If one structured tool with a `direct_view` (for example `winners`,
   `maximum`, `series`, `predecessors`) answers everything asked, it calls only that tool, and
   code projects the rows into the answer when the result is complete, untruncated and free of
   conflicting claims. These answers need one LLM call and their wording is produced by code.
2. **Further turns.** Otherwise the observation goes back to the model, which can call more tools:
   search text, read a document, inspect a table, or pull the claim ledger at a cut-off time.
   Identical repeated calls are answered from a per-question cache with a short note.
3. **Submit.** `submit_answer` carries the status, answer, explanation, citations and the list of
   requested items, each marked `established` or not. Code rejects the submission and sends the
   reason back (logged as `submit_rejected`) when a citation was never returned by a tool, when
   the status disagrees with the requested items, when `not_in_corpus` comes after only narrow
   structured lookups with no text search, or when the answer states a number or a proper name
   that appears in no observation. The last turn may only call `submit_answer`.
4. **Limits.** At most 7 turns, 20 model calls, 20 tool calls and 40 TigerGraph queries per
   question (`.env.example`).

Every step is written to the trace as it runs. TigerGraph steps carry the query name,
parameters, row count, an invocation id and the timestamp that the request log records.

## Reproduce

Needs Docker (or a TigerGraph Savanna workspace) and [uv](https://docs.astral.sh/uv/).

```sh
cp .env.example .env                       # add ROUND2_MODEL_API_KEY (DeepSeek)
./build.sh hackathon-resources-round2/corpus.jsonl    # starts the pinned TG 4.2.6 container, ~5 min
./run.sh questions_public.jsonl answers_public.jsonl > public.run.json
./run.sh questions_hidden.jsonl answers_hidden.jsonl > hidden.run.json
./ask.sh "Which nation won the most fencing golds at the 2024 Summer Olympics, and how many?"
./serve.sh                                 # web app + live agent at http://127.0.0.1:8710
```

The web app ([`web/`](web/README.md)) draws the graph as a star map, answers live, replays every
recorded run with its trace, re-runs a submitted question and diffs it, and scrubs the LA 2028
claim ledger through time. `web/dist` is committed, so `./serve.sh` needs no Node toolchain;
`ROUND2_LEGACY_CONSOLE=1 ./serve.sh` opens the older single-page console.

Each run writes its TigerGraph request log next to the answer file. Settings are fixed in
`.env.example`: `deepseek-flash`, temperature 0, seed 2028, thinking off. Dependencies are
locked in `uv.lock` and every script runs `uv run --locked`.

Checks:

```sh
./scripts/check.sh                                        # lock check + 157 offline tests
uv run --locked python scripts/verify_build_cache.py      # build caches cover the corpus
uv run --locked python evaluation/check_submission.py submission/round2 --tag round2-submission-v3.6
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
| Code | tag `round2-submission-v3.6` |

### How accuracy is measured

`evaluation/judge_public.py` scores each public answer against the published answer:
`not_in_corpus` questions score on status; a `not_in_corpus` reply to an answerable question
scores 0; otherwise an LLM judge (the run's model, temperature 0) splits the published answer
into atomic facts, marks each present or absent, and counts wrong extra items (contradictions,
or list members the published list does not contain). The question scores the F1 of fact recall
and precision; `accuracy_pct` is the mean. It is re-runnable and sees no corpus text.

## Rules we hold ourselves to

- No rule reads the question text: only the model sees it. Regexes in `src/round2/` parse corpus
  text, normalise the model's tool arguments, or check the model's draft answer against the
  observations (grounding gate).
- No question ids, benchmark file names or answers in runtime code; `tests/test_boundaries.py`
  fails the suite if any appear, if runtime code imports `evaluation/`, or if `.env.example`
  misses a key the code reads.
- The dev set (`tests/fixtures/dev_generalization.jsonl`) was written from the corpus and shares
  no question with the public set; the hidden set is only run, never read for development.
- Both submitted runs use the same commit and settings (checked by `check_submission.py`).

## Limitations

- Answer wording varies between runs for prose answers (see Repeatability).
- Athlete careers include team medals the corpus attributes to the athlete; the public key lists
  individual medals only, so two public answers carry one correct but unlisted extra item each.
- Tokens per question are higher than a single-call planner because each turn re-sends the
  prompt and tool schemas; cost stays low through prompt caching.
- Local models run on Apple Silicon MPS (bfloat16) or CPU (float32). Build vectors are committed,
  but query vectors are computed at run time, so another device can rank a near-tie differently.

## Repository layout

| Path | What it is |
|---|---|
| `build.sh`, `run.sh`, `ask.sh`, `serve.sh` | build the graph, answer a question file, ask one question, web app with the live agent |
| `web/` | the Meridian web app (React + TypeScript + Vite); data exported by `scripts/export_web_data.py` |
| `src/round2/` | parsers, schema loader, tools, ReAct agent, claim resolver, grounding gate, traces |
| `graph/` | GSQL schema and the 18 installed queries |
| `data/round2/` | committed build caches: claim extractions and links, passage and event-series vectors |
| `evaluation/` | judge, submission checker, metrics, reproduce, dev benchmark (never imported at runtime) |
| `tests/` | offline unit, boundary and schema-integrity tests; live phase validators |
| `submission/round2/` | the submitted bundle |
| `CHANGELOG.md` | what changed in each tagged version |
