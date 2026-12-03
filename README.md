# Round 2 Agentic GraphRAG on TigerGraph

An agent that answers questions about a 3,530-document corpus (Olympic events, films,
officeholders, and fictional LA 2028 source records) by querying a TigerGraph graph built from
that corpus. It plans its own steps with native tool calling, weighs sources that disagree with a
bi-temporal claim ledger stored in the graph, and says `not_in_corpus` when the graph holds no
answer. Before it accepts an answer the model wrote, code checks each value against the rows the
agent cites. Every answer line carries its citations, token counts, latency and a live trace whose
TigerGraph steps match the client query log one to one.

## Results

Submitted runs (tag `round2-submission-v3.7`, both sets from the same commit and settings):

| | Public (50) | Hidden (50) | Dev (55, own) |
|---|---:|---:|---:|
| Accuracy, fact-level F1 ([method](#how-accuracy-is-measured)) | **99.58%** | scored by the organisers | 99.39% |
| Status correct (`answered` / `partial` / `not_in_corpus`) | **50 / 50** | | 55 / 55 |
| Citation precision vs gold documents | 0.970 | | 0.963 |
| Citation recall vs gold documents | 0.957 | | 0.925 |
| Tokens per question (input + output) | 14,727 | 20,292 | 20,149 |
| Latency p50 (s) | 3.7 | 4.9 | 5.2 |
| Cost for the set (USD) | **0.061** | **0.115** | |

Numbers come from [`submission/round2/metrics.json`](submission/round2/metrics.json), recomputed
from the answer files by `evaluation/submission_metrics.py`; that file also holds LLM calls and
TigerGraph queries per question, latency average and p95, and the count of answers with a
TigerGraph step. Citation precision comes from `evaluation/citation_score.py`. Cost is low because
DeepSeek bills cached prompt tokens at 2% of the normal input price, and the system prompt and
tool schemas, which repeat on every turn, are served from that cache. Raw token counts are higher
than a single-call planner would use; we trade tokens for a loop that can chain tools on unseen
questions.

**Repeatability.** `evaluation/repeatability.py` compares two runs on statuses, citation sets,
TigerGraph query sequences (names and parameters, in order) and answer wording. Answer wording can
differ between runs on prose answers: DeepSeek at temperature 0 with a fixed seed is not
byte-deterministic. `evaluation/reproduce.py` re-runs chosen questions and diffs status,
citations, query sequence and answer against the submitted lines; it is the check for the live
call.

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
  A -->|9 retrieval tools| TG
  TG --> O["Observation formatter<br/>(code: rows with refs, coverage,<br/>resolution notes, time policy filter)"]
  A -->|set_time_policy| O
  O --> A
  O -->|"turn 1: declared asks,<br/>complete coverage"| D["Fast path<br/>(code projects the rows)"]
  D --> R[answer line + live trace]
  A --> V["submit_answer validator<br/>(code: each item vs its refs,<br/>computations re-run, status, citations)"]
  V --> R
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

The claims' publication and validity times also feed the time policy: the `round2_catalog` query
returns them as `claim_times` once per run, and the agent uses them to decide which source
documents existed, or were in force, at an instant.

### The tools

The five structured tools (`olympic_events`, `olympic_medals`, `athlete_results`, `films`,
`office_succession`) also take `asks` and `outputs` for the turn-1 fast path (below).

| Tool | Installed queries | What code does with the rows |
|---|---|---|
| `olympic_events` | `round2_events`, `tg_event_series_search` | lists, counts, extremes with ties, per-edition trends; an event name that matches nothing falls back to vector search over `EventSeries.emb`; large scans continue in 128-row pages, bounded by the remaining graph budget |
| `olympic_medals` | `round2_events`, `round2_medal_results` | winners per edition, NOC medal counts with ties, distinct nations, repeat winners of one event series |
| `athlete_results` | `round2_athlete_results` | an athlete's medals, each row with its `person_ids`; ambiguous names are reported as candidates |
| `films` | `round2_film_relationships`, `round2_passages_by_id` | credits, release-year and money filters, exact gross/budget ratios; a title with no film article falls back to passage search |
| `office_succession` | `round2_office_succession` | predecessors and successors one or two hops away, holders in a year, service duration |
| `hipporag_search` | `tg_hipporag_ppr`, `round2_claim_events`, `tg_claim_ledger`, `round2_film_credits_batch` | HNSW vector seeds plus lexical seeds, Personalized PageRank over the mention graph, Qwen3 reranking (skipped when the top hit is already confident); attaches the claim ledger of linked LA 2028 events and the credits of film hits |
| `get_claim_ledger` | `tg_claim_ledger` | resolves claims as `current`, `known_by` a time, or `valid_at` a time, and writes resolution notes; once a time policy is set, it resolves under that policy |
| `inspect_tables` | `round2_document_passages` | parses article tables; filters rows (numbers match exactly, text on word boundaries), deduplicates and aggregates them; extremes report the true tie count with a truncation flag |
| `document_passages` | `round2_document_passages` | reads a document's passages in order |
| `set_time_policy` | `round2_catalog` (`claim_times`, read once per run) | hides every source not available at an instant, in new and earlier observations (below) |
| `submit_answer` | — | the only way to finish; validated in code (below) |

The claim resolver uses five rules with no per-event tables: a source-class prior
(`official_decision` 5 > `official_record` 4 > `official_schedule` 3 > provisional display, draft
or legacy feed 2 > secondary media 1 > informal or model output 0) adjusted by modality; explicit
supersession; repetition of stale data is not confirmation; time cut-offs; and absence of a
record never proves a negative. Claims resolve in groups of the same topic, population scope and
linked event, so claims about different events never pool into one conflict or one winner. A
claim with no event link joins the only event group, or the group its claim links connect it to;
claims that fit neither resolve as a group of their own. Two different numbers for one scalar
topic in one document are reported as a conflict.

### How the agent decides what to do next

1. **Turn 1 fast path.** The model sees the question, the tool schemas and a catalog of the Games
   editions and sports in the graph. If one structured tool answers every result the question
   asks for, the model calls only that tool with `asks` (each distinct result requested, in
   order) and `outputs` (`outputs[i]` computes `asks[i]`; a trend with its highest and lowest
   editions is `["series","maximum","minimum"]`). Code answers in that one call only when every
   ask has an output, coverage is complete (all relevant editions covered, ties included, no
   truncation, no linked claim on the rows) and no cited source is hidden by the time policy.
   These answers need one LLM call and their wording is produced by code. Otherwise the model
   gets the rows with a note on what is missing. The `coverage_check` and `direct_projection`
   trace steps record the declaration and the outcome. A `direct_view` without `asks` is still
   accepted but no longer takes the fast path.
2. **Time policy.** When the question fixes an instant and asks what was known or in force then,
   the model calls `set_time_policy` (`known_by` or `valid_at`, `at` in ISO-8601). Code applies it
   before any other call in the same turn. Sources published after the instant (`known_by`), or
   not in force at it (`valid_at`), are hidden from every observation; earlier observations are
   re-rendered without them, and those sources can neither support the answer nor be cited. A
   dated `get_claim_ledger` call (`mode` + `at`) with no policy set installs the same policy
   implicitly. An instant guessed before any evidence is shown, in a year the question does not
   name, is refused.
3. **Further turns.** Every row the model sees has a ref: `o2.3` (row 3 of observation 2), `o2.s`
   (the observation's code-computed summary), `o2.c1` (a linked claim), `o2.m1` (a film mention),
   `o2.x4` (an entry of a code-computed list). The model can search text, read a document,
   inspect a table, or pull the claim ledger. An identical repeated tool call gets a short note
   instead of the same observation again, and an identical TigerGraph request within one
   question is served from a per-question cache.
4. **Submit.** `submit_answer` carries the status, answer, explanation and `requested_items`: one
   item per asked fact or verdict, plus a `context` item for any other statement the answer
   makes. Each item has a `value`, the `support` refs that state it, `established` true or
   false, and an optional `computation` (`count`, `sum`, `min`, `max`, `mean`, `difference` or
   `ratio` over a `field` or `operands`). Code checks each item against its refs:
   - numbers are checked strictly against the support, names and fact tokens must appear in it,
     and code re-runs any computation (`count` counts the cited rows or list entries);
   - a claim row supports only its own `value_text`, not other figures its quote mentions;
   - a number must appear in a sentence or line of the support that names the value's subject,
     which catches a figure taken from the wrong athlete;
   - award rows pooled from different people with the same name (an ambiguous `athlete_results`
     lookup) are rejected.

   Numbers and names in the answer text must come from validated items. Explanation sentences
   with numbers that no evidence states (other than small counts 0–10) are dropped. When a check
   fails, code sends the reasons back (logged as `submit_rejected`) and the model may fix and
   resubmit. After 2 rejections, on the final turn, or on an identical resubmission, code drops
   the unsupported items and rebuilds the answer from the items that pass. A malformed `answer`
   field is rebuilt from the validated items the same way.
5. **Status and citations.** The status is the more conservative of the model's claim and the
   status derived from the validated asked items (all established → `answered`, some →
   `partial`, none → `not_in_corpus`), so no turn is spent arguing about it. `not_in_corpus`
   also needs a corpus-wide `hipporag_search` (no `document_kind`, no `doc_ids`) or a claim
   ledger verdict that the value is authoritatively unavailable. Citations come from the asked
   items' supporting entries, narrowed to the entries that state the value. An item that is not
   established cites only rows or verdicts that themselves say the value is unavailable or
   unconfirmed, never a listing that shows absence by omission.
6. **Limits.** At most 7 turns, 20 model calls, 20 tool calls and 40 TigerGraph queries per
   question (`.env.example`). The last turn may only call `submit_answer`. A tool that reaches
   the graph budget mid-call returns an error observation, and the next turn must submit.

Every step is written to the trace as it runs. TigerGraph steps carry the query name,
parameters, row count, an invocation id and the timestamp that the request log records. A
request served from the per-question cache is a `graph_cache_hit` step, not a TigerGraph query,
so the trace and the request log still match one to one. The decisions above appear as
`coverage_check`, `direct_projection`, `set_time_policy`, `apply_time_policy` (sources hidden from
an observation), `validate_answer` and `submit_rejected` steps.

## Judges' setup and reproduction

The submitted public and hidden runs used DeepSeek `deepseek-flash`. The answer files,
metrics and query logs are in [`submission/round2/`](submission/round2/) at bundle commit
`f6d7d86`. The runtime tag `round2-submission-v3.7` resolves to `eabda97`, the source commit
recorded in both run manifests. Use that tag for live runs and the bundle directory for
the submitted answers.

### 1. Check out the submitted runtime

You need Git, [uv](https://docs.astral.sh/uv/), Python 3.11–3.13, and either Docker with
Compose running or a TigerGraph Savanna workspace. The first setup needs internet access
for the pinned packages, container image if applicable, the local Qwen model weights,
and the DeepSeek API. The local web build is already committed.

```sh
git clone https://github.com/Kultzuki/TigerGraphV2.git
cd TigerGraphV2
bundle_root="$(pwd)"
git worktree add --detach ../TigerGraphV2-v3.7 round2-submission-v3.7
cd ../TigerGraphV2-v3.7
cp .env.example .env
```

Use your GitHub account with access to the private repository. From the organizers'
`hackathon-resources-round2` folder, copy `corpus.jsonl`, `questions_public.jsonl`, and
`questions_hidden.jsonl` into `hackathon-resources-round2/` in the tagged checkout.
Git tracks the brief; the organizers distribute the three JSONL inputs separately.

### 2. Configure your own credentials and build the graph

In the tagged checkout's `.env`, fill in `ROUND2_MODEL_API_KEY` with your own DeepSeek key
that can call `deepseek-flash`. Check that these values match the recorded runs.
The submitted runs used `diverse` passage ranking.

```dotenv
ROUND2_MODEL_URL=https://api.deepseek.com/v1/chat/completions
ROUND2_MODEL=deepseek-flash
ROUND2_MODEL_API_KEY=
ROUND2_THINKING=false
ROUND2_SEED=2028
ROUND2_TEMPERATURE=0
ROUND2_FOLLOWUPS=true
ROUND2_PASSAGE_RANK=diverse
```

Keep the remaining model limits from `.env.example`. Store credentials in your local
`.env`. Environment variables already exported in the shell take precedence over that file.

- **Local Docker.** Keep the example TigerGraph settings. Start Docker before running
  the build. `build.sh` starts the pinned TigerGraph 4.2.6 container and uses localhost
  ports `9000` and `14240`. The default graph is `Round2V3`.
- **Savanna.** Set `TG_HOST` to your workspace's HTTPS origin and `TG_GRAPH` to a
  dedicated graph. Clear `TG_GSQL_PORT` and `TG_RESTPP_PORT` to use the cloud defaults.
  Set `TG_API_TOKEN` or `TG_SECRET`, or supply the workspace credentials through
  `TG_USERNAME` and `TG_PASSWORD`. Use credentials with permission to load the graph
  and install the queries. When using a token or secret, clear the example Docker
  username and password.

```sh
./build.sh hackathon-resources-round2/corpus.jsonl
```

The build loads the full corpus, installs the queries, and verifies the graph. It prints
the path to the generated `graph_counts.json`. The tagged build reuses the committed
claim and embedding caches for the published corpus.

### 3. Test a new question and reproduce submitted answers

Run these commands from the tagged checkout in the same shell as step 1.

```sh
./ask.sh "Which nation won the most fencing golds at the 2024 Summer Olympics, and how many?"
./serve.sh
```

The local live console is at [http://127.0.0.1:8710](http://127.0.0.1:8710/).
It uses your server-side `.env` to query TigerGraph and DeepSeek. The hosted
[Meridian demo](https://kultzuki.github.io/TigerGraphV2/) runs recorded public and dev
replays without credentials.

In another terminal, reproduce a sample or use `--qids` with the selected comma-separated
question IDs in place of `--sample 5`. Preserve or set `bundle_root` to the absolute path
of the original clone from step 1.

```sh
uv run --locked python evaluation/reproduce.py \
  "$bundle_root/submission/round2/answers_public.jsonl" \
  hackathon-resources-round2/questions_public.jsonl --sample 5

uv run --locked python evaluation/reproduce.py \
  "$bundle_root/submission/round2/answers_hidden.jsonl" \
  hackathon-resources-round2/questions_hidden.jsonl --sample 5
```

The script writes a scorecard under `outputs/reproduce/` with comparisons for answer
text, status, citations, and ordered TigerGraph query names and parameters. Prose
wording can vary across API calls.

To rerun both complete sets and validate the original bundle:

```sh
mkdir -p outputs/judging
./run.sh hackathon-resources-round2/questions_public.jsonl outputs/judging/answers_public.jsonl \
  > outputs/judging/public.run.json
./run.sh hackathon-resources-round2/questions_hidden.jsonl outputs/judging/answers_hidden.jsonl \
  > outputs/judging/hidden.run.json

uv run --locked python evaluation/check_submission.py "$bundle_root/submission/round2" \
  --tag round2-submission-v3.7
```

Each run manifest points to its TigerGraph request log. Dependencies are pinned in
`uv.lock`. Use `./scripts/check.sh` for the offline test suite and
`uv run --locked python scripts/verify_build_cache.py` to check cache coverage.

## Submission

| Item | Where |
|---|---|
| Answers | [`submission/round2/answers_public.jsonl`](submission/round2/answers_public.jsonl), [`submission/round2/answers_hidden.jsonl`](submission/round2/answers_hidden.jsonl) |
| Metrics | [`submission/round2/metrics.json`](submission/round2/metrics.json) |
| TigerGraph query logs | `submission/round2/tigergraph_public.requests.jsonl`, `submission/round2/tigergraph_hidden.requests.jsonl` |
| Run manifests (commit, settings, totals) | `submission/round2/public.run.json`, `submission/round2/hidden.run.json` |
| Graph counts | [`submission/round2/graph_counts.json`](submission/round2/graph_counts.json) |
| Public accuracy detail | `submission/round2/public.judge.json` |
| Code | tag `round2-submission-v3.7` |

### How accuracy is measured

`evaluation/judge_public.py` scores each public answer against the published answer:
`not_in_corpus` questions score on status; a `not_in_corpus` reply to an answerable question
scores 0; otherwise an LLM judge (the run's model, temperature 0) splits the published answer
into atomic facts, marks each present or absent, and counts wrong extra items (contradictions,
or list members the published list does not contain). The question scores the F1 of fact recall
and precision; `accuracy_pct` is the mean. It is re-runnable and sees no corpus text.

## Rules we hold ourselves to

- No rule picks tools or answers from the question text: only the model plans from it. Code uses
  the question only as a grounding source when it checks the model's output (a number, name or
  year the question states counts as given). Regexes in `src/round2/` parse corpus text,
  normalise the model's tool arguments, or check the model's submission against the rows it
  cites.
- No question ids, benchmark file names or answers in runtime code; `tests/test_boundaries.py`
  fails the suite if any appear, if runtime code imports `evaluation/`, or if `.env.example`
  misses a key the code reads.
- The dev set (`tests/fixtures/dev_generalization.jsonl`) was written from the corpus and shares
  no question with the public set; the hidden set is only run, never read for development.
- Both submitted runs use the same commit and settings (checked by `check_submission.py`).

## Limitations

- Answer wording varies between runs for prose answers (see Repeatability).
- Athlete careers include team medals the corpus attributes to the athlete; the public key lists
  individual medals only, so an athlete answer can carry a correct but unlisted extra item.
- The validator checks that each value is stated by the rows it cites, with the right subject
  for numbers. It cannot tell whether those rows are the ones the question meant. Dropping an
  unsupported asked item lowers the status (`partial`, or `not_in_corpus` when no asked item
  survives); it does not find the missing value.
- The time policy hides sources by the publication and validity times of their claims. Reference
  articles have no publication time and stay visible under any policy.
- Tokens per question are higher than a single-call planner because each turn re-sends the
  prompt and tool schemas; cost stays low through prompt caching.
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
| `tests/` | offline unit, boundary and schema-integrity tests; live phase validators |
| `submission/round2/` | the submitted bundle |
| `CHANGELOG.md` | what changed in each tagged version |
