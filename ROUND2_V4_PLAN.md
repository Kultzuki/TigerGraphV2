# Round 2 v4 plan: plan-first agent on DeepSeek V4.1 Flash 1017 (Baseten)

Status: proposal. Base: branch `v3.8.1-tokenrouter` at `2e6af29` (199 offline tests pass).

## Summary

v4 keeps the parts of the system that already lead: the graph and its 18 installed queries, the
claim ledger and time policy, the per-fact validator, and the trace-to-request-log audit. It
changes three things.

1. **Provider.** The runtime model becomes `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Baseten.
   Official `deepseek-flash` has served this checkpoint since 17 October 2026, so the v3.7
   submission came from the same weights.
2. **Control loop.** One planner call writes a short typed plan. Its steps can pass ids to later
   steps. Code runs the plan. A composer call writes the answer only when code cannot, and a
   repair call runs only when a step fails. The ReAct loop stays as a rare fallback. The goal is
   about a third of today's tokens per question at the same accuracy.
3. **Answers and evaluation.** Answers carry validated qualifiers again, such as when a decision
   took effect and what stays unverified. An independent Gemini judge and a larger dev set decide
   every change.

The Gemini credits pay for evaluation (the judge and dev-set authoring), not for runtime calls.

---

## 0. Before starting

| Check | Why it matters | Action |
|---|---|---|
| Submission deadline | If it has passed, new code cannot produce the scored answers, and judges reproduce the `round2-submission-v3.7` tag. That tag cannot drive Baseten (see §2.1, item 1). | If it has passed, keep the tag and top up official DeepSeek for the judging call (about $2 covers it). Otherwise, follow this plan. |
| Baseten tier | Your key is on the unverified tier (15 requests/min, 100K tokens/min). One v3.7-style public run sends about 113 requests and 740K tokens. | Add a payment method and confirm verification (120 RPM / 500K TPM). Set an enforced monthly budget, for example $10. Check the limits with the call in step 0.2. |
| Local git state | `.env.example` is modified and `evaluation/compare_subset.py` is untracked. GitHub `main` has `6ce049f` (v3.7 judge docs), which local `main` lacks. | Commit or stash both. Run `git fetch`, branch `v4` from `2e6af29`, and merge `origin/main` now (docs only) so tagging later has no conflict. |

---

## 1. Baseline and targets

### Where v3.7 stands (submitted runs, recomputed from the answer files)

| | Public | Hidden |
|---|---:|---:|
| Accuracy, blind re-judge (same rubric for five entries) | 99.2% (highest) | not scored yet |
| Status correct | 50/50 | |
| Tokens per question | 14,727 | 20,292 |
| LLM calls per question | 2.26 | 2.78 |
| Latency p50 / p95 | 3.7 s / 11.8 s | 4.9 s / 14.0 s |
| Cost for the set | $0.061 | $0.115 |

### Where the tokens go

- **The first call is 4,084 input tokens** (median). `SYSTEM_PROMPT` is 3,389 characters (about
  850 tokens). The 11 JSON tool schemas are 8,699 characters (about 2,170 tokens). The catalog
  block and the question make up the rest.
- **Every later turn re-sends all of that plus the history.** On public:
  - 13 questions finished in one call (4.2k tokens each);
  - 20 needed one retrieval round plus a submit turn (11.2k);
  - 12 needed two retrieval rounds (20.5k);
  - 5 had three or more rounds or validator rejections (33k to 51k).
- **Questions with three or more LLM calls** used 62% of public tokens and 74% of hidden tokens.
- **The fast path declined 20 of its 33 public attempts and 20 of its 32 hidden ones:**

  | Decline reason | Public | Hidden |
  |---|---:|---:|
  | "no output computes asked …": the call listed "which nation" and "how many" as two asks, but one output (`maximum`) answers both | 9 | 8 |
  | "outputs … not established completely" | 6 | 8 |
  | "rows are incomplete (missing_medal, unresolved_roster)" | 5 | 4 |

- **Baseten caching failed in your smoke test** (`outputs/baseten-demo`). Turn 2 reported 0 cached
  tokens, though it starts with turn 1's 4,090-token prefix. The client sends no
  `x-session-affinity` header, and Baseten needs one to route related requests to the same
  replica.

### Where the points go

- **v3.7, blind re-judge.** Three public questions lost points:
  - two athlete careers whose answer lists team-event medals, while the published key lists
    individual medals only (all but one entry lost these points);
  - one comparison that stated only one of the two times.
- **v3.8 on Gemini Neon.** Your judge script (each run judged by its own model) found eight
  questions with lost points, against two for v3.7. Six of the eight are questions v3.7 answered
  in full.
  - Four of those six miss a qualifier v3.7 stated: when a signed decision took effect, the
    nation count the same record states, that the event record confirms the venue, and that
    witness estimates remain unverified.
  - The other two miss one reason in a "why" answer and get one superlative wrong.
  - v3.8 renders only asked items and drops the validated context items, so qualifiers the model
    filed as context never reach the answer.
  - The model changed at the same time, so gate G0 separates the two causes.

### v4 targets

| | v3.7 (public / hidden) | Best other entry | v4 target |
|---|---|---|---|
| Accuracy | 99.2% blind | 98.8% | ≥ 99% public; ≥ 97% dev holdout (Gemini judge) |
| Status | 50/50 | 50/50 | 50/50; no invented answers on dev abstention traps |
| Citation precision / recall | 0.97 / 0.96 | 0.97 / 0.95 | ≥ 0.97 / 0.96 |
| Tokens per question | 14.7k / 20.3k | 3.8k / 3.7k | ≤ 5k / ≤ 6k (stretch ≤ 3.8k) |
| LLM calls per question | 2.26 / 2.78 | 1.42 | ≤ 1.7 |
| Latency p50 | 3.7 s / 4.9 s | 3.1 s / 4.3 s | ≤ 2.5 s |
| Latency p95 | 11.8 s / 14.0 s | 7.0 s / 9.0 s | ≤ 8 s |
| Cost per 50 questions | $0.061 / $0.115 | $0.38 | ≤ $0.08 (Baseten caches less than official DeepSeek did) |
| Public re-run identical (status / TG queries / citations) | not measured | 50 / 49 / 49 | 50 / 48 / 48 |

---

## 2. Models

### 2.1 Runtime: DeepSeek V4.1 Flash 1017 on Baseten

- **Endpoint:** `https://inference.baseten.co/v1/chat/completions`, model
  `deepseek-ai/DeepSeek-V4.1-Flash-1017`.
- **Price:** $0.30 input, $0.007 cached input, $1.20 output per million tokens (your dashboard).
- **Same weights as v3.7:** DeepSeek's release note for 17 October 2026 says 1017 is live on the
  API ([news](https://api-docs.deepseek.com/news/news261017/)), and `deepseek-flash` routes to it.

Baseten behaviour that the code must handle
([limits](https://docs.baseten.co/inference/model-apis/pricing-and-limits),
[reasoning](https://docs.baseten.co/inference/model-apis/reasoning),
[models](https://docs.baseten.co/inference/model-apis/overview),
[errors](https://docs.baseten.co/inference/errors)):

1. **Reasoning is on by default, at `high`, for this model.** The documented control is
   `reasoning_effort`, and `"none"` turns it off.
   - On any host other than `api.deepseek.com`, the v3.7 tag sends `chat_template_kwargs` for
     DeepSeek models, which Baseten does not document for this model. Expect reasoning to stay
     on, which makes v3.7's guard raise `AgentError`. One probe call (step 0.6) confirms it.
   - Today's code also picks `chat_template_kwargs` for Baseten when `ROUND2_THINKING_PARAM` is
     `auto`. With `reasoning_effort` selected and `ROUND2_REASONING_EFFORT` left empty,
     `_gemini_reasoning_effort` returns `"low"` for a non-Gemini model, which turns reasoning on.
2. **Caching is automatic.** Reuse needs an identical prefix (system text and tool definitions)
   and the same `x-session-affinity` value on related requests. Cached tokens appear in
   `usage.prompt_tokens_details.cached_tokens`. They are part of `prompt_tokens` and count toward
   the token rate limit.
3. **Rate limits:**
   - unverified Basic: 15 RPM / 100K TPM; verified Basic: 120 RPM / 500K TPM;
   - response headers `x-ratelimit-remaining-requests` and `x-ratelimit-remaining-tokens`;
   - `429` means a rate limit, `529` means no capacity, and `402` means a billing problem
     (credits spent).
4. **Seed:** accepted, but determinism is not guaranteed. The documented sampling parameters for
   this model are `temperature`, `top_p` and `stop`.
5. **Structured outputs:** `response_format` JSON schema and tool calling are both supported.
   Whether `"strict": true` on a function is accepted is untested here. `Model.ask` sends it, so
   step 0.6 probes it.
6. **Decision (4 Dec): the runtime slug is the Fast variant**,
   `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast`. It has the same weights, separate capacity, and
   costs $0.60 / $0.014 / $2.40.
   - **Limits on your account:** 120 RPM / 2,097,154 TPM, read from the limits endpoint.
   - **Fallback:** when Fast capacity is unavailable, Baseten serves the base model and bills base
     prices. `served_model` on each LLM step records which one answered.
   - **Live call:** use a second account with the same slug and settings; only the key differs.
   - **Consistency:** never mix the two variants across submitted runs.
   - **Budget:** Baseten costs in §6 double.
7. **Server-side tools** (the "Tool Calls" credit, for example web search) stay off. They would
   also break the "corpus only" rule. A test asserts that no request carries one.

### 2.2 Gemini ($30): evaluation, not runtime

Your own runs (`outputs/gemini-public-compare.wlQ3sq/comparison.json`, v3.8 code, public 50) are
below, next to v3.7 on DeepSeek. The code version and judge differ, but latency and cost do not
depend on either.

| Model (thinking) | Accuracy | p50 | Tokens/q | Cost per 50 | Price in / cached / out per M |
|---|---:|---:|---:|---:|---|
| Gemini 4 Neon (low) | 95.5% | 23.1 s | 16.6k | $2.15 | $3.00 / $0.15 / $15.00 |
| Gemini 4 Hydrogen (low) | 93.3% | 7.8 s | 13.1k | $0.87 | $1.50 / $0.075 / $7.50 |
| DeepSeek Flash (v3.7) | 99.6% | 3.7 s | 14.7k | $0.06 | $0.30 / $0.006 / $1.20 |

A second runtime provider would add a second rate limit and failure mode, and make reproduction
depend on two non-deterministic services. So Gemini does this work:

1. **Independent judge** for public and dev accuracy, replacing self-grading by the run's model.
   Neon judges the gates and the final run; Hydrogen judges routine iterations. A judge cache
   (step 0.5) means unchanged answers are never re-judged.
2. **Dev-set authoring.** Neon drafts questions and paraphrases from corpus documents. Code or you
   verify every gold answer (step 1.1).
3. **One bake-off, at gate G4:** Hydrogen as the repair model. Adopt it only if it beats DeepSeek
   with reasoning by at least 2 points on the dev questions that reach repair, without breaking
   the p95 target.

### 2.3 Settings per role

| Role | Model | `reasoning_effort` | `max_tokens` |
|---|---|---|---|
| plan | DeepSeek 1017 | none | 700 |
| compose | DeepSeek 1017 | none | 1200 |
| repair | DeepSeek 1017 (G4 bake-off: none / low / high / Hydrogen) | none until G4 | 700 |
| review_projection | DeepSeek 1017 | none | 300 (kept only if G6 says so) |
| ReAct fallback | DeepSeek 1017 | none | 2048 |
| judge (evaluation) | Gemini 4 Neon (gates), Hydrogen (routine) | low | 1500 |
| dev authoring (evaluation) | Gemini 4 Neon | medium | 3000 |

---

## 3. Architecture v4

```mermaid
flowchart LR
  Q[question] --> PL["plan (1 call)<br/>asks + typed steps with refs"]
  PL --> EX["execute (code)<br/>ToolExecutor: refs, arg resolution,<br/>time policy, cache, budgets, fallbacks"]
  EX <--> TG[(TigerGraph<br/>18 installed queries)]
  EX --> FP{"projections cover<br/>every ask?"}
  FP -->|yes| RD["render (code)"]
  FP -->|no| CO["compose (1 call)<br/>question + asks + compact evidence"]
  CO --> VA["validator (existing)<br/>per-fact support, computations,<br/>status, citations"]
  VA -->|ok| RD
  VA -->|rejected once| CO
  CO -->|needs evidence| RP["repair (≤1 call)<br/>failure report → extra steps"]
  EX -->|step failed| RP
  RP --> EX
  VA -->|"not_in_corpus, no corpus-wide search yet"| AB["absence check (code)<br/>one broad hipporag_search"]
  AB --> CO
  CO -->|still unresolved| RA["ReAct fallback (≤3 turns)<br/>seeded with the same evidence"]
  RA --> VA
  RD --> OUT[answer line + live trace]
```

### Plan language

The planner returns one JSON object through a forced `submit_plan` function call. The example uses
placeholders, as the prompts must.

```json
{
  "asks": ["<person>'s successor as <office>", "whom <person> had succeeded"],
  "time_policy": null,
  "steps": [
    {"id": "s1", "tool": "office_succession",
     "args": {"holder_name": "<person>", "office": "<office>", "hops": 1},
     "outputs": ["successors", "predecessors"], "answers": [0, 1]}
  ],
  "answer_shape": "value"
}
```

A chained plan passes ids between steps:

```json
{"id": "s2", "tool": "films",
 "args": {"person_id": {"$ref": "s1", "field": "person_id", "where": {"role": "writer"}}}}
```

The rules for parsing a plan:

- A step may reference only earlier steps.
- Ref fields are `event_id`, `series_id`, `person_id`, `doc_id`, `film_id` and `office_id`.
- `outputs[i]` must be a direct view of that tool, and `answers[i]` lists the asks that output
  answers. One output may answer several asks.
- `args` are checked by the existing `canonical_tool_call` before any graph call.
- A plan has at most four steps.

### What is reused and what is new

| Part | Status |
|---|---|
| Graph, schema, build, GSQL queries, build caches | unchanged |
| `StructuredTools`, `EvidenceTools`, `canonical_tool_call`, `dispatch_tool`, `format_tool_observation` | unchanged; the executor calls them |
| `answer_views` projections, `coverage_report` | reused; readable display values added (Phase 3) |
| `evidence_refs` (registry, `check_item`, `compose_from_items`, `apply_policy`, `TimePolicy`, `DocClock`) | reused; qualifier rendering added (Phase 3) |
| `claim_resolution.py` | unchanged unless a dev failure shows a general gap |
| `_execute_tool_call`, `_direct_answer`, `_validate_submission`, `_finalize` | moved out of `react_agent.py` into shared modules (Phase 2) |
| `ReActAgent` loop | kept as the fallback; can start from seeded evidence |
| `plan_agent.py`, `plan_language.py`, `tool_signatures.py`, `prompts.py`, `composer.py`, `ratelimit.py`, `arg_resolver.py` | new |

### Expected path and tokens, by v3.7 trace pattern

| v3.7 pattern | Public | Hidden | v3.7 tokens | v4 path | v4 estimate |
|---|---:|---:|---:|---|---:|
| fast path, 1 call | 13 | 12 | 4.2k | plan (+ review if kept) | 1.7–2.3k |
| 1 retrieval round + submit | 20 | 18 | 11.2–13.4k | plan + compose | 4–5k |
| 2 retrieval rounds + submit | 12 | 4 | 19–21k | plan with a ref + compose, or + repair | 5–7k |
| 3+ rounds or rejections | 5 | 16 | 24–71k | + compose retry, repair, or fallback | 8–15k |

Weighted, this gives about 4.9k tokens per public question and 6.3k per hidden one, before the
fast path converts more questions (step 3.1).

---

## 4. Phases

Each phase ends at a gate that the scorecard (step 1.2) measures. If a gate fails, stop and
bisect the phase's steps before continuing.

### Phase 0: Baseten provider and baselines (about 1 day)

**0.1 Git.** Do the git row in §0. Create branch `v4`.

**0.2 Baseten account.** Verify the account and set an enforced budget, then check the limits:

```sh
curl "https://api.baseten.co/v1/model_apis/deepseek-ai/DeepSeek-V4.1-Flash-1017" \
  -H "Authorization: Bearer $BASETEN_API_KEY"     # read team_details[].rate_limits
```

**0.3 `src/round2/model.py`**

| Change | Detail |
|---|---|
| Thinking switch for Baseten | In `_thinking_param`, map host `inference.baseten.co` to `"reasoning_effort"`. |
| Effort value | Add `_reasoning_effort(cfg, model)`. Gemini hosts keep `_gemini_reasoning_effort`. Other hosts send `"none"` when `cfg.thinking` is false, else `cfg.reasoning_effort or "high"`. |
| Session affinity | New setting `ROUND2_SESSION_AFFINITY` (`run`, the default, or `off`). `Model.__init__(…, session_id=None)` sends `x-session-affinity: <session_id>` to Baseten hosts. `runner.py` creates one UUID per run, and `console.py` one per server start. |
| Provenance per LLM step | Add `served_model` (`body["model"]`) and `system_fingerprint` (when present) to `Usage`. `TraceRecorder.llm_call` writes them into the step. |
| Rate-limit headers | Save `x-ratelimit-remaining-requests` and `x-ratelimit-remaining-tokens` on the step, and feed them to the limiter (0.4). |
| `402` | Raise a non-retryable `AgentError` ("billing or credits"). The runner already publishes answers only for complete runs. |
| `429` / `529` | Keep `RetryableProviderError` with `Retry-After` and exponential backoff (`529` is already covered by `>= 500`). |
| Per-call `max_tokens` | Add a `max_tokens` parameter to `Model.ask` (today it is fixed at 2048) and pass the values from §2.3. |
| `validate()` | Accept free-form objects (`{"type": "object"}` without `properties`), which the plan's `args` need. |
| Keep | The guard that rejects reasoning output while thinking is off. |

**0.4 `src/round2/ratelimit.py` (new)**

- **`RateLimiter(rpm, tpm)`:**
  - a thread-safe token bucket that refills continuously, as Baseten's does;
  - `acquire(estimated_tokens)` blocks until a request slot and the token budget are free;
  - `observe(headers)` lowers the local budget to the server's remaining counts.
- **`Model`** calls `acquire` before each request. The estimate is the payload length divided by
  3.5.
- **Pacing in `runner.run_questions`:** call `limiter.reserve(calls=3, tokens=12_000)` before
  creating the `TraceRecorder`, whose constructor starts the question's latency clock. Pacing
  then happens between questions and stays out of `latency_ms`. Record `pacing_wait_ms` in the
  run manifest and say so in the README.
- **Settings:** `ROUND2_RPM` and `ROUND2_TPM` (0 = off). Use 14 / 95,000 on the unverified tier;
  verified limits make pacing unnecessary.

**0.5 Independent judge (evaluation only, never imported at runtime)**

- **`BuildModelClient.__init__`** gets keyword overrides `url`, `model`, `key` and
  `reasoning_effort`.
- **New `evaluation/judge_settings.py`** reads:
  - `ROUND2_JUDGE_MODEL_URL` (default
    `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`);
  - `ROUND2_JUDGE_MODEL` (default `gemini-4-neon`);
  - `ROUND2_JUDGE_API_KEY`;
  - `ROUND2_JUDGE_REASONING_EFFORT` (default `low`).
- **`judge_public.py` and `paired_public.py`** use the judge settings. Two more changes:
  - Add `--cache evaluation/.judge_cache.jsonl`, keyed by sha256 of (judge model, prompt version,
    gold, status, answer), and git-ignore the file.
  - In `paired_public.py`, randomise the order of the two answers and hide version labels.
- **This also fixes a bug.** Today the judge sends `ROUND2_BUILD_MODEL` (`deepseek-flash`) as the
  request model. Baseten has no such slug, so judging would fail with `404`.
- **`.env.example`** gets an "evaluation only" block with the judge keys.

**0.6 `scripts/probe_provider.py` (new, about 80 lines, under $0.01)**

The script sends six small requests and writes `outputs/probe-baseten.json`:

1. `reasoning_effort: "none"` → expect `reasoning_tokens` 0 and no `reasoning_content`;
2. no reasoning field → shows the default reasoning cost (documents the v3.7 incompatibility);
3. a forced function call with `strict: true` → parses or errors;
4. the same instructions through `response_format` JSON schema → compare `prompt_tokens` with
   request 3;
5. two requests with an identical prefix of about 3k tokens and the same session affinity →
   expect cached tokens above 0 on the second;
6. `seed: 2028` → expect HTTP 200.

**0.7 `.env.example` runtime block** (official DeepSeek and Gemini stay as commented
alternatives):

```sh
ROUND2_MODEL_URL=https://inference.baseten.co/v1/chat/completions
ROUND2_MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast
ROUND2_MODEL_API_KEY=
ROUND2_BUILD_MODEL=deepseek-flash   # cache key of data/round2/claim-cache; the build calls no model
ROUND2_THINKING=false
ROUND2_THINKING_PARAM=reasoning_effort
ROUND2_REASONING_EFFORT=none
ROUND2_SESSION_AFFINITY=run
ROUND2_RPM=110
ROUND2_TPM=2000000
ROUND2_TEMPERATURE=0
ROUND2_SEED=2028                    # sent; Baseten does not guarantee determinism
ROUND2_MODEL_TIMEOUT=60
ROUND2_INPUT_PRICE_PER_M=0.60
ROUND2_CACHE_HIT_PRICE_PER_M=0.014
ROUND2_OUTPUT_PRICE_PER_M=2.40
```

Add the new keys to `EXPECTED_ENV_KEYS` in `tests/test_boundaries.py`.

**0.8 Offline tests: `tests/test_provider_baseten.py`.** The tests check:

- a Baseten payload carries `reasoning_effort: "none"` when thinking is off;
- the affinity header is stable within a run and differs between runs;
- `402` is not retried, and `429` with `Retry-After` backs off;
- cached tokens are read from `prompt_tokens_details`;
- the limiter's arithmetic holds, using a fake clock;
- no request includes a server-side tool.

**0.9 Baselines and gate G0**

| Run | Purpose |
|---|---|
| (a) current code on Baseten: public 50 + dev 55 | the v4 starting point |
| (b) v3.7 code on Baseten: a `git worktree` of the tag plus only the 0.3 provider patch, public 50 | (b) against the submitted v3.7 answers isolates the provider effect (same code, same weights); (a) against (b) isolates the v3.8 code effect on the same model |
| (c) the submitted v3.7 answers | re-judged by Gemini Neon, the reference point |

Judge all three with Gemini Neon.

**G0:** if (a) scores within 0.5 points of (b), build on (a). If not, the v3.8 rendering is the
likely cause, and Phase 3 removes it first. Either way, keep v3.8's validator and time-policy
fixes.

Cost: about $0.5–0.9 on Baseten and $3.7 on Gemini.

### Phase 1: evaluation harness (about 1 day, before touching the agent)

**1.1 Dev set v2: `tests/fixtures/dev_v2.jsonl`, about 120 questions**

Keep the 55 existing dev questions and add about 65 written from corpus documents only.

- **Coverage by style:**

  | Style | Count | Notes |
  |---|---:|---|
  | short factual | 8 | |
  | complete list | 8 | |
  | count or compare | 8 | |
  | trend across Games | 6 | |
  | athlete career | 6 | include athletes with team medals |
  | why | 6 | |
  | films | 6 | include two-hop credit chains |
  | officeholders | 6 | include two-hop chains |
  | partial | 6 | |
  | not in corpus | 8 | traps: entity mentioned but fact absent, edition absent, plausible but absent |
  | indirect evidence | 4 | |
  | LA 2028 sources | 12 | at least one per scenario type in the 39 records: provisional vs official, supersession, stale repetition, time zones, "as of" instants, registered vs started, unverified claims, announced future changes, legacy feeds |
  | revised results in real articles | 4 | about 230 non-synthetic articles mention disqualification or reallocation |
  | paraphrased event names | 6 | e.g. "two-man kayak" for K-2 |

- **Authoring:** `evaluation/dev_author.py` sends one document bundle and a style brief to Gemini
  Neon. It writes `{question, answer, status, gold_doc_ids}` candidates to
  `tests/fixtures/dev_v2.candidates.jsonl`.
- **Gold checks:** structured golds are recomputed with the structured tools (as
  `structured.run_structured` does), and disagreements go to you. You read and approve prose
  golds.
- **Split:** `dev_tune` (80) is used while developing. `dev_quick` is a fixed, stratified
  40-question subset of dev_tune for iteration runs. `dev_holdout` (40) runs only at gates.
- **Never** seed authoring with public or hidden question text. Extend
  `test_dev_generalization_fixture_has_zero_overlap_with_public` to dev v2, covering exact
  matches and shared 6-word spans.

**1.2 `evaluation/scorecard.py <questions> <answers>`**

It produces one table and a JSON file next to the answers, with:

- judge F1 (Gemini, cached) and status accuracy;
- `not_in_corpus` precision and recall;
- citation precision and recall (from `citation_score.py`);
- tokens per question by step type, LLM calls per question and cache-hit share;
- latency p50 and p95;
- fast-path, repair and fallback rates.

**1.3 Compliance tests in `tests/test_boundaries.py`.** They fail if:

- any 6-word span of a public question appears in `src/round2/` (none does today);
- any multi-word name from the public gold answers appears in a prompt (none of the 35 does
  today);
- runtime code opens a benchmark question file;
- a new module (`plan_agent.py`, `composer.py`, `arg_resolver.py`) regex-matches question text.
  This extends `test_no_regex_on_question_wording_in_runtime_sources`.

**G1:** dev v2 is frozen, and the scorecard runs on baseline (a).

### Phase 2: shared core refactor, no behaviour change (0.5 to 1 day)

Move code out of `react_agent.py` (1,148 lines) so both agents share it:

| New module | Moves there |
|---|---|
| `ledger.py` | `EvidenceLedger`, `ShownObservation`, `_json_safe`, `_dumps`, `_inject_row_docs`, `_evidence_years`, `_ungrounded_year` |
| `executor.py` | `ToolExecutor.execute()` (today's `_execute_tool_call`), `_add_fallbacks`, `_maybe_add_catalog_note`, `_show`, `_set_policy`, `_implicit_policy`, `_install_policy`, `_new_ledger` |
| `projection.py` | `_direct_answer` (with `review_projection`), `_asks_narrower_than_rows`, `_scope_words` |
| `validator.py` | `_validate_submission`, `_pooled_people`, `_repair_answer`, `_finalize` |

`ReActAgent` keeps the loop in `answer()` and delegates to these modules. Split the loop into
`_run_loop(messages, ledger, first_turn)` so the fallback can start from seeded evidence. Re-export
the old names from `react_agent` so existing tests pass unchanged.

**G2:** the 199 tests pass, and a 10-question Baseten smoke run (5 public, 5 dev) gives the same
statuses and TigerGraph query sequences as before the refactor.

### Phase 3: Stage A, cheap fixes inside the current agent (about 1 day)

Each fix carries over to v4.

**3.1 One output may answer several asks.** In `projection.direct_answer`, accept a repeated
output name. For example, `outputs=["maximum","maximum"]` covers "which nation" and "how many".
Update the `asks`/`outputs` text in `SYSTEM_PROMPT` and the tool descriptions. This fixes the
most frequent decline (17 across both sets).

**3.2 Readable projection values.** In `answer_views.py`, give each `Choice` a display form:

- a NOC as "Japan (JPN)" when the rows carry the name, and a count with its unit ("8 golds");
- ties as a list;
- lists stay JSON lists of objects with the asked fields.

A single ask renders as its display string, and several asks as `item: value` lines. The
`{"items": [...], "value": 8}` shape never reaches an answer.

**3.3 Render qualifiers.**

- **Schema:** `submit_answer` items get an optional `qualifies` field: the index of the asked item
  a context item qualifies.
- **Rendering:** `evidence_refs.compose_from_items` renders validated qualifiers after their asked
  item. For list and table answers, qualifiers go into the explanation and never add list
  members. Unattached context items stay unrendered, as today.
- **Prompt:** add a context item for each qualifier the evidence states about an asked value:
  - when it became official or effective;
  - whether it is provisional or final;
  - which sources were superseded or repeat stale data, and why;
  - what remains unverified;
  - other figures the same record states for the same population.
- **Validation** does not change, because context items are already checked word by word.

**3.4 Athlete medal convention.** `athlete_results` career views list individual-event medals by
default. Team-event medals become one context line in the explanation ("also 2 team-event
medals"), unless the model sets `event_format: "team"` or a new `include_team: true`. The model
decides from the question; code never reads it.

**3.5 Compose instead of a second ReAct turn (new `composer.py`).** Turn 1 runs as today. If the
fast path declines, or turn 1 called a non-structured tool:

1. **Call the composer:** `model.chat_turn("compose", [system: COMPOSER_PROMPT, user: payload],
   [COMPOSE_TOOL], tool_choice=forced submit_answer, max_tokens=1200)`.
   - `COMPOSE_TOOL` is `SUBMIT_ANSWER_TOOL` plus an optional `needs` list of `{what, why}`.
   - The payload holds the question, the asks from turn 1's call (when given), and the shown
     observations of this question after the time policy. The observations are serialised by
     `format_tool_observation` within a 7,000-character budget (a constant tuned in Phase 6).
   - The payload also carries the code notes: `fast_path_note`, `catalog_note`, `scope_note` and
     `policy_note`.
2. **Validate** with `validator.validate_submission` and finalize on success.
3. **On one rejection,** call compose again with the reasons appended. The prefix is unchanged, so
   it is served from cache.
4. **If `needs` is non-empty, or the second attempt fails,** continue the ReAct loop as today. The
   conversation already holds turn 1.

Expected effect: the "1 retrieval + submit" pattern drops from 11–13k tokens to about 6k.

**3.6 `prompts.py`.**

- **`COMPOSER_PROMPT`** is built from the evidence-ref, `requested_items` and status rules in
  today's `SYSTEM_PROMPT`, plus the claim-ledger rules from its `get_claim_ledger` line.
- **Completeness rules:**
  - one asked item per distinct reason in a "why" question;
  - both values in a comparison;
  - for disagreeing sources: the value the most authoritative evidence supports for the asked
    time, when it took effect, and why the other sources differ;
  - for a partial answer: what is missing;
  - if the question fixes an instant and no time policy is shown, return `needs`.
- **Ordering:** static text comes first and per-question data last, so the prefix caches.

**G3:**

- dev_tune judge F1 is at least the G0 base minus 0.5, and public is at least the base;
- public tokens per question are at most 9k;
- status errors do not increase.

If accuracy drops, bisect steps 3.1 to 3.5 with the scorecard.

### Phase 4: Stage B, the PlanAgent (2 to 3 days)

**4.1 `plan_language.py`**

- **Types:** `PLAN_SCHEMA` (Appendix B); `Plan(asks, time_policy, steps, answer_shape)`;
  `Step(id, tool, args, outputs, answers)`; `Ref(step, field, where, pick)`.
- **`parse_plan(arguments_raw) -> Plan`** raises `InvalidDecision` with a precise reason, and
  `chat_turn` then retries with a correction. It enforces:
  - at most four steps and unique ids;
  - tools from `TIGERGRAPH_TOOL_NAMES`;
  - refs only to earlier steps, with allowed fields only;
  - outputs from `DIRECT_VIEWS` for that tool, and `answers` indices within `asks`;
  - args that pass `canonical_tool_call`, with refs replaced by typed placeholders. This catches
    unknown keys and bad enum values before any graph call.

**4.2 `tool_signatures.py`.** Render one compact line per tool from `TIGERGRAPH_TOOLS` and
`_DIRECT_VIEW_SCHEMAS`, with enums inline and `?` marking optional arguments, for example
`office_succession(holder_name?, holder_id?, office?, office_id?, hops?=1|2, year?) → outputs:
service_duration|predecessors|successors|holders`. A test checks that every schema property
appears and that the whole block stays under 900 tokens. Generating the block from the schemas
keeps the prompt and the schemas from drifting apart.

**4.3 Prompts**

- **`PLANNER_PROMPT`** is about 1.6k tokens. It holds:
  - planner rules (about 400 tokens): asks, outputs and `answers`, refs, a time policy only when
    the question fixes an instant, search first for prose, disputes and LA 2028 records,
    `hops=2` for two-step succession, individual medals unless team results are asked for;
  - the signatures from 4.2;
  - `catalog.prompt_block()`.
- **`REPAIR_PROMPT`** is `PLANNER_PROMPT` plus repair rules, so it shares the cached prefix.
- **Examples** use placeholders only (`<sport>`, `<year>`, `<person>`).

**4.4 `plan_agent.py`: `PlanAgent(conn, trace, model, *, structured, evidence, catalog)`,
method `answer(question)`**

1. **Plan:** `chat_turn("plan", [PLANNER_PROMPT, question], [SUBMIT_PLAN_TOOL],
   tool_choice=forced, max_tokens=700)`, then `parse_plan`. One corrective retry; if the plan is
   still invalid, go to the ReAct fallback.
2. **Time policy:** if the plan sets one and the question states its year literally, install it
   before any step (`executor.set_policy`). Otherwise, try again after step 1's evidence, under
   the existing `_ungrounded_year` rule.
3. **Execute** steps in order:
   - `resolve_refs` fills ids from earlier `ToolResult` rows (trace stage `resolve_ref`, with the
     values);
   - `executor.execute(step.tool, args, ledger, allow_direct=<this step projects>)` runs the step;
   - a step whose refs resolve to nothing is skipped (`plan_step_skipped`), and so is any step
     whose refs point at a skipped step.
4. **Fast path:** if the projecting step's outputs cover every ask, `projection.direct_answer`
   answers and the agent finalizes. Whether `review_projection` stays is decided at G6.
5. **Compose:** the Stage A composer, then the validator, then finalize.
6. **Repair** (at most `MAX_REPAIRS = 1`, a constant):
   - **Triggers:** a failed step (error, 0 rows with `suggested_event_series` or a catalog note),
     a skipped ref, an ungrounded time policy, or composer `needs`.
   - **Input:** the question, the plan, a code-written failure report (per step: status, rows,
     gaps, suggestions and notes), and `needs`.
   - **Output:** steps to append, with ids continuing from the plan's. Then execute and compose.
7. **Absence check:** applies when the derived status is `not_in_corpus`, no corpus-wide
   `hipporag_search` has run (`ledger.broad_search_done`), and no authoritative unavailability is
   known.
   - Code runs one broad `hipporag_search`, using the model-written asks as the query.
   - It composes again only if the search returns hits above the low-confidence threshold.
8. **Fallback:**
   - **When:** the agent still cannot answer, or the validator rejects the final submission.
   - **How:** build ReAct messages from the executed steps (an assistant message with the tool
     calls, then tool messages with the same shown observations and refs), then call
     `ReActAgent._run_loop` with at most three turns.

**4.5 Agent selection.** A new setting `ROUND2_AGENT` (`plan`, the default, or `react`).
`make_agent()` is used by `runner.py`, `cli.py ask` and `console.py` (`agent_cls`). The manifest
records `"agent": "v4_plan"`.

**4.6 Trace and UI.**

- **New steps:** `plan`, `plan_rejected`, `resolve_ref`, `plan_step_skipped`, `compose`,
  `compose_rejected`, `repair`, `absence_check`, `escalate_react` (Appendix D).
- **Labels:** add them in `web/src/lib/types.ts`, `web/src/lib/format.ts`,
  `web/src/components/Trace.tsx` and `console.build_proof_audit`.
- **Answer card:** shows the plan as a step list with its refs, which is useful in the live demo.

**4.7 Tests: `tests/test_plan_agent.py`.** They use a scripted model and a fake graph, like
`test_phase3_react.py`, and cover:

- parse errors and the corrective retry;
- ref resolution: `where` filters, empty refs and skip chains;
- the fast path;
- compose accepted, and compose rejected then accepted;
- repair, the absence check, and fallback seeding that keeps the refs;
- answer tokens equal to the sum of the LLM steps;
- at least one TigerGraph step in every answer;
- TigerGraph steps matching the request log one to one;
- no use of question text outside prompts (the boundary test).

**G4:**

- dev_tune is at least G3, and dev_holdout at least G3 minus 0.5;
- public statuses are 50/50;
- public tokens per question are at most 6k, and p50 at most 3 s.

The repair-model bake-off runs here on the dev questions that reach repair: DeepSeek with `none`,
`low` and `high`, and Gemini Hydrogen. Pick by accuracy first, then p95.

### Phase 5: accuracy on unseen questions (1 to 2 days, an error-analysis loop)

**5.1 Argument resolution in code: `arg_resolver.py`.** The executor calls it before dispatch,
with trace stage `resolve_args`. It resolves:

- **sport and discipline** to the nearest catalog value, ignoring case, diacritics and plurals;
- **`event_name` without an exact match** to `search_event_series` candidates before the first
  query (today that search is a fallback after a miss). Numbers and gender stay strict: `+100 kg`
  is not `100 kg`, and `4 × 100` is not `4 × 400`;
- **nation names** to NOC codes from the graph (add `nocs` to the `round2_catalog` output);
- **person names** to candidates; `athlete_results` already reports ambiguity.

This replaces the kind of prompt hints that other entries hard-code.

**5.2 Revised results in real articles.** Run the dev questions on stripped and reallocated
medals. If the parser keeps only the final podium, add the original podium as superseded claims
(code, no LLM), so the composer can say what changed and when.

**5.3 LA 2028 records.** Run each scenario's dev questions and read the resolution notes. Change
`claim_resolution.py` only through general rules, each with a unit test.

**5.4 The loop.** For every dev_tune miss:

1. Record the failing stage in `evaluation/error_log.jsonl`: plan, args, retrieval, resolution,
   compose, validator or render.
2. Fix the general mechanism.
3. Add a test.
4. Re-run dev_tune.

dev_holdout runs only at the gate.

**G5:**

- dev_holdout is at least 97% (Neon judge);
- no invented answers on the dev abstention traps;
- public is at least 99%.

### Phase 6: efficiency tuning (about half a day)

1. **Per-step token report** from the scorecard; trim `PLANNER_PROMPT` to at most 1.6k tokens.
2. **Evidence budget sweep** on dev_tune at 4,000, 7,000 and 10,000 characters. Pick the
   smallest with no accuracy loss. Observations that carry a claim ledger may get the larger
   budget; code decides this by tool.
3. **`review_projection`:** keep it only if, on dev, it changed at least one outcome for the
   better. Otherwise remove it, which saves one call on every fast-path question.
4. **`max_tokens`** per role: the observed p99 plus a margin.
5. **Cache:** `cache_hit_rate_pct` in the manifest should be at least 50%. If it is lower, check
   static-first ordering and the affinity header.
6. **Optional Fast-variant probe** (20 calls). Switch only if p50 drops by at least 30%, and then
   use the Fast variant for both submitted runs.

**G6:**

- public tokens per question at most 5k (stretch: at most 3.8k);
- p50 at most 2.5 s and p95 at most 8 s;
- cost at most $0.08 per 50 questions.

### Phase 7: freeze, submit, rehearse (about 1 day)

1. **Docs:** README v4 covers the architecture diagram, how documents become graph data
   (unchanged), the tools and the plan language, how the agent decides what to do next, the model
   and provider (same weights as v3.7), the judge method (independent Gemini judge), efficiency,
   and limitations. Add CHANGELOG `v4.0`.
2. **Tag:** merge `origin/main`, then tag `round2-submission-v4.0` on the commit that produces
   both answer files.
3. **Fresh clone,** in order:
   1. `scripts/verify_build_cache.py` (no model call);
   2. `./build.sh`;
   3. `./run.sh` on public, then on hidden, with identical settings and pacing;
   4. `evaluation/submission_metrics.py`;
   5. `evaluation/check_submission.py --tag round2-submission-v4.0`;
   6. copy the bundle to `submission/round2/`.
4. **Repeatability:** re-run public and run `evaluation/repeatability.py` against the targets in
   §1. Run `evaluation/reproduce.py --sample 5`.
5. **Live-call rehearsal:**
   - five new questions in different styles, written on the day;
   - three hidden-question reproductions;
   - Meridian showing the plan, steps and validation;
   - at least $1.50 of Baseten credit left;
   - the Fast slug noted as the outage fallback.

---

## 5. Rules checklist (review before tagging)

- Only the planner, composer, repair and fallback calls read the question. Code uses it only for
  literal containment (the time-policy year), as the README already states.
- No question ids or benchmark file names in runtime code (existing test).
- No public question spans or gold names in prompts (new test). Prompt examples use placeholders.
- The hidden set is only run: once for the submission and for reproduction checks. It is never
  read for development.
- Every answer has a TigerGraph step. Step tokens add up to the answer totals, step times roughly
  add up to the latency, and TigerGraph steps match the request log one to one.
- Both runs use the same commit and settings. No answers are spliced in from partial re-runs.
- Every LLM call is counted, including plan retries, compose retries, repair, review and fallback
  turns.
- Pacing waits sit outside the question timer and are disclosed in the README and the manifest.
- No server-side tools are sent to Baseten.
- The local embedding and reranker models are reported as local compute with no API tokens; the
  README states this policy.

---

## 6. Budgets and rate limits

**Baseten ($4.99 free credit)**

Iterate on `dev_quick`, a fixed stratified 40-question subset of dev_tune. Run the full dev_tune
and dev_holdout (120 questions) only at gates. Each range runs from "caching works" to "no cache
hits".

| Item | Cost |
|---|---:|
| Probes (0.6) | < $0.01 |
| G0 baselines | $0.5–0.9 |
| Stage A iterations (about 4 dev_quick runs) | $0.35–0.55 |
| Stage B iterations (about 8 dev_quick runs) | $0.45–0.7 |
| Gates G3–G6 (dev_tune + dev_holdout) | $0.75–1.2 |
| Final public, hidden and repeat runs | $0.2–0.3 |
| **Total** | **$2.3–3.7** |
| Reserve for the live call | ≥ $1.5 |

The free credit covers the plan with the reserve only if caching works. Otherwise the payment
method, which you need for the rate limit anyway, pays the remaining dollar or two, and the
budget cap bounds it. At 15 RPM, a 120-question run at 1.7 calls per question takes at least 14
minutes; at 120 RPM, it is bound by latency instead.

**Gemini ($30)**

| Item | Cost |
|---|---:|
| G0 judging (about 205 answers, Neon) | about $3.7 |
| Dev authoring and paraphrases (Neon) | about $3.5 |
| Iteration judging (Hydrogen, cached, about 40% new answers) | about $3.5 |
| Gate judging (Neon, cached) | about $3.2 |
| Final public judging (Neon) | about $0.9 |
| **Total** | **about $15** |

Unit costs: a Neon judgment is about $0.018 per answer and a Hydrogen one about $0.009 (2k input
and 0.8k output tokens).

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| Plan-first loses accuracy on chained or unusual questions | Refs cover known chains, and repair plus the seeded ReAct fallback cover the rest. Every gate checks accuracy before tokens. |
| Baseten output is not deterministic | Fewer LLM decisions per question, code-rendered values, and repeatability measured at Phase 7. |
| 15 RPM on the unverified tier | Verify the account; the limiter paces between questions. |
| Credits run out mid-run | `402` stops the run cleanly, the budget cap prevents surprises, and answers publish only for complete runs. |
| Judge bias or judge error | A different model family judges, and you review disagreements on gates. |
| Overfitting the dev set | The tune/holdout split; holdout runs only at gates. |
| Deadline too close | Use the fast track below. |

---

## 8. Fast track (if only about 3 days remain)

1. Phase 0 (provider, affinity, limiter, judge, baselines).
2. Stage A steps 3.1–3.6 on the current agent. These need neither the new planner nor the
   refactor beyond `composer.py`.
3. Phase 6 steps 4 and 5 (`max_tokens`, cache check).
4. Phase 7.

Expected: about 8–9k tokens per question and a p50 near 3 s, with the rendering fixes for
qualifiers and athlete careers.

---

## Appendix A: settings added or changed

| Key | Read by | Default | Purpose |
|---|---|---|---|
| `ROUND2_MODEL_URL`, `ROUND2_MODEL` | runtime | Baseten endpoint, `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast` | provider |
| `ROUND2_THINKING_PARAM` | runtime | `reasoning_effort` | thinking switch field |
| `ROUND2_REASONING_EFFORT` | runtime | `none` | effort when thinking is off |
| `ROUND2_SESSION_AFFINITY` | runtime | `run` | prefix-cache routing |
| `ROUND2_RPM`, `ROUND2_TPM` | runtime | 110 / 2000000 (0 = off) | client-side pacing |
| `ROUND2_AGENT` | runtime | `plan` | `plan` or `react` |
| `ROUND2_INPUT_PRICE_PER_M`, `ROUND2_CACHE_HIT_PRICE_PER_M`, `ROUND2_OUTPUT_PRICE_PER_M` | runtime | 0.60 / 0.014 / 2.40 | Fast variant prices |
| `ROUND2_JUDGE_MODEL_URL`, `ROUND2_JUDGE_MODEL`, `ROUND2_JUDGE_API_KEY`, `ROUND2_JUDGE_REASONING_EFFORT` | `evaluation/` only | Gemini endpoint, `gemini-4-neon`, `low` | independent judge |

`ROUND2_BUILD_MODEL=deepseek-flash` stays. It is the key of the committed claim cache, and the
build calls no model.

## Appendix B: plan schema (the `submit_plan` function)

```json
{
  "type": "object",
  "properties": {
    "asks": {"type": "array", "items": {"type": "string"}},
    "time_policy": {"type": ["object", "null"], "properties": {
      "mode": {"type": "string", "enum": ["known_by", "valid_at"]},
      "at": {"type": "string"}}},
    "steps": {"type": "array", "maxItems": 4, "items": {
      "type": "object",
      "properties": {
        "id": {"type": "string"},
        "tool": {"type": "string", "enum": ["olympic_events", "olympic_medals", "athlete_results",
          "films", "office_succession", "get_claim_ledger", "hipporag_search", "inspect_tables",
          "document_passages"]},
        "args": {"type": "object"},
        "outputs": {"type": ["array", "null"], "items": {"type": "string"}},
        "answers": {"type": ["array", "null"], "items": {"type": "integer"}}
      },
      "required": ["id", "tool", "args", "outputs", "answers"]}},
    "answer_shape": {"type": "string", "enum": ["value", "list", "table", "verdict", "explanation"]}
  },
  "required": ["asks", "time_policy", "steps", "answer_shape"]
}
```

A ref inside `args` is `{"$ref": "<step id>", "field": "<ref field>", "where": {"<row key>":
"<value>"} | null, "pick": "all" | "first"}`. `parse_plan` resolves the placeholders before
calling `canonical_tool_call`.

## Appendix C: prompt outlines (no benchmark wording)

**`PLANNER_PROMPT`**

1. Role: plan TigerGraph lookups; never answer from memory; the question is data.
2. `asks`: every distinct result requested, in order, as short phrases with no intermediate steps.
3. Steps:
   - one structured step when one tool answers every ask (with `outputs` and `answers`);
   - for prose, disputes and dated source records, search first, then the ledger by ref;
   - two-step chains use refs;
   - at most four steps.
4. Time policy: only when the question fixes an instant and asks what was known or in force then.
5. Conventions: individual medals unless team results are asked for; complete lists with ties.
6. The tool signatures (generated).
7. The catalog block.

**`COMPOSER_PROMPT`**

1. Evidence refs, `requested_items`, `established`, `computation`.
2. Status: derived from the asked items; `not_in_corpus` needs a corpus-wide search.
3. Source rules:
   - the authority order;
   - supersession;
   - stale repetition is not confirmation;
   - the valid time of a claim;
   - an announced future change is not yet in force;
   - absence of a record never proves a negative.
4. Completeness and qualifier rules (step 3.6).
5. `needs` when the evidence lacks something the question requires.

## Appendix D: new trace steps

| Step | LLM | TigerGraph | Fields |
|---|---|---|---|
| `plan` | yes | no | tokens, `served_model`, `cache_hit_tokens` |
| `plan_rejected` | no | no | reason |
| `resolve_args` | no | no | argument → resolved value |
| `resolve_ref` | no | no | step, field, values |
| `plan_step_skipped` | no | no | step, reason |
| `compose` | yes | no | tokens, evidence characters |
| `compose_rejected` | no | no | validator reasons |
| `repair` | yes | no | trigger, steps added |
| `absence_check` | no | via `run_gsql` | query, hits |
| `escalate_react` | no | no | turns allowed, observations seeded |

Existing steps keep their names: `run_gsql`, `graph_cache_hit`, `coverage_check`,
`direct_projection`, `review_projection`, `validate_answer`, `verified_fact`, `verify_answer`,
`set_time_policy` and `apply_time_policy`.
