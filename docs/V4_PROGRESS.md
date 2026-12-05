# v4 progress log

Each phase appends a section. The plan is `ROUND2_V4_PLAN.md`.

## Phase 0: provider, rate limiter, independent judge, baselines

Status: **done (4 Dec 2026).** G0 decision: build on the current code, but Phase 3's rendering
and status fixes come first (see "G0 baselines").

### Branch and commits (`v4`)

| Commit | What |
|---|---|
| `b4dfdc0` | Add v4 implementation plan |
| `8b79244` | Merge `origin/main` (`6ce049f`, README only). v4 keeps its README; the v3.7 live-reproduction notes return in the Phase 7 README. |
| `da6ad48` | Plan: runtime slug is the Fast variant |
| `9182231` | Model client: Baseten reasoning switch, session affinity, provenance, rate limiter, 402 handling |
| `7bc298a` | Evaluation: independent Gemini judge with verdict cache |
| `53e4462` | `scripts/probe_provider.py` |

The old `.env.example` edit and `evaluation/compare_subset.py` are kept in `git stash`
(`stash@{0}`, "pre-v4").

### What changed

- **`src/round2/model.py`**
  - The `auto` thinking switch maps `inference.baseten.co` to `reasoning_effort`, and thinking
    off sends `"none"`. Gemini behaviour is unchanged.
  - One `_post()` path records usage, provenance and rate-limit headers on every response, failed
    attempts included.
  - HTTP 402 raises a non-retried billing error.
  - `Model.ask(max_tokens=…)` is new; the default values are unchanged.
  - `validate()` accepts free-form objects.
  - `BuildModelClient.usage` counts tokens behind a lock.
  - Request payloads are byte-identical to before.
- **`src/round2/ratelimit.py`** (new): continuously refilled RPM and TPM buckets, plus
  `observe()` for the `x-ratelimit-*` headers.
- **Trace and runner** (`trace.py`, `runner.py`, `console.py`)
  - LLM steps carry `served_model`, `system_fingerprint` and `ratelimit`.
  - A limiter wait inside a question is a `rate_limit_wait` stage.
  - Pacing between questions runs before `TraceRecorder` is created, so it stays out of
    `latency_ms`.
  - The manifest adds `session_affinity`, `session_id`, `rate_limits`, `served_models`,
    `pacing_wait_ms` and `rate_limit_wait_ms`.
  - One affinity UUID per run, per console server start and per `ask`.
- **Evaluation** (`evaluation/judge_settings.py`, `judge_public.py`, `paired_public.py`)
  - The judge reads the `ROUND2_JUDGE_*` keys (Gemini 4 Neon by default) and never the runtime
    model or `ROUND2_BUILD_MODEL`. The old behaviour would have sent `deepseek-flash` to Baseten
    and got a 404.
  - Verdicts are cached in `evaluation/.judge_cache.jsonl` (git-ignored), and `judge_usage`
    includes the cost.
  - Paired judging randomises the answer order per qid.
  - `METHOD` now names the independent judge.
- **`.env.example`**: Baseten Fast block with `reasoning_effort: none`, affinity `run`,
  `ROUND2_RPM=110` / `ROUND2_TPM=2000000`, Fast prices 0.60 / 0.014 / 2.40, and the evaluation-only
  judge block.
- **`.env`** (not in git): `ROUND2_SESSION_AFFINITY`, `ROUND2_RPM` and `ROUND2_TPM` appended.
- **Tests:** 199 → 238, all passing. `scripts/verify_build_cache.py` prints OK, so the claim-cache
  key is unchanged.

### Probe results (`outputs/probe-baseten.json`, 4 Dec 2026, $0.004)

| Check | Result |
|---|---|
| `reasoning_effort: "none"` | 0 reasoning tokens, no `reasoning_content` |
| No reasoning field | reasoning on (16 reasoning tokens, `reasoning_content` present). The v3.7 tag would trip its own guard on Baseten. |
| Forced function call, `strict: true` | HTTP 200; arguments parse |
| `response_format` JSON schema | HTTP 200; parses. **84 prompt tokens against 304** for the same schema sent as a tool definition. |
| Prompt caching, 2,896-token prefix, same affinity, Fast | 0 cached on the second request |
| `seed: 2028` | accepted |
| Rate limits (Fast) | 120 RPM / 2,097,154 TPM |
| `served_model` | `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast` |

**Follow-up cache test (about $0.03).** Each session sent repeated requests with one affinity UUID.

| Slug | Prefix | Cached tokens on later requests |
|---|---|---|
| Fast | 4,432 tokens | 0 on all four |
| base | 4,432 tokens | 4,352 from the second on |
| Fast | 4,229 tokens | 4,096 from the second on |
| base | 4,229 tokens | 4,096 from the second on |

Caching works on Fast but not reliably. Measure it in every run (`cache_hit_rate_pct`).

**Fast against base,** 4.2k-token prompt with about 40 output tokens:

| | Fast | base |
|---|---|---|
| Median latency | 1.45 s | 1.64 s |
| Rate limits on this account | 120 RPM / 2.1M TPM | 15 RPM / 100K TPM |

Fast is the right choice for the rate limits alone.

### G0 baselines (public 50, all judged by Gemini 4 Neon with the same cached judge)

| Run | Code / provider | Judge F1 | Status | Fully correct | Citations P / R | Tokens/q | Calls/q | p50 / p95 | Cache hit | Cost |
|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|
| (a1) | v4 branch (v3.8 agent) / Baseten Fast | 89.89 | 48/50 | 39 | 0.943 / 0.988 | 17,855 | 2.92 | 2.67 / 5.12 s | 76.0% | $0.221 |
| (a2) | same, repeated | 92.36 | 47/50 | 38 | n/m | 18,744 | 3.02 | 2.89 / 5.34 s | 83.4% | $0.202 |
| (b) | v3.7 tag + reasoning fix / Baseten Fast | 94.80 | 48/50 | 45 | 0.927 / 0.924 | 13,223 | 2.14 | 1.81 / 4.53 s | 73.8% | $0.173 |
| (c) | submitted v3.7 / official DeepSeek | 99.18 | 50/50 | 47 | 0.970 / 0.957 | 14,727 | 2.26 | 3.74 / 11.78 s | 90.2% | $0.061 |

n/m: not measured.

The outputs are under `outputs/v4-p0/` (`a_public`, `a2_public`, `b_public`), each with
`answers.jsonl`, `judge.json` and `answers-run-*/run.json`. Every LLM step reports
`served_model` as the Fast slug, and pacing and limiter waits were 0. The v3.7 baseline worktree
is `outputs/v37-baseten`: tag `round2-submission-v3.7` plus a 3-line, never-committed patch that
sends `reasoning_effort: "none"` to Baseten.

**Reading the numbers**

- **The v3.8 code effect, (a) against (b): about −2.4 to −4.9 points.** It is systematic: the same
  questions lose points in both (a) runs and score 1.0 in (b).
  - Dropped qualifiers:
    - 041: the jury decision time and which scoreboard was provisional;
    - 044: "effective from the signed July 1 allocation";
    - 045: the 31 nations;
    - 050: that both witness estimates remain unverified.
  - 024, a "why" answer: two of three reasons missing. In a2 it was also marked `partial`.
  - 046: status `partial` where the key says `not_in_corpus`. Every asked item was "not
    established", yet the derived status was not `not_in_corpus`.
  - 019 (rendering): the successor and predecessor items are mislabelled.
  - 015 (a1 only): the answer rendered as `4`, the count, instead of the medal list.
- **The provider effect, (b) against (c): about −4.4 points, mostly from single model choices.**
  - 001: the planner picked output `winners` instead of `repeat_winners`. This happened in a1 and
    b, not in a2 or c.
  - 030: `not_in_corpus` after a search, in b only.
  - The model is non-deterministic, even at temperature 0 with a seed.
- **Run-to-run noise is about 2.5 points on 50 questions** (a1 89.9 against a2 92.4). Decisions need
  two runs or the larger dev set.
- **Fast against official DeepSeek on the same v3.7 code:** p50 1.81 s against 3.74 s, and p95
  4.53 s against 11.78 s.
- **The v3.8 code costs more tokens:** 17.9–18.7k per question against 13.2k for v3.7 on the same
  provider. `review_projection` and extra turns account for it.

**G0 decision:** (a) is more than 0.5 points below (b), so by the plan's rule Phase 3 first removes
the v3.8 rendering and status regressions. Keep v3.8's validator and time-policy fixes, and keep
v4 on the current code.

**Spend in Phase 0:** Baseten about $0.64 (three public runs at $0.60 plus probes at $0.04).
Gemini judge $1.07.

### Deviations from the plan

- **Fast slug** instead of base (user decision): double price, 120 RPM.
- **`max_tokens`:** Phase 0 keeps today's values. The §2.3 values arrive with the new agent.
- **dev 55 baseline:** proposed to move to Phase 1, where dev v2 includes those 55 questions. This
  avoids paying for them twice.
- **Internal splits in `model.py`:** `_ask_payload` and `_chat_payload` now build payloads apart
  from the senders, so the limiter can estimate tokens first. Nothing outside `model.py` used the
  old signatures.

### Notes for later phases

- **Phase 3, in priority order:**
  1. Render validated qualifiers (041, 044, 045, 050).
  2. All asked items unavailable or unestablished must give `not_in_corpus` (046).
  3. Render one answer per ask with the right label (019), and never let a count replace the list
     an ask requests (015).
  4. "Why" answers need every reason (024).
- **`review_projection` passed a wrong output** (`winners` for a repeat-winner question, 001). An
  output-to-ask check in code, or a clearer output vocabulary, should catch it. This matters for
  Phases 3 and 4.
- **Gates:** run each gate twice or on dev v2, because public-50 noise is about 2.5 points.

- **Phase 4:** use `response_format` JSON schema for `submit_plan` instead of a tool definition.
  It sends fewer prompt tokens (84 against 304 for a small schema) and still parses.
- **Phase 6:** the Fast cache is unreliable, so cost estimates should not assume cache hits.
- **Judge:** `BuildModelClient.max_tokens` is fixed at 4096 (the plan says 1500). It is harmless.
  Judge requests are not paced by the runtime limiter and run at most 6 at a time.
- **Live call:** a second Baseten account with the same slug and settings. Check that account's
  Fast limits first, since a new account may start unverified.

## Phase 1: evaluation harness

Status: **done (G1).** I reviewed all 29 prose golds: code had already verified every quote, and every
`not_in_corpus` and partial gold was then checked against all 3,530 documents. One gold was wrong
(dev2-063, below). Three judgment calls are left for you (047, 054, 060).

### What was built

- **`evaluation/dev_author.py`**: `select` → `author` → `verify` → `finalize`.
  - **select:** 101 bundles across 13 styles, built from corpus documents only. Public gold
    documents are excluded as primary documents. The 39 LA 2028 records are hand-mapped into 12
    scenarios (`LA28_SCENARIOS`).
  - **author:** Gemini 4 Neon at medium effort.
  - **verify:** every fact needs a verbatim quote that code finds in the document. The question
    must share no exact text or 6-word span with any public or v3 dev question; near-duplicates
    are dropped; edition-absent traps are checked by title search.
  - **finalize:** deterministic picks and splits.
- **`evaluation/scorecard.py`**: judge F1, status confusion, `not_in_corpus` precision and
  recall, citation P/R, tokens by step type, calls, cache-hit share, latency, path rates, and
  breakdowns by category and split. `--compare` diffs two scorecards.
- **Compliance tests** in `tests/test_boundaries.py`:
  - no 6-word span of a public question and no multi-word public gold name in runtime sources
    (none found);
  - the dev fixtures must not overlap with public questions;
  - every runtime module is covered by the no-regex-on-question test.
- **Known overlaps, listed explicitly so any new one fails:**
  - 15 of the old 55 v3 dev questions share 6-word spans with public questions. dev-007 closely
    follows r2-pub-001. All 15 are in the tune split, never in holdout.
  - Two UI preset questions in `static/console.html` share spans too.
- **Tests:** 280, all passing.

### Dev v2 (`tests/fixtures/dev_v2*.jsonl`)

- **Contents:** 120 questions, the 55 from v3 dev plus 65 new.
  - 153 candidates were authored; 138 passed verification (all 15 rejects were span overlaps).
- **Splits:**
  - **tune:** 80 questions, the 55 old ones plus 25 new.
  - **holdout:** 40, all new, at least 2 per style. It runs only at gates.
  - **quick:** 41, a stratified subset of tune covering every category, for iteration runs.
- **dev2-063:** was `not_in_corpus`, but the 2004 men's 200 m article states Kenteris's suspension. It
  is now `partial`; the corpus states no penalty for Thanou.
- **Two golds fixed after cross-checking against the baseline run:**
  - **dev2-024:** scoped to 2018. The corpus also has Olsbu's 2022 medals, so the old gold list was
    incomplete.
  - **dev2-051:** the "absent edition" trap was wrong. The 2006 race exists as "Men's 50 kilometre
    freestyle" (32 nations), so it is now an answered near-miss question.

### Baseline on dev v2 (current v4 code, Baseten Fast)

`outputs/v4-p1/base_dev/` holds `answers.corrected.jsonl` (both fixed questions re-run),
`judge.corrected.json` and `scorecard.base.json`.

| | All 120 | tune 80 | holdout 40 |
|---|---:|---:|---:|
| Judge F1 | 91.68% | 93.7% | **87.5%** |
| Status correct | 111/120 | 96.2% | 85.0% |
| Tokens/q | 23,073 (p95 48,449) | 22,224 | 24,771 |

- **Other metrics (all 120):**
  - LLM calls/q 3.54, cache-hit share 78%;
  - latency p50 4.0 s, p95 13.8 s;
  - cost $0.61 for 120 questions;
  - `not_in_corpus` precision 0.88, recall 1.00.
- **The tune–holdout gap (95.0 against 87.5) is expected:** the old 55 were used during v3
  development. Holdout is the honest generalisation number.

### Holdout failure patterns, for Phases 3–5

These are general mechanisms, not per-question fixes.

| Pattern | Questions | Phase |
|---|---|---|
| Team members concatenated in infobox fields ("Marte OlsbuTiril Eckhoff…") are not linked to athletes, so team medals go missing | 027 | 5 (parser) |
| A "complete list of medallists" question answered with the gold medallists only | 009, 010 | 3/4 (output vocabulary, ask-to-output check) |
| Wrong podium position: listed the gold crew when the bronze crew was asked | 007 | 3/4 |
| No time-difference computation for h:mm:ss values; time format slip "1:45.01" | 016 | 3 |
| "Why" or revised-result answers missing reasons or details | 030, 033, 062 | 3 (completeness rules) |
| A fact stated only in body text or another article → wrong `not_in_corpus` | 005, 055 | 4 (absence check) / 5 |
| Two-hop office chain loses the second hop's dates | 042 | 4 (refs) |
| LA 2028 "as of" answers missing qualifiers (query opened 07:10, cleared 08:05) and a table-row value (Bouchardy's time) | 056, 061 | 3 |

### Spend so far (Phases 0 and 1)

- **Baseten:** about $1.27 (public baselines $0.60, probes $0.04, dev v2 baseline $0.62).
- **Gemini:** about $8.25 (judging $1.86, dev authoring $6.39). Authoring cost about 2× my
  estimate because Neon's medium-effort thinking produced 320k output tokens.

## v3.7 on the dev v2 holdout (the bar for v4)

Both runs are on Baseten Fast and judged by Gemini 4 Neon. Outputs: `outputs/v4-p1/v37_holdout/`.

| Holdout (40 new questions) | Judge F1 | Status correct |
|---|---:|---:|
| v3.7 code (tag plus the reasoning fix) | 82.9% | 37/40 |
| current v4 code | **87.5%** | 34/40 |

- **The two sets point opposite ways.** On public v3.7 leads (94.8 against 89.9–92.4), but on unseen
  questions the current code leads by 4.6 points. v3.8's validator and time-policy work helps on new
  questions; its rendering regressions cost points on public.
- **Phase 3 aims to keep both:** v3.8's validator, with v3.7's qualifiers and status behaviour.
- **Questions that moved by 0.2 or more:**

  | | v4 better | v3.7 better |
  |---|---|---|
  | Questions | dev2-021, 040, 042, 047 | dev2-030 |

## Phase 2: shared core refactor (no behaviour change)

Status: **done (G2 passed).**

- **The split:** `react_agent.py` went from 1,148 to 365 lines, with the moved code in four new
  modules:
  - `ledger.py`: `EvidenceLedger` and its helpers;
  - `executor.py`: `ToolExecutor`, with tool execution, the time policy and fallbacks;
  - `projection.py`: the fast path and `review_projection`;
  - `validator.py`: submission validation and finalize.
- **`ReActAgent`:** `answer()` builds the ledger and calls `_run_loop(messages, ledger, first_turn,
  max_turns)`, so a later agent can resume the loop from seeded evidence. Wrappers keep the old
  method names, and `react_agent` re-exports every moved name.
- **New: `evaluation/replay.py`.**
  - **record:** a live run that saves every model response by request hash.
  - **replay:** the same questions with the recorded responses; a request that was never recorded
    is a behaviour change.
  - **compare:** status, answer, citations, tokens and the normalised trace, with timings and ids
    dropped, float jitter tolerated, and the diagnostic `bridge_entities` list ignored.
  - **Recording used here:** `outputs/v4-p2/rec_before/` (30 questions: 10 public and 20 from
    dev_quick, 97 responses). Replaying it through the unchanged code gave 0 differences, after
    accounting for local-model float jitter.
- **G2 result:** replaying the recording through the refactored code gave 0 request misses and 0
  differing answers or traces. Tests: 289, all passing.
- **Possible bugs the refactor agent noticed, left unfixed:**
  - In `validator.py`, `problems` is never filled, so the `answer_problems` logging is always empty.
  - After a broadened `hipporag_search`, the result is cached under the scoped call's key.
  - The last turn forces a submit only if some tool already ran.

## Phase 3: composer, qualifiers, rendering

Status: **G3 passed on accuracy; the token target was missed and is moved to Phase 4.**

### What changed

| Commit | Content |
|---|---|
| `4318c48` | Composer (`composer.py`): after turn 1, one compose call with no tool schemas writes `submit_answer` from the turn-1 observations, with one retry; otherwise the ReAct loop continues. Also `prompts.py` (repeated outputs, individual-medal careers, premises as context, lists not counts, qualifiers through `qualifies`, one item per reason), qualifier rendering, premise demotion, readable fast-path values (`Choice.rendered`), and repeated outputs in `canonical_tool_call` |
| `47d6d8f` | The first observation is never omitted (evidence cap 48k characters, nested list clipping); a count computation on a list value is ignored; an unattached failing context item is dropped, not rejected; a code-run absence check (later disabled) |
| `371e66d` | The composer settles only fully established answers; `partial` and `not_in_corpus` go back to the ReAct loop, which retrieves further. Locators (refs, hex ids, snake_case names) are stripped from the model's explanation before grounding, after 69 explanation sentences were being dropped on the public set. Film money filters show their figures ("Ed Wood (gross $13.8 million; budget $18 million)") |

Tests: 343, all passing.

### Measured iterations

All runs on Baseten Fast, judged by Gemini 4 Neon.

| Run | Public F1 | Public status | dev_quick F1 | Holdout F1 | Tokens/q (public) | Calls/q |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (Phase 0/1) | 89.9 / 92.4 | 48 / 47 | 93.3 | 87.5 | 17.9–18.7k | 2.9–3.0 |
| 4318c48, public only | n/m | 45 | n/m | n/m | 15.9k | 3.2 |
| 47d6d8f | 91.9 | 45 | 87.1 | n/m | 11.4k | 2.5 |
| **371e66d** | **95.1** | **47** | **97.8 (41/41 status)** | **91.7** | 15.1k | 2.8 |
| v3.7 code on Baseten, for comparison | 94.8 | 48 | n/m | 82.9 | 13.2k | 2.1 |

n/m: not measured.

- **Against the baseline:** public +2.7 to +5.2 points, holdout +4.2. The current code now beats
  v3.7-on-Baseten on both sets (holdout by 8.8 points).
- **Tokens:** holdout averages 25.8k per question. The fast path plus an accepted composition is
  cheap; questions that go back to the ReAct loop pay for turn 1, the composer, and the full loop.
  Phase 4's planner targets this.
- **Dead ends recorded:**
  - **47d6d8f:** letting the composer settle `not_in_corpus` and `partial` cut tokens, but gave
    wrong abstentions on public 022 and 047 and dev2-033. Turn-1 search excerpts often lack the
    sentence, and the ReAct loop found it with a second retrieval.
  - **The code-run absence check** is kept but switched off (`ABSENCE_CHECK_ENABLED`), for the
    planner agent.

### Remaining public losses (371e66d)

- **001 (0.11):** the planner picked `winners` instead of `repeat_winners`.
- **019:** the predecessor of the wrong person.
- **023:** exact times not stated.
- **013, 015:** team medals.
- **043, 045:** a qualifier missing.
- **011:** `partial` on a trend.

### Holdout (371e66d) against the baseline

| Moved | Questions |
|---|---|
| Up | dev2-005, 027, 042, 055 (all now 1.0) |
| Down | dev2-020 (1.0 → 0, a `not_in_corpus` that the baseline answered), 030 (0.5 → 0.4), 064 (1.0 → 0.89) |
| Still low | 009, 010 (all medallists), 016 (time difference) |

### Spend to date (Phases 0–3)

- **Baseten:** about $3.04 of the $4.99 free credit (Fast-variant prices; replay runs make no calls).
  About $2 is left: roughly 3 public runs or one full dev run. Phase 4 needs a payment method
  (budget cap set).
- **Gemini:** about $9.95 of $30 (judging $3.56, dev authoring $6.39).

## Phase 4: token reduction (reduced scope)

Status: **done, without the token target; the full planner was not built.**

- **Measured first (Phase 3 runs):** 54–76% of tokens go to questions that leave the composer and
  run the ReAct loop, at 31–38k tokens each. Those long loops are also the most accurate
  questions: 3–5 turns average 0.98–0.99 judge score, against 0.93 for one-turn answers. So cutting
  turns trades away accuracy.
- **Built and measured: repair rounds** (`381e40d`). After a composition that cannot settle, the
  model runs one targeted retrieval turn with a message naming what is missing, and the composer
  runs again (up to 2 rounds).
  - dev_quick result: 23.5k tokens per question (+5%), 3.9 calls per question, F1 94.9 against
    97.8. No gain, so it is switched off (`MAX_REPAIRS = 0`, `8d1ce44`); the code and its test stay.
- **Not built:** the typed multi-step planner from the plan. Given the measurements above and the
  credit budget, it is high-risk for a token metric worth 10%; Phase 6 can try schema and prompt
  compaction instead.

## Phase 5: accuracy (general mechanisms)

Status: **done.**

| Commit | Fix |
|---|---|
| `1218a6e` | **Clock times are numbers in computations:** `h:mm:ss`, `m:ss.ff` and unit forms ("11 minutes 15 seconds"); difference, min, max, sum and mean over times; unit words allowed for computed times only. **`medallists` view:** all podium places, colour filter, completeness rules. **`winning_mark` metric:** for trend and extrema, gaps for missing or unparseable marks, ties kept, mixed units are a gap. **Output meanings** in the olympic_medals schema |
| `ac04101`, `989e727` | **Projection review:** sees meanings and short lists whole; names each request's `attribute` and the output `field` that states it, and code checks that field exists in the entries. A list of names no longer "answers" a score or a reason |

Tests: 371, all passing.

### Results (Baseten Fast, Gemini 4 Neon judge)

| Code | Public F1 | Public status | Holdout F1 | Holdout status | dev_quick F1 | Tokens/q (public / holdout) |
|---|---:|---:|---:|---:|---:|---:|
| Phase 0 baseline | 89.9 / 92.4 | 48 / 47 | 87.5 | 34/40 | 93.3 | 17.9k / 24.8k |
| Phase 3 (`371e66d`) | 95.1 | 47 | 91.7 | 37/40 | 97.8 | 15.1k / 25.8k |
| Phase 5 run A (`1218a6e`) | **98.3** | 49 | n/m | n/m | 93.8 | 14.4k / n/m |
| Phase 5 final (`989e727`) | 95.9 | 49 | **92.1** | 37/40 | 97.0 | 16.3k / 24.5k |
| v3.7 code on Baseten | 94.8 | 48 | 82.9 | 37/40 | n/m | 13.2k / n/m |

n/m: not measured.

- **Public across the two Phase 5 runs:** 98.3 and 95.9, mean 97.1. Run-to-run noise on 50
  questions is about 2.5 points, as measured in Phase 0.
- **Fixed by Phase 5:** public 001 (repeat winners) and 019; holdout 009 and 010 (all
  medallists), 020 (winning-time trend) and 016 (time difference, in run A).
- **Still flaky between runs:** dev2-055 (indirect evidence; ends `not_in_corpus` in some runs),
  dev2-042 (two-hop office dates), and public 024, 038, 039 and 043 (missing details).
- **Latency (final public):** p50 2.5 s, p95 6.9 s. Every LLM step was served by the Fast slug.

### Spend

- **Baseten key 1:** about $4.50 of $4.99 used, so it is retired. The rest of key 1 is kept in
  `.env` as `BASETEN_KEY_1`.
- **Baseten key 2:** now active; $0.23 used.
- **Baseten keys 3–5:** untouched, $1 each.
- **Phases 4–5 together:** about $1.75 of Baseten.
- **Gemini:** about $11.3 of $30.

## Phase 6: token compaction

Status: **done (small gain).**

- **Measured:**
  - The tool schemas are 8,867 characters, about 2.2k tokens, on every agent turn.
  - Passage text is 45% of observation size. Excerpt budgets were left unchanged, because
    indirect-evidence answers depend on them.
- **Change:** arguments that no model call used across about 2,100 v4 answers are no longer
  advertised in the schemas (`UNADVERTISED_ARGS` in `tool_schemas.py`), though code still accepts
  them. The schemas went from 8,867 to 8,257 characters.
- **dev_quick:** 21.7k tokens per question against 23.0k (−5%), F1 94.5 against 97.0. The questions
  that moved (dev-011, 012, 062, dev2-015) flipped both ways in earlier runs of unchanged code, so
  this is noise.
- **Also:** the manifest's agent label is now `v4_react_composer`; the composer docstring and the
  `.env.example` comments match the code (the official DeepSeek alternative needs
  `ROUND2_THINKING_PARAM=thinking`).
- **Docs:** the README is rewritten for v4, and CHANGELOG has a V4.0 section. The Results table has
  `TBD` cells for the final runs.
- **Spend:** key 2 has about $0.26 used for this run, so about $0.51 is left.

## Phase 7: final runs and bundle

Status: **runs and bundle done; commit, tag and push are left for the user.**

- **Code:** commit `d65f893`. Every run manifest records that `source_commit`, and every LLM step
  was served by `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast`.
- **Submitted runs:**

  | Run | F1 | Status | Citation P / R | Tokens/q | Calls/q | p50 / p95 | Cost |
  |---|---:|---:|---|---:|---:|---|---:|
  | Public | 95.16 | 48/50 | 0.939 / 0.938 | 16,185 | 2.86 | 2.27 / 5.83 s | $0.222 |
  | Hidden | not judged | 42 answered / 3 partial / 5 not_in_corpus | | 14,665 | 2.74 | 2.79 / 5.05 s | $0.260 |

- **Repeat public run:** F1 95.34. Against the submitted run, statuses matched 50/50, TigerGraph
  query sequences 47/50, citations 40/50 and answer text 30/50.
- **Holdout on the same commit (not part of the submission):** F1 92.64, status 38/40, citation P/R
  0.938 / 0.963, 22.9k tokens per question.
- **Evaluation fixes, no runtime change:** `public_eval.py` and `check_submission.py` now count the
  documents of rendered qualifiers (`verified_fact.qualifiers[].citations`) as fact citations.
  `check_submission.py` passes with no errors or warnings.
- **Bundle (`submission/round2/`):** answers, request logs, run manifests, `metrics.json`,
  `public.judge.json` and `public.repeatability.json`. `graph_counts.json` is unchanged, because
  the graph is unchanged since v3.7.
- **Baseten spend in Phase 7:** about $0.95. Key 3 has about $0.30 left, key 4 about $0.76 and
  key 5 $1.

## After the tag: three pipelines, web app, cleanup

- **Why:** the submission form asks for accuracy, tokens and latency of three pipelines (RAG,
  GraphRAG, Agentic GraphRAG) on the public 50.
- **What was added:** `src/round2/baselines.py` and `./run_baseline.sh`. Each baseline makes one
  retrieval and one LLM call, with the same model, graph and judge as the agent.
  - **RAG:** HNSW vector search only.
  - **GraphRAG:** vector plus lexical seeds, PageRank, reranking, and claim and film enrichment.
  - **Agent unchanged:** `hipporag_search(enrich=...)` and `run_questions(agent_factory=...)`
    default to the old behaviour.

  | Pipeline | F1 | Status | Tokens/q | p50 / p95 | Cost for 50 |
  |---|---:|---:|---:|---|---:|
  | RAG | 57.42 | 25/50 | 2,217 | 0.83 / 1.74 s | $0.082 |
  | GraphRAG | 70.73 | 33/50 | 2,699 | 1.88 / 3.03 s | $0.098 |
  | Agentic GraphRAG (submitted) | 95.16 | 48/50 | 16,185 | 2.27 / 5.83 s | $0.222 |

  Artifacts are in `submission/round2/pipelines/`.
- **Web app:**
  - Labels for the v4 trace steps, served model and cache hits on LLM steps, and qualifiers under
    each fact.
  - Data re-exported from the v4.0 bundle, with the holdout as the dev run.
  - `web/dist` rebuilt with bun; it serves no hidden data.
- **Cleanup:**
  - Removed the v3 plan, the old live validators (`tests/validate_phase*.py`,
    `tests/probe_phase0.py`) and their fixtures.
  - Moved the v4 plan and this log to `docs/`.
- **Checks:** 378 tests pass, `check_submission.py --tag round2-submission-v4.0` passes, and the
  build caches are verified.
- **Baseten:** key 4 has about $0.58 left and key 5 $1.

## Same-judge comparison with other entries (public 50)

Every entry's submitted public answers were graded by the same Gemini 4 Neon judge
(`evaluation/judge_public.py`, judge files in `outputs/competitors/`, not committed). Judge cost
was $1.32.

| Entry | F1 | Status | Fully correct | Tokens/q | Latency p50 / p95 | Cost for 50 |
|---|---:|---:|---:|---:|---|---:|
| AgentNinja | 99.18 | 50/50 | 47 | 8.5k | 13.4 / 37.6 s | $0.38 |
| Ours v3.7 (official DeepSeek) | 99.18 | 50/50 | 47 | 14.7k | 3.7 / 11.8 s | $0.06 |
| chittor | 98.81 | 50/50 | 47 | 5.8k | 10.2 / 17.6 s | $1.03 |
| Stellium | 97.18 | 49/50 | 44 | 3.8k | 3.1 / 7.0 s | $0.56 |
| **Ours v4 (submitted)** | **95.16** | 48/50 | 42 | 16.2k | **2.3 / 5.8 s** | $0.22 |
| harsh | 93.60 | 48/50 | 39 | 18.6k | 8.1 / 22.0 s | $0.44 |

- **Accuracy:** on public, v4 ranks fifth of these six.
- **Speed:** v4 has the best latency of all six.
- **Cost:** v4 is the cheapest of the five teams' current entries (v3.7's $0.06 was cheaper still).
- **Tokens:** v4 uses the second-most tokens per question.
- **Public is a seen set.** Competitors' prompts quote public question wording, and every team
  developed against it.
- **Only one other unseen measure exists:** our dev holdout, which competitors cannot be run on.
