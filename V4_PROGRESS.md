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
