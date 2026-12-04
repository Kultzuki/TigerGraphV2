# v4 progress log

Each phase appends a section. The plan is `ROUND2_V4_PLAN.md`.

## Phase 0: provider, rate limiter, independent judge, baselines

Status: **in progress.** Code, tests and the probe are done; the paid baseline runs (G0) are
waiting for the go-ahead and for Docker.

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

### G0 baselines

Pending; see the plan below. The v3.7 baseline worktree is ready at `outputs/v37-baseten` (tag
`round2-submission-v3.7` plus a 3-line, never-committed patch that sends `reasoning_effort:
"none"` to Baseten). Its `.env` is a copy of the main one.

### Deviations from the plan

- **Fast slug** instead of base (user decision): double price, 120 RPM.
- **`max_tokens`:** Phase 0 keeps today's values. The §2.3 values arrive with the new agent.
- **dev 55 baseline:** proposed to move to Phase 1, where dev v2 includes those 55 questions. This
  avoids paying for them twice.
- **Internal splits in `model.py`:** `_ask_payload` and `_chat_payload` now build payloads apart
  from the senders, so the limiter can estimate tokens first. Nothing outside `model.py` used the
  old signatures.

### Notes for later phases

- **Phase 4:** use `response_format` JSON schema for `submit_plan` instead of a tool definition.
  It sends fewer prompt tokens (84 against 304 for a small schema) and still parses.
- **Phase 6:** the Fast cache is unreliable, so cost estimates should not assume cache hits.
- **Judge:** `BuildModelClient.max_tokens` is fixed at 4096 (the plan says 1500). It is harmless.
  Judge requests are not paced by the runtime limiter and run at most 6 at a time.
- **Live call:** a second Baseten account with the same slug and settings. Check that account's
  Fast limits first, since a new account may start unverified.
