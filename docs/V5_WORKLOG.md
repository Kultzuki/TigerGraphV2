ra# v5 work log (5 December 2026)

What was done in this session, what it measured, and what is still open. The design itself is in
[V5_ARCHITECTURE.md](V5_ARCHITECTURE.md).

## 1. Goal

Switch the runtime model from DeepSeek V4.1 Flash (Baseten) to Google Gemini 3.8 Flash using the
existing Google key. Then rebuild the agent so it leads on accuracy (public, hidden, unseen
questions) and efficiency, within the hackathon rules.

## 2. Switching to Gemini 3.8 Flash

- **Model:** `gemini-3.8-flash` is available on the existing Google key (checked with the models list API).
- **Endpoint:** Google's OpenAI-compatible endpoint, `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`.
- **Thinking cannot be switched off:**
  - `reasoning_effort=minimal` is rejected with HTTP 400.
  - `none` is accepted but still thinks about 60 tokens per call.
  - The runtime therefore uses `ROUND2_THINKING=true` with `ROUND2_REASONING_EFFORT=low`.
- **Price** (Google paid tier, introductory rate through 31 December 2026): $0.75 input, $0.075 cached input, $3.75 output per million tokens. Thinking is billed as output.
- **Code fix:** Gemini counts thinking inside `max_tokens`, so the composer (1,200-token cap) and the RAG/GraphRAG baselines (900-token cap) now add thinking headroom when thinking is on.
- **`.env`:**
  - Now points at Gemini 3.8 Flash. The Google key is copied from `ROUND2_JUDGE_API_KEY` and was never printed.
  - Backup of the old file: `.env.bak-20261205-203223`.
  - New keys: `ROUND2_AGENT=v5` and `ROUND2_FOLLOWUP_ROUNDS=1`.
- **`.env.example`:** documents Gemini 3.8 Flash as the runtime, the new keys, and the Baseten DeepSeek setup as the alternative.

## 3. First test: v4 code unchanged on Gemini

dev_quick (41 questions): F1 94.9, but 35.5k tokens per question, 5 model calls and p50 latency 15 s.

- 73% of tokens went to questions that fell back to the ReAct loop. Every turn there resends the whole conversation.
- The validator rejected Gemini's paraphrases 2–5 times per hard question. Examples: "whereas", "roughly", "conflated", and refs passed as computation operands.

## 4. Competitor research (read-only, no paid calls)

A sub-agent read the three repos you linked (freshly pulled in `/tmp/tg-compare/`).

| | AgentNinja | chittor | Stellium |
|---|---|---|---|
| Runtime model | gemini-3.8-flash, low thinking | gemini-3.1-pro | gemini-3.8-flash, low thinking |
| Design | planner loop, parallel tool batches | plan call + answer call | one routing call; structured answers composed in code |
| LLM calls / question | 2.36 | 2.10 | 1.44 |
| Public tokens / question | 8.5k | 5.8k | 3.8k |
| Public latency p50 / p95 | 13.4 / 37.6 s | 10.2 / 17.6 s | 2.95 / 6.7 s |
| Cost / question | $0.0075 | $0.021 | $0.0035 |
| Same-judge public F1 | 99.2 | 98.8 | 97.2 |

**Ideas taken from them:**
- Retrieve everything in one parallel planning turn.
- Read the event article in full for "why" questions.
- Keep a supported partial answer instead of discarding it.
- Explain why lower sources differ.
- Run a corpus-wide search before `not_in_corpus`.

**Possible rule issues in their code:** no qid branching, regex on question wording or hard-coded answers. Some prompt examples in AgentNinja and chittor closely mirror public gold phrasing. AgentNinja commits `questions_hidden.jsonl` to its repo.

## 5. The new architecture: v5 (plan, expand, compose)

New package `src/round2/v5/`:

| File | Role |
|---|---|
| `v5/agent.py` | `PlanComposeAgent`: plan → expand → compose → refine; v4's ReAct loop only as a last-resort fallback |
| `v5/prompts.py` | The planner prompt: all retrievals in one turn, never answers |
| `v5/expand.py` | Code reads full passages of the top two excerpted articles (no model call) |
| `v5/followup.py` | Compact follow-up round: earlier observations as short digests, plus what is missing |
| `src/round2/agents.py` | Picks v5 or v4 from `ROUND2_AGENT`; used by `./run.sh` and the web console |

**Per question:**
1. One plan call, plus one fix turn if a tool call had bad arguments. Identical repeated calls run once.
2. Code expansion.
3. One compose call, two if the first is rejected. The second attempt keeps its supported items.
4. Only if an asked result is still missing: one compact retrieval round and a settling compose. The best validated answer so far is always kept.

**Your other agent's four suggestions:**
- **Keep supported facts when another part fails: done.**
  - The best validated answer is kept.
  - A verdict is trimmed to its supported sentences.
  - The second compose attempt keeps the items that pass.
  - An unrelated topic's unavailability record no longer lets `not_in_corpus` skip the corpus-wide search.
- **Retrieve competing records automatically: partly done.** Full-article expansion is in, and the claim ledger was already attached to searches. A dedicated official/provisional/superseded expansion step is not built.
- **Less context on follow-up turns: done.** Follow-up rounds see digests, not the full conversation.
- **Use the 12-question challenge set: done live.** v5 scored 97.4 on it. It was not replayed with stubbed responses.

## 6. Changes shared with v4 (validator and tools)

These files are used by both agents:
- **`grounding.py`:**
  - Connective and hedge words ("whereas", "roughly", "total", "including") no longer fail the word check.
  - Explanation words ("conflated", "superseded", "republished") are allowed in explanations.
- **`evidence_refs.py`:**
  - **Paraphrase allowance:** an explanation (a verdict, or a string of 8 or more content words) may use one unstated word per 4 content words. Numbers, names and codes are still checked strictly.
  - **Computations:** a computation is ignored when every number in the value is stated by its cited rows and the computation cannot run, or a count/sum recounts them differently. A min/max that picks another row still rejects. Refs passed as operands get a clear message.
  - **Citations:** code-computed values over summaries cite the rows they were computed from.
  - **Subject binding** checks prose values only. Lists are checked entry by entry; this fixed a list answer that had been zeroed.
  - **Qualifier labels:** qualifiers shorter than 4 words render with their label ("Number of non-starters: 2").
- **`validator.py`:**
  - Failing verdicts are trimmed to their supported sentences on any attempt when at least half of them survive.
  - A fact value that only states an absence ("None", "no data") is recorded as not established.
- **`composer.py`:**
  - The second attempt is validated as final.
  - The model no longer writes a free-text `answer`; code renders it from the validated items.
  - It takes code-retrieved observations (`extra`).
  - It keeps the best candidate.
  - A settling composition no longer asks for more evidence.
- **`react_agent.py`:** after a failed composition, the ReAct loop now gets the validator's reasons.
- **`tool_schemas.py`:**
  - Placeholder arguments (null, "", [], {}) count as not given.
  - `anchor_role` without `related` is ignored, and `gross_*_multiple=0` means no filter.
  - `athlete_results` defaults to individual events. Team/relay events need a second call with `event_format: "team"`, and the observation says so.
- **`prompts.py`:**
  - "Why" items carry their stated details (figures, times).
  - Computation rules are clearer.
  - A partial trend keeps its stated part.
  - Anything the question only describes gets its name as the first fact.
- **`runner.py`, `console.py`, `model.py`:** agent selection, the new settings `ROUND2_AGENT` and `ROUND2_FOLLOWUP_ROUNDS`, and the agent name in the run manifest.

**Tests:** all 378 pass. Seven were updated to the new behaviour:
- `test_composer.py` (2)
- `test_phase3_react.py`
- `test_acceptance_v38.py`
- `test_audit_regressions.py`
- `test_rendering_v4.py`
- `test_boundaries.py` (the new env keys)

## 7. Every measured run

Runtime Gemini 3.8 Flash, judge Gemini 4 Neon. Answers are in `outputs/gem38/` and `outputs/v5/`.

| Run | Set | F1 | Fully correct | Status | Tok/q | Calls/q | p50 / p95 | Cost |
|---|---|---:|---:|---:|---:|---:|---|---:|
| v4 code | dev_quick 41 | 94.9 | 31 | 40/41 | 35.5k | 4.98 | 14.9 / 33.4 s | $0.75 |
| v4 + validator fixes | dev_quick | 93.3 | 31 | 38/41 | 31.2k | 4.37 | 20.7 / 37.1 s | $0.66 |
| v5 iteration 1 | dev_quick | 93.2 | 30 | 39/41 | 18.7k | 2.98 | 13.3 / 19.1 s | $0.58 |
| v5 iteration 2 | dev_quick | 94.8 | 36 | 40/41 | 16.5k | 2.88 | 9.1 / 18.1 s | $0.51 |
| v5 iteration 3 | dev_quick | 94.1 | 33 | 40/41 | 17.0k | 2.95 | 11.4 / 20.2 s | $0.52 |
| v5 | public 50, run 1 | **98.0** | 45 | 50/50 | 13.5k | 2.54 | 6.8 / 19.4 s | $0.52 |
| v5 | public, run 2 | 96.2 | 42 | 49/50 | 12.9k | 2.60 | 7.5 / 19.8 s | $0.49 |
| v5 | public, run 3 | 94.5 | 42 | 49/50 | 15.4k | 2.92 | 8.8 / 19.4 s | $0.58 |
| v5 | holdout 40 | **95.7** | 36 | 37/40 | 19.9k | 3.02 | 9.5 / 25.6 s | $0.59 |
| v5 | challenge 12 (fresh) | 97.4 | 10 | 11/12 | 21.5k | 2.83 | 9.1 / 22.5 s | $0.20 |

**Comparison points:**
- Submitted v4 on DeepSeek: public 95.2, holdout 92.6, p50 2.3 s, 16.2k tok/q, $0.0044/q.
- Competitors on the same judge: 99.2, 98.8, 97.2.

**What the runs show:**
- **Holdout:** +3.1 points over v4 on 40 unseen questions.
- **Public:** 94.5–98.0. The code changed between those runs, and runs of unchanged code also move about ±2 points (Gemini ignores temperature).
- **Fixes after public run 3:** list subject binding and the athlete-career default. They were checked only on the affected questions:
  - The 10 weakest public questions: 003 went 0 → 1.0, 020 and 023 were back at 1.0.
  - 013, 015 and holdout dev2-024 then matched the gold.
  - There has been no full public run with the final code.

## 8. Still losing points (last runs)

- **Missing companion facts:**
  - public 024: "all eight under 10 s in the semi-finals"
  - public 045: "31 nations"
  - public 047: "the signed certificate says 40"
  - public 050: "both witness estimates remain unverified"
- **The event article as a cited establishing source** is sometimes left out (public 043).
- **Holdout:**
  - dev2-055 (indirect evidence) ends `not_in_corpus`.
  - dev2-021 leaves the smallest field of a trend unestablished.

## 9. Spend

- **Gemini, this session:** about $8.4 measured ($5.7 runtime, $2.8 judging), plus a few cents of probes and one failed holdout attempt.
- **Gemini, total:** about $23 of the $30 used, so about $7 left (estimate; Google's billing page has the exact figure).
- **Baseten:** no new spend. Key 5 still has $1.

## 10. Open items

- **Speed and cost:** v5 is slower and costlier per question than v4 and Stellium (p50 7–9 s, about $0.011/q). Each Gemini call takes 3–4.5 s. Closing the gap needs more questions answered straight from graph rows with no compose call.
- **Baselines:** RAG and GraphRAG have not been re-run on Gemini.
- **Submission bundle:** `submission/round2/`, the README, the web data and `docs/DEMO.md` still show v4.
- **Uncommitted work:** nothing is committed yet (18 modified files, plus `src/round2/agents.py`, `src/round2/v5/` and these docs).
- **Untracked helper scripts:** `outputs/gem38/` (env, parallel runner, merge, summary). `outputs/` is git-ignored.

## 11. Next steps

1. **Commit (you run this):**
   ```
   git switch -c v5
   git add src/round2 tests .env.example docs/V5_ARCHITECTURE.md docs/V5_WORKLOG.md
   git commit -m "v5: plan-expand-compose agent on Gemini 3.8 Flash"
   ```
2. **Final runs on the clean tree** (about $3 of Gemini):
   - public
   - hidden
   - a repeat public run for repeatability
   - RAG and GraphRAG baselines on public
3. **Rebuild the bundle and check it:** `submission_metrics.py`, `check_submission.py`.
4. **Update docs and web data:** README Results and Model sections, the web data, `docs/DEMO.md`.
5. **Tag** `round2-submission-v5.0` (you run the tag and push).
