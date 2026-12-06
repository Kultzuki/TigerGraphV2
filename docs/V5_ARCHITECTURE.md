# v5: plan, expand, compose on Gemini 3.8 Flash

v5 replaces v4's ReAct loop with a fixed, bounded flow. The runtime model is Google Gemini 3.8 Flash
(`gemini-3.8-flash`, thinking level `low`) through Google's OpenAI-compatible endpoint. The
TigerGraph graph (`Round2V3`), its installed GSQL queries, the tool layer, the composer and the
item-level validator are shared with v4. Code: `src/round2/v5/`; switch: `ROUND2_AGENT=v5` (default)
or `v4`.

## Why the change

Running v4 unchanged on Gemini 3.8 Flash (dev_quick, 41 questions) gave F1 94.9 and 93.3, but
35.5k and 31.2k tokens per question, about 5 model calls and a p50 latency of 15–21 s. 73% of the
tokens went to questions that fell back to the ReAct loop, where every turn resends the whole
conversation and the validator rejected Gemini's paraphrases two to five times.

## The flow

| Step | Model calls | What happens |
|---|---|---|
| 1. Plan | 1 | The planner (`v5/prompts.py`) issues every retrieval the question needs in one turn, in parallel: structured lookups per entity plus one `hipporag_search` per prose need. If one structured call covers every asked result, the existing fast path answers from code. A plan whose calls fail on arguments gets one fix turn that sees the errors. Identical repeated calls run once. |
| 2. Expand | 0 | `v5/expand.py` reads the full passages (`document_passages`) of the top two excerpted, non-record articles of the searches. The choice uses only result ranks, scores and document kinds, never the question's wording. |
| 3. Compose | 1 (2 on a rejection) | The composer writes `submit_answer` from all observations; code validates every item. A second attempt after a rejection is validated as final, so its supported items stand. The free-text `answer` field is gone: code renders the answer from validated items. |
| 4. Refine | 0 or 2 | Only if an asked result is still unestablished: one compact retrieval round (`v5/followup.py`: earlier observations as short digests plus what is missing), then a settling composition. The best validated composition is kept, so a later round never loses a supported fact. An abstention first gets a corpus-wide search in code. |
| Fallback | up to 3 | If nothing validates at all, v4's ReAct loop runs over the same evidence and ends in a forced submission. |

## Validator and tool changes (shared with v4)

- **Connectives and hedges** ("whereas", "roughly", "total", "including") no longer fail the word check.
- **Paraphrase allowance:** explanations (verdicts, and string values of 8 or more content words) may use one unstated word per four content words. Numbers, names and codes are still checked strictly.
- **Computations:**
  - A computation is ignored when the value's numbers are all stated literally by its cited rows and the computation cannot run.
  - The same applies when a count or sum recounts the rows differently.
  - A min or max that picks a different row still rejects.
  - Refs passed as operands get a specific message.
- **Code-computed values over summaries** cite the rows they were computed from.
- **Absence values:**
  - A fact value that only states an absence ("None", "no data", "not certified") is recorded as not established.
  - A verdict is recorded that way only when it says "no data", "unknown" or similar, so a yes/no denial still stands.
- **Subject binding** checks prose values only. Lists and tables are checked entry by entry.
- **Qualifier labels:** a qualifier shorter than four words renders with its label ("Thompson's time: 9.789"), so a bare figure cannot be read as another value's.
- **Tool arguments:**
  - Placeholder values (null, "", [], {}) count as not given.
  - `anchor_role` without `related` is ignored.
  - `athlete_results` defaults to individual events. Team and relay events need a second call with `event_format: "team"`.
- **Absence guard:** another topic's unavailability record no longer lets `not_in_corpus` skip the corpus-wide search.

## Measured so far (Gemini 3.8 Flash runtime, Gemini 4 Neon judge)

| Set | Run | F1 | Status | Tok/q | Calls/q | p50 / p95 latency | Cost/q |
|---|---|---:|---:|---:|---:|---|---:|
| dev_quick (41) | v4 code, run 1 | 94.9 | 40/41 | 35.5k | 4.98 | 14.9 / 33.4 s | $0.018 |
| dev_quick | v4 code + validator fixes | 93.3 | 38/41 | 31.2k | 4.37 | 20.7 / 37.1 s | – |
| dev_quick | v5, iteration 2 | 94.8 | 40/41 | 16.5k | 2.88 | 9.1 / 18.1 s | $0.012 |
| dev_quick | v5, iteration 3 | 94.1 | 40/41 | 17.0k | 2.95 | 11.4 / 20.2 s | $0.013 |
| public (50) | v5, iteration 3 | 98.0 | 50/50 | 13.5k | 2.54 | 6.8 / 19.4 s | $0.010 |
| public | v5, iteration 4 | 96.2 | 49/50 | 12.9k | 2.60 | 7.5 / 19.8 s | $0.010 |
| public | v5, iteration 5 | 94.5 | 49/50 | 15.4k | 2.92 | 8.8 / 19.4 s | $0.012 |
| holdout (40) | v5, iteration 4 | **95.7** | 37/40 | 19.9k | 3.02 | 9.5 / 25.6 s | $0.015 |
| challenge (12, fresh) | v5, iteration 4 | 97.4 | 11/12 | 21.5k | 2.83 | 9.1 / 22.5 s | $0.017 |

For comparison, the submitted v4 on DeepSeek scored 95.2 public (p50 2.3 s, 16.2k tokens/q,
$0.0044/q) and 92.6 on the holdout. The same judge scored the other entries' public answers at
99.2 (AgentNinja), 98.8 (chittor) and 97.2 (Stellium).

- **Noise:** public F1 moves about ±2 points between runs of the same code (Gemini ignores
  temperature).
- **After iteration 5:** a fix for list values (the subject-binding check had zeroed `r2-pub-003`)
  and the athlete-career default were checked on the affected questions only. 003, 013, 015 and
  holdout dev2-024 then answered as the gold expects.
- **Latency:** Gemini 3.8 Flash takes about 2.8 s per planner call and 4.5 s per composer call.
  At two to three calls per question, that sets a p50 floor near 7 s.
