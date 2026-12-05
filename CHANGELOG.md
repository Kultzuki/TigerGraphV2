# Changelog

Each submission tag names the code that produced its answer files. Numbers are from the runs
recorded under `outputs/` at the time (public accuracy is our own measurement).

## V4.0 (round2-submission-v4.0)

Provider, evaluation and answer-composition release. The runtime model is DeepSeek V4.1 Flash
1017 on Baseten (the weights official DeepSeek serves as `deepseek-flash`); after turn 1, one
composer call writes the answer from the rows already fetched, and the ReAct loop runs only when
that answer is not fully established. Every change was decided by an independent Gemini judge on
public 50 and a new dev set. The graph data is unchanged since v3.7. Measurements per phase are in
`docs/V4_PROGRESS.md`; final results: see "Results" in `README.md`.

- **Phase 0: provider, rate limiter, judge.**
  - Runtime `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast` on `inference.baseten.co`. With thinking
    off the client sends `reasoning_effort: "none"` (Baseten reasons by default) and still rejects
    any reasoning in a response. Prices $0.60 / $0.014 / $2.40 per million input / cached / output
    tokens.
  - One `x-session-affinity` UUID per run (`ROUND2_SESSION_AFFINITY=run`) so Baseten can reuse the
    prompt cache; the manifest reports `cache_hit_rate_pct`.
  - New `src/round2/ratelimit.py`: client-side requests and tokens per minute (`ROUND2_RPM=110`,
    `ROUND2_TPM=2000000`), lowered by the `x-ratelimit-*` headers. Pacing between questions runs
    before the latency clock (`pacing_wait_ms`); a wait inside a question is a `rate_limit_wait`
    step.
  - Every LLM step records `served_model`, `system_fingerprint` and the rate-limit headers. HTTP
    402 stops the run without retrying. `Model.ask` takes `max_tokens`.
  - Independent judge (`evaluation/judge_settings.py`): `judge_public.py` and `paired_public.py`
    read the `ROUND2_JUDGE_*` keys (Gemini 4 Neon by default), never the runtime model, and cache
    verdicts in `evaluation/.judge_cache.jsonl`. `scripts/probe_provider.py` probes reasoning,
    strict tools, JSON schema, caching, seed and limits.
- **Phase 1: evaluation harness.** Dev set v2 (`tests/fixtures/dev_v2*.jsonl`): 120 questions,
  the 55 v3 dev questions plus 65 written from corpus documents by `evaluation/dev_author.py`,
  each fact backed by a verbatim quote code found in its document and no 6-word span shared with a
  public question; splits tune 80, holdout 40 (all new) and quick 41. `evaluation/scorecard.py`
  reports judge F1, status confusion, `not_in_corpus` precision and recall, citations, tokens by
  step, calls, cache hits, latency and path rates. Compliance tests fail on public-question spans
  or public gold names in runtime sources, and on dev fixtures that overlap the public questions.
- **Phase 2: refactor, no behaviour change.** `react_agent.py` split into `ledger.py`,
  `executor.py`, `projection.py` and `validator.py`. New `evaluation/replay.py` records model
  responses and replays them through changed code; the refactor replayed with 0 request misses and
  0 differing answers or traces.
- **Phase 3: composer, qualifiers, rendering.**
  - New `composer.py`: after turn 1, one forced `submit_answer` call with no retrieval tool
    schemas writes the answer from the shown observations (capped at 48,000 characters, the first
    observation always whole), retried once on rejection. It settles only fully established
    answers; `partial`, `not_in_corpus`, `needs` or a second rejection return to the ReAct loop
    with its messages unchanged.
  - New `prompts.py`: repeated outputs (one output may answer several asks), individual-medal
    careers, premises as context, complete lists instead of counts, qualifiers, one item per
    reason in "why" answers.
  - Qualifiers: a context item's `qualifies` index attaches it to an asked item, and code renders
    validated qualifiers after the value (in the explanation for list answers). Premise demotion:
    an asked number the question already states becomes context. An unattached failing context
    item is dropped instead of rejecting the submission. A count computation on a list value is
    ignored.
  - Readable fast-path values ("Japan (JPN): 8 golds"); film money filters show their figures.
  - Refs, hex ids and snake_case names are stripped from the model's explanation before its
    sentences are checked.
- **Phase 4: token reduction, reduced scope.** Repair rounds (a targeted retrieval turn after a
  composition that cannot settle, then another composition) were built and measured on dev_quick:
  +5% tokens and no accuracy gain, so they are off (`MAX_REPAIRS = 0`); the code and its test stay.
  The code-run absence check is also off (`ABSENCE_CHECK_ENABLED = False`). The typed multi-step
  planner from the plan was not built.
- **Phase 5: accuracy.**
  - Clock times are numbers in computations (`h:mm:ss`, `m:ss.ff`, unit forms): difference, min,
    max, sum and mean over times; unit words allowed for computed times only.
  - New `medallists` output (every podium place, optional colour) and `winning_mark` metric for
    trends and extrema (marks compared by number, gaps for missing or unparseable marks, ties
    kept). Output meanings in the `olympic_medals` schema.
  - `review_projection` sees each output's meaning and short lists whole, and names for each
    request the `attribute` asked and the output `field` that states it; code checks the field
    exists in the output's entries, so a list of names no longer answers a score or a reason.
- **Phase 6: unadvertised arguments.** Arguments no model call used across about 2,100 v4 answers
  are left out of the tool schemas the model sees but still accepted by code (`UNADVERTISED_ARGS`
  in `tool_schemas.py`). The 11 schemas shrink from 8,867 to 8,257 characters as compact JSON.
- **Tests:** 199 → 371 offline tests.
- **New trace steps:** `compose` (LLM), `compose_rejected`, `escalate_react`, `rate_limit_wait`;
  LLM steps carry `served_model`.

## V3.8 (uncommitted; tag pending)

Model switch and answer-rendering release: the runtime model is Google Gemini 4 Neon, code
renders the answer from the validated items, and the fast path needs an independent review. The
graph data is unchanged (the committed claim cache is reused with no model call).
Results: see "Results (v3.8, Gemini 4 Neon)" in `README.md`.

- **Model.** DeepSeek (`deepseek-flash`, out of credit) replaced by `gemini-4-neon` through
  Google's OpenAI-compatible endpoint, thinking on at medium effort:
  - `.env.example`: `ROUND2_MODEL_URL=https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`,
    `ROUND2_THINKING=true`, `ROUND2_REASONING_EFFORT=medium` (with thinking off the code rejects any
    reasoning tokens), `ROUND2_MODEL_TIMEOUT=180`, temperature 0; the DeepSeek URL stays as a
    commented alternative;
  - `ROUND2_BUILD_MODEL=deepseek-flash` is the claim-extraction cache key, so `./build.sh` reuses
    `data/round2/claim-cache` with no model call (`scripts/verify_build_cache.py` prints "OK: build
    caches cover the corpus; no model call needed."); left at the runtime model, the cache misses
    and the graph would change;
  - `ROUND2_SEED` is not sent to Gemini (the code omits it for that host);
  - prices at Google standard tier: $3.00 input, $0.15 cached input, $15.00 output per million
    tokens, output including thinking;
  - token accounting: Gemini reports thinking only in `total_tokens`, so `_record_usage` in
    `model.py` adds `total - prompt - completion` to output tokens and records it as
    `reasoning_tokens`. Budgets are unchanged (7 turns, 20 model calls, 20 tool calls, 40 graph
    queries).
- **Answer validation and grounding** (`evidence_refs.py`, `grounding.py`, `react_agent.py`):
  - every fact is checked against its own cited rows: numbers, multi-word names, proper words and
    now ordinary content words, so a number-free invented claim ("was disqualified") is rejected;
  - subject binding splits coordinated clauses, so a number must be stated about the same named
    subject and values swapped between two people are rejected; computations
    (count/sum/min/max/mean/difference/ratio) are re-run by code;
  - numbers in the question, document ids, offsets and other locator fields no longer ground
    anything;
  - a value whose own supporting claim or verdict is typed unavailable or unconfirmed (modality or
    resolved state) cannot be submitted as established; on the final attempt it is reported as not
    established.
- **Code-rendered answers.** The answer is rendered from the validated asked items (one
  `item: value` line each; a single item keeps its native value shape, lists stay lists); asked
  items that are not established are stated as missing, so partial answers say what is missing.
  The model's answer text is recorded (`answer_text_ignored`), not emitted. The explanation keeps
  only the model's sentences that the cited evidence states, then code adds the documents each
  item came from and the time policy used. Citations are the union of per-fact documents; context
  items are validated but neither rendered nor cited. This replaces the v3.7 rule that dropped
  explanation sentences with unstated numbers (small counts 0–10 exempt).
- **Time.**
  - Publication time vs effective time (`claim_resolution.py`): a notice already published at the
    policy instant that takes effect later resolves as `announced_future` while the value in force
    still stands, under `known_by` and `valid_at`; resolution notes say so;
  - a time-policy instant must be grounded by the question text literally or by typed evidence
    (publication/validity times of the shown sources, full calendar dates in rows); a row that only
    contains the year's digits no longer authorizes it. An ungrounded dated ledger call is refused
    before it runs (v3.7 ran it for that call only);
  - citations hidden by the time policy are removed from every fact.
- **Fast-path coverage review.** The turn-1 fast path also requires an independent model call
  (`review_projection`) that sees the original question and the computed results, not the
  planner's `asks`, and maps every requested result to an output. If anything is missing the agent
  continues ReAct with the rows already fetched (no repeated graph query). The review is counted in
  tokens and recorded in the `direct_projection` trace step.
- **Recovery and aggregation:**
  - an empty `hipporag_search` restricted by `document_kind` or `doc_ids` is repeated once over the
    whole corpus before absence can be accepted (trace step `broaden_search`);
  - event scans that would exceed the graph budget stop with the pages read and are reported
    truncated with `next_offset` (trace step `graph_budget_partial`); extrema and trend bounds are
    not established when the scan is truncated or values are missing
    (`extrema_population: "reported rows only"`);
  - tables: tied rows beyond the summary cap get an exact-filter continuation; rows cut from an
    observation get a continuation offset; the table overview reports `rows_with_leading_integer`
    and `leading_integer_range`; header misalignment no longer mislabels columns;
  - medal summaries keep every athlete tied with the last one shown.
- **Web app and console.** The public browsing API and the static site serve public and dev runs
  only; hidden-set answers stay in the submission bundle (`discover_submissions` defaults to
  `include_hidden=False`; `web/public/data/runs/hidden.json` removed). The static site uses
  relative URLs and works under a project subpath. New per-fact view in the answer card.
- **Tests:** 192 offline tests (`.venv/bin/python -m unittest discover -s tests`), including the
  new `tests/test_acceptance_v38.py`.
- **New trace steps:** `broaden_search`, `graph_budget_partial`; `review_projection` model call.

## V3.7 (`round2-submission-v3.7`)

Answer-validation release: code checks every value the agent submits against the rows it cites,
a question can fix a time policy, and the turn-1 fast path needs the asked results declared. The
graph data is unchanged; the `round2_catalog` query also returns claim times.
Results: public status 50 / 50, judge accuracy 99.58%, citation precision
0.970 (recall 0.957), tokens/question 14,727; dev status 55 / 55, judge 99.39%. v3.6 for
comparison: 50 / 50, 99.58%, precision 0.954 (recall 1.000), 14,055 tokens/question.

- **Claim-level answer validation** (new `src/round2/evidence_refs.py`, `_validate_submission` in
  `react_agent.py`):
  - every row shown to the model has a ref: `o2.3` (row), `o2.s` (code-computed summary), `o2.c1`
    (linked claim), `o2.m1` (film mention), `o2.x4` (code-computed list entry);
  - `submit_answer` carries `requested_items`: `{item, kind (fact | verdict | context), established,
    value, support refs, optional computation {op (count | sum | min | max | mean | difference |
    ratio), field | operands}}`;
  - each item is checked against its refs: numbers strictly, names and fact tokens must appear in
    the support, and code re-runs computations (`count` counts the cited rows or list entries);
  - a claim row supports only its own `value_text`, not other figures its quote mentions;
  - subject binding: a number must appear in a sentence or line of the support that names the
    value's subject, which catches swapped athletes;
  - award rows pooled from different people with the same name (an ambiguous `athlete_results`
    lookup) are rejected;
  - numbers and names in the answer text must come from validated items; explanation sentences
    with numbers that no evidence states (other than small counts 0–10) are dropped, not argued
    over;
  - every submission is validated, retries included. After 2 rejections, on the final turn, or on
    an identical resubmission, unsupported items are dropped and the answer is rebuilt from the
    items that pass (a dropped asked item lowers the status to `partial`, or to `not_in_corpus`
    when no asked item survives);
  - the status is the more conservative of the model's claim and the status derived from the
    validated asked items (all established → `answered`, some → `partial`, none →
    `not_in_corpus`); no extra turn is spent arguing about status;
  - `not_in_corpus` needs a corpus-wide `hipporag_search` (no `document_kind`, no `doc_ids`) or an
    authoritative unavailability verdict from the claim ledger;
  - citations come from the asked items' supporting entries, narrowed to the entries that state the
    value. An item that is not established cites only rows or verdicts that themselves say the
    value is unavailable or unconfirmed, never listings that show absence by omission;
  - a malformed `answer` field is repaired by rebuilding the answer from the validated items.
- **Time policy.** A new `set_time_policy` tool (`mode` `known_by` | `valid_at`, `at` ISO-8601),
  processed first within a turn:
  - sources published after the instant (`known_by`), or not in force at it (`valid_at`), are
    hidden from every observation, earlier ones included (they are re-rendered), and can neither
    support the answer nor be cited;
  - publication and validity times come from the `round2_catalog` GSQL query (`claim_times`);
  - a dated `get_claim_ledger` call (`mode` + `at`) with no policy set installs the policy
    implicitly;
  - an instant guessed before any evidence, in a year the question does not name, is refused.
- **Declared fast path.** Structured tools take `asks` (every distinct result the question
  requests, in order) and `outputs` (`outputs[i]` computes `asks[i]`, e.g.
  `["series","maximum","minimum"]` for a trend with its highest and lowest editions):
  - code answers in one call only when every ask has an output, coverage is complete (all relevant
    editions covered, ties included) and no cited source is hidden by the time policy; otherwise
    the model gets the rows and a note on what is missing;
  - trace steps `coverage_check` and `direct_projection` record the declaration and the outcome;
  - `direct_view` is still accepted, but no longer takes the fast path without `asks`.
- **Audit fixes** from an external audit with offline probes. Each is a general mechanism, with no
  question-specific rules:
  - claim resolution groups claims by linked event as well as topic and scope, so different events
    no longer pool into one false conflict or a single winner. An unlinked claim joins the only
    event group, or the group its claim links connect it to;
  - different numbers for one scalar topic in one document are reported as conflicting instead of
    joined ("12; 28");
  - `inspect_tables` column filters match numbers exactly and text on word boundaries (Rank "1" no
    longer matches 10–19);
  - table summaries report true tie counts (`max_count` / `min_count`) with truncation flags; the
    tie cap rose from 10 to 30 rows;
  - large event scans use 128-row pages after the first page and are bounded by the remaining
    graph budget, so a corpus-wide count no longer exhausts the 40-query budget;
  - a graph budget hit mid-tool returns an error observation and forces a final submit instead of
    aborting the question;
  - identical TigerGraph requests within one question are served from a per-question cache. Each
    is recorded as a `graph_cache_hit` trace step, not as a TigerGraph query, so the request log
    and the traces still match one to one;
  - `athlete_results` rows carry `person_ids`.
- **Web app (Meridian).** The trace view labels the new steps (`validate_answer`,
  `submit_rejected`, `set_time_policy` with its implicit flag, `apply_time_policy`,
  `coverage_check`, `graph_cache_hit`). The answer card shows badges for a time policy, validator
  drops and fast-path coverage.
- **New trace steps:** `validate_answer`, `set_time_policy`, `apply_time_policy`,
  `coverage_check`, `graph_cache_hit`.

## V3.6 (`round2-submission-v3.6`)

Reproducibility and efficiency release; the graph, tools and prompts are unchanged.
Public 50: 99.6% fact-level F1, status 50/50, citation recall 1.00, 14,055 tokens/question,
p50 3.6 s, $0.037. Hidden 50: 21,290 tokens/question, p50 4.7 s, $0.076.

- **Fresh clone builds with no model call.** The LLM claim extractions and links and the Qwen3
  passage and event-series vectors moved from the ignored `outputs/` folder to the tracked
  `data/round2/`. `scripts/verify_build_cache.py` builds them in memory with every model entry
  point disabled and fails on any cache miss.
- **Pinned local models.** `Qwen/Qwen3-Embedding-0.6B` and `Qwen/Qwen3-Reranker-0.6B` load fixed
  Hugging Face revisions (`ROUND2_EMBED_REVISION`, `ROUND2_RERANK_REVISION`).
- **Search excerpts center on the rarest query terms.** A passage window covering a name the
  passage mentions once beats the article's opening, so the sentence about the asked-about
  person reaches the model on the first search.
- **Fewer wasted agent turns** (public: 131 → 115 LLM calls, tokens −14%):
  - `get_claim_ledger` with a `topic` that matches no extracted `topic_key` returns the seeds'
    full dossier instead of an empty ledger (9 of 16 public ledger calls were empty before);
  - the zero-token grounding gate no longer rejects possessive names ("NBC's Leigh Diffey"),
    the same clock time in another format (22:15:00 / 22:15 / 10:15 p.m.), or a count of the
    items the answer itself lists;
  - a gender prefix in a model's `event_name` ("men's 80 kg") folds into `gender`, because stored
    event names never carry one; the first query now matches instead of falling back;
  - an identical repeated tool call gets a short note instead of the same observation again.
- **More complete traces.** Rejected submissions (`submit_rejected`, with the reason) and
  repeated tool calls (`select_tool` with `cached: true`) are now trace steps.
- **Re-runnable accuracy.** `evaluation/judge_public.py` replaces manual adjudication: fact-level
  F1 with an LLM judge, status-only scoring for `not_in_corpus`. Also `citation_score.py` and
  `compare_runs.py`.
- The submitted bundle is tracked in `submission/round2/`.

## V3.5 (`round2-submission-v3.5`)

- Truncated-passage dedup fix, `films(title=...)` lexical fallback, release-year film view,
  `competitors` direct view, tighter cutoff/table/fact prompt rules.
- Public 50: 92% strict (manual), status 50/50, 16,341 tokens/question, $0.051.
- Hidden 50: 22,079 tokens/question, $0.118.

## V3.4 (`round2-submission-v3.4`)

- Micro-polish, `evaluation/check_submission.py`, 55-question dev suite, Live Proof Console.
- Public 50: 90% strict, status 49/50, 18,693 tokens/question.

## V3.1 to V3.3

- Phases A to D.5: local Docker TigerGraph 4.2.6, HTTP pooling, DeepSeek defaults, MPS reranker,
  10-tool surface, one-turn direct views, Rule-4 cleanup, cutoff guard, adaptive rerank,
  `EventSeries.emb` and enriched PPR.
- V3.1 public 50: 96% strict, 28,540 tokens/question, 9.2 s average latency.

## V3 (`round2-submission-v3`)

- Graphiti-style bi-temporal claim ledger, HippoRAG 2 HNSW + PPR, table inspector, ReAct agent.
