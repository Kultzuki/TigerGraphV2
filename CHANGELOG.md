# Changelog

Each submission tag names the code that produced its answer files. Numbers are from the runs
recorded under `outputs/` at the time (public accuracy is our own measurement).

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
