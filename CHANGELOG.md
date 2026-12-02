# Changelog

Each submission tag names the code that produced its answer files. Numbers are from the runs
recorded under `outputs/` at the time (public accuracy is our own measurement).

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
