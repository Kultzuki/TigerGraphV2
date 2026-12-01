# Round 2 TigerGraph QA (V3 Architecture)

## Architecture Overview

```text
corpus.jsonl
  ├──► Structured Parser (events, medals, athletes, films, offices, infoboxes)
  ├──► Graphiti Bi-Temporal Claim Extractor & Linker (EvidenceClaim + 5 lineage edge types)
  ├──► HippoRAG 2 Mention Graph + Local Qwen3-Embedding-0.6B (512-dim HNSW Passage.emb)
  └──► SQLite FTS5 Passage Index (outputs/passages.sqlite3)
         │
         ▼
   TigerGraph 4.2.6 (Round2V3)
         │
         ▼
question ──► V3 Native Tool-Calling ReActAgent (17 TigerGraph tools + submit_answer)
               ├── Structured Tools (events, medals, trends, extrema, athlete, films, offices)
               ├── Bi-Temporal Claim Ledger (get_claim_ledger, claim_events)
               ├── HippoRAG 2 Hybrid Retrieval (HNSW + FTS5 + PPR + Qwen3-Reranker-0.6B)
               ├── Universal Table Inspector (inspect_tables)
               └── EvidenceLedger Grounding Gate ──► cited answer + 1-to-1 request trace
```

### Key Components

1. **Structured Knowledge Graph (`src/round2/dataset.py`, `graph/corpus_schema.gsql`, `graph/round2_*.gsql`)**
   - Parses Olympic articles, games editions, event series, podium medal awards/claims/recipients, athletes, films (credits, budgets, grosses, exact ratios), and political/public officeholder terms (`OfficeTerm` with predecessors, successors, and dates).
   - Stores original `Document`, ordered `Passage` vertices with zero-based Unicode offsets, and `InfoboxField` spans.

2. **Graphiti Bi-Temporal Claim Ledger (`src/round2/claim_extractor.py`, `claim_linker.py`, `claim_build.py`, `claim_resolution.py`, `graph/evidence_schema.gsql`, `graph/tg_claim_ledger.gsql`)**
   - Universal LLM-extracted `EvidenceClaim` vertices with verbatim `exact_quote` spans, `source_class`, `modality`, `population_scope`, and bi-temporal timestamps (`published_at`, `observed_at`, `effective_from`, `effective_until`).
   - Five semantic lineage edge types (`ClaimSupersedes`, `ClaimRepeats`, `ClaimCorroborates`, `ClaimContradicts`, `ClaimClarifies`) plus `tg_claim_ledger` and `resolve_ledger` for `current`, `known_by`, and `valid_at` resolution.

3. **HippoRAG 2 + Native TigerGraph HNSW (`src/round2/hipporag_build.py`, `local_models.py`, `graph/hipporag_schema.gsql`, `graph/tg_hipporag_ppr.gsql`)**
   - Undirected entity-mention graph (`PassageMentionsEvent`, `PassageMentionsPerson`, `PassageMentionsFilm`, `PassageMentionsOffice`).
   - Local Apple Silicon MPS / CPU models (`Qwen/Qwen3-Embedding-0.6B` at 512 dims and `Qwen/Qwen3-Reranker-0.6B` cross-encoder with MPS-safe batched scoring and cache cleanup) with cache-first loading and `$0.00` embedding/reranking cost.
   - Native TigerGraph 4.2.6 HNSW vector index on `Passage.emb`, combined with SQLite FTS5 lexical seeds, `tg_hipporag_ppr` Personalized PageRank, Reciprocal Rank Fusion (RRF), and cross-encoder reranking (`hipporag_search`).

4. **Universal Table Inspector (`src/round2/tables.py`, `EvidenceTools.inspect_tables`)**
   - Deterministic parser and query engine for pipe/Markdown/Wikipedia tables reconstructed from TigerGraph `Passage` vertices.
   - Provides `mode="overview"` (headers, row counts, sample rows, `status_marker_counts`, `rows_overlapping_earlier_tables`) and `mode="rows"` (`contains`, `exclude_contains`, `column_filters`, `deduplicate_by`, `numeric_column`, `total_rows_in_selected_tables`, `excluded_row_count`).

5. **V3 Native Tool-Calling ReAct Agent (`src/round2/react_agent.py`, `tool_schemas.py`, `model.py`)**
   - Multi-turn OpenAI-compatible function-calling loop (`ReActAgent`) over 17 TigerGraph tools + `submit_answer`.
   - Enforces `EvidenceLedger` grounding (rejects ungrounded answers or hallucinated citations not observed in TigerGraph tool outputs) and records 1-to-1 `tigergraph.requests.jsonl` traces, token sums, and cache-hit / USD cost accounting in `run.json`.

---

## Setup & Configuration

Install `uv` and sync dependencies:

```sh
uv sync --locked --cache-dir .uv-cache
```

Copy `.env.example` to `.env` and configure:
- **TigerGraph 4.2.6**: `TG_HOST`, `TG_GRAPH=Round2V3`, and `TG_USERNAME`/`TG_PASSWORD`, `TG_SECRET`, or `TG_API_TOKEN`.
- **LLM Provider**: `ROUND2_MODEL_URL=https://api.deepseek.com/v1/chat/completions`, `ROUND2_MODEL=deepseek-v4-pro` (or `deepseek-flash`), `ROUND2_MODEL_API_KEY`, `ROUND2_THINKING=false`, `ROUND2_TEMPERATURE=0`, `ROUND2_MAX_AGENT_TURNS=7`.
- **Local Models**: `ROUND2_EMBED_PROVIDER=local`, `ROUND2_EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B`, `ROUND2_EMBED_DIM=512`, `ROUND2_RERANK_MODEL=Qwen/Qwen3-Reranker-0.6B`, `ROUND2_DEVICE=auto`.
- **Transparent Cost Accounting**: `ROUND2_INPUT_PRICE_PER_M`, `ROUND2_CACHE_HIT_PRICE_PER_M`, `ROUND2_OUTPUT_PRICE_PER_M` (accumulates `cache_hit_tokens`, `cache_miss_tokens`, `cache_hit_rate_pct`, and `estimated_cost_usd` in `run.json`).

---

## Build the Corpus Graph

Place the Round 2 corpus and question files in `hackathon-resources-round2/`, then run:

```sh
./build.sh hackathon-resources-round2/corpus.jsonl
```

This single command:
1. Parses structured entities, extracts/links bi-temporal `EvidenceClaim` vertices/edges (cached under `outputs/claim-cache-v3/`), builds HippoRAG 2 mention edges and local 512-dim `Passage.emb` vectors (cached under `outputs/passage-embeddings-v3/`), and builds `outputs/passages.sqlite3` (FTS5).
2. Ensures the TigerGraph schema, `Passage.emb` HNSW vector attribute, and all `round2_*.gsql` + `tg_*.gsql` queries are installed.
3. Uploads all vertices, edges, and passage vectors, then verifies live relationships, passage spans, claim readbacks, and HippoRAG HNSW/PPR readbacks, writing `graph_counts.json`, `coverage.json`, `claim_audit.json`, `hipporag_audit.json`, and `tigergraph.requests.jsonl` under `outputs/phase4-*/`.

To install/refresh queries only on an existing verified graph:

```sh
./build.sh --install-tools
```

---

## Answer Questions

Run the V3 ReAct agent on any question JSONL (`{"qid": ..., "question": ...}`):

```sh
./run.sh <questions.jsonl> <answers.jsonl> > <run.json>
```

Each run writes:
- `<answers.jsonl>` (exact 9-field Round 2 schema: `qid`, `status`, `answer`, `explanation`, `citations`, `input_tokens`, `output_tokens`, `latency_ms`, `trace`)
- A timestamped run directory alongside `<answers.jsonl>` containing `run.json` (including `cache_hit_tokens`, `cache_hit_rate_pct`, `estimated_cost_usd`), `answers.jsonl`, and `tigergraph.requests.jsonl`.

---

## Unified V3 Tool Suite (17 TigerGraph Tools + `submit_answer`)

### Structured Graph Tools (`src/round2/tools.py`)
| Tool | Purpose |
|---|---|
| `events`, `event_counts` | Query or group Olympic events by edition, sport, discipline, gender, format, class, or adjacent edition (`relative_edition`). |
| `medal_results`, `medal_counts` | Podium awards, repeated gold winners, athlete medal counts, and NOC medal tallies with ties. |
| `series_trend`, `event_extrema` | Participation metrics (`competitors`, `nations`, `teams`) across editions of a series or across events in a sport. |
| `athlete_results` | Medal career for an athlete (supports `event_format="individual"` and `color`). |
| `films`, `related_films` | Film credits, release years, budgets/grosses, exact gross-to-budget ratios, and shared-credit links. |
| `office_succession` | Officeholder terms, predecessors, successors, and merged service durations. |

### Claim Ledger, Hybrid Retrieval & Table Tools (`src/round2/evidence_tools.py`)
| Tool | Purpose |
|---|---|
| `get_claim_ledger` | Bi-temporal claim resolution (`current`, `known_by`, `valid_at`) over `EvidenceClaim` + 5 lineage edge types via `tg_claim_ledger`. |
| `claim_events` | Discover linked `event_id` and `person_id` anchors from source `doc_id`s. |
| `hipporag_search` | TigerGraph HNSW vector + FTS5 lexical-seeded `tg_hipporag_ppr` + RRF + `Qwen3-Reranker-0.6B` reranking. |
| `inspect_tables` | Overview, filter, deduplicate, count, and numerically summarize rows in document body tables. |
| `document_passages`, `search_passages`, `passages_by_id` | Read full document passages in source order, keyword-search via FTS5, or fetch specific passages by ID. |

---

## Verified `Round2V3` Graph & Benchmark Summary

- **TigerGraph 4.2.6 (`Round2V3`)**: `3,530` documents, `18,971` passages (512-dim HNSW `Passage.emb`), `2,749` events, `8,599` medal awards, `549` films, `240` office terms, `146` Graphiti `EvidenceClaim` vertices + 5 lineage edge types, and `298,665` verified relationships.
- **Public 50 (`round2-submission-v3`, `deepseek-flash`)**: `92.0%` strict (`46/50`), `167/167` facts (`100%`), `4/4` abstentions, `100.0%` retrieval recall, `96.25%` citation recall, `50/50` TigerGraph-backed.
- **Hidden 50 (`round2-submission-v3`, `deepseek-flash`)**: `50/50` completed, `50/50` TigerGraph-backed, `4` `not_in_corpus` abstentions.

---

## Testing & Verification

```sh
# Offline unit test suite (0 skipped)
uv run --locked --cache-dir .uv-cache python -m unittest discover -s tests

# Phase 0-3 live verifications against Round2V3
uv run --locked --cache-dir .uv-cache python tests/probe_phase0.py
uv run --locked --cache-dir .uv-cache python tests/validate_phase1.py --live
uv run --locked --cache-dir .uv-cache python tests/validate_phase2.py --live
uv run --locked --cache-dir .uv-cache python tests/validate_phase3_agent.py --live
```

## Public Evaluation & Matched Submission Workflow

```sh
# Public 50-question evaluation
mkdir -p outputs/phase4-public50
uv run --locked --cache-dir .uv-cache python evaluation/public_eval.py prepare hackathon-resources-round2/questions_public.jsonl outputs/phase4-public50/public_questions.jsonl
./run.sh outputs/phase4-public50/public_questions.jsonl outputs/phase4-public50/public_answers.jsonl > outputs/phase4-public50/public.run.json
uv run --locked --cache-dir .uv-cache python evaluation/public_eval.py validate hackathon-resources-round2/questions_public.jsonl hackathon-resources-round2/corpus.jsonl outputs/phase4-public50/public.run.json
uv run --locked --cache-dir .uv-cache python evaluation/public_eval.py review hackathon-resources-round2/questions_public.jsonl hackathon-resources-round2/corpus.jsonl outputs/phase4-public50/public.run.json > outputs/phase4-public50/public.review.jsonl
uv run --locked --cache-dir .uv-cache python evaluation/public_eval.py score hackathon-resources-round2/questions_public.jsonl hackathon-resources-round2/corpus.jsonl outputs/phase4-public50/public.run.json outputs/phase4-public50/public.adjudication.jsonl > outputs/phase4-public50/public.score.json
```

For the final submission, commit and tag the clean V3 checkout, run both the public and hidden 50-question splits from that tagged commit with identical `TG_GRAPH=Round2V3` and model settings, and generate `metrics.json` with `evaluation/submission_metrics.py --tag <tag>`.
