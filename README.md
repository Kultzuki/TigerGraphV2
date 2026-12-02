# Round 2 TigerGraph Agentic GraphRAG (V3.5)

## Architecture Overview

```text
corpus.jsonl
  ├──► Structured Parser (Olympic events, medals, athletes, films, office terms, infoboxes)
  ├──► Graphiti Bi-Temporal Claim Extractor & Linker (EvidenceClaim + 5 lineage edge types)
  ├──► HippoRAG 2 Mention Graph + Local Qwen3-Embedding-0.6B (512-dim HNSW Passage.emb & EventSeries.emb)
  └──► SQLite FTS5 Passage Index (outputs/passages.sqlite3)
         │
         ▼
   Local Docker TigerGraph 4.2.6 (Round2V3)
         │
         ▼
question ──► V3.5 Native Tool-Calling ReActAgent (9 TigerGraph tools + submit_answer = 10-tool surface)
               ├── 1-Turn direct_view Fast Path (events, medals, athletes, films, officeholders)
               ├── Enriched HippoRAG 2 Hybrid PPR + EventSeries.emb HNSW + Adaptive Qwen3-Reranker-0.6B
               ├── Bi-Temporal Claim Ledger (current / known_by / valid_at over 5 lineage edges)
               ├── Universal Table Inspector (inspect_tables: overview, filter, deduplicate, aggregate)
               └── Zero-Token Grounding Gate & EvidenceLedger ──► cited 9-field answer + 1-to-1 trace
```

### Key V3.5 Components

1. **Structured Knowledge Graph (`src/round2/dataset.py`, `graph/corpus_schema.gsql`, `graph/round2_*.gsql`)**
   - Parses Olympic articles, games editions, event series, podium medal awards/claims/recipients, athletes, films (credits, budgets, grosses, exact ratios), and officeholder terms (`OfficeTerm` with predecessors, successors, year filtering, and merged service durations).
   - Stores original `Document`, ordered `Passage` vertices with zero-based Unicode offsets, and `InfoboxField` spans.

2. **Graphiti Bi-Temporal Claim Ledger (`src/round2/claim_extractor.py`, `claim_linker.py`, `claim_build.py`, `claim_resolution.py`, `graph/evidence_schema.gsql`, `graph/tg_claim_ledger.gsql`)**
   - Universal LLM-extracted `EvidenceClaim` vertices (`146` claims) with verbatim `exact_quote` spans, `source_class` authority tiers (`0..5`), `modality`, `population_scope`, and bi-temporal timestamps (`published_at`, `observed_at`, `effective_from`, `effective_until`).
   - Five semantic lineage edge types (`ClaimSupersedes`, `ClaimRepeats`, `ClaimCorroborates`, `ClaimContradicts`, `ClaimClarifies`) resolved live via `tg_claim_ledger` and `resolve_ledger` for `current`, `known_by`, and `valid_at` modes.

3. **HippoRAG 2 + Dual Native TigerGraph HNSW Indexes (`src/round2/hipporag_build.py`, `local_models.py`, `graph/hipporag_schema.gsql`, `graph/tg_hipporag_ppr.gsql`, `graph/tg_event_series_search.gsql`)**
   - Undirected entity-mention graph (`PassageMentionsEvent`, `PassageMentionsPerson`, `PassageMentionsFilm`, `PassageMentionsOffice`).
   - Dual 512-dim native TigerGraph 4.2.6 HNSW vector indexes: `Passage.emb` (`18,971` passages) and `EventSeries.emb` (`661` Olympic event series for semantic paraphrased-event fallback).
   - Local Apple Silicon MPS / CPU models (`Qwen/Qwen3-Embedding-0.6B` and `Qwen/Qwen3-Reranker-0.6B`) with adaptive reranker skip on confident hits and `$0.00` embedding/reranking cost.

4. **Consolidated 10-Tool Surface & 1-Turn `direct_view` Fast Path (`src/round2/tool_schemas.py`, `answer_views.py`, `react_agent.py`)**
   - **9 TigerGraph tools + `submit_answer`**: `olympic_events`, `olympic_medals`, `athlete_results`, `films`, `office_succession`, `get_claim_ledger`, `hipporag_search`, `inspect_tables`, `document_passages`, and `submit_answer`.
   - Single-turn `direct_view` projection (`list`, `count`, `maximum`, `minimum`, `nations`, `series`, `winners`, `repeat_winners`, `athlete_counts`, `athlete_career`, `film_filter`, `film_ratio_max`, `service_duration`, `predecessors`, `successors`, `holders`) answers unambiguous structured queries in 1 LLM call.
   - Zero-token numeric/name grounding gate (`src/round2/grounding.py`) and strict `EvidenceLedger` citation/cutoff enforcement.

5. **Live Proof Console (`src/round2/console.py`, `src/round2/static/console.html`, `./serve.sh`, `./ask.sh`)**
   - Self-contained zero-dependency web console for live judging:
     - **Live Ask** + **Proof & Grounding Audit Drawer** (`direct_projection`, `inspect_tables`, `grounding_check`, citation-union & 1-to-1 log verification, TG/LLM/local latency & cost telemetry).
     - **Submission Replay & Live Reproduce** (public, hidden, and dev runs with side-by-side live repeatability diff).
     - **Bi-Temporal Claim Lineage DAG + `as-of` Timestamp Scrubber** (`/api/claims` SVG DAG over `EvidenceClaim` vertices and all 5 lineage edge types).
     - **HippoRAG 2 PPR Bridge & `EventSeries.emb` Explorer** (`/api/explore/hipporag`, `/api/explore/event_series`).

---

## Quick Start (Local Docker TigerGraph 4.2.6)

```sh
# 1. Start local TigerGraph 4.2.6 container
docker compose up -d

# 2. Install locked Python environment
uv sync --locked --cache-dir .uv-cache

# 3. Copy and configure .env (see .env.example for all TG_* and ROUND2_* variables)
cp .env.example .env

# 4. One-command corpus build + schema/HNSW/GSQL install + live verification
./build.sh hackathon-resources-round2/corpus.jsonl

# 5. Run batch QA, single-question CLI, or Live Proof Console
./run.sh <questions.jsonl> <answers.jsonl> > <run.json>
./ask.sh "Who won the men's 10 metre platform diving at the Summer Olympics held immediately after 2024?"
./serve.sh
```

Locked runtime model configuration: `deepseek-flash` (`ROUND2_THINKING=false`, `ROUND2_TEMPERATURE=0`, `ROUND2_SEED=2028`, `TG_GRAPH=Round2V3`).

---

## Quality Gates, Rule-4 Boundaries & Submission Checker

```sh
# Full offline quality gate (uv.lock check + unittest suite + Rule-4 boundary & schema-integrity audits)
./scripts/check.sh

# Automated Round 2 submission bundle verifier (9-key schema, 1-to-1 request logs, metrics recomputation, --tag)
uv run --locked --cache-dir .uv-cache python evaluation/check_submission.py outputs/submission-round2-v3.5 --tag round2-submission-v3.5

# Live phase validations against Round2V3
uv run --locked --cache-dir .uv-cache python tests/validate_phase1.py --live
uv run --locked --cache-dir .uv-cache python tests/validate_phase2.py --live
uv run --locked --cache-dir .uv-cache python tests/validate_phase3_agent.py --live

# 55-question out-of-sample adversarial dev generalization benchmark
uv run --locked --cache-dir .uv-cache python evaluation/dev_eval.py --out-dir outputs/v35-dev55
```

- **Rule 4 Enforcement (`tests/test_boundaries.py`)**: statically verifies zero question IDs, zero benchmark filenames, zero `evaluation` imports, zero regexes on `question` wording in runtime sources, 100% `.env.example` coverage, and zero overlap between `tests/fixtures/dev_generalization.jsonl` and `questions_public.jsonl`.
- **Schema Integrity (`tests/test_schema_integrity.py`)**: verifies 1-to-1 alignment of all vertices, edges, `Passage.emb` / `EventSeries.emb` vector attributes, and GSQL query signatures across `graph/*.gsql` and `src/round2/`.

---

## Verified `Round2V3` Graph & Benchmark Summary

- **Graph (`Round2V3` on Docker TG 4.2.6)**: `3,530` documents, `18,971` passages (`Passage.emb` 512d HNSW), `661` event series (`EventSeries.emb` 512d HNSW), `2,749` events, `8,599` medal awards, `549` films, `240` office terms, `146` `EvidenceClaim` vertices + 5 lineage edge types, `298,665` verified relationships.

| Benchmark | Questions | Status / Strict Acc | Citation Recall | Retrieval Recall | Avg / p50 / p95 Latency | Avg Tokens/Q | Est. Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V3.5 Public 50 (`round2-submission-v3.5`)** | 50 | **92.0%** (46/50 strict, **50/50 status**, **98.50% fact-F1**) | 98.96% | 98.96% | 4.51s / 4.37s / 10.50s | 16,341 | `$0.0511` |
| **V3.5 Hidden 50 (`round2-submission-v3.5`)** | 50 | blind (`null`, 50/50 TG) | — | — | 5.68s / 4.80s / 13.31s | 22,079 | `$0.1181` |
| **V3.5 Adversarial Dev (`outputs/v35-dev55`)** | 55 | **98.18%** (54/55 status) | 96.57% | **100.0%** (52/52) | 9.69s / 6.03s / 30.71s | 22,571 | `$0.1292` |
| **V3.4 Adversarial Dev (`outputs/v34-dev55`)** | 55 | **100.0%** (55/55 status) | **100.0%** (118/118) | **100.0%** (52/52) | 5.05s / 4.94s / 10.31s | 22,870 | `$0.0795` |
| **V3.4 Public 50 (`round2-submission-v3.4`)** | 50 | **90.0%** (45/50 strict, 49/50 status) | 97.92% | 100.0% | 4.99s / 5.14s / 10.79s | 18,693 | `$0.0931` |
| **V3.4 Hidden 50 (`round2-submission-v3.4`)** | 50 | blind (`null`, 50/50 TG) | — | — | 5.78s / 5.23s / 12.08s | 22,392 | `$0.1180` |
| **V3.1 Public 50 (`submission-round2-v3.1`)** | 50 | **96.0%** (48/50 strict) | 96.25% | 100.0% | 9.17s / 7.24s / 22.06s | 28,540 | `$0.1260` |
| **V3.1 Hidden 50 (`submission-round2-v3.1`)** | 50 | blind (`null`, 50/50 TG) | — | — | 14.70s / 11.72s / 39.73s | 32,948 | `$0.1709` |

**V3.5 submission notes** (tag `round2-submission-v3.5` @ `d7ad5a9`, both runs share `source_sha256` `55946fe3…`):

- `check_submission.py --tag round2-submission-v3.5`: `"ok": true`, 0 errors. Public + Hidden cost `$0.1692` total (`$0.0511` + `$0.1181`, 20% cheaper than V3.4); cache hit rate `92.32%` / `76.39%`; `2.62` / `3.24` LLM calls/Q; `2.78` / `3.94` TG queries/Q.
- V3.5 improvements over V3.4: fixed truncated-passage dedup suppression (`r2-pub-022`, `r2-pub-024`), added `films(title=...)` lexical fallback (`r2-pub-030`), added release-year film view (`r2-pub-005`) and `competitors` direct view, and tightened cutoff/table/fact prompt rules — raising Public 50 status accuracy to `50/50` (`100%`).
- Matched Public 50 misses (4/50): `r2-pub-013` / `r2-pub-015` (corpus-verified team gold medals outside the individual-only key, `supported_extras=1`), `r2-pub-023` (stated Lyles `9.784` and 5 ms margin, omitted Thompson's `9.789`), `r2-pub-047` (LLM sampling variance; missed registration snapshot/certificate on this run).
- Full 50/50 public repeatability on V3.5 (`outputs/v35-pub50/repeatability/scorecard.json`, pre-freeze benchmark `48/50` strict / `99.58%` fact-F1 / `100%` citations): status `50/50`, citations `47/50` (mean Jaccard `0.9783`), TG query sequence `34/50`, answer text `17/50`.
