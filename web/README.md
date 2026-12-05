# Meridian web app

A React + TypeScript app (Vite) over the Round 2 system. It works in two modes:

- **Live**: `./serve.sh` (repo root) serves this app and the agent API on
  http://127.0.0.1:8710. Every question runs the agent on TigerGraph, the Ledger re-resolves claims
  on the graph as you scrub time, and Explore runs the agent's retrieval queries.
- **Replay**: any static host of `dist/` + `public/data/` replays the recorded public, hidden and
  dev runs with their full traces. The status pill in the top bar shows which mode is active.

## Pages

| Page | What it shows |
|---|---|
| Ask | The corpus as a star map: one node per document, event series and claim, clustered by sport, films, officeholders and LA 2028 source records. Ask a question; retrieved documents brighten, cited ones pulse, the camera flies to them. The answer card has the answer, explanation, citations (click to fly), cost, a timed trace waterfall grouped by agent turn, and the checks the validator ran. |
| Results | Public and dev runs: status mix, accuracy, tokens, latency and cost; on the public set, RAG, GraphRAG and Agentic GraphRAG side by side; latency and token distributions; every question with its judge score; a drawer with the full answer line, the published answer, the judge's facts and a **Reproduce live** button that re-runs the question and diffs status, citations, TigerGraph query sequence and answer. |
| Ledger | The bi-temporal claim ledger per LA 2028 event: a lane per source (ordered by authority tier), claims at their publication time, lineage edges (supersedes, repeats, corroborates, contradicts, clarifies), an as-of scrubber, verdicts and resolution notes. |
| Explore | Live hybrid search (HNSW + lexical seeds → Personalized PageRank in GSQL → rerank) and `EventSeries.emb` vector search, with scores, bridge entities and the TigerGraph calls. |
| Docs | Pipeline diagram, how documents become graph data, the tools, how the agent decides, live vertex and edge counts, rules, commands. |

Three themes (Meridian, Aurora, Daylight). Links are shareable: `?q=<question>`, `?tab=results`,
`?theme=aurora`. Press `/` to focus the question box, `⌘↵` to ask.

## Develop

```sh
cd web
bun install            # or: npm install (versions are pinned exactly; bun.lock is committed)
bun run dev            # http://localhost:5173, proxies /api to ./serve.sh on :8710
bun run build          # type-checks (strict) and writes dist/, which ./serve.sh serves
bun run build:static   # dist/ plus public/data, for a static host (replay mode)
```

The data under `public/data` is generated, not hand-written:

```sh
uv run --locked python scripts/export_web_data.py      # needs TigerGraph for the ledger snapshots
uv run --locked python scripts/export_web_data.py --no-claims
```

It writes the constellation layout (`graph.json`, computed from the corpus and the committed claim
cache), the recorded runs (`runs/*.json` from `submission/round2/` and the dev holdout run in
`outputs/v4-final/holdout/`; when that folder is missing the committed `runs/dev.json` is kept;
hidden-set answers are never exported), the headline
metrics and the RAG / GraphRAG / Agentic GraphRAG comparison copied from
`submission/round2/pipelines/summary.json` (`site.json`, `pipelines`) and the claim ledger resolved at every publication time (`claims.json`,
through the agent's own `get_claim_ledger` tool). Nothing in `web/` or these scripts is imported by
the answering system.

## Layout

| Path | What it is |
|---|---|
| `src/App.tsx` | page state, live/replay switching, question routing |
| `src/graph/Constellation.tsx` | canvas renderer: glow sprites, batched edges, camera tweening, hover and selection |
| `src/components/` | answer card, trace waterfall, ask panel, top bar, metrics strip, shared bits |
| `src/pages/` | Results, Ledger, Explore, Docs |
| `src/lib/` | data loading and API client, types, formatting and trace summaries |
| `../scripts/serve_web.py` | serves `dist/` + `public/` and the existing console API on one port; adds `/api/health` and `/api/ledger` |
