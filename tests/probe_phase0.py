"""Phase 0 live exit-gate probe: Apple M5 local models + TigerGraph 4.2.6 Vector/PPR on Round2V3."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import ahocorasick
from pyTigerGraph.common.exception import TigerGraphException
from requests.exceptions import HTTPError

from round2.config import ROOT, LocalModelSettings, Settings
from round2.graph import connect, ensure_graph, install_queries
from round2.local_models import LocalEmbedder, LocalReranker

REPORT_PATH = ROOT / "outputs" / "phase0-probe" / "report.json"

QUERY_TEXT = "How many athletes actually started in the 2024 Men's 400m heats?"

PASSAGES = [
    {
        "id": "p1",
        "doc_id": "PROBE-DOC-1",
        "text": (
            "2024 Men's 400m Round 1 Heats Results table: Heat 1 had 8 starters including "
            "Matej Dvoracek (CZE), Heat 2 had 8 starters, with 47 total starters across 6 heats."
        ),
        "entity_id": "e_bridge",
    },
    {
        "id": "p2",
        "doc_id": "PROBE-DOC-2",
        "text": (
            "Qualification for Men's 400m at 2024 Summer Olympics: Up to 48 athletes were able "
            "to qualify through entry standards or world rankings."
        ),
        "entity_id": "e_other",
    },
    {
        "id": "p3",
        "doc_id": "PROBE-DOC-3",
        "text": (
            "Matej Dvoracek trains with coach Elena Vasquez in Prague and switched spikes after "
            "his spring biomechanics review."
        ),
        "entity_id": "e_bridge",
    },
    {
        "id": "p4",
        "doc_id": "PROBE-DOC-4",
        "text": (
            "The 1998 sci-fi film grossed $120 million worldwide against a production budget "
            "of $45 million."
        ),
        "entity_id": "e_film",
    },
]

ENTITIES = [
    {"id": "e_bridge", "name": "Matej Dvoracek"},
    {"id": "e_other", "name": "Qualification Standard"},
    {"id": "e_film", "name": "SciFi Film"},
]

PROBE_VECTOR_PPR_QUERY = """
CREATE OR REPLACE QUERY probe_hipporag_ppr(
    LIST<FLOAT> query_vec,
    INT top_k = 2,
    INT num_iters = 10,
    FLOAT damping = 0.85
) FOR GRAPH $graphname SYNTAX v3 {
    MapAccum<VERTEX, FLOAT> @@vec_dist;
    SumAccum<FLOAT> @vec_sim = 0.0;
    SumAccum<FLOAT> @seed = 0.0;
    SumAccum<FLOAT> @ppr = 0.0;
    SumAccum<FLOAT> @next_ppr = 0.0;
    SumAccum<INT> @deg = 0;
    SumAccum<FLOAT> @@seed_sum = 0.0;
    INT iter = 0;

    seeds = vectorSearch({ProbePassage.emb}, query_vec, top_k, {distance_map: @@vec_dist});

    seeds = SELECT s FROM (s:seeds)
        POST-ACCUM
            IF (1.0 - @@vec_dist.get(s)) < 0.01 THEN
                s.@vec_sim = 0.01
            ELSE
                s.@vec_sim = 1.0 - @@vec_dist.get(s)
            END;

    seeds = SELECT s FROM (s:seeds)
        POST-ACCUM
            @@seed_sum += s.@vec_sim;

    seeds = SELECT s FROM (s:seeds)
        POST-ACCUM
            s.@seed = s.@vec_sim / @@seed_sum,
            s.@ppr = s.@vec_sim / @@seed_sum;

    all_passages = {ProbePassage.*};
    all_entities = {ProbeEntity.*};
    deg_step = SELECT p FROM (p:all_passages) -[:ProbeMentions]- (e:ProbeEntity)
        ACCUM p.@deg += 1, e.@deg += 1;

    WHILE iter < num_iters DO
        step1 = SELECT t FROM (s:all_passages) -[:ProbeMentions]- (t:ProbeEntity)
            WHERE s.@ppr > 0.0 AND s.@deg > 0
            ACCUM t.@next_ppr += damping * (s.@ppr / s.@deg);
        step2 = SELECT t FROM (s:all_entities) -[:ProbeMentions]- (t:ProbePassage)
            WHERE s.@ppr > 0.0 AND s.@deg > 0
            ACCUM t.@next_ppr += damping * (s.@ppr / s.@deg);

        upd1 = SELECT p FROM (p:all_passages)
            POST-ACCUM
                p.@ppr = (1.0 - damping) * p.@seed + p.@next_ppr,
                p.@next_ppr = 0.0;
        upd2 = SELECT e FROM (e:all_entities)
            POST-ACCUM
                e.@ppr = e.@next_ppr,
                e.@next_ppr = 0.0;
        iter = iter + 1;
    END;

    ranked = SELECT p FROM (p:all_passages)
        WHERE p.@ppr > 0.0 OR p.@vec_sim > 0.0
        ORDER BY p.@ppr DESC, p.@vec_sim DESC;

    PRINT ranked AS rows;
}
""".strip()

PROBE_SEEDED_PPR_QUERY = """
CREATE OR REPLACE QUERY probe_hipporag_ppr_seeded(
    SET<VERTEX<ProbePassage>> seed_passages,
    INT num_iters = 10,
    FLOAT damping = 0.85
) FOR GRAPH $graphname SYNTAX v2 {
    SumAccum<FLOAT> @seed = 0.0;
    SumAccum<FLOAT> @ppr = 0.0;
    SumAccum<FLOAT> @next_ppr = 0.0;
    SumAccum<INT> @deg = 0;
    SumAccum<FLOAT> @@seed_count = 0.0;
    INT iter = 0;

    seeds = seed_passages;
    seeds = SELECT s FROM seeds:s POST-ACCUM @@seed_count += 1.0;
    seeds = SELECT s FROM seeds:s
        POST-ACCUM
            s.@seed = 1.0 / @@seed_count,
            s.@ppr = 1.0 / @@seed_count;

    all_passages = {ProbePassage.*};
    all_entities = {ProbeEntity.*};
    deg_step = SELECT p FROM all_passages:p -(ProbeMentions:e)- ProbeEntity:t
        ACCUM p.@deg += 1, t.@deg += 1;

    WHILE iter < num_iters DO
        step1 = SELECT t FROM all_passages:s -(ProbeMentions:e)- ProbeEntity:t
            WHERE s.@ppr > 0.0 AND s.@deg > 0
            ACCUM t.@next_ppr += damping * (s.@ppr / s.@deg);
        step2 = SELECT t FROM all_entities:s -(ProbeMentions:e)- ProbePassage:t
            WHERE s.@ppr > 0.0 AND s.@deg > 0
            ACCUM t.@next_ppr += damping * (s.@ppr / s.@deg);

        upd1 = SELECT p FROM all_passages:p
            POST-ACCUM
                p.@ppr = (1.0 - damping) * p.@seed + p.@next_ppr,
                p.@next_ppr = 0.0;
        upd2 = SELECT e FROM all_entities:e
            POST-ACCUM
                e.@ppr = e.@next_ppr,
                e.@next_ppr = 0.0;
        iter = iter + 1;
    END;

    ranked = SELECT p FROM all_passages:p
        WHERE p.@ppr > 0.0
        ORDER BY p.@ppr DESC;

    PRINT ranked AS rows;
}
""".strip()


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def run_local_gate(local_cfg: LocalModelSettings) -> tuple[dict[str, Any], list[float], list[list[float]]]:
    automaton = ahocorasick.Automaton()
    for ent in ENTITIES:
        automaton.add_word(ent["name"], ent["id"])
    automaton.make_automaton()
    matched = [val for _, val in automaton.iter(PASSAGES[0]["text"])]
    assert matched == ["e_bridge"], f"Aho-Corasick mismatch: {matched}"

    embedder = LocalEmbedder(local_cfg.embed_model, local_cfg.embed_dim, local_cfg.device)
    t0 = time.perf_counter()
    passage_texts = [p["text"] for p in PASSAGES]
    passage_vecs = embedder.embed_passages(passage_texts)
    t_passages_ms = round((time.perf_counter() - t0) * 1000, 1)

    t1 = time.perf_counter()
    query_vecs = embedder.embed_queries([QUERY_TEXT])
    t_query_ms = round((time.perf_counter() - t1) * 1000, 1)
    query_vec = query_vecs[0]

    assert len(passage_vecs) == 4 and len(query_vec) == local_cfg.embed_dim
    norms = [math.sqrt(sum(x * x for x in v)) for v in [query_vec, *passage_vecs]]
    for norm in norms:
        assert abs(norm - 1.0) < 1e-2, f"Expected unit norm, got {norm}"

    cos_sims = {p["id"]: round(_cosine(query_vec, vec), 4) for p, vec in zip(PASSAGES, passage_vecs, strict=True)}
    assert max(cos_sims["p1"], cos_sims["p2"]) > cos_sims["p4"], f"Unexpected cosine sims: {cos_sims}"

    reranker = LocalReranker(local_cfg.rerank_model, local_cfg.device)
    t2 = time.perf_counter()
    reranked = reranker.rerank(QUERY_TEXT, PASSAGES)
    t_rerank_ms = round((time.perf_counter() - t2) * 1000, 1)

    rerank_scores = {row["id"]: round(row["rerank_score"], 6) for row in reranked}
    assert reranked[0]["id"] == "p1", f"Expected p1 #1 from reranker, got {reranked[0]['id']} ({rerank_scores})"
    assert rerank_scores["p1"] > rerank_scores["p2"] > rerank_scores["p4"], (
        f"Expected p1 > p2 > p4, got {rerank_scores}"
    )

    gate1 = {
        "ahocorasick_ok": True,
        "embedder_device": embedder.device,
        "embedder_dim": local_cfg.embed_dim,
        "embed_passages_including_load_ms": t_passages_ms,
        "embed_query_ms": t_query_ms,
        "vector_norms": [round(n, 5) for n in norms],
        "cosine_similarities": cos_sims,
        "reranker_device": reranker.device,
        "rerank_including_load_ms": t_rerank_ms,
        "rerank_scores": rerank_scores,
        "rerank_order": [row["id"] for row in reranked],
    }
    return gate1, query_vec, passage_vecs


def run_tigergraph_gate(
    settings: Settings,
    query_vec: list[float],
    passage_vecs: list[list[float]],
) -> dict[str, Any]:
    if settings.graph != "Round2V3":
        raise SystemExit(f"Refusing to run probe on non-Round2V3 graph: {settings.graph}")

    with connect(settings) as conn:
        engine_version = conn.getVer()
        existing_graphs = [g.get("graphName") or g.get("GraphName") for g in conn.listGraphs()]
        ensure_graph(conn)

        native_vector_supported = False
        vector_error: str | None = None
        vector_index_status: Any = None
        installed_query_name = ""
        rows: list[dict[str, Any]] = []

        try:
            conn.runSchemaChange(
                [
                    'ADD VERTEX ProbePassage (PRIMARY_ID id STRING, doc_id STRING, text STRING) WITH primary_id_as_attribute="true"',
                    'ADD VERTEX ProbeEntity (PRIMARY_ID id STRING, name STRING) WITH primary_id_as_attribute="true"',
                    "ADD UNDIRECTED EDGE ProbeMentions (FROM ProbePassage, TO ProbeEntity)",
                ],
                graphName=settings.graph,
            )

            try:
                conn.runSchemaChange(
                    ['ALTER VERTEX ProbePassage ADD VECTOR ATTRIBUTE emb(DIMENSION=512, METRIC="cosine", INDEXTYPE="HNSW")'],
                    graphName=settings.graph,
                )
                vecs_meta = conn.getVertexVectors("ProbePassage")
                native_vector_supported = any(
                    (item[0] if isinstance(item, tuple) else item) == "emb" for item in vecs_meta
                )
            except (TigerGraphException, HTTPError, KeyError, TypeError) as exc:
                native_vector_supported = False
                vector_error = f"{type(exc).__name__}: {exc}"
                print(f"[probe] vector attribute unavailable: {vector_error}", flush=True)

            passage_payload = {}
            for p, vec in zip(PASSAGES, passage_vecs, strict=True):
                attrs: dict[str, Any] = {
                    "doc_id": {"value": p["doc_id"]},
                    "text": {"value": p["text"]},
                }
                if native_vector_supported:
                    attrs["emb"] = {"value": vec}
                passage_payload[p["id"]] = attrs

            entity_payload = {e["id"]: {"name": {"value": e["name"]}} for e in ENTITIES}
            edge_payload = {
                p["id"]: {"ProbeMentions": {"ProbeEntity": {p["entity_id"]: {}}}}
                for p in PASSAGES
            }
            upsert_res = conn.upsertData(
                {
                    "vertices": {"ProbePassage": passage_payload, "ProbeEntity": entity_payload},
                    "edges": {"ProbePassage": edge_payload},
                },
                atomic=True,
                ackAll=True,
            )

            if native_vector_supported:
                for _ in range(30):
                    if conn.getVectorStatus("ProbePassage", "emb"):
                        break
                    time.sleep(1.0)
                vector_index_status = conn.getVectorIndexStatus(settings.graph, "ProbePassage", "emb")
                installed_query_name = "probe_hipporag_ppr"
                try:
                    install_queries(conn, {installed_query_name: PROBE_VECTOR_PPR_QUERY})
                except Exception as exc:
                    resp = getattr(exc.__cause__, "response", None)
                    print(f"[probe] install_queries failed: {exc} | body: {getattr(resp, 'text', exc.__cause__)}", flush=True)
                    raise
                raw = conn.runInstalledQuery(
                    installed_query_name,
                    params={"query_vec": query_vec, "top_k": 1, "num_iters": 10, "damping": 0.85},
                    timeout=30_000,
                )
            else:
                installed_query_name = "probe_hipporag_ppr_seeded"
                try:
                    install_queries(conn, {installed_query_name: PROBE_SEEDED_PPR_QUERY})
                except Exception as exc:
                    resp = getattr(exc.__cause__, "response", None)
                    print(f"[probe] install_queries failed: {exc} | body: {getattr(resp, 'text', exc.__cause__)}", flush=True)
                    raise
                raw = conn.runInstalledQuery(
                    installed_query_name,
                    params={"seed_passages": [("p1",)], "num_iters": 10, "damping": 0.85},
                    timeout=30_000,
                )

            rows = raw[0]["rows"]
            by_id = {}
            for row in rows:
                vid = row.get("v_id") or row.get("id")
                attrs = row.get("attributes", {})
                by_id[vid] = {
                    "id": vid,
                    "doc_id": attrs.get("doc_id"),
                    "ppr_score": float(attrs.get("@ppr", 0.0)),
                    "vec_sim": float(attrs.get("@vec_sim", 0.0)),
                }
            assert "p1" in by_id and by_id["p1"]["ppr_score"] > 0.0, f"Missing/zero p1: {rows}"
            assert "p3" in by_id and by_id["p3"]["ppr_score"] > 0.0, f"2-hop bridge p3 missing/zero: {rows}"
            assert by_id.get("p4", {}).get("ppr_score", 0.0) == 0.0, f"Unrelated p4 got PPR>0: {rows}"
            if native_vector_supported:
                assert by_id["p1"]["vec_sim"] > 0.0, f"Expected p1 vec_sim > 0: {rows}"

            return {
                "graph": settings.graph,
                "engine_version": engine_version,
                "existing_graphs_before": existing_graphs,
                "native_vector_supported": native_vector_supported,
                "vector_error": vector_error,
                "vector_index_status": vector_index_status,
                "upsert_result": upsert_res,
                "installed_query": installed_query_name,
                "ppr_rows": rows,
            }
        finally:
            if installed_query_name:
                try:
                    conn.gsql(f"USE GRAPH {settings.graph}\nDROP QUERY {installed_query_name}")
                except Exception:
                    pass
            try:
                conn.runSchemaChange(
                    [
                        "DROP EDGE ProbeMentions",
                        "DROP VERTEX ProbePassage",
                        "DROP VERTEX ProbeEntity",
                    ],
                    graphName=settings.graph,
                )
            except Exception:
                pass
            schema_after = conn.getSchema(udts=False, force=True)
            remaining_probe = [
                v["Name"] for v in schema_after.get("VertexTypes", []) if v["Name"].startswith("Probe")
            ] + [
                e["Name"] for e in schema_after.get("EdgeTypes", []) if e["Name"].startswith("Probe")
            ]
            if remaining_probe:
                raise RuntimeError(f"Probe cleanup left types behind: {remaining_probe}")


def main() -> None:
    local_cfg = LocalModelSettings.load()
    settings = Settings.load()

    gate1, query_vec, passage_vecs = run_local_gate(local_cfg)
    gate2 = run_tigergraph_gate(settings, query_vec, passage_vecs)
    gate2["cleanup_verified"] = True

    report = {"gate1_local_m5": gate1, "gate2_tigergraph": gate2}
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
