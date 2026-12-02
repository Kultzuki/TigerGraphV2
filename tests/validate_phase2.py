"""Phase 2 validation: offline mention/table checks and live Round2V3 HippoRAG 2 PPR + Table Inspector."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from round2.claim_build import build_claim_layer
from round2.config import CLAIM_CACHE_DIR, ROOT, Settings
from round2.corpus import Document, read_corpus
from round2.dataset import CorpusModel
from round2.evidence_tools import EvidenceTools
from round2.graph import connect
from round2.hipporag_build import HIPPO_BUILD, build_mention_layer
from round2.local_models import warmup_local_models
from round2.tables import inspect_tables_from_passages
from round2.trace import TraceRecorder


def _passage_dicts(doc: Document) -> list[dict]:
    return [
        {
            "doc_id": doc.id,
            "passage_id": p.id,
            "start_offset": p.start,
            "end_offset": p.end,
            "section": p.section,
            "text": p.text,
        }
        for p in doc.passages()
    ]


def _verify_table_offsets(doc_text: str, result_rows: list[dict]) -> None:
    for row in result_rows:
        for ref in row.get("references", ()):
            assert doc_text[ref["start_offset"] : ref["end_offset"]] == ref["text"], (
                f"Table offset mismatch at {ref['doc_id']} {ref['start_offset']}:{ref['end_offset']}"
            )


def run_offline() -> dict:
    corpus_path = ROOT / "hackathon-resources-round2/corpus.jsonl"
    documents, _ = read_corpus(corpus_path)
    docs_by_id = {d.id: d for d in documents}
    docs_by_title = {d.title: d for d in documents}
    corpus = CorpusModel(documents).graph

    schema_sha = hashlib.sha256((ROOT / "graph/evidence_schema.gsql").read_bytes()).hexdigest()
    claims, _ = build_claim_layer(documents, corpus, CLAIM_CACHE_DIR, schema_sha, max_workers=4)

    t0 = time.perf_counter()
    hippo, audit = build_mention_layer(corpus, claims)
    mention_s = round(time.perf_counter() - t0, 3)

    print(
        f"[Offline Mentions] time={mention_s}s total_edges={audit['total_edges']:,} "
        f"counts={audit['edge_counts']}"
    )
    print(f"[Offline Mentions] top_entities={audit['top_entities'][:8]}")

    assert mention_s < 5.0, f"Mention builder too slow: {mention_s}s"
    assert audit["edge_counts"]["PassageMentionsPerson"] > 40_000
    assert audit["edge_counts"]["PassageMentionsEvent"] > 5_000
    # Ensure noisy 1-word Film hubs ("Black", "Friday", "Josh", "Raja") are suppressed
    black_deg = sum(1 for _, tgt in hippo.edges["PassageMentionsFilm"] if tgt == "Q515416")
    assert black_deg <= 5, f"Noisy single-word Film hub 'Black' leaked: degree={black_deg}"

    # Table Inspector on Q116495941 (2024 Men's 400m)
    d_400m = docs_by_id["Q116495941"]
    p_400m = _passage_dicts(d_400m)
    ov_400m = inspect_tables_from_passages(d_400m.id, d_400m.title, p_400m, mode="overview")
    # Heats 1..6 are table indices 2..7 (after WR/OR/WL table 0 and Area records table 1)
    heats_all = inspect_tables_from_passages(
        d_400m.id, d_400m.title, p_400m, table_indices=[2, 3, 4, 5, 6, 7], limit=100
    )
    heats_started = inspect_tables_from_passages(
        d_400m.id, d_400m.title, p_400m, table_indices=[2, 3, 4, 5, 6, 7], exclude_contains="DNS", limit=100
    )
    _verify_table_offsets(d_400m.text, heats_all.rows)
    print(
        f"[Offline Table Q116495941] tables={ov_400m.summary['total_tables']} "
        f"heats_listed={heats_all.summary['matched_row_count']} "
        f"heats_started={heats_started.summary['matched_row_count']} "
        f"markers={heats_all.summary['status_marker_counts']}"
    )
    assert heats_all.summary["matched_row_count"] == 46
    assert heats_started.summary["matched_row_count"] == 45
    assert heats_all.summary["status_marker_counts"].get("DNS") == 1
    assert heats_all.summary["status_marker_counts"].get("DNF") == 1

    # Table Inspector on Q1056853 (In the Mood for Love)
    d_film = docs_by_id["Q1056853"]
    p_film = _passage_dicts(d_film)
    film_tbl = inspect_tables_from_passages(d_film.id, d_film.title, p_film, mode="rows", limit=100)
    _verify_table_offsets(d_film.text, film_tbl.rows)
    assert film_tbl.summary["total_tables"] == 1
    assert film_tbl.summary["matched_row_count"] == 44

    # Table Inspector on Q1252563 (Douglas Wick filmography containing Working Girl)
    d_wick = docs_by_id["Q1252563"]
    p_wick = _passage_dicts(d_wick)
    wick_film = inspect_tables_from_passages(d_wick.id, d_wick.title, p_wick, contains="Working Girl")
    _verify_table_offsets(d_wick.text, wick_film.rows)
    assert wick_film.summary["matched_row_count"] >= 1

    # Unseen non-Olympic Markdown table check
    unseen_doc = Document(
        "UNSEEN-TBL-01",
        "Harbor Bridge Telemetry",
        "Bridge Span 3 Log\n\n| Sensor | LatencyMs | Status |\n| --- | --- | --- |\n"
        "| S-101 | 12.5 | OK |\n| S-102 | 18.0 | OK |\n| S-103 | 9.5 | WARN |\n",
        "", "", "", False, (), 0,
    )
    unseen_res = inspect_tables_from_passages(
        unseen_doc.id, unseen_doc.title, _passage_dicts(unseen_doc), numeric_column="LatencyMs", deduplicate_by="Status"
    )
    _verify_table_offsets(unseen_doc.text, unseen_res.rows)
    assert unseen_res.summary["distinct_count"] == 2
    assert unseen_res.summary["numeric_summary"]["min"] == 9.5
    assert unseen_res.summary["numeric_summary"]["max"] == 18.0

    print("All offline Phase 2 checks PASSED!")
    return {
        "mention_build_s": mention_s,
        "mention_audit": {k: v for k, v in audit.items() if k != "dataset_sha256"},
        "wick_working_girl_rows": wick_film.summary["matched_row_count"],
    }


def run_live() -> dict:
    settings = Settings.load()
    if settings.graph != "Round2V3":
        raise SystemExit(f"Refusing to run live Phase 2 validation on non-Round2V3 graph: {settings.graph}")

    out_dir = ROOT / "outputs/phase2-validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    req_log = out_dir / "tigergraph.requests.jsonl"
    if req_log.exists():
        req_log.unlink()
    trace = TraceRecorder("phase2-live-validation", req_log)

    with connect(settings) as conn:
        hippo_markers = conn.getVertices(HIPPO_BUILD, limit=2)
        assert len(hippo_markers) == 1 and hippo_markers[0]["attributes"].get("verified") is True, (
            f"Round2HippoBuild not verified: {hippo_markers}"
        )
        vec_ready = conn.getVectorStatus("Passage", "emb")
        vec_idx_status = conn.getVectorIndexStatus(settings.graph, "Passage", "emb")
        assert vec_ready is True, "Passage.emb HNSW vector index not ready"
        assert not (isinstance(vec_idx_status, dict) and vec_idx_status.get("NeedRebuildServers")), (
            f"Passage.emb needs rebuild: {vec_idx_status}"
        )

        warmup_local_models()
        tools = EvidenceTools(conn, trace)
        queries = [
            (
                "narrative_100m_2024",
                "Why did Noah Lyles win gold over Kishane Thompson in the 2024 men's 100 metres final?",
                {"limit": 5},
                "Q116495917",
            ),
            (
                "causal_romankov_1984",
                "Why was Aleksandr Romankov absent from the 1984 Olympic men's foil?",
                {"limit": 8},
                {"Q5443136"},
            ),
            (
                "multihop_spielberg_film",
                "Which Steven Spielberg film grossed less than twice its budget?",
                {"limit": 8},
                None,
            ),
            (
                "scoped_source_record",
                "Why does a July 28 newsletter report 42 competitors for women's 10 metre air pistol?",
                {"document_kind": "source_record", "limit": 5},
                {"SYN-LA28-S004", "SYN-LA28-S024", "SYN-LA28-S039"},
            ),
            (
                "scoped_doc_ids",
                "Why was the women's triple jump podium at the 2028 Summer Olympics changed?",
                {"doc_ids": ["SYN-LA28-020"], "limit": 5},
                {"SYN-LA28-020"},
            ),
            (
                "pure_vector_only",
                "Why was the men's 63.5 kg boxing competition suspended on its first day?",
                {"lex_top_k": 0, "limit": 5},
                {"SYN-LA28-106"},
            ),
        ]

        hippo_report: dict[str, dict] = {}
        for name, qtext, kwargs, expected_docs in queries:
            res = tools.hipporag_search(qtext, **kwargs)
            returned_docs = [r["doc_id"] for r in res.rows]
            if expected_docs is not None:
                if isinstance(expected_docs, str):
                    expected_set = {expected_docs}
                else:
                    expected_set = set(expected_docs)
                assert expected_set & set(returned_docs), (
                    f"[{name}] expected one of {sorted(expected_set)} in {returned_docs}"
                )
            if name == "scoped_source_record":
                assert all(r["document_kind"] == "source_record" for r in res.rows)
            if name == "scoped_doc_ids":
                assert set(returned_docs) == {"SYN-LA28-020"}
            if name == "pure_vector_only":
                assert res.summary["lexical_seeds"] == 0
                assert res.summary["vector_seeds"] > 0
            hippo_report[name] = {
                "returned": len(res.rows),
                "top_docs": returned_docs[:5],
                "vector_seeds": res.summary["vector_seeds"],
                "lexical_seeds": res.summary["lexical_seeds"],
                "bridge_entities": res.summary["bridge_entities"][:5],
                "top_scores": res.rows[0]["scores"] if res.rows else None,
            }
            print(
                f"[Live HippoRAG {name}] docs={returned_docs[:4]} "
                f"vec={res.summary['vector_seeds']} lex={res.summary['lexical_seeds']} "
                f"bridges={len(res.summary['bridge_entities'])}"
            )

        # Live Table Inspector checks
        t_400m = tools.inspect_tables("Q116495941", table_indices=[2, 3, 4, 5, 6, 7], exclude_contains="DNS", limit=100)
        assert t_400m.summary["matched_row_count"] == 45
        t_film = tools.inspect_tables("Q1056853", mode="rows", limit=100)
        assert t_film.summary["matched_row_count"] == 44

        # Verify request log has zero 512-float arrays
        log_lines = req_log.read_text(encoding="utf-8").splitlines()
        assert len(log_lines) == trace.graph_calls
        for line in log_lines:
            rec = json.loads(line)
            qvec = rec.get("params", {}).get("query_vec")
            if qvec is not None:
                assert isinstance(qvec, dict) and "dim" in qvec and "sha256" in qvec

        rerank_ms = [s["ms"] for s in trace.steps if s.get("tool") == "rerank_passages"]
        embed_ms = [s["ms"] for s in trace.steps if s.get("tool") == "embed_query"]
        rerank_p50_ms = round(statistics.median(rerank_ms), 1) if rerank_ms else 0.0
        embed_max_ms = max(embed_ms) if embed_ms else 0
        print(
            f"[Live Timings] rerank_passages p50={rerank_p50_ms} ms (all={rerank_ms}), "
            f"embed_query max={embed_max_ms} ms (all={embed_ms})"
        )

        report = {
            "graph": settings.graph,
            "hippo_marker": hippo_markers[0]["attributes"],
            "vector_ready": vec_ready,
            "vector_index_status": vec_idx_status,
            "hipporag_queries": hippo_report,
            "table_inspector": {
                "Q116495941_heats_started": t_400m.summary["matched_row_count"],
                "Q1056853_accolades": t_film.summary["matched_row_count"],
            },
            "timings": {
                "rerank_passages_ms": rerank_ms,
                "rerank_passages_p50_ms": rerank_p50_ms,
                "embed_query_ms": embed_ms,
                "embed_query_max_ms": embed_max_ms,
            },
            "graph_calls": trace.graph_calls,
        }
        report_path = out_dir / "report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved live Phase 2 validation report to {report_path}")
        print("All live Phase 2 assertions PASSED!")
        return report


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--offline", action="store_true")
    group.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.offline:
        run_offline()
    else:
        run_live()


if __name__ == "__main__":
    main()
