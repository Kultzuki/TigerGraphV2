import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from round2.config import LocalModelSettings
from round2.corpus import Document, parse_infoboxes, stable_id
from round2.dataset import CorpusModel, Dataset
from round2.evidence_tools import EvidenceTools
from round2.graph import GraphError
from round2.hipporag_build import (
    HIPPO_PPR_QUERY,
    build_mention_layer,
    build_passage_embeddings,
)
from round2.ingest import (
    ensure_vector_attribute,
    schema_definitions,
    undirected_edge_names,
    verify_relationships,
)
from round2.local_models import (
    LocalEmbedder,
    clear_model_cache,
    get_embedder,
    get_reranker,
)
from round2.passages import build_index
from round2.tables import inspect_tables_from_passages, parse_document_tables
from round2.trace import TraceRecorder


class Phase2LocalModelsTests(unittest.TestCase):
    def tearDown(self):
        clear_model_cache()

    def test_singletons_and_length_sorted_batching(self):
        cfg = LocalModelSettings(embed_dim=64, device="cpu")
        e1 = get_embedder(cfg)
        e2 = get_embedder(cfg)
        self.assertIs(e1, e2)
        r1 = get_reranker(cfg)
        r2 = get_reranker(cfg)
        self.assertIs(r1, r2)

        texts = ["long " * 40, "short", "medium text here", "x", "another " * 10]
        mock_st = MagicMock()
        mock_st.encode.side_effect = lambda batch, **kwargs: np.asarray(
            [[float(len(t)), *[0.0] * 63] for t in batch], dtype=np.float32
        )
        with patch("sentence_transformers.SentenceTransformer", return_value=mock_st):
            embedder = LocalEmbedder(dim=64, device="cpu")
            vecs = embedder.embed_passages(texts, batch_size=2, sort_by_length=True)
        self.assertEqual([v[0] for v in vecs], [float(len(t)) for t in texts])


class Phase2MentionAndEmbeddingTests(unittest.TestCase):
    def test_mention_precision_diacritics_and_structural_links(self):
        film_text = "[Infobox film]\n  name: Black\n  director: Sanjay Leela Bhansali\n\nBlack is a 2005 drama."
        fb, fbs = parse_infoboxes("F1", film_text)
        film_doc = Document("F1", "Black", film_text, "", "", "", False, fb, fbs)

        film2_text = "[Infobox film]\n  name: Jurassic Park\n  director: Steven Spielberg\n\nJurassic Park opened in 1993."
        f2b, f2bs = parse_infoboxes("F2", film2_text)
        film2_doc = Document("F2", "Jurassic Park", film2_text, "", "", "", False, f2b, f2bs)

        noise_text = (
            "The room was dark on a black friday when Roland Kokeny visited Jurassic Park with Steven Spielberg."
        )
        noise_doc = Document("N1", "Noise Note", noise_text, "", "", "", False, (), 0)

        ev_text = (
            "[Infobox Olympic event]\n  event: Men's K-2 1000 metres\n  gold: Rudolf Dombi Roland Kökény\n"
            "  goldNOC: HUN\n\nRudolf Dombi and Roland Kökény won gold."
        )
        eb, ebs = parse_infoboxes("E1", ev_text)
        ev_doc = Document("E1", "Canoeing at the 2012 Summer Olympics – Men's K-2 1000 metres", ev_text, "", "", "", False, eb, ebs)

        corpus = CorpusModel([film_doc, film2_doc, noise_doc, ev_doc]).graph
        layer, audit = build_mention_layer(corpus)

        noise_pid = noise_doc.passages()[0].id
        mentioned_films_in_noise = {t for s, t in layer.edges["PassageMentionsFilm"] if s == noise_pid}
        self.assertNotIn("F1", mentioned_films_in_noise)  # "black" lowercase single-word ignored
        self.assertIn("F2", mentioned_films_in_noise)     # "Jurassic Park" exact multi-word matched

        # Film F1 still linked to its own infobox/lead passage structurally
        f1_pids = {p.id for p in film_doc.passages()}
        self.assertTrue(any((pid, "F1") in layer.edges["PassageMentionsFilm"] for pid in f1_pids))

        # Diacritic folding matched "Roland Kokeny" in noise_doc to "Roland Kökény"
        kokeny_ids = [pid for pid, p in corpus.vertices["Person"].items() if "kokeny" in p["name_key"]]
        self.assertEqual(len(kokeny_ids), 1)
        self.assertIn((noise_pid, kokeny_ids[0]), layer.edges["PassageMentionsPerson"])
        self.assertGreater(audit["total_edges"], 0)

    def test_passage_embedding_cache_hit_and_invalidation(self):
        doc = Document("D1", "Title", "Passage one.", "", "", "", False, (), 0)
        corpus = CorpusModel([doc]).graph
        fake_embedder = Mock(device="cpu")
        fake_embedder.embed_passages.return_value = [[0.5] * 8]

        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            cfg1 = LocalModelSettings(embed_model="m1", embed_dim=8, device="cpu")
            vecs1, aud1 = build_passage_embeddings(corpus, cache, cfg1, embedder=fake_embedder)
            self.assertFalse(aud1["cache_hit"])
            self.assertEqual(len(vecs1), 1)
            self.assertEqual(fake_embedder.embed_passages.call_count, 1)

            vecs2, aud2 = build_passage_embeddings(corpus, cache, cfg1, embedder=fake_embedder)
            self.assertTrue(aud2["cache_hit"])
            self.assertEqual(vecs1, vecs2)
            self.assertEqual(fake_embedder.embed_passages.call_count, 1)

            cfg2 = LocalModelSettings(embed_model="m2", embed_dim=8, device="cpu")
            _, aud3 = build_passage_embeddings(corpus, cache, cfg2, embedder=fake_embedder)
            self.assertFalse(aud3["cache_hit"])
            self.assertEqual(fake_embedder.embed_passages.call_count, 2)


class Phase2TableInspectorTests(unittest.TestCase):
    def test_headered_headerless_multipassage_and_aggregation(self):
        # Construct a document with an infobox, an image-caption pipe leak, a headerless heat table spanning 2 passages,
        # and a Markdown headered table with clock times.
        p0_text = "[Infobox Olympic event]\n  event: Men's 400m\n\n"
        p1_text = (
            "Heats\n"
            " home in Hope|left\n"
            "Heat 1\n"
            "1 | 6 | Matthew Hudson-Smith | GBR | 44.78 | Q\n"
            "2 | 3 | Christopher Bailey | USA | 44.89 | Q\n"
        )
        p2_text = (
            "3 | 4 | Steven Gardiner | BAH | DNS\n"
            "4 | 5 | Zablon Ekwam | KEN | DNF\n\n"
            "Distance Summary\n"
            "| Runner | Time |\n"
            "| --- | --- |\n"
            "| Alice | 1:02.50 |\n"
            "| Bob | 1:01.25 |\n"
        )
        full = p0_text + p1_text + p2_text
        passages = [
            {
                "doc_id": "D1",
                "passage_id": stable_id("D1", 0, len(p0_text)),
                "start_offset": 0,
                "end_offset": len(p0_text),
                "section": "infobox",
                "text": p0_text,
            },
            {
                "doc_id": "D1",
                "passage_id": stable_id("D1", len(p0_text), len(p0_text) + len(p1_text)),
                "start_offset": len(p0_text),
                "end_offset": len(p0_text) + len(p1_text),
                "section": "body",
                "text": p1_text,
            },
            {
                "doc_id": "D1",
                "passage_id": stable_id("D1", len(p0_text) + len(p1_text), len(full)),
                "start_offset": len(p0_text) + len(p1_text),
                "end_offset": len(full),
                "section": "body",
                "text": p2_text,
            },
        ]

        tables, headings = parse_document_tables("D1", "Men's 400m", passages)
        self.assertEqual(len(tables), 2)
        self.assertIn("Heat 1", headings)
        self.assertFalse(tables[0].has_header)
        self.assertEqual(len(tables[0].rows), 4)
        self.assertEqual(len(tables[0].passage_ids), 2)  # spans p1 and p2
        self.assertTrue(tables[1].has_header)
        self.assertEqual(tables[1].headers, ("Runner", "Time"))
        self.assertEqual(len(tables[1].rows), 2)

        # Verify 100% verbatim offsets on every row
        for tbl in tables:
            for row in tbl.rows:
                self.assertEqual(full[row.start_offset : row.end_offset], row.raw_line)

        # Overview mode
        overview = inspect_tables_from_passages("D1", "Men's 400m", passages)
        self.assertEqual(overview.coverage.unit, "table")
        self.assertEqual(len(overview.rows), 2)

        # Filter out DNS from table 0 -> 3 starters
        starters = inspect_tables_from_passages(
            "D1", "Men's 400m", passages, table_indices=[0], exclude_contains="DNS"
        )
        self.assertEqual(starters.summary["matched_row_count"], 3)
        self.assertEqual(starters.summary["status_marker_counts"], {"Q": 2, "DNF": 1})

        # Numeric clock-time summary on table 1
        timed = inspect_tables_from_passages(
            "D1", "Men's 400m", passages, table_indices=[1], numeric_column="Time", deduplicate_by="Runner"
        )
        self.assertEqual(timed.summary["distinct_count"], 2)
        self.assertAlmostEqual(timed.summary["numeric_summary"]["min"], 61.25)
        self.assertAlmostEqual(timed.summary["numeric_summary"]["max"], 62.50)


class Phase2ToolsAndIngestTests(unittest.TestCase):
    def test_hipporag_search_rrf_rerank_and_compact_logging(self):
        p1_text = "Heat 1 had 47 total starters across 6 heats."
        p2_text = "Matej Dvoracek trains in Prague with coach Elena Vasquez."
        p1_id = stable_id("D1", 0, len(p1_text))
        p2_id = stable_id("D2", 0, len(p2_text))

        graph = Dataset()
        graph.vertex("Document", "D1", title="400m Results", kind="event")
        graph.vertex("Document", "D2", title="Athlete Bio", kind="person")
        graph.vertex("Passage", p1_id, doc_id="D1", start_offset=0, end_offset=len(p1_text), section="body", text=p1_text)
        graph.vertex("Passage", p2_id, doc_id="D2", start_offset=0, end_offset=len(p2_text), section="body", text=p2_text)

        sha = "a" * 64
        with TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "passages.sqlite3"
            req_log = Path(tmp) / "requests.jsonl"
            build_index(idx_path, graph, sha)
            trace = TraceRecorder("q-test", req_log)

            fake_embedder = Mock()
            fake_embedder.embed_queries.return_value = [[0.1] * 16]
            fake_reranker = Mock()
            fake_reranker.score.return_value = [0.2, 0.95]  # promote p2 (ppr_bridge) above p1!

            conn = Mock()
            conn.runInstalledQuery.return_value = [
                {
                    "rows": [
                        {
                            "v_id": p1_id,
                            "attributes": {
                                "id": p1_id, "doc_id": "D1", "start_offset": 0, "end_offset": len(p1_text),
                                "section": "body", "text": p1_text,
                                "@ppr": 0.45, "@vec_sim": 0.82, "@seed": 0.9, "@is_lex_seed": True,
                            },
                        },
                        {
                            "v_id": p2_id,
                            "attributes": {
                                "id": p2_id, "doc_id": "D2", "start_offset": 0, "end_offset": len(p2_text),
                                "section": "body", "text": p2_text,
                                "@ppr": 0.21, "@vec_sim": 0.0, "@seed": 0.0, "@is_lex_seed": False,
                            },
                        },
                    ],
                    "documents": [
                        {"v_id": "D1", "attributes": {"id": "D1", "title": "400m Results", "kind": "event"}},
                        {"v_id": "D2", "attributes": {"id": "D2", "title": "Athlete Bio", "kind": "person"}},
                    ],
                    "bridge_entities": [
                        {"entity_type": "Person", "entity_id": "P1", "label": "Matej Dvoracek", "score": 0.35}
                    ],
                    "builds": [{"v_id": "corpus", "attributes": {"id": "corpus", "corpus_sha256": sha, "verified": True}}],
                    "hippo_builds": [{"v_id": "corpus", "attributes": {"id": "corpus", "corpus_sha256": sha, "verified": True}}],
                }
            ]

            tools = EvidenceTools(conn, trace, index_path=idx_path, embedder=fake_embedder, reranker=fake_reranker)
            res = tools.hipporag_search("How many total starters were in Heat 1?", limit=2, rerank=True)

        self.assertEqual([r["passage_id"] for r in res.rows], [p2_id, p1_id])
        self.assertIn("ppr_bridge", res.rows[0]["retrieval_sources"])
        self.assertEqual(res.summary["bridge_entities"][0]["label"], "Matej Dvoracek")
        gsql_step = next(s for s in trace.steps if s["tool"] == "run_gsql")
        self.assertEqual(gsql_step["query"], HIPPO_PPR_QUERY)
        self.assertEqual(gsql_step["params"]["query_vec"]["dim"], 16)
        self.assertIn("sha256", gsql_step["params"]["query_vec"])

    def test_schema_undirected_and_vector_helpers(self):
        _, edge_ddl, _ = schema_definitions()
        undirected = undirected_edge_names(edge_ddl)
        self.assertEqual(
            undirected,
            {"PassageMentionsPerson", "PassageMentionsFilm", "PassageMentionsOffice", "PassageMentionsEvent"},
        )

        conn = Mock(graphname="Round2V3")
        conn.getVertexVectors.side_effect = [[], [("emb",)]]
        ensure_vector_attribute(conn, "Passage", "emb", 512)
        conn.runSchemaChange.assert_called_once()
        # Idempotent on second call when attribute already exists
        conn.getVertexVectors.side_effect = [[("emb",)]]
        ensure_vector_attribute(conn, "Passage", "emb", 512)
        self.assertEqual(conn.runSchemaChange.call_count, 1)

        # Undirected relationship verification uses round2_undirected_relationships
        graph = Dataset()
        graph.vertex("Passage", "p1")
        graph.vertex("Person", "per1")
        graph.edge("PassageMentionsPerson", "p1", "per1")
        conn.runInstalledQuery.return_value = [
            {"rows": [{"edge_type": "PassageMentionsPerson", "source_id": "p1", "target_id": "per1"}]}
        ]
        with TemporaryDirectory() as tmp:
            trace = TraceRecorder("verify", Path(tmp) / "req.jsonl")
            total, _ = verify_relationships(
                conn,
                trace,
                graph,
                {"PassageMentionsPerson": ("Passage", "Person")},
                undirected_edges={"PassageMentionsPerson"},
            )
        self.assertEqual(total, 1)
        self.assertEqual(conn.runInstalledQuery.call_args.args[0], "round2_undirected_relationships")

    def test_inspect_tables_tool_calls_tigergraph_document_passages(self):
        p_text = "Year | Film | Credit\n1985 | Cocoon | Director"
        pid = stable_id("D_RON", 0, len(p_text))
        payload = {
            "rows": [
                {
                    "v_id": pid,
                    "attributes": {
                        "id": pid,
                        "doc_id": "D_RON",
                        "start_offset": 0,
                        "end_offset": len(p_text),
                        "section": "body",
                        "text": p_text,
                    },
                }
            ],
            "documents": [
                {
                    "v_id": "D_RON",
                    "attributes": {
                        "id": "D_RON",
                        "title": "Ron Howard",
                        "kind": "person",
                        "character_count": len(p_text),
                    },
                }
            ],
        }
        conn = Mock()
        conn.runInstalledQuery.return_value = [payload]
        with TemporaryDirectory() as tmp:
            trace = TraceRecorder("tbl", Path(tmp) / "req.jsonl")
            tools = EvidenceTools(conn, trace)
            res = tools.inspect_tables("D_RON", contains="Cocoon")
        self.assertEqual(len(res.rows), 1)
        self.assertEqual(res.rows[0]["fields"]["Film"], "Cocoon")
        self.assertEqual(conn.runInstalledQuery.call_args.args[0], "round2_document_passages")

    def test_repeated_subheadings_and_overview_sample_rows_preserved(self):
        from round2.corpus import stable_id
        from round2.tables import parse_document_tables
        from round2.tool_schemas import format_tool_observation

        body = (
            "Heats\n\nHeat 1\n1 | Alice Smith | 10.1\n2 | Bob Jones | 10.2\n3 | Carol Lee | DNS\n\n"
            "Repechage\n\nHeat 1\n1 | Carol Lee | 10.5\n2 | Dave Kim | 10.6\n"
        )
        pid = stable_id("D1", 0, len(body))
        passages = [{"passage_id": pid, "doc_id": "D1", "section": "body", "start_offset": 0, "end_offset": len(body), "text": body}]
        tables, section_headings = parse_document_tables("D1", "Doc", passages)
        self.assertEqual(len(tables), 2)
        self.assertEqual(section_headings, ["Heats", "Heat 1", "Repechage", "Heat 1"])

        conn = MagicMock()
        conn.runInstalledQuery.return_value = [{
            "documents": [{"v_id": "D1", "attributes": {"id": "D1", "title": "Doc", "kind": "event", "character_count": len(body)}}],
            "rows": [{"v_id": pid, "attributes": {
                "id": pid, "doc_id": "D1", "section": "body",
                "start_offset": 0, "end_offset": len(body), "text": body,
            }}],
        }]
        with TemporaryDirectory() as tmp:
            trace = TraceRecorder("t-table-ov", Path(tmp) / "req.jsonl")
            tools = EvidenceTools(conn, trace)
            res = tools.inspect_tables("D1", mode="overview")
            rows_res = tools.inspect_tables("D1", table_indices=[0], exclude_contains="DNS")
        obs = format_tool_observation("inspect_tables", res)
        self.assertEqual(len(obs["rows"][0]["sample_rows"]), 3)
        self.assertEqual(obs["rows"][0]["sample_rows"][-1], ["3", "Carol Lee", "DNS"])
        self.assertEqual(obs["rows"][0]["status_marker_counts"], {"DNS": 1})
        self.assertEqual(obs["rows"][0]["rows_overlapping_earlier_tables"], 0)
        self.assertEqual(obs["rows"][1]["rows_overlapping_earlier_tables"], 1)
        self.assertEqual(rows_res.summary["total_rows_in_selected_tables"], 3)
        self.assertEqual(rows_res.summary["matched_row_count"], 2)
        self.assertEqual(rows_res.summary["excluded_row_count"], 1)

    def test_hipporag_auto_enrichment_budget_guard_and_low_confidence(self):
        from round2.tool_schemas import extract_doc_ids

        sha = "b" * 64

        def make_env(tmp_dir: str, docs_spec: list[tuple[str, str, str, str, str]], *, max_graph_calls: int | None = None):
            idx_path = Path(tmp_dir) / "passages.sqlite3"
            req_log = Path(tmp_dir) / "requests.jsonl"
            graph = Dataset()
            rows_payload = []
            docs_payload = []
            for doc_id, title, kind, section, body in docs_spec:
                pid = stable_id(doc_id, 0, len(body))
                graph.vertex("Document", doc_id, title=title, kind=kind)
                graph.vertex("Passage", pid, doc_id=doc_id, start_offset=0, end_offset=len(body), section=section, text=body)
                rows_payload.append({
                    "v_id": pid,
                    "attributes": {
                        "id": pid, "doc_id": doc_id, "start_offset": 0, "end_offset": len(body),
                        "section": section, "text": body,
                        "@ppr": 0.4, "@vec_sim": 0.7, "@seed": 0.5, "@is_lex_seed": False,
                    },
                })
                docs_payload.append({"v_id": doc_id, "attributes": {"id": doc_id, "title": title, "kind": kind}})
            build_index(idx_path, graph, sha)
            trace = TraceRecorder("q-enrich", req_log, max_graph_calls=max_graph_calls)
            hippo_payload = {
                "rows": rows_payload,
                "documents": docs_payload,
                "bridge_entities": [],
                "builds": [{"v_id": "corpus", "attributes": {"id": "corpus", "corpus_sha256": sha, "verified": True}}],
                "hippo_builds": [{"v_id": "corpus", "attributes": {"id": "corpus", "corpus_sha256": sha, "verified": True}}],
            }
            return idx_path, req_log, trace, hippo_payload

        # 1. Film (non-infobox vs infobox) + source_record 1-hop enrichment and TraceRecorder 1-to-1 logging
        with TemporaryDirectory() as tmp:
            specs = [
                ("F_INFO", "Infobox Film", "film", "infobox", "director: A"),
                ("F_PLOT1", "Plot Film 1", "film", "body", "Plot summary one."),
                ("F_PLOT2", "Plot Film 2", "film", "body", "Plot summary two."),
                ("SR1", "LA28 Note", "source_record", "body", "Newsletter note."),
            ]
            idx_path, req_log, trace, hippo_payload = make_env(tmp, specs, max_graph_calls=10)
            fake_embedder = Mock()
            fake_embedder.embed_queries.return_value = [[0.1] * 8]
            fake_reranker = Mock()
            fake_reranker.score.return_value = [0.9, 0.85, 0.8, 0.75]

            def fake_query(name, params, timeout=30000):
                if name == HIPPO_PPR_QUERY:
                    return [hippo_payload]
                if name == "round2_film_credits_batch":
                    fids = params["film_ids"]
                    return [{
                        "rows": [
                            {"v_id": fid, "attributes": {"id": fid, "doc_id": fid, "name": f"Title {fid}", "release_raw": "2001"}}
                            for fid in fids
                        ],
                        "credits": [
                            {"v_id": f"c_{fid}", "attributes": {"id": f"c_{fid}", "doc_id": fid, "role": "composer", "name": "A. R. Rahman", "state": "reported", "start_offset": 0}}
                            for fid in fids
                        ],
                        "people": [],
                    }]
                if name == "round2_claim_events":
                    return [{
                        "rows": [{"v_id": "EV1", "attributes": {"id": "EV1", "games_id": "2028-summer", "series_id": "s1"}}],
                        "series": [{"v_id": "s1", "attributes": {"id": "s1", "sport": "shooting", "season": "summer"}}],
                        "records": [{"v_id": "r1", "attributes": {"event_id": "EV1", "doc_id": "EV_DOC1", "source_label": "Women's 10m air pistol", "competitors_state": "reported", "competitors_secondary": -1, "nations_state": "missing", "teams_state": "missing"}}],
                        "people": [{"v_id": "P1", "attributes": {"id": "P1", "name": "Jane Doe"}}],
                        "person_links": [{"claim_id": "cl1", "subject_id": "P1"}],
                        "event_links": [{"claim_id": "cl1", "subject_id": "EV1", "doc_id": "SR1"}],
                    }]
                if name == "tg_claim_ledger":
                    quote = "Gold awarded to Jane Doe"
                    p_txt = f"Official Jury Decision: {quote}."
                    q_start = p_txt.index(quote)
                    p_id = stable_id("JURY_DOC", 0, len(p_txt))
                    return [{
                        "builds": [{"v_id": "corpus", "attributes": {"id": "corpus", "corpus_sha256": sha, "verified": True}}],
                        "passages": [{"v_id": p_id, "attributes": {"id": p_id, "doc_id": "JURY_DOC", "start_offset": 0, "end_offset": len(p_txt), "text": p_txt}}],
                        "rows": [{
                            "v_id": "cl_jury",
                            "attributes": {
                                "id": "cl_jury", "doc_id": "JURY_DOC", "passage_id": p_id,
                                "start_offset": q_start, "end_offset": q_start + len(quote), "exact_quote": quote,
                                "source_name": "Jury", "source_class": "official_decision",
                                "published_at": "2028-07-24T12:00:00Z", "published_epoch": 1848052800,
                                "observed_at": "2028-07-24T12:00:00Z", "effective_from": "", "effective_until": "",
                                "valid_from_epoch": 1848052800, "valid_until_epoch": -1,
                                "topic_key": "gold_winner", "population_scope": "official",
                                "value_text": "Jane Doe", "modality": "certified", "entity_names_json": '["Jane Doe"]',
                            },
                        }],
                        "links": [],
                        "event_links": [{"claim_id": "cl_jury", "subject_id": "EV1"}],
                        "person_links": [{"claim_id": "cl_jury", "subject_id": "P1"}],
                        "events": [{"v_id": "EV1", "attributes": {"id": "EV1", "games_id": "2028-summer", "series_id": "s1"}}],
                        "series": [{"v_id": "s1", "attributes": {"id": "s1", "sport": "shooting", "season": "summer"}}],
                        "event_records": [{"v_id": "r1", "attributes": {"event_id": "EV1", "doc_id": "EV_DOC1", "source_label": "Women's 10m air pistol", "competitors_state": "reported", "competitors_secondary": -1, "nations_state": "missing", "teams_state": "missing"}}],
                        "people": [{"v_id": "P1", "attributes": {"id": "P1", "name": "Jane Doe"}}],
                        "documents": [{"v_id": "JURY_DOC", "attributes": {"id": "JURY_DOC", "title": "Jury Decision", "kind": "source_record"}}],
                    }]
                raise AssertionError(f"Unexpected query {name}")

            conn = Mock()
            conn.runInstalledQuery.side_effect = fake_query
            tools = EvidenceTools(conn, trace, index_path=idx_path, embedder=fake_embedder, reranker=fake_reranker)
            res = tools.hipporag_search("plot composer newsletter", limit=4, lex_top_k=0, rerank=True)

            # F_INFO skipped because section == "infobox"; F_PLOT1 and F_PLOT2 enriched in 1 batched RPC
            self.assertCountEqual([f["doc_id"] for f in res.summary["linked_film_credits"]], ["F_PLOT1", "F_PLOT2"])
            self.assertEqual(res.summary["linked_film_credits"][0]["credits_by_role"], {"composer": ["A. R. Rahman"]})
            self.assertEqual(res.summary["linked_claim_events"][0]["event_id"], "EV1")
            self.assertEqual(res.summary["linked_claim_events"][0]["source_doc_ids"], ["SR1"])
            self.assertIn("linked_claim_ledger", res.summary)
            self.assertEqual(res.summary["linked_claim_ledger"]["summary"]["verdicts"][0]["value_text"], "Jane Doe")
            self.assertNotIn("low_confidence_hits", res.summary)

            # TraceRecorder & request log 1-to-1 compliance (1 PPR + 1 batched films + 1 claim_events + 1 claim_ledger = 4)
            log_lines = req_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(trace.graph_calls, 4)
            self.assertEqual(len(log_lines), 4)

            # extract_doc_ids captures doc_ids inside linked_film_credits, linked_claim_events, and linked_claim_ledger
            extracted = extract_doc_ids("hipporag_search", res)
            self.assertTrue({"F_PLOT1", "F_PLOT2", "SR1", "EV_DOC1", "JURY_DOC"} <= extracted)

        # 1b. Auto-chaining skips round2_claim_ledger when > 2 linked_claim_events resolve
        with TemporaryDirectory() as tmp:
            specs = [("SR1", "LA28 Note", "source_record", "body", "Multi-event note.")]
            idx_path, req_log, trace, hippo_payload = make_env(tmp, specs, max_graph_calls=10)
            fake_embedder = Mock()
            fake_embedder.embed_queries.return_value = [[0.1] * 8]
            fake_reranker = Mock()

            def fake_query_3ev(name, params, timeout=30000):
                if name == HIPPO_PPR_QUERY:
                    return [hippo_payload]
                if name == "round2_claim_events":
                    return [{
                        "rows": [
                            {"v_id": f"EV{i}", "attributes": {"id": f"EV{i}", "games_id": "2028-summer", "series_id": "s1"}}
                            for i in range(1, 4)
                        ],
                        "series": [{"v_id": "s1", "attributes": {"id": "s1", "sport": "shooting", "season": "summer"}}],
                        "records": [
                            {"v_id": f"r{i}", "attributes": {"event_id": f"EV{i}", "doc_id": f"EV_DOC{i}", "source_label": f"Event {i}", "competitors_state": "reported", "competitors_secondary": -1, "nations_state": "missing", "teams_state": "missing"}}
                            for i in range(1, 4)
                        ],
                        "people": [],
                        "person_links": [],
                        "event_links": [{"claim_id": f"cl{i}", "subject_id": f"EV{i}", "doc_id": "SR1"} for i in range(1, 4)],
                    }]
                raise AssertionError(f"Unexpected query {name} (should not auto-chain >2 events)")

            conn = Mock()
            conn.runInstalledQuery.side_effect = fake_query_3ev
            tools = EvidenceTools(conn, trace, index_path=idx_path, embedder=fake_embedder, reranker=fake_reranker)
            res_3ev = tools.hipporag_search("multi-event note", limit=2, lex_top_k=0, rerank=False)
            self.assertEqual(len(res_3ev.summary["linked_claim_events"]), 3)
            self.assertNotIn("linked_claim_ledger", res_3ev.summary)
            self.assertEqual(trace.graph_calls, 2)

        # 2. Batched film enrichment fetches all 4 film docs in 1 RPC even with tight graph_calls budget (max_graph_calls=5)
        with TemporaryDirectory() as tmp:
            specs = [(f"F{i}", f"Film {i}", "film", "body", f"Plot {i}") for i in range(5)]
            idx_path, req_log, trace, hippo_payload = make_env(tmp, specs, max_graph_calls=5)
            fake_embedder = Mock()
            fake_embedder.embed_queries.return_value = [[0.1] * 8]
            fake_reranker = Mock()
            fake_reranker.score.return_value = [0.9, 0.8, 0.7, 0.6, 0.5]
            conn = Mock()
            conn.runInstalledQuery.side_effect = lambda name, params, timeout=30000: (
                [hippo_payload]
                if name == HIPPO_PPR_QUERY
                else [{
                    "rows": [
                        {"v_id": fid, "attributes": {"id": fid, "doc_id": fid, "name": "X", "release_raw": "2000"}}
                        for fid in params["film_ids"]
                    ],
                    "credits": [], "people": [],
                }]
            )
            tools = EvidenceTools(conn, trace, index_path=idx_path, embedder=fake_embedder, reranker=fake_reranker)
            res = tools.hipporag_search("plot", limit=5, lex_top_k=0, rerank=True)
            self.assertEqual(len(res.summary["linked_film_credits"]), 4)
            self.assertEqual(trace.graph_calls, 2)

        # 3. Budget guard skips all enrichment when graph_calls >= max_graph_calls - 2, and low_confidence_hits fires
        with TemporaryDirectory() as tmp:
            specs = [
                ("F0", "Film 0", "film", "body", "Plot unrelated one"),
                ("F1", "Film 1", "film", "body", "Plot unrelated two"),
            ]
            idx_path, req_log, trace, hippo_payload = make_env(tmp, specs, max_graph_calls=3)
            fake_embedder = Mock()
            fake_embedder.embed_queries.return_value = [[0.1] * 8]
            fake_reranker = Mock()
            fake_reranker.score.return_value = [0.01, 0.02]
            conn = Mock()
            conn.runInstalledQuery.return_value = [hippo_payload]
            tools = EvidenceTools(conn, trace, index_path=idx_path, embedder=fake_embedder, reranker=fake_reranker)
            res = tools.hipporag_search("completely absent entity", limit=2, lex_top_k=0, rerank=True)
            self.assertEqual(trace.graph_calls, 1)
            self.assertNotIn("linked_film_credits", res.summary)
            self.assertTrue(res.summary.get("low_confidence_hits"))

            # rerank=False must not set low_confidence_hits
            trace2 = TraceRecorder("q-norerank", Path(tmp) / "req2.jsonl", max_graph_calls=3)
            tools2 = EvidenceTools(conn, trace2, index_path=idx_path, embedder=fake_embedder, reranker=fake_reranker)
            res2 = tools2.hipporag_search("completely absent entity", limit=2, lex_top_k=0, rerank=False)
            self.assertNotIn("low_confidence_hits", res2.summary)

    def test_hipporag_rerank_pool_tightening_and_trivial_skip(self):
        sha = "c" * 64
        with TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "passages.sqlite3"
            graph = Dataset()
            rows_payload = []
            docs_payload = []
            for i in range(20):
                doc_id = f"D{i}"
                body = f"Passage content {i}"
                pid = stable_id(doc_id, 0, len(body))
                graph.vertex("Document", doc_id, title=f"Doc {i}", kind="event")
                graph.vertex("Passage", pid, doc_id=doc_id, start_offset=0, end_offset=len(body), section="body", text=body)
                rows_payload.append({
                    "v_id": pid,
                    "attributes": {
                        "id": pid, "doc_id": doc_id, "start_offset": 0, "end_offset": len(body),
                        "section": "body", "text": body,
                        "@ppr": 0.5 - i * 0.01, "@vec_sim": 0.8 - i * 0.01, "@seed": 0.5, "@is_lex_seed": False,
                    },
                })
                docs_payload.append({"v_id": doc_id, "attributes": {"id": doc_id, "title": f"Doc {i}", "kind": "event"}})
            build_index(idx_path, graph, sha)

            fake_embedder = Mock()
            fake_embedder.embed_queries.return_value = [[0.1] * 8]
            conn = Mock()
            hippo_meta = {
                "bridge_entities": [],
                "builds": [{"v_id": "corpus", "attributes": {"id": "corpus", "corpus_sha256": sha, "verified": True}}],
                "hippo_builds": [{"v_id": "corpus", "attributes": {"id": "corpus", "corpus_sha256": sha, "verified": True}}],
            }

            # 1. Pool size tightened to max(8, limit+2) capped at 12 for limit <= 12
            conn.runInstalledQuery.return_value = [{"rows": rows_payload, "documents": docs_payload, **hippo_meta}]
            reranker1 = Mock()
            reranker1.score.return_value = [0.5] * 12
            trace1 = TraceRecorder("q-pool", Path(tmp) / "req1.jsonl")
            tools1 = EvidenceTools(conn, trace1, index_path=idx_path, embedder=fake_embedder, reranker=reranker1)
            res1 = tools1.hipporag_search("query", limit=10, lex_top_k=0, rerank=True)
            self.assertEqual(res1.coverage.scanned, 12)
            self.assertEqual(len(reranker1.score.call_args.args[1]), 12)

            # 2. Single candidate skips reranker and does not emit low_confidence_hits
            conn.runInstalledQuery.return_value = [{"rows": rows_payload[:1], "documents": docs_payload[:1], **hippo_meta}]
            reranker2 = Mock()
            trace2 = TraceRecorder("q-one", Path(tmp) / "req2.jsonl")
            tools2 = EvidenceTools(conn, trace2, index_path=idx_path, embedder=fake_embedder, reranker=reranker2)
            res2 = tools2.hipporag_search("query", limit=5, lex_top_k=0, rerank=True)
            reranker2.score.assert_not_called()
            self.assertNotIn("low_confidence_hits", res2.summary)

            # 3. Single scoped doc with len(pool) <= limit skips reranker
            conn.runInstalledQuery.return_value = [{"rows": rows_payload[:3], "documents": docs_payload[:3], **hippo_meta}]
            reranker3 = Mock()
            trace3 = TraceRecorder("q-scoped-skip", Path(tmp) / "req3.jsonl")
            tools3 = EvidenceTools(conn, trace3, index_path=idx_path, embedder=fake_embedder, reranker=reranker3)
            res3 = tools3.hipporag_search("query", doc_ids=["D0"], limit=5, lex_top_k=0, rerank=True)
            reranker3.score.assert_not_called()
            self.assertNotIn("low_confidence_hits", res3.summary)

            # 4. Single scoped doc with len(pool) > limit still runs reranker
            reranker4 = Mock()
            reranker4.score.return_value = [0.4, 0.9, 0.2]
            trace4 = TraceRecorder("q-scoped-run", Path(tmp) / "req4.jsonl")
            tools4 = EvidenceTools(conn, trace4, index_path=idx_path, embedder=fake_embedder, reranker=reranker4)
            res4 = tools4.hipporag_search("query", doc_ids=["D0"], limit=2, lex_top_k=0, rerank=True)
            reranker4.score.assert_called_once()
            self.assertEqual(len(res4.rows), 2)
