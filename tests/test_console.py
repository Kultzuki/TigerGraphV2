"""Offline unit tests for src/round2/console.py, src/round2/static/console.html, and CLI ask."""

from __future__ import annotations

import io
import json
import re
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from functools import partial
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from unittest.mock import patch

from round2 import cli
from round2.config import LocalModelSettings, Settings
from round2 import console
from round2.console import ConsoleService, make_server, serve_console
from round2.model import ModelSettings
from round2.tools import CorpusCatalog


class _FakeConn:
    def __init__(self, *, catalog_calls_counter: list[int] | None = None) -> None:
        self._catalog_calls_counter = catalog_calls_counter

    def __enter__(self) -> "_FakeConn":
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def getVertexCount(self, _vtype: str, realtime: bool = True) -> dict[str, int]:
        assert realtime is True
        return {
            "Document": 3530,
            "Passage": 18971,
            "EvidenceClaim": 146,
            "Person": 12086,
        }

    def runInstalledQuery(self, query: str, params: dict | None = None, timeout: int = 30_000):
        if query == "round2_edge_counts":
            return [{
                "rows": [
                    {"edge_type": "ClaimSupersedes", "edge_count": 21},
                    {"edge_type": "ClaimRepeats", "edge_count": 17},
                    {"edge_type": "PassageMentionsPerson", "edge_count": 62598},
                ]
            }]
        return [{"rows": []}]

    def getVer(self) -> str:
        return "4.2.6"


def _fake_settings() -> Settings:
    return Settings(
        host="https://example-tg.invalid:14240",
        graph="Round2V3",
        username="SENTINEL_USER_DO_NOT_LEAK",
        password="SENTINEL_PASSWORD_DO_NOT_LEAK",
        secret="SENTINEL_SECRET_DO_NOT_LEAK",
        token="SENTINEL_TG_TOKEN_DO_NOT_LEAK",
        gsql_port=None,
        restpp_port=None,
    )


def _fake_model_settings() -> ModelSettings:
    return ModelSettings(
        model="gemini-3-flash-preview",
        url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        key="SENTINEL_API_KEY_DO_NOT_LEAK",
        max_model_calls=20,
        max_tool_calls=20,
        max_graph_calls=40,
        retries=3,
        timeout=60,
        followups=True,
        thinking=False,
        passage_rank="diverse",
        seed=2028,
        build_model="gemini-3-flash-preview",
        max_agent_turns=7,
        temperature=0.0,
        input_price_per_m=0.5,
        cache_hit_price_per_m=0.05,
        output_price_per_m=3.0,
    )


def _fake_local_settings() -> LocalModelSettings:
    return LocalModelSettings(
        embed_provider="local",
        embed_model="Qwen/Qwen3-Embedding-0.6B",
        embed_dim=512,
        rerank_model="Qwen/Qwen3-Reranker-0.6B",
        device="mps",
    )


def _fake_catalog(_conn) -> CorpusCatalog:
    return CorpusCatalog(
        summer_years=(2020, 2024),
        winter_years=(2022,),
        sports=("athletics", "swimming"),
        disciplines=("100m",),
    )


class _FakeModel:
    def __init__(self, cfg: ModelSettings, trace) -> None:
        self.settings = cfg
        self.trace = trace
        self.calls = 0


class _FakeAgent:
    """Deterministic fake ReActAgent that logs 1 TG step + 1 LLM step + verified_fact."""

    def __init__(self, conn, trace, model, *, catalog: CorpusCatalog | None = None) -> None:
        self.conn = conn
        self.trace = trace
        self.model = model
        self.catalog = catalog

    def answer(self, question: str) -> dict:
        with self.trace.llm_call("agent_turn_1") as usage:
            usage.report(1200, 80)
            usage.cache_hit_tokens = 600

        self.trace.graph_call(
            "round2_medal_results",
            {"year": 2024, "sport": "athletics", "event_name": "decathlon"},
            lambda: [{"doc_id": "Q999", "winner": "Markus Rooth"}],
        )
        with self.trace.stage(
            "inspect_coverage",
            tool_name="medal_results",
            matched=1,
            scanned=1,
            truncated=False,
            gaps=[],
            evidence_doc_ids=["Q999"],
        ):
            pass

        with self.trace.stage(
            "grounding_check",
            passed=True,
            ungrounded_numbers=[],
            ungrounded_names=[],
        ):
            pass

        if "2036" in question:
            with self.trace.stage(
                "verified_fact",
                request=question,
                kind="fact",
                supported=False,
                complete=False,
                reason="2036 is not in the corpus.",
                citations=[],
            ):
                pass
            return self.trace.answer(
                "not_in_corpus",
                "The 2036 Summer Olympics are not in the loaded corpus.",
                "No 2036 edition exists in the corpus.",
                [],
            )

        with self.trace.stage(
            "verified_fact",
            request=question,
            kind="fact",
            supported=True,
            complete=True,
            reason="Verified from TigerGraph medal results.",
            citations=["Q999"],
        ):
            pass
        return self.trace.answer(
            "answered",
            "Markus Rooth",
            "Markus Rooth won the men's decathlon at Paris 2024.",
            ["Q999"],
        )


def _dispatch_via_socketpair(server, method: str, path: str, body: dict | None = None) -> tuple[int, dict[str, str], bytes]:
    client_sock, server_sock = socket.socketpair()
    server_err: list[BaseException] = []

    def _serve_one() -> None:
        try:
            server.finish_request(server_sock, ("127.0.0.1", 0))
        except BaseException as exc:  # pragma: no cover
            server_err.append(exc)
        finally:
            server.shutdown_request(server_sock)

    worker = threading.Thread(target=_serve_one, daemon=True)
    worker.start()

    conn = HTTPConnection("127.0.0.1", timeout=10)
    conn.sock = client_sock
    try:
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json", "Connection": "close"} if payload is not None else {"Connection": "close"}
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw
    finally:
        conn.close()
        worker.join(timeout=5)
        if server_err:
            raise server_err[0]


def _http_json(server, path: str, *, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    status, _headers, raw = _dispatch_via_socketpair(server, method, path, body=body)
    return status, json.loads(raw.decode("utf-8"))


class ConsoleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.outputs_dir = Path(self.tmp.name)
        self.conn_count = 0
        self.conn_lock = threading.Lock()

        def _connect(_settings):
            with self.conn_lock:
                self.conn_count += 1
            return _FakeConn()

        self.service = ConsoleService(
            _fake_settings(),
            _fake_model_settings(),
            _fake_local_settings(),
            outputs_dir=self.outputs_dir,
            connect_fn=_connect,
            catalog_loader=_fake_catalog,
            model_cls=_FakeModel,
            agent_cls=_FakeAgent,
        )
        # Requests below are dispatched through socketpair. No listening port is needed.
        unbound = patch("round2.console.ThreadingHTTPServer", partial(ThreadingHTTPServer, bind_and_activate=False))
        unbound.start()
        self.addCleanup(unbound.stop)
        self.server = make_server(self.service, host="127.0.0.1", port=0, quiet=True)

    def tearDown(self) -> None:
        self.server.server_close()
        self.tmp.cleanup()

    def test_root_serves_self_contained_html(self):
        status, headers, raw = _dispatch_via_socketpair(self.server, "GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("content-type", ""))
        html = raw.decode("utf-8")

        self.assertIn("Round 2 TigerGraph QA", html)
        self.assertIn("/api/stats", html)
        self.assertIn("/api/runs", html)
        self.assertIn("/api/ask", html)
        self.assertIn("/api/reproduce", html)
        self.assertIn("/api/claims", html)
        self.assertIn("/api/explore/hipporag", html)
        self.assertIn("/api/explore/event_series", html)
        self.assertNotRegex(html, re.compile(r"<(?:script|link)\b[^>]*(?:src|href)=[\"']https?://", re.I))

    def test_stats_returns_graph_catalog_metrics_and_zero_secrets(self):
        sub_dir = self.outputs_dir / "submission-round2-v3.1"
        sub_dir.mkdir(parents=True)
        (sub_dir / "metrics.json").write_text(
            json.dumps({"public": {"questions": 50, "accuracy_pct": 96.0}}),
            encoding="utf-8",
        )

        status, _headers, raw = _dispatch_via_socketpair(self.server, "GET", "/api/stats")
        self.assertEqual(status, 200)
        raw_body = raw.decode("utf-8")
        data = json.loads(raw_body)

        self.assertEqual(data["graph"]["name"], "Round2V3")
        self.assertEqual(data["graph"]["engine_version"], "4.2.6")
        self.assertEqual(data["graph"]["documents"], 3530)
        self.assertEqual(data["graph"]["passages"], 18971)
        self.assertEqual(data["graph"]["evidence_claims"], 146)
        self.assertEqual(data["graph"]["claim_lineage_edges"], 38)
        self.assertEqual(data["graph"]["hipporag_mention_edges"], 62598)
        self.assertEqual(data["catalog"]["summer_years"], [2020, 2024])
        self.assertEqual(data["model_config"]["model"], "gemini-3-flash-preview")
        self.assertEqual(data["latest_submission"]["id"], "submission-round2-v3.1")
        self.assertEqual(data["latest_submission"]["metrics"]["public"]["accuracy_pct"], 96.0)

        for sentinel in (
            "SENTINEL_USER_DO_NOT_LEAK",
            "SENTINEL_PASSWORD_DO_NOT_LEAK",
            "SENTINEL_SECRET_DO_NOT_LEAK",
            "SENTINEL_TG_TOKEN_DO_NOT_LEAK",
            "SENTINEL_API_KEY_DO_NOT_LEAK",
        ):
            self.assertNotIn(sentinel, raw_body)
        for forbidden_key in ("password", "secret", "api_key", "token"):
            self.assertNotIn(forbidden_key, data["model_config"])

    def test_runs_serve_public_and_dev_but_not_hidden_submissions(self):
        sub_dir = self.outputs_dir / "submission-round2-v3.1"
        sub_dir.mkdir(parents=True)
        (sub_dir / "metrics.json").write_text(json.dumps({"public": {"questions": 1}, "hidden": {"questions": 1}}),
                                              encoding="utf-8")
        q_pub = sub_dir / "public_questions.jsonl"
        q_pub.write_text(json.dumps({"qid": "q-pub-1", "question": "Who won gold?"}) + "\n", encoding="utf-8")
        (sub_dir / "public.run.json").write_text(
            json.dumps({"questions_file": str(q_pub), "model": "gemini-3-flash-preview", "questions": 1}),
            encoding="utf-8",
        )
        (sub_dir / "answers_public.jsonl").write_text(
            json.dumps({
                "qid": "q-pub-1",
                "status": "answered",
                "answer": "Alice",
                "explanation": "Alice won.",
                "citations": ["DOC1"],
                "input_tokens": 1000,
                "output_tokens": 50,
                "latency_ms": 500,
                "trace": [
                    {"step": 1, "tool": "agent_turn_1", "tigergraph": False, "ms": 200, "input_tokens": 1000, "output_tokens": 50, "cache_hit_tokens": 500},
                    {"step": 2, "tool": "run_gsql", "tigergraph": True, "query": "round2_events", "params": {}, "rows": 1, "ms": 50, "invocation_id": "inv-1"},
                ],
            }) + "\n",
            encoding="utf-8",
        )
        (sub_dir / "tigergraph_public.requests.jsonl").write_text(
            json.dumps({"qid": "q-pub-1", "step": 2, "query": "round2_events", "invocation_id": "inv-1"}) + "\n",
            encoding="utf-8",
        )
        (sub_dir / "hidden.run.json").write_text(
            json.dumps({"model": "gemini-3-flash-preview", "questions": 1}),
            encoding="utf-8",
        )
        (sub_dir / "answers_hidden.jsonl").write_text(
            json.dumps({
                "qid": "q-hid-1",
                "status": "not_in_corpus",
                "answer": "Not found.",
                "explanation": "Absent.",
                "citations": [],
                "input_tokens": 800,
                "output_tokens": 40,
                "latency_ms": 300,
                "trace": [],
            }) + "\n",
            encoding="utf-8",
        )

        status, data = _http_json(self.server, "/api/runs")
        self.assertEqual(status, 200)
        self.assertEqual(len(data["submissions"]), 1)
        sub = data["submissions"][0]
        self.assertEqual(sub["id"], "submission-round2-v3.1")
        self.assertIn("public", sub["splits"])
        # Organizer hidden answers stay submission-only: the browsing API never serves them.
        self.assertNotIn("hidden", sub["splits"])
        self.assertNotIn("q-hid-1", json.dumps(data))
        self.assertEqual(sub["metrics"], {"public": {"questions": 1}})
        local, = console.discover_submissions(self.outputs_dir, include_hidden=True)
        self.assertIn("hidden", local["splits"])
        pub_row = sub["splits"]["public"]["rows"][0]
        self.assertEqual(pub_row["question"], "Who won gold?")
        self.assertEqual(pub_row["cache_hit_rate_pct"], 50.0)
        self.assertEqual(len(pub_row["request_log_entries"]), 1)

    def test_ask_endpoint_and_validation(self):
        status, data = _http_json(
            self.server,
            "/api/ask",
            method="POST",
            body={"question": "Who won the men's decathlon at Paris 2024?", "qid": "live-dec"},
        )
        self.assertEqual(status, 200)
        for field in (
            "qid", "status", "answer", "explanation", "citations",
            "input_tokens", "output_tokens", "latency_ms", "trace",
            "cache_hit_rate_pct", "estimated_cost_usd", "request_log_entries",
        ):
            self.assertIn(field, data)
        self.assertEqual(data["qid"], "live-dec")
        self.assertEqual(data["status"], "answered")
        self.assertEqual(data["answer"], "Markus Rooth")
        self.assertEqual(data["citations"], ["Q999"])
        self.assertEqual(data["cache_hit_rate_pct"], 50.0)
        self.assertEqual(len(data["request_log_entries"]), 1)
        self.assertEqual(data["request_log_entries"][0]["query"], "round2_medal_results")

        bad_status, bad_data = _http_json(self.server, "/api/ask", method="POST", body={"question": "   "})
        self.assertEqual(bad_status, 400)
        self.assertIn("error", bad_data)

    def test_reproduce_endpoint_exact_match_and_diff(self):
        submitted_match = {
            "qid": "q-1",
            "status": "answered",
            "answer": "Markus\u00a0Rooth",
            "explanation": "Won decathlon.",
            "citations": ["Q999"],
            "input_tokens": 1200,
            "output_tokens": 80,
            "latency_ms": 150,
            "trace": [
                {
                    "step": 2,
                    "tigergraph": True,
                    "query": "round2_medal_results",
                    "params": {"year": 2024, "sport": "athletics", "event_name": "decathlon"},
                }
            ],
        }
        status, data = _http_json(
            self.server,
            "/api/reproduce",
            method="POST",
            body={
                "qid": "q-1",
                "question": "Who won the men's decathlon at Paris 2024?",
                "submitted": submitted_match,
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(data["diff"]["status_match"])
        self.assertTrue(data["diff"]["citation_match"])
        self.assertEqual(data["diff"]["citation_jaccard"], 1.0)
        self.assertTrue(data["diff"]["tg_query_sequence_match"])
        self.assertTrue(data["diff"]["answer_match"])

        submitted_mismatch = {
            **submitted_match,
            "status": "partial",
            "answer": "Someone Else",
            "citations": ["Q999", "Q111"],
        }
        status2, data2 = _http_json(
            self.server,
            "/api/reproduce",
            method="POST",
            body={
                "qid": "q-2",
                "question": "Who won the men's decathlon at Paris 2024?",
                "submitted": submitted_mismatch,
            },
        )
        self.assertEqual(status2, 200)
        self.assertFalse(data2["diff"]["status_match"])
        self.assertFalse(data2["diff"]["citation_match"])
        self.assertEqual(data2["diff"]["citation_jaccard"], 0.5)
        self.assertFalse(data2["diff"]["answer_match"])

    def test_concurrent_stats_and_ask_thread_safety(self):
        def _hit_stats(_idx: int) -> int:
            code, _ = _http_json(self.server, "/api/stats")
            return code

        def _hit_ask(idx: int) -> int:
            code, payload = _http_json(
                self.server,
                "/api/ask",
                method="POST",
                body={"question": f"Who won decathlon {idx}?", "qid": f"conc-{idx}"},
            )
            self.assertEqual(payload["qid"], f"conc-{idx}")
            return code

        with ThreadPoolExecutor(max_workers=6) as pool:
            stats_codes = list(pool.map(_hit_stats, range(4)))
            ask_codes = list(pool.map(_hit_ask, range(4)))

        self.assertEqual(stats_codes, [200, 200, 200, 200])
        self.assertEqual(ask_codes, [200, 200, 200, 200])
        self.assertEqual(self.conn_count, 8)

    def test_cli_ask_json_and_terminal_report(self):
        sample_payload = {
            "qid": "live-001",
            "graph": "Round2V3",
            "model": "gemini-3-flash-preview",
            "status": "answered",
            "answer": "Markus Rooth",
            "explanation": "Markus Rooth won the men's decathlon.",
            "citations": ["Q999"],
            "input_tokens": 1200,
            "output_tokens": 80,
            "latency_ms": 420,
            "cache_hit_rate_pct": 50.0,
            "estimated_cost_usd": 0.00057,
            "request_log": "/tmp/tigergraph.requests.jsonl",
            "request_log_entries": [],
            "trace": [
                {"step": 1, "tool": "agent_turn_1", "tigergraph": False, "ms": 200, "input_tokens": 1200, "output_tokens": 80, "cache_hit_tokens": 600},
                {"step": 2, "tool": "run_gsql", "tigergraph": True, "query": "round2_medal_results", "params": {}, "rows": 1, "ms": 40},
            ],
        }

        with (
            patch("round2.cli.Settings.load", return_value=_fake_settings()),
            patch("round2.console.run_live_ask", return_value=sample_payload),
        ):
            buf_text = io.StringIO()
            with redirect_stdout(buf_text):
                rc1 = cli.main(["ask", "Who won the men's decathlon at Paris 2024?"])
            self.assertEqual(rc1, 0)
            out_text = buf_text.getvalue()
            self.assertIn("Status:", out_text)
            self.assertIn("Markus Rooth", out_text)
            self.assertIn("round2_medal_results", out_text)
            self.assertIn("Cache Hit: 50.00%", out_text)

            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc2 = cli.main(["ask", "Who won the men's decathlon at Paris 2024?", "--json"])
            self.assertEqual(rc2, 0)
            parsed = json.loads(buf_json.getvalue())
            self.assertEqual(parsed["answer"], "Markus Rooth")

    def test_serve_console_preloads_catalog_and_local_models(self):
        fake_server = unittest.mock.MagicMock()
        fake_server.server_address = ("127.0.0.1", 8710)
        with (
            patch("round2.console.ModelSettings.load", return_value=_fake_model_settings()),
            patch("round2.console.LocalModelSettings.load", return_value=_fake_local_settings()),
            patch("round2.console.connect", return_value=_FakeConn()),
            patch("round2.console.ConsoleService._get_catalog", return_value=_fake_catalog(None)) as cat_loader,
            patch("round2.console.warmup_local_models") as warmup_mock,
            patch("round2.console.make_server", return_value=fake_server),
        ):
            rc = serve_console(_fake_settings(), host="127.0.0.1", port=8710)
        self.assertEqual(rc, 0)
        cat_loader.assert_called_once()
        warmup_mock.assert_called_once()
        fake_server.serve_forever.assert_called_once_with()
        fake_server.server_close.assert_called_once_with()

    def test_claims_and_explorer_endpoints_and_proof_audit(self):
        from round2.tool_results import Coverage, ToolResult

        class _FakeClaimConn(_FakeConn):
            def getVertices(self, vtype: str, limit: int = 500):
                return [{
                    "v_id": "c1",
                    "attributes": {"doc_id": "SYN-LA28-S029", "topic_key": "triathlon_schedule", "published_at": "2028-07-26T17:00:00+00:00"},
                }]

            def runInstalledQuery(self, query: str, params: dict | None = None, timeout: int = 30_000):
                if query == "tg_claim_ledger":
                    return [{
                        "rows": [
                            {
                                "v_id": "c1",
                                "attributes": {
                                    "doc_id": "SYN-LA28-S029",
                                    "passage_id": "p1",
                                    "topic_key": "triathlon_schedule",
                                    "claim_summary": "Scheduled 29 July 19:00 PDT",
                                    "population_scope": "men_triathlon",
                                    "value_text": "29 July 2028 19:00 PDT",
                                    "source_name": "LA28 ops",
                                    "source_class": "official_schedule",
                                    "modality": "reported",
                                    "published_at": "2028-07-26T17:00:00+00:00",
                                    "published_epoch": 1848243600,
                                    "observed_at": "",
                                    "effective_from": "",
                                    "effective_until": "",
                                    "valid_from_epoch": -1,
                                    "valid_until_epoch": -1,
                                    "exact_quote": "29 July 2028, 19:00 PDT",
                                },
                            },
                            {
                                "v_id": "c2",
                                "attributes": {
                                    "doc_id": "SYN-LA28-S034",
                                    "passage_id": "p2",
                                    "topic_key": "triathlon_schedule",
                                    "claim_summary": "Moved to 30 July 09:00 PDT",
                                    "population_scope": "men_triathlon",
                                    "value_text": "30 July 2028 09:00 PDT",
                                    "source_name": "LA28 director",
                                    "source_class": "official_decision",
                                    "modality": "binding",
                                    "published_at": "2028-07-28T23:00:00+00:00",
                                    "published_epoch": 1848438000,
                                    "observed_at": "",
                                    "effective_from": "",
                                    "effective_until": "",
                                    "valid_from_epoch": -1,
                                    "valid_until_epoch": -1,
                                    "exact_quote": "Moved to 30 July 09:00 PDT",
                                },
                            },
                        ],
                        "links": [
                            {"claim_id": "c2", "relation": "ClaimSupersedes", "related_id": "c1", "related_doc_id": "SYN-LA28-S029"}
                        ],
                    }]
                return super().runInstalledQuery(query, params, timeout)

        class _FakeEvidence:
            def __init__(self, conn, trace, local_cfg=None):
                self.conn = conn
                self.trace = trace

            def hipporag_search(self, query: str, **kwargs):
                return ToolResult(
                    [{"passage_id": "p1", "doc_id": "Q1", "title": "Doc 1", "section": "body", "document_kind": "event", "scores": {"rrf": 0.03}, "text": "hello"}],
                    Coverage({}, "passage", 1, 1, 0, ""),
                    {
                        "bridge_entities": [{"entity_id": "e1", "entity_type": "Event", "label": "Sprint", "score": 0.9}],
                        "reranked": False,
                        "rerank_skipped_confident": True,
                        "ppr_candidates": 10,
                        "vector_seeds": 5,
                        "lexical_seeds": 5,
                    },
                )

            def search_event_series(self, query: str, **kwargs):
                return [{"series_id": "s1", "sport": "canoeing", "gender": "men", "event_name": "k-1 1000 m", "season": "Summer", "sim": 0.91}]

        svc = ConsoleService(
            _fake_settings(),
            _fake_model_settings(),
            _fake_local_settings(),
            outputs_dir=self.outputs_dir,
            connect_fn=lambda _s: _FakeClaimConn(),
            catalog_loader=_fake_catalog,
            model_cls=_FakeModel,
            agent_cls=_FakeAgent,
            evidence_cls=_FakeEvidence,
        )
        srv = make_server(svc, host="127.0.0.1", port=0, quiet=True)
        try:
            # 1. GET /api/claims (current)
            code, data = _http_json(srv, "/api/claims?mode=current")
            self.assertEqual(code, 200)
            self.assertEqual(len(data["nodes"]), 2)
            self.assertEqual(len(data["edges"]), 1)
            self.assertEqual(data["edges"][0]["relation"], "supersedes")
            self.assertEqual(len(data["timeline_points"]), 2)

            # 2. GET /api/claims (known_by before S034)
            code2, data2 = _http_json(srv, "/api/claims?mode=known_by&at=2028-07-27T12:00:00-07:00")
            self.assertEqual(code2, 200)
            self.assertEqual(data2["excluded_by_cutoff_doc_ids"], ["SYN-LA28-S034"])

            # 3. GET /api/claims invalid timestamp -> 400
            bad_code, _ = _http_json(srv, "/api/claims?mode=known_by&at=not-a-timestamp")
            self.assertEqual(bad_code, 400)

            # 4. POST /api/explore/hipporag
            hcode, hdata = _http_json(srv, "/api/explore/hipporag", method="POST", body={"query": "sprint kayak"})
            self.assertEqual(hcode, 200)
            self.assertTrue(hdata["rerank_status"]["rerank_skipped_confident"])
            self.assertEqual(len(hdata["bridge_entities"]), 1)
            self.assertEqual(len(hdata["event_series_suggestions"]), 1)

            # 5. POST /api/explore/event_series
            scode, sdata = _http_json(srv, "/api/explore/event_series", method="POST", body={"query": "single-seat kayak"})
            self.assertEqual(scode, 200)
            self.assertEqual(sdata["suggestions"][0]["event_name"], "k-1 1000 m")

            # 6. proof_audit attached to /api/ask
            acode, adata = _http_json(srv, "/api/ask", method="POST", body={"question": "Who won decathlon?"})
            self.assertEqual(acode, 200)
            self.assertIn("proof_audit", adata)
            self.assertTrue(adata["proof_audit"]["grounding_all_passed"])
            self.assertTrue(adata["proof_audit"]["citation_union_match"])
        finally:
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
