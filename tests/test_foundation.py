import json
import os
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from uuid import UUID

from requests import Response

from round2.config import ROOT, ConfigurationError, Settings
from round2.graph import GraphError, connect, installed_rows
from round2.smoke import QUERY, VERTEX, Document, prepare_graph, smoke_round_trip
from round2.trace import TraceRecorder

FIXTURE = ROOT / "tests/fixtures/smoke_corpus.jsonl"


class FoundationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.log = self.directory / "requests.jsonl"
        self.document = Document.first_from(FIXTURE)

    def test_fixture_matches_corpus_and_build_reads_one_record(self):
        self.assertEqual(self.document, Document.first_from(ROOT / "hackathon-resources-round2/corpus.jsonl"))
        self.assertEqual(len(FIXTURE.read_text().splitlines()), 1)
        path = self.directory / "corpus.jsonl"
        path.write_text(FIXTURE.read_text() + "unread second line\n")
        self.assertEqual(Document.first_from(path), self.document)

    def test_config_environment_precedence_and_errors(self):
        env_file = self.directory / ".env"
        env_file.write_text("TG_HOST=http://localhost\nTG_GRAPH=Dev\nTG_SECRET=test-only\n")
        with patch.dict(os.environ, {"TG_GRAPH": "SeparateDev"}, clear=True):
            settings = Settings.load(env_file)
            self.assertEqual(settings.graph, "SeparateDev")
            self.assertNotIn(settings.secret, repr(settings))
            for key, value in [("TG_GRAPH", "dev()"), ("TG_HOST", "https://user:pass@host"),
                               ("TG_RESTPP_PORT", "99999"), ("TG_HOST", ""), ("TG_SECRET", "")]:
                with self.subTest(key=key), patch.dict(os.environ, {key: value}):
                    with self.assertRaises(ConfigurationError):
                        Settings.load(env_file)

    def test_installed_query_transport_and_persisted_answer(self):
        # Exercise the real SDK serializer. Only the HTTP response is substituted.
        doc = self.document
        settings = Settings("https://unit.invalid:443", "Round2Dev", "unit", "unit", "", "", None, None)
        response = Response()
        response.status_code = 200
        row = {"v_type": VERTEX, "v_id": doc.doc_id, "attributes": {"title": doc.title}}
        response._content = json.dumps({"error": False, "results": [{"rows": [row]}]}).encode()
        with connect(settings) as conn, patch("requests.Session.send", return_value=response) as send:
            answer = smoke_round_trip(conn, doc, self.directory)
        send.assert_called_once()
        request = send.call_args.args[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.url, f"https://unit.invalid:443/restpp/query/Round2Dev/{QUERY}")
        self.assertEqual(json.loads(request.body), {"source_id": doc.doc_id})
        self.assertTrue(send.call_args.kwargs["verify"])
        self.assertEqual(set(answer), {"qid", "status", "answer", "explanation", "citations", "trace",
                                       "input_tokens", "output_tokens", "latency_ms"})
        self.assertEqual((answer["status"], answer["answer"], answer["citations"]), ("answered", doc.title, [doc.doc_id]))
        self.assertEqual((answer["input_tokens"], answer["output_tokens"]), (0, 0))
        self.assertEqual(answer["trace"][0]["rows"], 1)
        self.assertEqual(UUID(answer["trace"][0]["invocation_id"]).version, 4)
        self.assertEqual(datetime.fromisoformat(answer["trace"][0]["timestamp"]).tzinfo, UTC)
        self.assertEqual([s["step"] for s in answer["trace"]], [1, 2])
        self.assertGreaterEqual(answer["latency_ms"], sum(s["ms"] for s in answer["trace"]))
        self.assertEqual(json.loads((self.directory / "tigergraph.requests.jsonl").read_text()),
                         {"qid": answer["qid"], **answer["trace"][0]})

    def test_graph_setup_scopes_changes_to_development_graph(self):
        conn = Mock(graphname="Round2Dev")
        conn.listGraphs.return_value = []
        conn.getSchema.return_value = {"VertexTypes": []}
        conn.gsql.return_value = "succeeded: 1, skipped: 0, failed: 0.\nQuery installation finished."
        conn.upsertVertex.return_value = 1
        prepare_graph(conn, self.document)
        conn.createGraph.assert_called_once_with("Round2Dev")
        self.assertEqual(conn.runSchemaChange.call_args.kwargs, {"graphName": "Round2Dev"})
        conn.listGraphs.return_value = [{"graphName": "Round2Dev"}]
        conn.getSchema.return_value = {"VertexTypes": [{"Name": VERTEX}]}
        prepare_graph(conn, self.document)
        self.assertEqual(conn.createGraph.call_count, 1)
        self.assertEqual(conn.runSchemaChange.call_count, 1)
        self.assertEqual(conn.upsertVertex.call_count, 2)
        conn.gsql.return_value = "succeeded: 0, skipped: 0, failed: 1.\nQuery installation finished."
        with self.assertRaises(GraphError):
            prepare_graph(conn, self.document)
        self.assertEqual(conn.upsertVertex.call_count, 2)

    def test_failed_graph_call_and_retry_have_distinct_log_entries(self):
        conn = Mock()
        conn.runInstalledQuery.side_effect = [TimeoutError("private response"), [{"rows": []}]]
        trace = TraceRecorder("retry", self.log)
        with self.assertRaises(TimeoutError):
            installed_rows(conn, trace, QUERY, {})
        self.assertEqual(installed_rows(conn, trace, QUERY, {}), [])
        requests = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual(requests, [{"qid": "retry", **step} for step in trace.steps])
        self.assertNotEqual(requests[0]["invocation_id"], requests[1]["invocation_id"])
        self.assertEqual(requests[0]["error"], "TimeoutError")
        self.assertNotIn("error", requests[1])
        self.assertNotIn("private response", self.log.read_text())

    def test_bad_graph_evidence_cannot_produce_answer(self):
        for i, result in enumerate(([{"other": []}], [{"rows": []}],
                                    [{"rows": [{"v_type": VERTEX, "v_id": "wrong", "attributes": {}}]}])):
            with self.subTest(result=result):
                directory = self.directory / str(i)
                directory.mkdir()
                conn = Mock()
                conn.runInstalledQuery.return_value = result
                with self.assertRaises(GraphError):
                    smoke_round_trip(conn, self.document, directory)
                self.assertFalse((directory / "answers_smoke.jsonl").exists())
                steps = json.loads((directory / "failed-trace.json").read_text())
                self.assertEqual(steps[-1]["error"], "GraphError")

    def test_llm_usage_includes_failed_attempts_with_reported_usage(self):
        trace = TraceRecorder("usage", self.log)
        with self.assertRaises(TimeoutError), trace.llm_call("plan"):
            raise TimeoutError()
        with self.assertRaises(ValueError), trace.llm_call("plan") as usage:
            usage.report(10, 2)
            raise ValueError("response schema mismatch")
        with trace.llm_call("plan") as usage:
            usage.report(11, 3)
        answer = trace.answer("partial", "fixture", "unit test", [])
        self.assertEqual((answer["input_tokens"], answer["output_tokens"]), (21, 5))
        self.assertFalse(answer["trace"][0]["usage_reported"])
        self.assertEqual(sum(step["input_tokens"] for step in answer["trace"]), answer["input_tokens"])
        self.assertEqual([s["step"] for s in answer["trace"]], [1, 2, 3])
        self.assertFalse(self.log.exists())
