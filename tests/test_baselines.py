"""Offline tests for the single-retrieval RAG and GraphRAG baselines."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

from round2 import baselines
from round2.baselines import AGENT_NAMES, BaselinePipeline, baseline_factory, build_payload
from round2.cli import main as cli_main
from round2.config import ROOT
from round2.corpus import stable_id
from round2.evidence_tools import EvidenceTools
from round2.hipporag_build import HIPPO_PPR_QUERY
from round2.model import Model, ModelSettings
from round2.runner import run_questions
from round2.trace import TraceRecorder

if str(ROOT / "evaluation") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation"))
from public_eval import ANSWER_FIELDS, check_trace  # noqa: E402

SHA = "c" * 64
DOCS = [
    # doc_id, title, kind, section, body, vec_sim
    ("DOC_A", "Alpha Article", "event", "body", "Alpha body text about the topic.", 0.91),
    ("DOC_F", "Film Plot", "film", "body", "A film plot summary.", 0.80),
    ("DOC_S", "Source Note", "source_record", "body", "A newsletter note.", 0.72),
    ("DOC_B", "Beta Article", "event", "body", "Beta body text.", 0.60),
]
CORPUS = {doc_id: body for doc_id, _, _, _, body, _ in DOCS}
CORPUS["LEDGER_DOC"] = "ledger"


def _ppr_payload():
    rows, docs = [], []
    for doc_id, title, kind, section, body, sim in DOCS:
        pid = stable_id(doc_id, 0, len(body))
        rows.append({"v_id": pid, "attributes": {
            "id": pid, "doc_id": doc_id, "start_offset": 0, "end_offset": len(body), "section": section,
            "text": body, "@ppr": sim / 3, "@vec_sim": sim, "@seed": sim / 3, "@is_lex_seed": False}})
        docs.append({"v_id": doc_id, "attributes": {"id": doc_id, "title": title, "kind": kind}})
    marker = [{"v_id": "corpus", "attributes": {"id": "corpus", "corpus_sha256": SHA, "verified": True}}]
    return {"rows": rows, "documents": docs, "bridge_entities": [], "builds": marker, "hippo_builds": marker}


def _fake_query(name, params, timeout=30000):
    if name == HIPPO_PPR_QUERY:
        return [_ppr_payload()]
    if name == "round2_film_credits_batch":
        return [{"rows": [{"v_id": f, "attributes": {"id": f, "doc_id": f, "name": "Film Plot", "release_raw": "2001"}}
                          for f in params["film_ids"]],
                 "credits": [], "people": []}]
    if name == "round2_claim_events":
        return [{"rows": [], "series": [], "records": [], "people": [], "person_links": [], "event_links": []}]
    if name == "round2_catalog":
        return [{"rows": [], "sports": [], "disciplines": []}]
    raise AssertionError(f"unexpected query {name}")


def _reply(arguments, prompt=40, completion=12):
    if "facts" not in arguments:
        arguments = {"status": arguments["status"], "missing": "",
                     "facts": [{"statement": arguments["answer"], "citations": arguments["citations"]}]
                     if arguments["status"] != "not_in_corpus" else []}
    response = MagicMock(status_code=200, headers={})
    response.json.return_value = {
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
        "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a1", "type": "function", "function": {"name": "answer", "arguments": json.dumps(arguments)}}]}}],
    }
    return response


class BaselineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.cfg = ModelSettings("m", "https://example.invalid/v1", "k", 6, 5, 10, 1, 30)
        self.embedder = Mock()
        self.embedder.embed_queries.return_value = [[0.1] * 8]
        self.reranker = Mock()
        self.reranker.score.side_effect = lambda q, texts: [1.0 - 0.1 * i for i in range(len(texts))]

    def _run(self, pipeline, arguments, *, retries_extra=()):
        log = self.dir / f"{pipeline}.requests.jsonl"
        log.touch()
        trace = TraceRecorder(f"q-{pipeline}", log, max_graph_calls=self.cfg.max_graph_calls)
        conn = MagicMock()
        conn.runInstalledQuery.side_effect = _fake_query
        evidence = EvidenceTools(conn, trace, index_path=self.dir / "missing.sqlite3",
                                 embedder=self.embedder, reranker=self.reranker)
        spy = Mock(wraps=evidence.hipporag_search)
        evidence.hipporag_search = spy
        posts = []

        def fake_post(url, timeout, allow_redirects, headers, **request):
            posts.append(request["json"])
            return _reply(arguments)

        with patch("requests.Session.post", side_effect=fake_post):
            model = Model(self.cfg, trace)
            row = BaselinePipeline(conn, trace, model, pipeline=pipeline, evidence=evidence).answer("What is alpha?")
        return row, spy, posts, conn, log

    def _assert_valid_line(self, row, log):
        self.assertEqual(set(row), ANSWER_FIELDS)
        self.assertTrue(row["explanation"].strip())
        graph, totals, calls = check_trace(row["trace"], row["qid"], CORPUS, completed=True)
        self.assertGreaterEqual(len(graph), 1)
        self.assertEqual(calls, 1)
        self.assertEqual((row["input_tokens"], row["output_tokens"]), (totals["input_tokens"], totals["output_tokens"]))
        llm_steps = [s for s in row["trace"] if "input_tokens" in s]
        self.assertEqual([s["tool"] for s in llm_steps], ["answer"])
        self.assertEqual(row["input_tokens"], sum(s["input_tokens"] for s in llm_steps))
        self.assertEqual(row["output_tokens"], sum(s["output_tokens"] for s in llm_steps))
        logged = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual([e["invocation_id"] for e in logged], [s["invocation_id"] for s in graph])
        self.assertEqual(row["trace"][-1]["tool"], "baseline_answer")
        self.assertGreaterEqual(row["latency_ms"], sum(s["ms"] for s in row["trace"]))

    def test_rag_is_vector_only_and_unenriched(self):
        row, spy, posts, conn, log = self._run("rag", {
            "status": "answered", "answer": "Alpha.", "explanation": "From DOC_A.",
            "citations": ["DOC_A", "NOT_RETRIEVED"]})
        self._assert_valid_line(row, log)
        _, kwargs = spy.call_args
        self.assertEqual((kwargs["limit"], kwargs["lex_top_k"], kwargs["num_iters"], kwargs["rerank"], kwargs["enrich"]),
                         (16, 0, 0, False, False))
        self.assertEqual(spy.call_count, 1)
        queries = [c.args[0] for c in conn.runInstalledQuery.call_args_list]
        self.assertEqual(queries, [HIPPO_PPR_QUERY])
        params = conn.runInstalledQuery.call_args.kwargs["params"]
        self.assertEqual((params["lexical_seed_ids"], params["num_iters"]), ([], 0))
        self.reranker.score.assert_not_called()
        self.assertNotIn("hipporag_lexical_seeds", [s["tool"] for s in row["trace"]])
        self.assertEqual(row["citations"], ["DOC_A"])
        final = row["trace"][-1]
        self.assertEqual((final["pipeline"], final["dropped_citations"]), ("rag", ["NOT_RETRIEVED"]))
        # Passages reach the model in vector-similarity order, with no graph context.
        sent = json.loads(posts[0]["messages"][1]["content"])
        self.assertEqual([p["doc_id"] for p in sent["passages"]], ["DOC_A", "DOC_F", "DOC_S", "DOC_B"])
        self.assertEqual(set(sent), {"question", "passages"})
        self.assertEqual(posts[0]["max_tokens"], 900)
        self.assertEqual(posts[0]["tool_choice"]["function"]["name"], "answer")

    def test_graphrag_uses_full_defaults_and_enrichment(self):
        row, spy, posts, conn, log = self._run("graphrag", {
            "status": "partial", "answer": "Alpha.", "explanation": "Partly covered.", "citations": ["DOC_A", "ELSEWHERE"]})
        self._assert_valid_line(row, log)
        _, kwargs = spy.call_args
        self.assertEqual(kwargs, {"limit": 8})
        queries = [c.args[0] for c in conn.runInstalledQuery.call_args_list]
        self.assertEqual(queries[0], HIPPO_PPR_QUERY)
        self.assertIn("round2_film_credits_batch", queries)
        self.assertIn("round2_claim_events", queries)
        self.reranker.score.assert_called_once()
        sent = json.loads(posts[0]["messages"][1]["content"])
        self.assertIn("linked_film_credits", sent["graph_context"])
        # Only the shown source supporting the statement survives.
        self.assertEqual(row["status"], "partial")
        self.assertEqual(row["citations"], ["DOC_A"])
        self.assertTrue(set(row["citations"]) <= {d[0] for d in DOCS})
        self.assertFalse(row["trace"][-1]["fallback_citations"])

    def test_not_in_corpus_keeps_empty_citations(self):
        row, *_ = self._run("rag", {"status": "not_in_corpus", "answer": "Not in the corpus.",
                                    "explanation": "No passage says.", "citations": []})
        self.assertEqual((row["status"], row["citations"]), ("not_in_corpus", []))

    def test_payload_is_capped(self):
        obs = {"rows": [{"doc_id": f"D{i}", "title": "T", "text": " ".join(f"Sentence number {j}." for j in range(300))} for i in range(8)],
               "summary": {"linked_claim_ledger": {"rows": [{"doc_id": "L", "value_text": "v" * 500}] * 20,
                                                   "summary": {}}}}
        data = build_payload("q", obs, graph_context=True, cap=12_000)
        self.assertLessEqual(baselines._size(data), 12_000)
        self.assertTrue(any(p.get("text_truncated") for p in data["passages"]))

    def test_run_questions_records_baseline_agent_and_keeps_default(self):
        questions = self.dir / "questions.jsonl"
        questions.write_text(json.dumps({"qid": "q1", "question": "What is alpha?"}) + "\n")
        answers = self.dir / "answers.jsonl"
        conn = MagicMock()
        conn.runInstalledQuery.side_effect = _fake_query
        conn_cm = MagicMock()
        conn_cm.__enter__.return_value = conn
        conn_cm.__exit__.return_value = False
        arguments = {"status": "answered", "answer": "Alpha.", "explanation": "DOC_A.", "citations": ["DOC_A"]}
        with (patch("round2.runner.ModelSettings.load", return_value=self.cfg),
              patch("round2.runner.connect", return_value=conn_cm),
              patch("round2.runner.warmup_local_models"),
              patch("round2.evidence_tools.get_embedder", return_value=self.embedder),
              patch("round2.evidence_tools.get_reranker", return_value=self.reranker),
              patch("requests.Session.post", side_effect=lambda *a, **k: _reply(arguments))):
            meta = run_questions(MagicMock(graph="unit"), questions, answers,
                                 agent_factory=baseline_factory("rag"), agent_name=AGENT_NAMES["rag"])
        manifest = json.loads(Path(meta["metadata"]).read_text())
        self.assertEqual((manifest["state"], manifest["agent"], manifest["questions"]), ("complete", "baseline_rag", 1))
        row, = [json.loads(line) for line in answers.read_text().splitlines()]
        self.assertEqual(row["citations"], ["DOC_A"])
        self.assertEqual((manifest["input_tokens"], manifest["model_calls"]), (row["input_tokens"], 1))
        self.assertEqual(manifest["graph_calls"], sum(s["tigergraph"] for s in row["trace"]))
        self.assertEqual(AGENT_NAMES, {"rag": "baseline_rag", "graphrag": "baseline_graphrag"})

    def test_cli_dispatches_baseline(self):
        questions = self.dir / "q.jsonl"
        questions.write_text("{}\n")
        with (patch("round2.cli.Settings.load", return_value=MagicMock()),
              patch("round2.runner.run_questions", return_value={"state": "complete"}) as run,
              patch("sys.stdout"), patch("sys.stderr")):
            self.assertEqual(cli_main(["baseline", "--pipeline", "graphrag", str(questions), str(self.dir / "a.jsonl")]), 0)
        self.assertEqual(run.call_args.kwargs["agent_name"], "baseline_graphrag")
        self.assertTrue(callable(run.call_args.kwargs["agent_factory"]))
        with self.assertRaises(SystemExit):
            cli_main(["baseline", "--pipeline", "other", str(questions), str(self.dir / "a.jsonl")])

    def test_run_sh_is_unchanged_and_baseline_script_mirrors_it(self):
        self.assertIn("round2 run \"$@\"", (ROOT / "run.sh").read_text())
        script = (ROOT / "run_baseline.sh").read_text()
        self.assertIn("uv run --locked --project \"$root\" --cache-dir \"$root/.uv-cache\" round2 baseline", script)


if __name__ == "__main__":
    unittest.main()
