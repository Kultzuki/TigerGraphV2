import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from round2.answer_views import structured_choices
from round2.model import AgentError, ChatTurnResult, Model, ModelSettings, ToolCall, obj, text
from round2.react_agent import ReActAgent
from round2.runner import run_questions
from round2.tool_results import Coverage, ToolResult
from round2.trace import GraphCallLimit, TraceRecorder


class AgentTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.trace = TraceRecorder("unit", self.directory / "log.jsonl", max_graph_calls=1)
        self.cfg = ModelSettings("model", "https://example.invalid/inference", "unused", 5, 4, 1, 1, 10)

    def test_bad_model_decision_retries_with_usage(self):
        def reply(value):
            response = MagicMock(status_code=200)
            response.json.return_value = {"usage": {"prompt_tokens": 4, "completion_tokens": 3},
                "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [{"function": {
                    "name": "check", "arguments": json.dumps({"key": value})}}]}}]}
            return response
        with patch("requests.Session.post", side_effect=[reply("invented"), reply("yes")]):
            model = Model(self.cfg, self.trace)
            self.assertEqual(model.ask("check", "choose", {}, obj(key=text("yes"))), {"key": "yes"})
        self.assertEqual(sum(s["output_tokens"] for s in self.trace.steps), 6)
        self.assertIn("error", self.trace.steps[0])

    def test_graph_limit_precedes_next_page_and_log(self):
        # Real pagination issues distinct page_offset per page; the second page must hit the budget
        # before it is fetched or logged.
        self.trace.graph_call("query", {"page_offset": 0}, lambda: [])
        with self.assertRaises(GraphCallLimit):
            self.trace.graph_call("query", {"page_offset": 1}, lambda: self.fail("budget bypassed"))
        self.assertEqual(len(self.trace.request_log.read_text().splitlines()), 1)

    def test_identical_request_is_deduped_off_budget_and_off_the_log(self):
        # An identical (query, params) request within one question reuses the earlier response: no new
        # TigerGraph call, no budget spent, and nothing added to the request log.
        first = self.trace.graph_call("query", {"page_offset": 0}, lambda: ["row"])
        reused = self.trace.graph_call("query", {"page_offset": 0}, lambda: self.fail("cache bypassed"))
        self.assertEqual(reused, first)
        self.assertEqual(self.trace.graph_calls, 1)
        self.assertEqual(len(self.trace.request_log.read_text().splitlines()), 1)
        hit = self.trace.steps[-1]
        self.assertEqual(hit["tool"], "graph_cache_hit")
        self.assertFalse(hit["tigergraph"])
        self.assertEqual(hit["reuses_step"], self.trace.steps[0]["step"])

    def test_failed_question_preserves_previous_answers_and_never_exposes_gold(self):
        source = self.directory / "questions"
        source.write_text(json.dumps({"qid": "opaque", "question": "Question text", "answer": "gold sentinel",
                                      "tool": "pretend", "status": "answered"}) + "\n")
        output = self.directory / "answers"
        output.write_text("previous successful run\n")
        with (patch("round2.runner.ModelSettings.load", return_value=self.cfg), patch("round2.runner.connect"),
              patch("round2.runner.load_corpus_catalog", return_value=None),
              patch("round2.runner.warmup_local_models") as warmup_mock,
              patch("round2.runner.Agent.answer", side_effect=AgentError("timeout")) as method):
            with self.assertRaises(AgentError):
                run_questions(MagicMock(graph="unit"), source, output)
        warmup_mock.assert_called_once_with()
        method.assert_called_once_with("Question text")
        self.assertEqual(output.read_text(), "previous successful run\n")
        manifest, = self.directory.glob("answers-run-*/run.json")
        self.assertEqual(json.loads(manifest.read_text())["state"], "failed")
        self.assertTrue((manifest.parent / "failure.jsonl").is_file())

    def test_incomplete_event_pages_and_empty_scopes_cannot_prove_zero_or_complete_list(self):
        coverage = Coverage({}, "event", 3, 1, 1, "scoped", truncated=True)
        row = {"year": 2024, "records": [{"doc_id": "D1", "source_label": "one", "venue": "",
                "date_raw": "", "winning_value": "", "nations": None, "teams": None, "competitors": None}],
               "references": [{"doc_id": "D1"}]}
        choices = structured_choices("events", ToolResult([row], coverage))
        self.assertTrue(choices)
        self.assertFalse(any(c.complete for c in choices))
        self.assertFalse(structured_choices("events", ToolResult([], coverage)))

    def test_graph_execution_failure_does_not_become_corpus_absence(self):
        model = Model(self.cfg, self.trace)
        turn = ChatTurnResult(
            content="",
            tool_calls=(ToolCall(id="c1", name="olympic_events", arguments_raw='{"year": 2024}'),),
            finish_reason="tool_calls",
            raw_message={
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "olympic_events", "arguments": '{"year": 2024}'}}],
            },
        )
        model.chat_turn = MagicMock(return_value=turn)
        structured = MagicMock()
        structured.events.side_effect = TimeoutError("TigerGraph timed out")
        agent = ReActAgent(None, self.trace, model, structured=structured, evidence=MagicMock())
        with self.assertRaises(TimeoutError):
            agent.answer("List the events")

    def test_rate_limit_backoff_is_logged_and_retry_usage_is_preserved(self):
        response = MagicMock(status_code=429, headers={"Retry-After": "8"})
        response.json.return_value = {}
        success = MagicMock(status_code=200)
        success.json.return_value = {"usage": {"prompt_tokens": 6, "completion_tokens": 2},
            "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [{"function": {
                "name": "check", "arguments": '{"key":"yes"}'}}]}}]}
        with (patch("requests.Session.post", side_effect=[response, success]),
              patch("round2.model.sleep") as backoff):
            self.assertEqual(Model(self.cfg, self.trace).ask("check", "choose", {}, obj(key=text("yes"))),
                             {"key": "yes"})
        backoff.assert_called_once_with(8)
        self.assertEqual([s["tool"] for s in self.trace.steps], ["check", "model_backoff", "check"])
        self.assertEqual(sum(s.get("input_tokens", 0) for s in self.trace.steps), 6)
