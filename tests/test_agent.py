import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from round2.agent import Agent, compatible_event, matches_event_label
from round2.answer_views import structured_choices
from round2.model import AgentError, Model, ModelSettings, obj, text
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
        with patch("round2.model.requests.post", side_effect=[reply("invented"), reply("yes")]):
            model = Model(self.cfg, self.trace)
            self.assertEqual(model.ask("check", "choose", {}, obj(key=text("yes"))), {"key": "yes"})
        self.assertEqual(sum(s["output_tokens"] for s in self.trace.steps), 6)
        self.assertIn("error", self.trace.steps[0])

    def test_graph_limit_precedes_next_page_and_log(self):
        self.trace.graph_call("query", {}, lambda: [])
        with self.assertRaises(GraphCallLimit):
            self.trace.graph_call("query", {}, lambda: self.fail("budget bypassed"))
        self.assertEqual(len(self.trace.request_log.read_text().splitlines()), 1)

    def test_failed_question_preserves_previous_answers_and_never_exposes_gold(self):
        source = self.directory / "questions"
        source.write_text(json.dumps({"qid": "opaque", "question": "Question text", "answer": "gold sentinel",
                                      "tool": "pretend", "status": "answered"}) + "\n")
        output = self.directory / "answers"
        output.write_text("previous successful run\n")
        with (patch("round2.runner.ModelSettings.load", return_value=self.cfg), patch("round2.runner.connect"),
              patch.object(Agent, "answer", side_effect=AgentError("timeout")) as method):
            with self.assertRaises(AgentError):
                run_questions(MagicMock(graph="unit"), source, output)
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

    def test_missing_predicate_searches_matched_event_articles(self):
        agent = Agent(MagicMock(), self.trace, MagicMock())
        fact = {"request": "Why was the race delayed?", "terms": "race delay",
                "tool": "event_claim", "mode": "current", "at": ""}
        event = {"id": "event", "year": 2028, "sport": "rowing", "records": [{"source_label": "race"}],
                 "references": [{"doc_id": "article"}]}
        coverage = Coverage({}, "event", 1, 1, 1, "matched")
        with (patch.object(agent, "arguments", return_value={"scope": {"event_name": "race"}}),
              patch.object(agent, "call", side_effect=[ToolResult([event], coverage), ToolResult([], coverage)]),
              patch.object(agent, "find_claim_events", return_value=None) as discovery,
              patch.object(agent, "choose", return_value=None), patch.object(agent, "search") as search):
            self.assertIs(agent.source_fact(fact), search.return_value)
        discovery.assert_called()
        search.assert_called_once_with(fact, ["article"], articles_only=True)

    def test_graph_execution_failure_does_not_become_corpus_absence(self):
        agent = Agent(MagicMock(), self.trace, MagicMock())
        with (patch.object(agent, "arguments", return_value={"scope": {}}),
              patch.object(agent, "call", side_effect=TimeoutError), patch.object(agent, "search") as search):
            with self.assertRaises(TimeoutError):
                agent.structured_fact({"request": "List the events", "tool": "events"})
        search.assert_not_called()

    def test_close_event_alias_checks_the_measurement_and_discipline(self):
        self.assertTrue(compatible_event("floor exercise", "floor"))
        self.assertTrue(compatible_event("50 metre freestyle", "50-metre freestyle"))
        self.assertFalse(compatible_event("air pistol", "air rifle"))
        self.assertFalse(compatible_event("100 m freestyle", "100 m freestyle relay"))
        self.assertFalse(compatible_event("+100 kg", "100 kg"))
        self.assertTrue(matches_event_label("Triathlon", {"event_name": "", "sport": "triathlon"}))
        self.assertFalse(matches_event_label("triathlon relay", {"event_name": "", "sport": "triathlon"}))

    def test_alias_lookup_keeps_the_absent_edition_and_does_not_broaden_to_other_years(self):
        agent = Agent(MagicMock(), self.trace, MagicMock())
        scope = {"year": 2022, "season": "Summer", "sport": "archery", "event_name": "individual archery"}
        empty = ToolResult([], Coverage({}, "event", 0, 0, 0, "empty scope"))
        with patch.object(agent, "call", return_value=empty) as call:
            self.assertIsNone(agent.event_alias({"request": "Who won in 2022?"}, scope))
        call.assert_called_once_with("events", {"scope": {"year": 2022, "season": "Summer", "sport": "archery"}})

    def test_missing_official_evidence_does_not_prove_the_underlying_negative(self):
        agent = Agent(MagicMock(), self.trace, MagicMock())
        limit = {"doc_id": "audit", "value": None, "disposition": "limiting_evidence", "links": []}
        witness = {"doc_id": "witness", "value": True, "disposition": "context_only",
                   "source_name": "Witness", "published_at": "2028-07-20", "source_type": "witness", "links": []}
        found = agent.source_verdict({"request": "Does the missing entry establish a negative?"},
                                     [limit, witness], {"state": "unresolved", "value": None}, [limit])
        self.assertEqual(found.value, {"establishes_fact": False, "finding": "unconfirmed"})
        self.assertEqual(found.citations, ("audit", "witness"))

    def test_rate_limit_backoff_is_logged_and_retry_usage_is_preserved(self):
        response = MagicMock(status_code=429, headers={"Retry-After": "8"})
        response.json.return_value = {}
        success = MagicMock(status_code=200)
        success.json.return_value = {"usage": {"prompt_tokens": 6, "completion_tokens": 2},
            "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [{"function": {
                "name": "check", "arguments": '{"key":"yes"}'}}]}}]}
        with (patch("round2.model.requests.post", side_effect=[response, success]),
              patch("round2.model.sleep") as backoff):
            self.assertEqual(Model(self.cfg, self.trace).ask("check", "choose", {}, obj(key=text("yes"))),
                             {"key": "yes"})
        backoff.assert_called_once_with(8)
        self.assertEqual([s["tool"] for s in self.trace.steps], ["check", "model_backoff", "check"])
        self.assertEqual(sum(s.get("input_tokens", 0) for s in self.trace.steps), 6)

    def test_release_filter_keeps_the_requested_years_in_the_projection(self):
        model = MagicMock()
        model.ask.side_effect = lambda name, prompt, data, schema, check: check({
            "view": "titles", "parameters": [{"key": "role", "value": "director"},
                {"key": "name", "value": "A Director"}, {"key": "released_to", "value": "1989"}],
        })
        args = Agent(MagicMock(), self.trace, model).arguments("films", "Films by A Director before 1990")
        self.assertEqual(args["_view"], "releases")
        self.assertEqual(args["_filters"], {"released_to": 1989})

    def test_preliminary_report_must_have_applied_at_a_valid_time_cutoff(self):
        agent = Agent(MagicMock(), self.trace, MagicMock())
        report = {"claim_status": "provisional", "value": "First report", "doc_id": "display",
                  "source_type": "scoreboard", "valid_from_epoch": 120, "valid_until_epoch": -1}
        fact = {"mode": "valid_at", "at": "1970-01-01T00:01:59+00:00", "request": "Initial result at the cutoff"}
        self.assertIsNone(agent.preliminary_claim(fact, [report]).value)
        visible = agent.preliminary_claim(dict(fact, at="1970-01-01T00:02:00+00:00"), [report])
        self.assertEqual(visible.value, {"provisional": "First report"})
        self.assertEqual(visible.citations, ("display",))
