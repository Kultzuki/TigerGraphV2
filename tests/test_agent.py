import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, call, patch

from round2.agent import Agent, compatible_event, matches_event_label
from round2.answer_views import structured_choices
from round2.dataset import Dataset
from round2.model import AgentError, Model, ModelSettings, obj, text
from round2.passages import build_index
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

    def test_office_duration_binds_the_neighbor_from_the_previous_fact(self):
        agent = Agent(None, self.trace, Model(self.cfg, self.trace))
        first = "Who held the office both before and after Rowan Hale?"
        second = "How long did that person hold the office in total?"
        facts = [{"request": request, "tool": "office_succession", "terms": "borough mayor",
                  "mode": "current", "at": "", "claim_view": "value"} for request in (first, second)]
        neighbor = {"id": "neighbor", "name": "Eli Soto"}
        row = {"holder": {"id": "holder", "name": "Rowan Hale"}, "office_id": "mayor", "office_name": "Mayor",
               "start_raw": "2001-01-01", "end_raw": "2002-01-01", "start_date": "2001-01-01",
               "end_date": "2002-01-01", "start_precision": "day", "end_precision": "day",
               "predecessor_state": "parsed", "successor_state": "parsed",
               "predecessors": [neighbor], "successors": [neighbor], "references": [{"doc_id": "borough-record"}]}
        coverage = Coverage({}, "term", 1, 1, 1, "fixture")

        def reply(stage, instructions, prompt, schema, usage):
            usage.report(2, 1)
            data = json.loads(prompt)
            if stage == "plan":
                self.assertEqual(agent.prior_findings, [])
                return {"facts": facts}
            self.assertEqual(stage, "tool_arguments")
            if data["request"] == first:
                self.assertNotIn("prior_findings", data)
                person, view = "Rowan Hale", "predecessor_and_successor"
            else:
                previous, = data["prior_findings"]
                self.assertEqual((previous["request"], previous["supported"]), (first, True))
                person, = previous["value"][0]["both_preceded_and_succeeded"]
                view = "duration"
            return {"view": view, "parameters": [{"key": "holder", "value": person},
                                                  {"key": "office", "value": "Mayor"}]}

        agent.prior_findings = [{"request": "Old question", "value": "old answer", "supported": True}]
        with (patch.object(agent.model, "_generate", side_effect=reply),
              patch.object(agent, "call", side_effect=[
                  ToolResult([row], coverage), ToolResult([{**row, "holder": neighbor}], coverage)
              ]) as graph, patch.object(agent.evidence, "verify_index")):
            answer = agent.answer(first + " " + second)
        self.assertEqual(graph.call_args_list, [
            call("office_succession", {"holder": {"name": "Rowan Hale"}, "office": "Mayor"}),
            call("office_succession", {"holder": {"name": "Eli Soto"}, "office": "Mayor"}),
        ])
        self.assertEqual(answer["status"], "answered")
        self.assertEqual(answer["answer"][1]["value"]["days"], 365)

    def test_infobox_hit_expands_to_a_verified_body_paragraph_before_rewriting(self):
        agent = Agent(None, self.trace, Model(self.cfg, self.trace))
        fact = {"request": "Why did the harbor close?", "terms": "harbor closure"}
        infobox = {"passage_id": "infobox", "doc_id": "harbor", "title": "Harbor closure",
                   "document_kind": "event", "section": "infobox", "text": "[Infobox]\n  status: Closed",
                   "start_offset": 0}
        paragraph = "The bridge failed inspection. A tide alert blocked the alternate entrance."
        body = {**infobox, "passage_id": "body", "section": "body", "text": "Report\n\n" + paragraph,
                "start_offset": len(infobox["text"])}
        staged_index = Dataset()
        staged_index.vertex("Document", "harbor", title=infobox["title"], kind="event")
        for row in (infobox, body):
            staged_index.vertex("Passage", row["passage_id"], doc_id=row["doc_id"], text=row["text"])
        agent.evidence.index_path = self.directory / "passages.db"
        build_index(agent.evidence.index_path, staged_index, "a" * 64)
        coverage = Coverage({}, "passage", 1, 1, 1, "fixture")
        agent.prior_findings = [{"request": "Which harbor?", "value": "Harbor Point", "supported": True}]

        def reply(stage, instructions, prompt, schema, usage):
            usage.report(2, 1)
            data = json.loads(prompt)
            self.assertEqual(data["prior_findings"], agent.prior_findings)
            if stage == "select_passage":
                return {"excerpts": [] if len(data["passages"]) == 1 else
                        [{"key": "2", "quote": "The bridge failed inspection."}]}
            self.assertEqual(stage, "verify_passage_claim")
            self.assertEqual(data["options"]["1"][0]["excerpt"], paragraph)
            return {"key": "1"}

        with (patch.object(agent.model, "_generate", side_effect=reply) as generate,
              patch.object(agent, "call", side_effect=[ToolResult([infobox], coverage),
                                                       ToolResult([infobox, body], coverage)]) as graph):
            answer = agent.search(fact)
        self.assertEqual(graph.call_args_list, [
            call("search_passages", {"terms": "harbor closure", "limit": 5}),
            call("document_passages", {"doc_id": "harbor"}),
        ])
        self.assertEqual([c.args[0] for c in generate.call_args_list],
                         ["select_passage", "select_passage", "verify_passage_claim"])
        self.assertEqual((answer.value, answer.citations, answer.complete), (paragraph, ("harbor",), True))
        quote, = [s for s in self.trace.steps if s["tool"] == "verified_quote"]
        start = body["start_offset"] + len("Report\n\n")
        self.assertEqual((quote["start_offset"], quote["end_offset"]), (start, start + len(paragraph)))

    def test_article_expansion_skips_a_complete_hit_and_an_oversized_article(self):
        agent = Agent(None, self.trace, Model(self.cfg, self.trace))
        index = Dataset()
        rows = []
        for doc, count in (("complete", 1), ("large", 13)):
            index.vertex("Document", doc, title=doc, kind="event")
            for pos in range(count):
                index.vertex("Passage", f"{doc}-{pos}", doc_id=doc, text=f"paragraph {pos}")
            rows.append({"doc_id": doc, "passage_id": f"{doc}-0", "title": doc, "section": "infobox",
                         "document_kind": "event"})
        agent.evidence.index_path = self.directory / "passages.db"
        build_index(agent.evidence.index_path, index, "a" * 64)
        with patch.object(agent, "call") as graph:
            found = agent.expand_articles(ToolResult(rows, Coverage({}, "passage", 2, 2, 2, "fixture")), "review")
        self.assertIsNone(found)
        graph.assert_not_called()

    def test_targeted_search_gets_the_resolved_referent_from_prior_findings(self):
        agent = Agent(None, self.trace, Model(self.cfg, self.trace))
        agent.prior_findings = [{"request": "Who prepared the report?", "value": "Jules Min", "supported": True}]
        fact = {"request": "Where did that person work?", "terms": "workplace"}
        empty = ToolResult([], Coverage({}, "passage", 0, 0, 0, "fixture"))

        def reply(stage, instructions, prompt, schema, usage):
            usage.report(2, 1)
            self.assertEqual(stage, "targeted_search")
            self.assertEqual(json.loads(prompt)["prior_findings"], agent.prior_findings)
            return {"terms": "Jules Min"}

        with patch.object(agent.model, "_generate", side_effect=reply), patch.object(agent, "call", return_value=empty) as graph:
            agent.search(fact)
        self.assertEqual(graph.call_args.kwargs, {})
        self.assertEqual(graph.call_args.args[1]["terms"], "Jules Min")

    def test_preliminary_report_must_have_applied_at_a_valid_time_cutoff(self):
        agent = Agent(MagicMock(), self.trace, MagicMock())
        report = {"claim_status": "provisional", "value": "First report", "doc_id": "display",
                  "source_type": "scoreboard", "valid_from_epoch": 120, "valid_until_epoch": -1}
        fact = {"mode": "valid_at", "at": "1970-01-01T00:01:59+00:00", "request": "Initial result at the cutoff"}
        self.assertIsNone(agent.preliminary_claim(fact, [report]).value)
        visible = agent.preliminary_claim(dict(fact, at="1970-01-01T00:02:00+00:00"), [report])
        self.assertEqual(visible.value, {"provisional": "First report"})
        self.assertEqual(visible.citations, ("display",))
