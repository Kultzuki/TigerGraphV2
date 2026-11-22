import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from round2.agent import Agent, Finding
from round2.model import Model, ModelSettings
from round2.tool_results import Coverage, ToolResult
from round2.trace import TraceRecorder


def claim(doc, predicate, value, *, source, status="recorded", passage=None, links=()):
    passage = passage or f"{doc} records {predicate}."
    return {"doc_id": doc, "claim_id": f"{doc}:{predicate}", "predicate_key": predicate, "qualifier": "",
            "value": value, "source_type": source, "source_name": doc, "claim_status": status,
            "source_passage": passage, "source_start": 17, "references": [{"text": passage}],
            "valid_from_epoch": -1, "valid_until_epoch": -1, "published_epoch": 0, "published_at": "",
            "observed_at": "", "effective_from": "", "links": links}


def claim_history(rows):
    return ToolResult(rows, Coverage({}, "claim", len(rows), len(rows), len(rows), "fixture"))


class ClaimRegressions(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.trace = TraceRecorder("fixture", Path(temp.name) / "requests.jsonl")
        settings = ModelSettings("test", "https://example.invalid", "unused", 10, 10, 10, 0, 35)
        self.agent = Agent(None, self.trace, Model(settings, self.trace))

    def answer_claim(self, question, rows, decisions, *, view="history", tool="event_claim",
                     articles=("event-article",)):
        fact = {"request": question, "tool": tool, "terms": "meet records", "mode": "current", "at": "",
                "claim_view": view}
        with (self.mock_decisions({"plan": {"facts": [fact]}, **decisions}),
              patch.object(self.agent, "source_fact", side_effect=lambda planned: self.agent.claim_finding(
                  planned, claim_history(rows), "Spring meet", articles)),
              patch.object(self.agent.evidence, "verify_index"),
              patch.object(self.agent, "call") as call):
            answer = self.agent.answer(question)
        call.assert_not_called()
        return answer

    def mock_decisions(self, replies):
        def generate(stage, instructions, prompt, schema, usage):
            usage.report(2, 1)
            reply = replies[stage]
            return reply(json.JSONDecoder().raw_decode(prompt)[0]) if callable(reply) else reply

        return patch.object(self.agent.model, "_generate", side_effect=generate)

    def test_anonymous_entries_leave_names_unavailable_in_both_claim_views(self):
        question = "Name the entrants who scratched before the spring meet."
        rows = [
            claim("register", "entry_count", 26, source="registration"),
            claim("register", "reserve_entry_ids", ["R1", "R2"], source="registration"),
            claim("register", "reserve_names", None, source="registration", status="unavailable",
                  passage="The two entries are anonymous reserve slots."),
            claim("jury", "nonstarter_count", 2, source="shooting_jury", status="certified"),
            claim("jury", "starter_count", 24, source="shooting_jury", status="certified"),
            claim("jury", "starter_noc_count", 5, source="shooting_jury", status="certified"),
            claim("newsletter", "medalists", ["A Winner"], source="sports_newsletter", status="reported"),
        ]

        def select_history(data):
            return {"keys": [key for key, row in data["options"].items() if row["predicate"] != "medalists"]}

        def verify(data):
            self.assertEqual(data["question"], question)
            self.assertEqual(data["request"], question)
            values = {r["fact"]: r["value"] for r in data["values"]}
            self.assertEqual(len(values), 6)
            self.assertIn("reserve_names", values)
            self.assertIsNone(values["reserve_names"])
            self.assertEqual(values["reserve_entry_ids"], ["R1", "R2"])
            return {"status": "not_in_corpus"}

        def explain(data):
            self.assertIsNone(data["decision"])
            self.assertEqual(set(data["passages"]), {"jury", "register"})
            self.assertEqual({r["doc_id"] for r in data["claims"]}, {"jury", "register"})
            return {"support": [{"doc": "register", "quote": rows[2]["source_passage"]}]}

        def select_value(data):
            target, = (key for key, row in data["options"].items() if row["predicate"] == "reserve_names")
            return {"key": target}

        def select_limits(data):
            self.assertEqual(set(data["records"]), {"jury"})
            return {"docs": ["jury"]}

        for view, decisions in (
            ("history", {"identify_history_predicates": select_history, "verify_claim_history": verify}),
            ("value", {"identify_predicate": select_value, "select_limiting_records": select_limits}),
        ):
            with self.subTest(view=view):
                answer = self.answer_claim(question, rows, decisions | {"explain_claim": explain}, view=view)
                self.assertEqual(answer["status"], "not_in_corpus")
                self.assertEqual(answer["citations"], ["jury", "register"])
                self.assertIn(rows[2]["source_passage"], answer["explanation"])

    def test_relationship_cannot_be_inferred_from_distinct_athletes_or_ids(self):
        question = "What family relationship do Harper and Lane have?"
        rows = [
            claim("delegation", "distinct_athletes", True, source="delegation"),
            claim("register", "athlete_registration_id", "ATH-17", source="registration"),
            claim("register", "family_relationship", None, source="registration", status="unavailable"),
            claim("delegation", "family_relationship", None, source="delegation", status="unavailable"),
        ]
        decisions = {"identify_history_predicates": {"keys": ["1", "2", "3"]},
                     "verify_claim_history": {"status": "not_in_corpus"},
                     "explain_claim": {"support": []}}
        answer = self.answer_claim(question, rows, decisions, tool="person_claim")
        self.assertEqual(answer["status"], "not_in_corpus")
        self.assertEqual(answer["citations"], ["delegation", "register"])

    def test_history_preserves_values_when_only_part_of_request_is_established(self):
        rows = [claim("register", "entry_count", 26, source="registration"),
                claim("register", "reserve_names", None, source="registration", status="unavailable")]
        decisions = {"identify_history_predicates": {"keys": ["1", "2"]},
                     "verify_claim_history": {"status": "partial"},
                     "explain_claim": {"support": []}}
        answer = self.answer_claim("How many entered, and who held the reserves?", rows, decisions, articles=())
        self.assertEqual(answer["status"], "partial")
        self.assertEqual([row["value"] for row in answer["answer"]], [26, None])
        self.assertEqual(answer["citations"], ["register"])

    def test_claim_quote_recovers_exact_whitespace_and_offsets(self):
        body = "Meeting minutes\n\nThe\tprimary list\n  omits names.\n"
        text = "The\tprimary list\n  omits names."
        row = claim("register", "reserve_names", None, source="registration", status="unavailable", passage=body)
        fact = {"request": "Who was listed as a reserve?", "mode": "current", "at": ""}
        finding = Finding(citations=("register",))
        decision = {"support": [{"doc": "register", "quote": "The primary list omits names."}]}
        with self.mock_decisions({"explain_claim": decision}):
            result = self.agent.explain_claim(fact, finding, claim_history([row]), [])
        self.assertIn(text, result.reason)
        verified, = [step for step in self.trace.steps if step["tool"] == "verified_claim_quote"]
        start = row["source_start"] + body.index(text)
        self.assertEqual((verified["start_offset"], verified["end_offset"]), (start, start + len(text)))

    def test_exhausted_claim_quote_retries_are_traced(self):
        row = claim("register", "reserve_names", None, source="registration", status="unavailable",
                    passage="The" + " " * 896 + "entry was withheld.")
        fact = {"request": "Who was listed as a reserve?", "mode": "current", "at": ""}
        finding = Finding(citations=("register",))
        self.agent.model.settings = replace(self.agent.model.settings, retries=1)
        quotes = ["The ... entry was withheld.", "The entry was withheld."]
        decisions = ({"support": [{"doc": "register", "quote": quote}]} for quote in quotes)
        with self.mock_decisions({"explain_claim": lambda _: next(decisions)}) as generate:
            result = self.agent.explain_claim(fact, finding, claim_history([row]), [])
        self.assertIs(result, finding)
        self.assertEqual(generate.call_count, 2)
        retry, exhausted, fallback = self.trace.steps
        self.assertEqual([step["error"] for step in (retry, exhausted)], ["InvalidDecision"] * 2)
        self.assertEqual(fallback["tool"], "unusable_claim_explanation")
