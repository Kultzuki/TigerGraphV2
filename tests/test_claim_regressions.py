import json
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch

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
                     articles=("event-article",), article_text=None):
        fact = {"request": question, "tool": tool, "terms": "meet records", "mode": "current", "at": "",
                "claim_view": view}
        with (self.mock_decisions({"plan": {"facts": [fact]}, **decisions}),
              patch.object(self.agent, "source_fact", side_effect=lambda planned: self.agent.claim_finding(
                  planned, claim_history(rows), "Spring meet", articles)),
              patch.object(self.agent.evidence, "verify_index"),
              patch.object(self.agent, "call", return_value=claim_history(
                  [{"doc_id": "event-article", "text": article_text, "start_offset": 30, "title": "Meet report"}]
                  if article_text is not None else [])) as graph):
            answer = self.agent.answer(question)
        if article_text is None:
            graph.assert_not_called()
        else:
            graph.assert_called_once_with("document_passages", {"doc_id": "event-article"})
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
            claim("newsletter", "starter_count", 26, source="sports_newsletter", status="reported"),
            claim("newsletter", "medalists", ["A Winner"], source="sports_newsletter", status="reported"),
        ]

        def select_history(data):
            return {"keys": [key for key, row in data["options"].items() if row["predicate"] != "medalists"],
                    "targets": [key for key, row in data["options"].items() if row["predicate"] == "reserve_names"]}

        def verify(data):
            self.assertEqual(data["question"], question)
            self.assertEqual(data["request"], question)
            values = {r["fact"]: r["value"] for r in data["values"]}
            self.assertEqual(len(values), 6)
            self.assertIn("reserve_names", values)
            self.assertIsNone(values["reserve_names"])
            self.assertEqual(values["reserve_entry_ids"], ["R1", "R2"])
            self.assertEqual(data["targets"], [["reserve_names", ""]])
            self.assertEqual([q["doc_id"] for q in data["verified_quotes"]], ["register"])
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
            ("history", {"identify_history_predicates": select_history, "verify_claim_history": verify,
                         "select_limiting_records": select_limits}),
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
        decisions = {"identify_history_predicates": {"keys": ["1", "2", "3"], "targets": ["3"]},
                     "verify_claim_history": {"status": "not_in_corpus"},
                     "explain_claim": {"support": []}}
        answer = self.answer_claim(question, rows, decisions, tool="person_claim")
        self.assertEqual(answer["status"], "not_in_corpus")
        self.assertEqual(answer["citations"], ["delegation", "register"])

    def test_history_preserves_values_when_only_part_of_request_is_established(self):
        rows = [claim("register", "entry_count", 26, source="registration"),
                claim("register", "reserve_names", None, source="registration", status="unavailable")]
        decisions = {"identify_history_predicates": {"keys": ["1", "2"], "targets": ["1", "2"]},
                     "verify_claim_history": {"status": "partial"},
                     "explain_claim": {"support": []}}
        answer = self.answer_claim("How many entered, and who held the reserves?", rows, decisions, articles=())
        self.assertEqual(answer["status"], "partial")
        self.assertEqual([row["value"] for row in answer["answer"]], [26, None])
        self.assertEqual(answer["citations"], ["register"])

    def test_history_verifies_a_revision_with_the_original_and_actual_venue_quotes(self):
        draft = claim("draft", "venue", "East Hall", source="draft_allocation", status="draft",
                      passage="The initial schedule assigned the final to East Hall.")
        final = claim("decision", "venue", "North Field", source="venue_assignment", status="certified",
                      passage="The organizers reassigned the final to North Field.",
                      links=[{"related_id": draft["claim_id"], "doc_id": "draft", "relation": "supersedes"}])
        article = "The final took place at North Field on Sunday."

        def verify(data):
            self.assertIn('East Hall" (superseded)', data["values"][0]["evidence"])
            self.assertEqual(data["values"][0]["value"], "North Field")
            self.assertEqual([q["quote"] for q in data["verified_quotes"]],
                             [draft["source_passage"], final["source_passage"], article])
            return {"status": "answered"}

        decisions = {"identify_history_predicates": {"keys": ["1"], "targets": ["1"]},
                     "explain_claim": {"support": [{"doc": "draft", "quote": draft["source_passage"]},
                                                   {"doc": "decision", "quote": final["source_passage"]},
                                                   {"doc": "event-article", "quote": article}]},
                     "verify_claim_history": verify}
        answer = self.answer_claim("Where was the final first scheduled and where did it take place?",
                                   [draft, final], decisions, article_text=article)
        self.assertEqual(answer["status"], "answered")
        self.assertEqual(answer["citations"], ["decision", "draft", "event-article"])
        stages = [s["tool"] for s in self.trace.steps]
        self.assertLess(stages.index("explain_claim"), stages.index("verify_claim_history"))
        self.assertTrue(next(s for s in self.trace.steps if s["tool"] == "verified_fact")["complete"])

    def test_history_uses_verified_population_evidence_to_explain_a_discrepancy(self):
        rows = [
            claim("register", "entry_count", 18, source="registration", passage="There were 18 entry slots."),
            claim("jury", "starter_count", 16, source="shooting_jury", passage="Only 16 entrants started."),
            claim("newsletter", "starter_count", 18, source="sports_newsletter",
                  passage="Eighteen athletes competed at the meet."),
        ]
        article = "Sixteen athletes competed at the spring meet."

        def verify(data):
            self.assertEqual([record["value"] for record in data["values"]], [18, 16])
            self.assertIn("18 (context_only)", data["values"][1]["evidence"])
            self.assertEqual({q["quote"] for q in data["verified_quotes"]},
                             {article, *(r["source_passage"] for r in rows)})
            return {"status": "answered"}

        decisions = {"identify_history_predicates": {"keys": ["1", "2"], "targets": ["1", "2"]},
                     "explain_claim": {"support": [{"doc": row["doc_id"], "quote": row["source_passage"]}
                                                   for row in rows] + [{"doc": "event-article", "quote": article}]},
                     "verify_claim_history": verify}
        answer = self.answer_claim("Why do the meet report and newsletter give different competitor totals?",
                                   rows, decisions, article_text=article)
        self.assertEqual(answer["status"], "answered")
        self.assertEqual(answer["citations"], ["event-article", "jury", "newsletter", "register"])

    def test_history_keeps_reported_but_unconfirmed_claims_partial(self):
        audit = claim("audit", "pause_exists", None, source="operations_audit", status="unavailable",
                      passage="The review could neither confirm nor rule out an interruption.")
        witness = claim("observer", "pause_exists", True, source="observer", status="reported",
                        passage="A participant reported a pause near the end of the meet.")

        def verify(data):
            value = data["values"][0]["value"]
            self.assertIsNone(value["official"])
            self.assertEqual(value["reports"][0]["status"], "unverified")
            self.assertEqual([q["doc_id"] for q in data["verified_quotes"]], ["audit", "observer"])
            return {"status": "partial"}

        decisions = {"identify_history_predicates": {"keys": ["1"], "targets": ["1"]},
                     "explain_claim": {"support": [{"doc": row["doc_id"], "quote": row["source_passage"]}
                                                   for row in (audit, witness)]},
                     "verify_claim_history": verify}
        answer = self.answer_claim("What interruption was reported, and what did the review confirm?",
                                   [audit, witness], decisions, articles=())
        self.assertEqual(answer["status"], "partial")
        self.assertEqual(answer["citations"], ["audit", "observer"])

    def test_resolved_person_discovers_event_and_keeps_a_separate_attribution_time_scope(self):
        request_at = "Which federation did Kit Reed represent at the cutoff?"
        request_credit = "Which federation received credit for the earlier medal?"
        at = "2027-06-01T12:00:00+00:00"
        person = {"id": "kit", "name": "Kit Reed"}
        event = {"id": "final", "person_ids": ["kit"], "records": [{"source_label": "Spring final"}],
                 "references": []}
        facts = [{"tool": "person_claim", "request": request, "terms": "Kit Reed spring final",
                  "mode": mode, "at": when, "claim_view": "value"}
                 for request, mode, when in ((request_at, "valid_at", at), (request_credit, "current", ""))]
        history = claim_history([
            claim("transfer", "sporting_nationality", "Irish federation", source="transfer_notice") |
            {"valid_from_epoch": int(datetime.fromisoformat(at).timestamp())},
            claim("certificate", "entry_noc", "GBR", source="entry_certificate"),
        ])

        def predicate(data):
            key = "sporting_nationality" if data["request"] == request_at else "entry_noc"
            return {"key": next(id for id, row in data["options"].items() if row["predicate"] == key)}

        decisions = {"plan": {"facts": facts}, "tool_arguments": {
            "parameters": [{"key": "name", "value": "Kit Reed"}], "view": "select"},
            "identify_predicate": predicate}
        personal = replace(claim_history([]), summary={"people": [person]})
        linked = replace(claim_history([event]), summary={"people": [person]})
        with (self.mock_decisions(decisions),
              patch.object(self.agent, "find_claim_events", return_value=linked) as discovery,
              patch.object(self.agent, "call", side_effect=[personal, history, personal, history]) as graph,
              patch.object(self.agent.evidence, "verify_index")):
            answer = self.agent.answer("At the cutoff who did Kit represent, and who received the earlier medal credit?")
        self.assertEqual(discovery.call_args_list, [call(fact, {}, source_docs=()) for fact in facts])
        anchors = {"subject_type": "event", "subject_id": "final", "related_subjects": [["kit", "Person"]]}
        self.assertEqual(graph.call_args_list[1::2], [call("claim_history", anchors)] * 2)
        self.assertEqual(answer["status"], "answered")
        self.assertEqual([item["value"] for item in answer["answer"]], ["Irish federation", "GBR"])
        resolution = [(s["mode"], s["predicate"]) for s in self.trace.steps if s["tool"] == "resolve_source_authority"]
        self.assertEqual(resolution, [("valid_at", "sporting_nationality"), ("current", "entry_noc")])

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
