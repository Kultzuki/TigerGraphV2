"""v4 Phase 3 rendering: qualifiers beside their asked item, premise demotion, readable fast-path values.

Offline: submissions are validated against a registry of synthetic passage rows, and projections are
computed from hand-built tool results, so only code decides what is rendered.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock

from round2.answer_views import DIRECT_VIEWS, Choice, try_direct_projection
from round2.ledger import EvidenceLedger
from round2.tool_results import Coverage, ToolResult, extrema
from round2.tool_schemas import SUBMIT_ANSWER_TOOL
from round2.trace import TraceRecorder
from round2.validator import finalize, validate_submission

VENUE = [
    ("FINAL", "The final assignment places the track cycling final at Carson Velodrome."),
    ("DRAFT", "The draft venue plan was superseded by the final assignment."),
    ("ENTRY", "Lena Ortiz and Mara Quist registered for the heat."),
    ("NOTE", "Both witness estimates remain unverified."),
]


def fact(item, value, support, *, established=True, kind="fact", **other):
    return {"item": item, "kind": kind, "established": established, "value": value, "support": support, **other}


def context(item, value, support, **other):
    return fact(item, value, support, kind="context", **other)


class Harness(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.trace = TraceRecorder("rendering", Path(temp.name) / "requests.jsonl")

    def ledger(self, question, passages=VENUE):
        ledger = EvidenceLedger(question=question)
        rows = [{"doc_id": doc, "passage_id": f"p{i}", "text": text} for i, (doc, text) in enumerate(passages)]
        obs = {"tool": "document_passages", "rows": rows}
        n = ledger.registry.assign(obs)
        ledger.registry.register(n, obs)
        ledger.tool_calls_executed = 1
        ledger.broad_search_done = True
        return ledger

    def submit(self, question, items, *, status="answered", final_chance=False, passages=VENUE):
        ledger = self.ledger(question, passages)
        payload = {"status": status, "answer": "model text", "explanation": "Model explanation.",
                   "requested_items": items}
        accepted, error = validate_submission(question, json.dumps(payload), ledger, final_chance=final_chance,
                                              trace=self.trace)
        return accepted, error, ledger

    def answer(self, question, items, **kw):
        accepted, error, ledger = self.submit(question, items, **kw)
        self.assertIsNone(error)
        return finalize(question, accepted, ledger, turns=1, trace=self.trace, evidence=MagicMock())

    def step(self, answer, tool):
        steps = [s for s in answer["trace"] if s["tool"] == tool]
        return steps[-1]


VENUE_Q = "Which venue hosts the track cycling final?"
VENUE_ITEM = fact("Track cycling final venue", "Carson Velodrome", ["o1.1"])
SUPERSEDED = context("Draft venue", "The draft venue plan was superseded by the final assignment.", ["o1.2"],
                     qualifies=0)


class QualifierRenderingTests(Harness):
    def test_schema_offers_an_optional_integer_qualifies(self):
        items = SUBMIT_ANSWER_TOOL["function"]["parameters"]["properties"]["requested_items"]["items"]
        self.assertEqual(items["properties"]["qualifies"], {"type": "integer"})
        self.assertNotIn("qualifies", items["required"])

    def test_a_scalar_answer_carries_its_qualifiers_in_parentheses(self):
        ans = self.answer(VENUE_Q, [VENUE_ITEM, SUPERSEDED,
                                    context("Final", "The final assignment places the track cycling final", ["o1.1"],
                                            qualifies=0)])
        self.assertEqual(ans["answer"], "Carson Velodrome (The draft venue plan was superseded by the final "
                                        "assignment; The final assignment places the track cycling final)")
        self.assertEqual(ans["status"], "answered")
        # The qualifier's document joins the citations, and its verified_fact shows it.
        self.assertEqual(ans["citations"], ["DRAFT", "FINAL"])
        fact_step = next(s for s in ans["trace"] if s["tool"] == "verified_fact"
                         and s.get("request") == "Track cycling final venue")
        self.assertEqual(fact_step["qualifiers"][0], {"item": "Draft venue", "value": SUPERSEDED["value"],
                                                      "citations": ["DRAFT"]})
        self.assertEqual(len(fact_step["qualifiers"]), 2)
        self.assertFalse([s for s in ans["trace"] if s["tool"] == "verified_fact" and s.get("request") == VENUE_Q])

    def test_several_items_append_qualifiers_to_their_own_line(self):
        question = "Which venue hosts the final, and who registered?"
        ans = self.answer(question, [
            fact("Registered athletes", "Lena Ortiz and Mara Quist", ["o1.3"]),
            VENUE_ITEM,
            {**SUPERSEDED, "qualifies": 1},
        ])
        self.assertEqual(ans["answer"], "- Registered athletes: Lena Ortiz and Mara Quist\n"
                                        "- Track cycling final venue: Carson Velodrome (The draft venue plan was "
                                        "superseded by the final assignment)")
        self.assertEqual(ans["citations"], ["DRAFT", "ENTRY", "FINAL"])

    def test_a_list_answer_stays_native_and_its_qualifiers_go_to_the_explanation(self):
        question = "Who registered for the heat?"
        ans = self.answer(question, [
            fact("Registered athletes", ["Lena Ortiz", "Mara Quist"], ["o1.3"]),
            context("Estimates", "Both witness estimates remain unverified.", ["o1.4"], qualifies=0),
        ])
        self.assertEqual(ans["answer"], ["Lena Ortiz", "Mara Quist"])
        self.assertIn("Registered athletes: Both witness estimates remain unverified.", ans["explanation"])
        self.assertEqual(ans["citations"], ["ENTRY", "NOTE"])

    def test_unattached_context_stays_unrendered_and_uncited(self):
        ans = self.answer(VENUE_Q, [VENUE_ITEM, {k: v for k, v in SUPERSEDED.items() if k != "qualifies"}])
        self.assertEqual(ans["answer"], "Carson Velodrome")
        self.assertEqual(ans["citations"], ["FINAL"])
        self.assertNotIn("qualifies_ignored", self.step(ans, "validate_answer"))

    def test_invalid_qualifies_is_ignored_never_rejected(self):
        cases = {
            "on a fact": [{**VENUE_ITEM, "qualifies": 1}, {**SUPERSEDED, "qualifies": None}],
            "out of range": [VENUE_ITEM, {**SUPERSEDED, "qualifies": 5}],
            "itself": [VENUE_ITEM, {**SUPERSEDED, "qualifies": 1}],
            "a context target": [VENUE_ITEM, {**SUPERSEDED, "qualifies": 2},
                                 context("Final", "The final assignment", ["o1.1"])],
            "not an integer": [VENUE_ITEM, {**SUPERSEDED, "qualifies": "0"}],
            "a boolean": [VENUE_ITEM, {**SUPERSEDED, "qualifies": True}],
            "not established": [VENUE_ITEM, {**SUPERSEDED, "established": False, "value": None}],
        }
        for case, items in cases.items():
            with self.subTest(case=case):
                ans = self.answer(VENUE_Q, items)
                self.assertEqual((ans["status"], ans["answer"], ans["citations"]),
                                 ("answered", "Carson Velodrome", ["FINAL"]))
                step = self.step(ans, "validate_answer")
                self.assertTrue(step["passed"])
                self.assertEqual(len(step["qualifies_ignored"]), 1, step.get("qualifies_ignored"))

    def test_a_failing_qualifier_is_never_rendered(self):
        invented = {**SUPERSEDED, "value": "The draft venue was Velodrome 9."}
        accepted, error, _ = self.submit(VENUE_Q, [VENUE_ITEM, invented])
        self.assertIsNone(accepted)
        self.assertIn("item 2", error)
        ans = self.answer(VENUE_Q, [VENUE_ITEM, invented], final_chance=True)
        self.assertEqual((ans["answer"], ans["citations"]), ("Carson Velodrome", ["FINAL"]))

    def test_qualifiers_of_a_failing_asked_item_are_not_rendered(self):
        wrong = fact("Track cycling final venue", "Dominguez Hills", ["o1.1"])
        ans = self.answer(VENUE_Q, [wrong, SUPERSEDED], final_chance=True)
        self.assertNotIn("superseded", json.dumps(ans["answer"]))
        self.assertNotIn("DRAFT", ans["citations"])


DNS = [
    ("ENTRY", "2 registered athletes did not start; the list does not name them."),
    ("HEAT", "Heat 1 had 3 starters and 2 non-starters."),
]


class PremiseDemotionTests(Harness):
    names = fact("Names of the non-starters", None, ["o1.1"], established=False)

    def test_a_count_restating_the_question_does_not_make_the_answer_partial(self):
        for question, value in (("Which two athletes registered but did not start?", "2"),
                                ("Which two athletes registered but did not start?", 2),
                                ("Which 2 athletes registered but did not start?", "two"),
                                ("Which TWO athletes registered but did not start?", "two.")):
            with self.subTest(question=question, value=value):
                ans = self.answer(question, [self.names, fact("Number of non-starters", value, ["o1.1"])],
                                  status="partial", passages=DNS)
                step = self.step(ans, "validate_answer")
                self.assertEqual(step["demoted_premise"], ["Number of non-starters"])
                self.assertEqual((step["derived_status"], ans["status"]), ("not_in_corpus", "not_in_corpus"))
                self.assertEqual(ans["citations"], ["ENTRY"])

    def test_numbers_the_question_does_not_state_stay_asked(self):
        question = "Which athletes registered but did not start, and how many starters did heat 1 have?"
        ans = self.answer(question, [self.names, fact("Starters in heat 1", "3", ["o1.2"])], status="partial",
                          passages=DNS)
        step = self.step(ans, "validate_answer")
        self.assertNotIn("demoted_premise", step)
        self.assertEqual(ans["status"], "partial")
        self.assertIn("Starters in heat 1: 3", ans["answer"])

    def test_digits_inside_a_longer_number_do_not_count(self):
        question = "Which athletes registered for heat 12 but did not start?"
        ans = self.answer(question, [self.names, fact("Number of non-starters", "2", ["o1.1"])], status="partial",
                          passages=DNS)
        self.assertNotIn("demoted_premise", self.step(ans, "validate_answer"))
        self.assertEqual(ans["status"], "partial")

    def test_the_only_asked_item_is_never_demoted(self):
        question = "Did 2 registered athletes not start?"
        ans = self.answer(question, [fact("Number of non-starters", "2", ["o1.1"])], passages=DNS)
        self.assertNotIn("demoted_premise", self.step(ans, "validate_answer"))
        self.assertEqual((ans["status"], ans["answer"]), ("answered", "2"))

    def test_every_premise_kept_when_all_asked_items_restate_the_question(self):
        question = "Were there 2 non-starters and 3 starters in heat 1?"
        ans = self.answer(question, [fact("Non-starters", "2", ["o1.2"]), fact("Starters", "3", ["o1.2"])],
                          passages=DNS)
        self.assertNotIn("demoted_premise", self.step(ans, "validate_answer"))
        self.assertEqual(ans["status"], "answered")

    def test_a_demoted_premise_with_qualifies_renders_as_a_qualifier(self):
        question = "Which two athletes registered but did not start?"
        ans = self.answer(question, [self.names, fact("Number of non-starters", "2", ["o1.1"], qualifies=0)],
                          status="not_in_corpus", passages=DNS)
        step = self.step(ans, "validate_answer")
        self.assertEqual(step["demoted_premise"], ["Number of non-starters"])
        self.assertNotIn("qualifies_ignored", step)
        self.assertEqual(ans["status"], "not_in_corpus")
        # A bare figure is rendered with its label, so it cannot be read as another value's figure.
        self.assertIn("(Number of non-starters: 2)", ans["answer"])

    def test_prose_values_and_verdicts_are_not_demoted(self):
        question = "Which two athletes registered but did not start?"
        for item in (fact("Non-starters", "2 registered athletes did not start", ["o1.1"]),
                     fact("Non-starters", "2", ["o1.1"], kind="verdict")):
            with self.subTest(item=item):
                ans = self.answer(question, [self.names, item], status="partial", passages=DNS)
                self.assertNotIn("demoted_premise", self.step(ans, "validate_answer"))
                self.assertEqual(ans["status"], "partial")


def coverage(scope=None, n=3):
    return Coverage(scope or {}, "event", n, n, n, "fixture")


def medal_rows(*entries, **extra):
    return [{"noc_code": noc, "count": count, "references": [{"doc_id": doc}], **extra} for noc, count, doc in entries]


class RenderedChoiceTests(unittest.TestCase):
    def project(self, tool, result, view, **filters):
        choice = try_direct_projection(tool, result, filters={"direct_view": view, **filters})
        self.assertIsNotNone(choice, f"{tool}/{view} did not project")
        return choice

    def test_choice_rendered_defaults_to_the_value(self):
        choice = Choice("label", [1, 2], ("D",))
        self.assertEqual(choice.rendered, [1, 2])
        self.assertEqual(Choice("label", 3, ("D",), display="3 events"), Choice("label", 3, ("D",)))

    def test_medal_count_extrema_name_the_nation_and_unit(self):
        rows = medal_rows(("JPN", 8, "D1"), ("USA", 3, "D2"), ("IRI", 3, "D3"))
        result = ToolResult(rows, coverage({"color": "gold"}),
                            {"extrema": extrema(rows, key="noc_code", value="count", established=True)})
        maximum = self.project("medal_counts", result, "maximum")
        self.assertEqual(maximum.value, {"items": ["JPN"], "value": 8})
        self.assertEqual(maximum.rendered, "JPN: 8 golds")
        self.assertEqual(self.project("medal_counts", result, "minimum").rendered, "USA and IRI: 3 golds")
        self.assertEqual(self.project("medal_counts", result, "nations").rendered, "3 nations: IRI, JPN, USA")
        groups = self.project("medal_counts", result, "count")
        self.assertEqual(groups.rendered, groups.value)
        self.assertIsInstance(groups.rendered, list)

    def test_a_nation_name_carried_by_the_rows_is_shown_with_its_code(self):
        rows = [{**row, "noc_name": name} for row, name in
                zip(medal_rows(("JPN", 1, "D1"), ("USA", 0, "D2")), ("Japan", "United States"))]
        result = ToolResult(rows, coverage(), {"extrema": extrema(rows, key="noc_code", value="count",
                                                                  established=True)})
        self.assertEqual(self.project("medal_counts", result, "maximum").rendered, "Japan (JPN): 1 medal")

    def test_event_count_extrema_show_the_group_and_events(self):
        rows = [{"group": g, "count": c, "references": [{"doc_id": d}]} for g, c, d in ((2020, 5, "D1"), (2024, 9, "D2"))]
        result = ToolResult(rows, coverage({"group_by": "year"}),
                            {"extrema": extrema(rows, key="group", value="count", established=True)})
        self.assertEqual(self.project("event_counts", result, "maximum").rendered, "2024: 9 events")
        self.assertEqual(self.project("event_counts", result, "minimum").rendered, "2020: 5 events")
        groups = self.project("event_counts", result, "count")
        self.assertEqual(groups.rendered, groups.value)

    def test_event_extrema_name_the_events_and_metric(self):
        rows = [{"id": f"e{i}", "state": "reported", "event_label": label, "year": 2024, "metric": "nations",
                 "value": n, "unit": "nation", "references": [{"doc_id": f"D{i}"}]}
                for i, (label, n) in enumerate((("Women's 10 metre platform", 21), ("Men's 10 metre platform", 21),
                                                ("Mixed synchronized", 12)))]
        result = ToolResult(rows, coverage({"metric": "nations"}),
                            {"extrema": extrema(rows, key="id", value="value", established=True)})
        self.assertEqual(self.project("event_extrema", result, "maximum").rendered,
                         "Women's 10 metre platform and Men's 10 metre platform: 21 nations")
        self.assertEqual(self.project("event_extrema", result, "minimum").rendered, "Mixed synchronized: 12 nations")

    def test_series_extrema_are_readable_and_the_series_stays_native(self):
        rows = [{"id": f"y{y}", "year": y, "state": "reported", "metric": "nations", "value": n, "unit": "nation",
                 "series_id": "s", "references": [{"doc_id": f"D{y}"}]} for y, n in ((2000, 14), (2004, 17), (2008, 17))]
        result = ToolResult(rows, coverage({"metric": "nations"}), {"series": [
            {"series_id": "s", "extrema_by_unit": {"nation": extrema(rows, key="id", value="value", established=True)}}]})
        self.assertEqual(self.project("series_trend", result, "maximum").rendered, "2004 and 2008: 17 nations")
        self.assertEqual(self.project("series_trend", result, "minimum").rendered, "2000: 14 nations")
        series = self.project("series_trend", result, "series")
        self.assertEqual(series.rendered, series.value)
        self.assertIsInstance(series.rendered, dict)

    def test_event_lists_and_counts_are_unchanged(self):
        def event(label, doc, nations):
            record = {"doc_id": doc, "source_label": label, "venue": "", "date_raw": "", "winning_value": "",
                      "nations": nations, "teams": None, "competitors": None, "competitors_unit": "",
                      "references": [{"doc_id": doc}]}
            return {"year": 2024, "records": [record], "references": [{"doc_id": doc}]}
        rows = [event("Men's K-2", "D1", 12), event("Women's K-2", "D2", 14)]
        result = ToolResult(rows, coverage(n=2))
        for view in ("list", "count", "nations"):
            with self.subTest(view=view):
                choice = self.project("events", result, view)
                self.assertEqual(choice.rendered, choice.value)
        self.assertEqual(self.project("events", ToolResult(rows[:1], coverage(n=1)), "nations").rendered, 12)

    def test_award_lists_stay_native(self):
        winner = {"person_id": "p1", "name": "Dana Gray", "references": [{"doc_id": "D1"}]}
        row = {"id": "award", "year": 2012, "color": "gold", "series_id": "series", "event_label": "Rowing",
               "noc_code": "GBR", "claims": [{"recipients": [winner]}], "references": [{"doc_id": "D1"}]}
        choice = self.project("medal_results", ToolResult([row], coverage({"color": "gold"}, n=1)), "winners")
        self.assertEqual(choice.rendered, choice.value)
        self.assertIsInstance(choice.rendered, list)

    def test_every_direct_view_has_a_rendered_form(self):
        # Views outside the count and extremum shapes keep their native value as the rendered form.
        rendered = {"maximum", "minimum", "nations"}
        native = {view for views in DIRECT_VIEWS.values() for view in views.values()} - rendered
        self.assertEqual(native, {"list", "count", "competitors", "teams", "venue", "date_raw", "winning_value",
                                  "groups", "ranking", "series", "awards", "medallists", "repeated_winners",
                                  "athlete_counts", "film_filter", "gross_budget_ratio_max", "duration",
                                  "predecessor", "successor", "holders"})


if __name__ == "__main__":
    unittest.main()
