"""Synthetic regression tests for Stage 1: typed requested-result slots, locator demotion,
team roster list separation, and explicit trend extrema."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from round2.answer_views import structured_choices
from round2.ledger import EvidenceLedger
from round2.model import ToolCall
from round2.tool_results import Coverage, ToolResult
from round2.trace import TraceRecorder
from round2.v5.agent import extract_plan_slots
from round2.v5.drafts import DraftBook
from round2.validator import validate_submission


def _make_ledger(question: str, observations: list[dict], *, broad_search_done: bool = True) -> EvidenceLedger:
    ledger = EvidenceLedger(question=question)
    ledger.tool_calls_executed = len(observations)
    ledger.tool_calls_succeeded = len(observations)
    ledger.broad_search_done = broad_search_done
    for obs in observations:
        n = ledger.registry.assign(obs)
        ledger.registry.register(n, obs)
        from round2.ledger import ShownObservation
        ledger.observations.append(ShownObservation(n, obs.get("tool", "hipporag_search"), obs, None))
    return ledger


class Stage1TypedSlotsTests(unittest.TestCase):
    def test_unavailable_detail_with_article_locator_derives_not_in_corpus(self):
        question = "How long did the 2099 Summer Olympics men's singles squash final between Mira Vale and Tala Ren last?"
        obs = {
            "tool": "hipporag_search",
            "rows": [
                {
                    "doc_id": "SYN-SQ-1",
                    "title": "Squash at the 2099 Summer Olympics – Men's singles",
                    "text": "Mira Vale defeated Tala Ren 11-8, 11-6, 11-9 in the final.",
                }
            ],
        }
        ledger = _make_ledger(question, [obs], broad_search_done=True)
        payload = {
            "status": "partial",
            "explanation": "The squash article states the score but does not record the match duration.",
            "requested_items": [
                {
                    "request_id": "r1",
                    "item": "duration of the 2099 men's singles squash final",
                    "kind": "fact",
                    "established": False,
                    "value": None,
                    "support": ["o1.1"],
                },
                {
                    "request_id": "r2",
                    "item": "event article for 2099 men's singles squash",
                    "kind": "fact",
                    "established": True,
                    "value": "Squash at the 2099 Summer Olympics – Men's singles",
                    "support": ["o1.1"],
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("t1", Path(tmp) / "req.jsonl")
            accepted, err = validate_submission(question, json.dumps(payload), ledger, final_chance=False, trace=trace)
        self.assertIsNone(err)
        self.assertIsNotNone(accepted)
        self.assertEqual(accepted["status"], "not_in_corpus")

    def test_genuine_partial_preserved_when_one_requested_output_is_new_fact(self):
        question = "Who won the 2099 Summer Olympics men's singles squash final, and how long did the match last?"
        obs = {
            "tool": "hipporag_search",
            "rows": [
                {
                    "doc_id": "SYN-SQ-1",
                    "title": "Squash at the 2099 Summer Olympics – Men's singles",
                    "text": "Mira Vale defeated Tala Ren 11-8, 11-6, 11-9 to win the gold medal.",
                }
            ],
        }
        ledger = _make_ledger(question, [obs], broad_search_done=True)
        payload = {
            "status": "partial",
            "explanation": "Mira Vale won the final; match duration is not recorded.",
            "requested_items": [
                {
                    "request_id": "r1",
                    "item": "winner of the 2099 men's singles squash final",
                    "kind": "fact",
                    "established": True,
                    "value": "Mira Vale",
                    "support": ["o1.1"],
                },
                {
                    "request_id": "r2",
                    "item": "duration of the 2099 men's singles squash final",
                    "kind": "fact",
                    "established": False,
                    "value": None,
                    "support": ["o1.1"],
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("t2", Path(tmp) / "req.jsonl")
            accepted, err = validate_submission(question, json.dumps(payload), ledger, final_chance=False, trace=trace)
        self.assertIsNone(err)
        self.assertIsNotNone(accepted)
        self.assertEqual(accepted["status"], "partial")
        self.assertIn("Mira Vale", str(accepted["answer"]))

    def test_concatenated_camelcase_team_roster_validates_as_separate_list_entries(self):
        question = "Which four athletes were on the silver-medal relay team at the 2099 Games?"
        obs = {
            "tool": "olympic_medals",
            "rows": [
                {
                    "doc_id": "SYN-REL-1",
                    "event_label": "Women's relay",
                    "color": "silver",
                    "text": "Ana ReedBea ColeCara DiazDana Fox",
                }
            ],
        }
        ledger = _make_ledger(question, [obs], broad_search_done=False)
        payload = {
            "status": "answered",
            "explanation": "The silver-medal relay team comprised four athletes.",
            "requested_items": [
                {
                    "request_id": "r1",
                    "item": "silver-medal relay team athletes",
                    "kind": "fact",
                    "established": True,
                    "value": ["Ana Reed", "Bea Cole", "Cara Diaz", "Dana Fox"],
                    "support": ["o1.1"],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("t3", Path(tmp) / "req.jsonl")
            accepted, err = validate_submission(question, json.dumps(payload), ledger, final_chance=False, trace=trace)
        self.assertIsNone(err)
        self.assertIsNotNone(accepted)
        self.assertEqual(accepted["status"], "answered")
        self.assertEqual(accepted["answer"], ["Ana Reed", "Bea Cole", "Cara Diaz", "Dana Fox"])

    def test_series_trend_emits_explicit_peak_and_trough_with_ties(self):
        rows = [
            {"id": "e1", "year": 2000, "metric": "nations", "value": 15, "unit": "nations", "state": "reported",
             "series_id": "s1", "references": [{"doc_id": "D1"}]},
            {"id": "e2", "year": 2004, "metric": "nations", "value": 20, "unit": "nations", "state": "reported",
             "series_id": "s1", "references": [{"doc_id": "D2"}]},
            {"id": "e3", "year": 2008, "metric": "nations", "value": 20, "unit": "nations", "state": "reported",
             "series_id": "s1", "references": [{"doc_id": "D3"}]},
        ]
        summary = {
            "series": [{
                "series_id": "s1",
                "extrema_by_unit": {
                    "nations": {
                        "established": True,
                        "minimum": {"value": 15, "items": ["e1"], "references": [{"doc_id": "D1"}]},
                        "maximum": {"value": 20, "items": ["e2", "e3"], "references": [{"doc_id": "D2"}, {"doc_id": "D3"}]},
                    }
                },
            }]
        }
        res = ToolResult(rows, Coverage({"metric": "nations"}, "event", 3, 3, 3, "test"), summary)
        choices = structured_choices("series_trend", res)
        series_choice = next(c for c in choices if c.view == "series")
        self.assertEqual(series_choice.value["peak"], {"years": [2004, 2008], "value": 20, "unit": "nations"})
        self.assertEqual(series_choice.value["trough"], {"years": [2000], "value": 15, "unit": "nations"})

    def test_draftbook_retains_omitted_extremum_slot_and_extracts_typed_slots(self):
        calls = [
            ToolCall("c1", "olympic_events", json.dumps({
                "mode": "trend", "sport": "Rowing", "event_name": "Single sculls", "metric": "nations",
                "years": [2000, 2004, 2008],
                "asks": ["nations trend", "most nations edition", "fewest nations edition"],
                "outputs": ["series", "maximum", "minimum"],
            })),
            ToolCall("c2", "olympic_events", json.dumps({
                "mode": "list", "sport": "Rowing", "year": 2004, "read_event_evidence": True,
                "asks": ["2004 event article"],
            })),
        ]
        specs = extract_plan_slots(calls)
        by_label = {s["label"]: s for s in specs}
        self.assertEqual(by_label["nations trend"]["shape"], "trend")
        self.assertEqual(by_label["most nations edition"]["shape"], "comparison")
        self.assertEqual(by_label["fewest nations edition"]["shape"], "comparison")
        self.assertEqual(by_label["2004 event article"]["role"], "context")

        book = DraftBook()
        for s in specs:
            book.identify(s["label"], scope=s["scope"], shape=s["shape"], role=s["role"])
        # Context slot is not in requested labels
        self.assertEqual(len(book.requested_slots()), 3)
        self.assertEqual(len(book.context_slots()), 1)

        # If composer only submits r1 (trend) and omits r2/r3 (peak/trough), DraftBook keeps r2/r3 explicit!
        obs = {"tool": "olympic_events", "rows": [{"doc_id": "D1", "year": 2000, "nations": 15}]}
        ledger = _make_ledger("trend?", [obs])
        book.shown_refs.add("o1.1")
        assembled = book.assemble([
            {"request_id": "r1", "item": "nations trend", "kind": "fact", "established": True,
             "value": "2000: 15", "support": ["o1.1"]},
        ], ledger)
        ids = [it["request_id"] for it in assembled]
        self.assertEqual(ids, ["r1", "r2", "r3"])
        self.assertFalse(assembled[1]["established"])
        self.assertFalse(assembled[2]["established"])


if __name__ == "__main__":
    unittest.main()
