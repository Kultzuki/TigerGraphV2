"""Synthetic regression tests for typed slot required_fields enforcement (career entries vs bare
count, repeat-winners entries vs bare names, valid scalar count, valid names-only roster,
deterministic projection check, and zero-extra-graph-call compose recovery) and sentence-scoped
verdict subject binding (fixing false abstentions on multi-sentence prose explanations)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from round2.composer import compose
from round2.ledger import EvidenceLedger, ShownObservation
from round2.model import ModelSettings, ToolCall
from round2.projection import direct_answer
from round2.tool_results import Coverage, ToolResult
from round2.trace import TraceRecorder
from round2.v5.agent import extract_plan_slots
from round2.v5.drafts import DraftBook
from round2.validator import validate_submission
from test_composer import ScriptedModel, submit


def _ledger_with_obs(question: str, obs_list: list[tuple[str, dict]]) -> EvidenceLedger:
    ledger = EvidenceLedger(question=question)
    ledger.tool_calls_executed = len(obs_list)
    ledger.tool_calls_succeeded = len(obs_list)
    ledger.broad_search_done = True
    for tool, obs in obs_list:
        n = ledger.registry.assign(obs)
        ledger.registry.register(n, obs)
        ledger.observations.append(ShownObservation(n, tool, obs, None))
    return ledger


class SlotRequiredFieldsAndVerdictTests(unittest.TestCase):
    def test_bare_count_rejected_on_career_list_slot_and_recovered_without_extra_graph_call(self):
        question = "What Olympic medals does the corpus record for Nora Lind? Give year, event, and medal."
        obs = {
            "tool": "athlete_results",
            "rows": [
                {"doc_id": "D1", "year": 2012, "event_label": "Women's +78 kg", "color": "gold", "athlete": "Nora Lind"},
                {"doc_id": "D2", "year": 2016, "event_label": "Women's +78 kg", "color": "silver", "athlete": "Nora Lind"},
            ],
        }
        ledger = _ledger_with_obs(question, [("athlete_results", obs)])
        book = DraftBook()
        book.identify("Nora Lind Olympic medals", shape="list", required_fields=("year", "event", "medal"))

        # Attempt 1 submits bare count `2`; attempt 2 recovers full entries from already-retrieved rows!
        bad_submit = submit([
            {"request_id": "r1", "item": "Nora Lind Olympic medals", "kind": "fact",
             "established": True, "value": 2, "support": ["o1.1", "o1.2"]},
        ])
        good_submit = submit([
            {"request_id": "r1", "item": "Nora Lind Olympic medals", "kind": "fact",
             "established": True,
             "value": [
                 {"year": 2012, "event": "Women's +78 kg", "medal": "gold"},
                 {"year": 2016, "event": "Women's +78 kg", "medal": "silver"},
             ],
             "support": ["o1.1", "o1.2"]},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("sf-1", Path(tmp) / "req.jsonl")
            cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 20, 0, 20)
            model = ScriptedModel(trace, cfg, [bad_submit, good_submit])
            res = compose(question, [], ledger, ["Nora Lind Olympic medals"],
                          model=model, trace=trace, executor=None, book=book)
        self.assertIsNotNone(res.accepted)
        self.assertEqual(res.accepted["status"], "answered")
        self.assertEqual(trace.graph_calls, 0)  # recovered purely from already-retrieved evidence!
        self.assertEqual(len(res.accepted["answer"]), 2)
        self.assertEqual(res.accepted["answer"][0]["medal"], "gold")

    def test_bare_names_rejected_on_repeat_winners_slot_even_when_asks_omitted(self):
        # Planner omitted `asks` but declared outputs=["repeat_winners"]
        calls = [ToolCall("c1", "olympic_medals", json.dumps({
            "sport": "Snowboarding", "season": "Winter", "color": "gold", "outputs": ["repeat_winners"],
        }))]
        specs = extract_plan_slots(calls)
        self.assertEqual(len(specs), 1)
        self.assertEqual(specs[0]["shape"], "list")
        self.assertEqual(specs[0]["required_fields"], ("athlete", "event", "years"))

        book = DraftBook()
        for s in specs:
            book.identify(s["label"], scope=s["scope"], shape=s["shape"], required_fields=s["required_fields"])

        question = "Which athletes won the same Winter event at two different Games?"
        obs = {
            "tool": "olympic_medals",
            "rows": [
                {"doc_id": "D1", "year": 2002, "event_label": "Men's halfpipe", "athlete": "Karl Berg"},
                {"doc_id": "D2", "year": 2006, "event_label": "Men's halfpipe", "athlete": "Karl Berg"},
            ],
        }
        ledger = _ledger_with_obs(question, [("olympic_medals", obs)])
        # Bare self-named item without event or years must be rejected!
        bad = {
            "status": "answered",
            "explanation": "Karl Berg won twice.",
            "requested_items": [
                {"item": "Karl Berg", "kind": "fact", "established": True,
                 "value": "Karl Berg", "support": ["o1.1", "o1.2"]},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("sf-2", Path(tmp) / "req.jsonl")
            acc, err = validate_submission(question, json.dumps(bad), ledger, final_chance=False,
                                           trace=trace, slot_requirements=book.slot_requirements())
        self.assertIsNone(acc)
        self.assertIn("missing required field(s)", err)

        # Complete entry with athlete, event, and years passes!
        good = {
            "status": "answered",
            "explanation": "Karl Berg won Men's halfpipe in 2002 and 2006.",
            "requested_items": [
                {"request_id": "r1", "item": "repeat winners", "kind": "fact", "established": True,
                 "value": [{"athlete": "Karl Berg", "event": "Men's halfpipe", "years": [2002, 2006]}],
                 "support": ["o1.1", "o1.2"]},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("sf-2b", Path(tmp) / "req.jsonl")
            acc2, err2 = validate_submission(question, json.dumps(good), ledger, final_chance=False,
                                             trace=trace, slot_requirements=book.slot_requirements())
        self.assertIsNone(err2)
        self.assertEqual(acc2["status"], "answered")

    def test_valid_scalar_count_and_names_only_roster_still_pass(self):
        question = "How many medals did Nora Lind win, and who were the four relay runners?"
        obs = {
            "tool": "olympic_medals",
            "rows": [{"doc_id": "D1", "text": "Nora Lind won 3 medals. Relay: Ana Reed, Bea Cole, Cara Diaz, Dana Fox."}],
        }
        ledger = _ledger_with_obs(question, [("olympic_medals", obs)])
        slot_reqs = {
            "r1": {"shape": "scalar", "required_fields": [], "label": "medal count"},
            "r2": {"shape": "list", "required_fields": [], "label": "relay runners"},
        }
        payload = {
            "status": "answered",
            "explanation": "Stated by D1.",
            "requested_items": [
                {"request_id": "r1", "item": "medal count", "kind": "fact", "established": True,
                 "value": 3, "support": ["o1.1"]},
                {"request_id": "r2", "item": "relay runners", "kind": "fact", "established": True,
                 "value": ["Ana Reed", "Bea Cole", "Cara Diaz", "Dana Fox"], "support": ["o1.1"]},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("sf-3", Path(tmp) / "req.jsonl")
            acc, err = validate_submission(question, json.dumps(payload), ledger, final_chance=False,
                                           trace=trace, slot_requirements=slot_reqs)
        self.assertIsNone(err)
        self.assertEqual(acc["status"], "answered")

    def test_direct_projection_declines_when_required_field_absent(self):
        rows = [{
            "id": "ev1", "series_id": "s1", "year": 2099, "season": "Summer", "sport": "Rowing",
            "discipline": "", "gender": "men", "event_format": "individual", "event_class": "",
            "event_name": "Men's single sculls", "event_label": "Men's single sculls",
            "records": [{"doc_id": "D1", "source_label": "Men's single sculls", "venue": "Arena",
                         "date_raw": "14 July 2099", "winning_value": "1:42", "nations": 20, "teams": None,
                         "competitors": 20, "competitors_unit": "competitors", "references": [{"doc_id": "D1"}]}],
            "references": [{"doc_id": "D1"}],
        }]
        res = ToolResult(rows, Coverage({"year": 2099, "sport": "Rowing"}, "event", 1, 1, 1, "f"), {})
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("sf-4", Path(tmp) / "req.jsonl")
            trace.graph_call("events", {}, lambda: [1])
            cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 20, 0, 20)
            model = ScriptedModel(trace, cfg, [])
            ledger = EvidenceLedger(question="List events with venue")
            ans = direct_answer(
                "olympic_events", res,
                {"projection_method": "events", "asks": ["events"], "outputs": ["list"], "required_fields": ["venue"]},
                {"tool": "olympic_events", "rows": rows}, ledger, trace=trace, model=model, skip_review=True,
            )
        self.assertIsNone(ans)
        dp = [s for s in trace.steps if s.get("tool") == "direct_projection"][-1]
        self.assertEqual(dp["blocker_code"], "missing_requested_field")

    def test_multi_sentence_verdict_does_not_inherit_person_subject_across_sentences(self):
        # Exercises the exact r2-pub-024 false-abstention bug: Sentence 1 names a runner,
        # Sentence 2 states race-wide figures (6, 25, 100) without naming that runner.
        question = "Why was the 2099 men's 100 metres final considered one of the closest in history?"
        text = (
            "Mira Vale won the 2099 men's 100 metres final in 9.79 seconds. "
            "All 8 finalists ran under 10 seconds in the 100 metres, and the top 6 were separated by 0.06 seconds "
            "with a 25 millisecond margin between first and second."
        )
        obs = {"tool": "document_passages", "doc_id": "SYN-RACE-1", "rows": [{"doc_id": "SYN-RACE-1", "text": text}]}
        ledger = _ledger_with_obs(question, [("document_passages", obs)])
        payload = {
            "status": "answered",
            "explanation": "From the event article.",
            "requested_items": [{
                "request_id": "r1",
                "item": "why the 2099 men's 100 metres final was one of the closest in history",
                "kind": "verdict",
                "established": True,
                "value": (
                    "Mira Vale won in 9.79 seconds. "
                    "All 8 finalists ran under 10 seconds in the 100 metres, and the top 6 were separated by 0.06 seconds "
                    "with a 25 millisecond margin."
                ),
                "support": ["o1.1"],
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("sf-5", Path(tmp) / "req.jsonl")
            acc, err = validate_submission(question, json.dumps(payload), ledger, final_chance=False, trace=trace)
        self.assertIsNone(err)
        self.assertIsNotNone(acc)
        self.assertEqual(acc["status"], "answered")


if __name__ == "__main__":
    unittest.main()
