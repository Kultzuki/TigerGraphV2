"""Synthetic regression tests for clause-level scope in subject_clauses() and verdict validation:
1. Named athlete followed by a race-wide statistic in the same sentence (comma/semicolon).
2. Adjacent events/categories with different numeric attributes (e.g. Greco-Roman 60 kg, freestyle 57 kg).
3. Legitimate shared-subject continuation (inherits subject and passes when grounded, fails when wrong).
4. Swapped figure attributed to the wrong person/event (must still be rejected, including in verdicts)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from round2.grounding import subject_clauses
from round2.ledger import EvidenceLedger, ShownObservation
from round2.trace import TraceRecorder
from round2.validator import validate_submission


def _make_ledger(question: str, text: str) -> EvidenceLedger:
    obs = {"tool": "document_passages", "doc_id": "SYN-D1", "rows": [{"doc_id": "SYN-D1", "text": text}]}
    ledger = EvidenceLedger(question=question)
    ledger.tool_calls_executed = 1
    ledger.tool_calls_succeeded = 1
    ledger.broad_search_done = True
    n = ledger.registry.assign(obs)
    ledger.registry.register(n, obs)
    ledger.observations.append(ShownObservation(n, "document_passages", obs, None))
    return ledger


class ClauseLevelSubjectGroundingTests(unittest.TestCase):
    def test_named_athlete_followed_by_race_wide_statistic_in_same_sentence(self):
        question = "Why was the 2099 men's 100 metres final so close?"
        source = (
            "Mira Vale won in 9.79 seconds and Tala Ren finished third in 9.81 seconds. "
            "The final contained 6 runners with top-25 all-time marks, and all 8 finalists ran under 10 seconds "
            "with a 0.12-second gap between first and last."
        )
        verdict = (
            "Tala Ren finished third in 9.81 seconds; the final contained 6 runners with top-25 all-time marks, "
            "and all 8 finalists ran under 10 seconds with a 0.12-second gap."
        )
        # 6, 25, 8, 10, 0.12 must NOT inherit 'tala ren'!
        pairs = subject_clauses(verdict, question)
        bound_nums = {num for num, _ in pairs}
        self.assertIn("9.81", bound_nums)
        self.assertNotIn("6", bound_nums)
        self.assertNotIn("25", bound_nums)
        self.assertNotIn("8", bound_nums)
        self.assertNotIn("0.12", bound_nums)

        ledger = _make_ledger(question, source)
        payload = {
            "status": "answered",
            "explanation": "From SYN-D1.",
            "requested_items": [{
                "request_id": "r1", "item": "why the 2099 final was close", "kind": "verdict",
                "established": True, "value": verdict, "support": ["o1.1"],
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("cg-1", Path(tmp) / "req.jsonl")
            acc, err = validate_submission(question, json.dumps(payload), ledger, final_chance=False, trace=trace)
        self.assertIsNone(err)
        self.assertEqual(acc["status"], "answered")

    def test_adjacent_events_with_different_numeric_attributes(self):
        question = "Which wrestling events did Team Alpha win?"
        source = (
            "Team Alpha won Men's Greco-Roman 60 kg, Men's freestyle 57 kg, "
            "Men's freestyle 65 kg, and Women's freestyle 53 kg."
        )
        value = "Men's Greco-Roman 60 kg, Men's freestyle 57 kg, Men's freestyle 65 kg, Women's freestyle 53 kg"
        pairs = subject_clauses(value, question)
        # Only 60 belongs to Greco-Roman; 57, 65, 53 belong to their own freestyle categories!
        self.assertEqual(pairs, [("60", [["greco", "roman"]])])

        ledger = _make_ledger(question, source)
        payload = {
            "status": "answered",
            "explanation": "From SYN-D1.",
            "requested_items": [{
                "request_id": "r1", "item": "wrestling events won by Team Alpha", "kind": "fact",
                "established": True, "value": value, "support": ["o1.1"],
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("cg-2", Path(tmp) / "req.jsonl")
            acc, err = validate_submission(question, json.dumps(payload), ledger, final_chance=False, trace=trace)
        self.assertIsNone(err)
        self.assertEqual(acc["status"], "answered")

    def test_legitimate_shared_subject_continuation_preserved(self):
        question = "What times did Mira Vale record?"
        source = "Mira Vale won the final in 9.79 seconds and ran 9.84 seconds in the heats. Tala Ren ran 9.95 seconds."
        good_val = "Mira Vale won the final in 9.79 seconds, and ran 9.84 seconds in the heats."
        pairs = subject_clauses(good_val, question)
        self.assertEqual(pairs, [("9.79", [["mira", "vale"]]), ("9.84", [["mira", "vale"]])])

        ledger = _make_ledger(question, source)
        good_payload = {
            "status": "answered", "explanation": "From SYN-D1.",
            "requested_items": [{
                "request_id": "r1", "item": "Mira Vale times", "kind": "fact",
                "established": True, "value": good_val, "support": ["o1.1"],
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("cg-3a", Path(tmp) / "req.jsonl")
            acc, err = validate_submission(question, json.dumps(good_payload), ledger, final_chance=False, trace=trace)
        self.assertIsNone(err)
        self.assertEqual(acc["status"], "answered")

        # Continuation attributing Tala Ren's 9.95 to Mira Vale MUST still be rejected!
        bad_payload = {
            "status": "answered", "explanation": "From SYN-D1.",
            "requested_items": [{
                "request_id": "r1", "item": "Mira Vale times", "kind": "fact",
                "established": True,
                "value": "Mira Vale won the final in 9.79 seconds, and ran 9.95 seconds in the heats.",
                "support": ["o1.1"],
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("cg-3b", Path(tmp) / "req.jsonl")
            acc_bad, err_bad = validate_submission(question, json.dumps(bad_payload), ledger, final_chance=False, trace=trace)
        self.assertIsNone(acc_bad)
        self.assertIn("9.95", err_bad)

    def test_swapped_figure_rejected_even_in_verdict(self):
        question = "Why was the finish between Mira Vale and Tala Ren notable?"
        source = "Mira Vale won gold in 9.79 seconds. Tala Ren finished second in 9.84 seconds."
        ledger = _make_ledger(question, source)
        swapped_verdict = {
            "status": "answered", "explanation": "From SYN-D1.",
            "requested_items": [{
                "request_id": "r1", "item": "finish explanation", "kind": "verdict",
                "established": True,
                "value": "Mira Vale won gold in 9.84 seconds, while Tala Ren finished second in 9.79 seconds.",
                "support": ["o1.1"],
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("cg-4", Path(tmp) / "req.jsonl")
            acc, err = validate_submission(question, json.dumps(swapped_verdict), ledger, final_chance=False, trace=trace)
        self.assertIsNone(acc)
        self.assertIn("another subject", err)


if __name__ == "__main__":
    unittest.main()
