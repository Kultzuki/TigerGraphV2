"""Synthetic unit tests for the R11 efficiency pass across RAG, GraphRAG, and Agentic GraphRAG."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from round2.answer_views import coverage_report
from round2.baselines import _dedup_overlapping_passages, build_payload
from round2.ledger import EvidenceLedger
from round2.model import ModelSettings
from round2.projection import direct_answer
from round2.tool_results import Coverage, Gap, ToolResult
from round2.trace import TraceRecorder
from test_composer import ScriptedModel


class EfficiencyPassTests(unittest.TestCase):
    def test_rag_deduplicates_overlapping_passage_spans(self):
        rows = [
            {"doc_id": "D1", "title": "T1", "start_offset": 0, "end_offset": 20, "text": "0123456789abcdefghij"},
            {"doc_id": "D1", "title": "T1", "start_offset": 10, "end_offset": 25, "text": "abcdefghijKLMNO"},
            {"doc_id": "D1", "title": "T1", "start_offset": 5, "end_offset": 15, "text": "56789abcde"},
        ]
        deduped = _dedup_overlapping_passages(rows)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(deduped[0]["text"], "0123456789abcdefghij")
        self.assertEqual(deduped[1]["text"], "KLMNO")

    def test_graphrag_reserves_prompt_space_for_deciding_passages_over_metadata(self):
        big_meta = [{"event_id": f"E{i}", "label": "Verbose event metadata " * 10} for i in range(40)]
        obs = {
            "rows": [
                {"doc_id": "ART1", "title": "Final", "document_kind": "event",
                 "text": "The deciding official finish time was 9.79 seconds."},
            ],
            "summary": {
                "linked_claim_events": big_meta,
                "linked_claim_ledger": {
                    "rows": [{"event_ids": ["E1"], "topic_key": "time", "population_scope": "final",
                              "doc_id": "OFF", "disposition": "authoritative", "exact_quote": "Official 9.79s."}],
                    "summary": {"verdicts": [{"event_ids": ["E1"], "topic_key": "time", "population_scope": "final",
                                              "state": "established", "supporting_doc_ids": ["OFF"]}]},
                },
            },
        }
        data = build_payload("What was the official finish time?", obs, graph_context=True, cap=2400)
        self.assertTrue(data["passages"])
        self.assertIn("9.79 seconds", data["passages"][0]["text"])
        self.assertIn("linked_claim_ledger", data["graph_context"])

    def test_athlete_results_missing_medal_gap_does_not_block_one_call_fast_path(self):
        rows = [{
            "id": "a1", "year": 2024, "sport": "Swimming", "event_label": "Women's 800 m freestyle",
            "series_id": "s1", "color": "gold", "state": "reported",
            "recipients": [{"person_id": "p1", "name": "Nora Lind", "noc_code": "USA"}],
            "references": [{"doc_id": "D1"}],
        }]
        cov = Coverage(
            {"person_name": "Nora Lind", "event_format": "individual"}, "award", 1, 1, 1, "f",
            gaps=[Gap("ev_other", "medal", "missing_medal"), Gap("ev_relay", "roster", "unresolved_roster")],
        )
        res = ToolResult(rows, cov, {"people": [{"id": "p1", "name": "Nora Lind"}], "candidate_count": 1})
        rep = coverage_report(res, tool="athlete_results")
        self.assertTrue(rep["complete"])

        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("eff-1", Path(tmp) / "req.jsonl")
            trace.graph_call("athlete_results", {}, lambda: [1])
            cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 20, 0, 20)
            model = ScriptedModel(trace, cfg, [])
            ledger = EvidenceLedger(question="What medals did Nora Lind win?")
            ans = direct_answer(
                "athlete_results", res,
                {"projection_method": "athlete_results", "asks": ["Nora Lind medals"], "outputs": ["athlete_career"]},
                {"tool": "athlete_results", "rows": rows}, ledger, trace=trace, model=model, skip_review=True,
            )
        self.assertIsNotNone(ans)
        self.assertEqual(ans["status"], "answered")
        self.assertEqual(model.calls, 0)


if __name__ == "__main__":
    unittest.main()
