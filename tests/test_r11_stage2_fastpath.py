"""Synthetic regression tests for Stage 2: compact planner schema, expanded deterministic
projections (rankings with ties, event fields, 1-call batch), cached read reuse, and
safe fallback when valid rows omit a requested field."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from round2.executor import ToolExecutor
from round2.ledger import EvidenceLedger
from round2.model import ModelSettings
from round2.projection import batch_projection, direct_answer
from round2.tool_results import Coverage, ToolResult
from round2.trace import TraceRecorder
from round2.v5.agent import COMPACT_RETRIEVAL_TOOLS, RETRIEVAL_TOOLS
from test_composer import ScriptedModel


def _event_result(venue: str = "Grand Arena", winning_value: str = "1:42.10") -> ToolResult:
    rows = [{
        "id": "ev1",
        "series_id": "s1",
        "year": 2099,
        "season": "Summer",
        "sport": "Rowing",
        "discipline": "",
        "gender": "men",
        "event_format": "individual",
        "event_class": "",
        "event_name": "Men's single sculls",
        "event_label": "Men's single sculls",
        "records": [{
            "doc_id": "SYN-EV-1",
            "source_label": "Men's single sculls",
            "venue": venue,
            "date_raw": "14 July 2099",
            "winning_value": winning_value,
            "nations": 24,
            "teams": None,
            "competitors": 24,
            "competitors_unit": "competitors",
            "references": [{"doc_id": "SYN-EV-1"}],
        }],
        "references": [{"doc_id": "SYN-EV-1"}],
    }]
    return ToolResult(rows, Coverage({"year": 2099, "sport": "Rowing"}, "event", 1, 1, 1, "fixture"), {})


def _medal_counts_tied_result() -> ToolResult:
    rows = [
        {"noc_code": "AAA", "count": 3, "references": [{"doc_id": "D1"}, {"doc_id": "D2"}, {"doc_id": "D3"}]},
        {"noc_code": "BBB", "count": 3, "references": [{"doc_id": "D4"}, {"doc_id": "D5"}, {"doc_id": "D6"}]},
        {"noc_code": "CCC", "count": 1, "references": [{"doc_id": "D7"}]},
    ]
    summary = {
        "extrema": {
            "established": True,
            "maximum": {"items": ["AAA", "BBB"], "value": 3, "references": [{"doc_id": "D1"}, {"doc_id": "D4"}]},
            "minimum": {"items": ["CCC"], "value": 1, "references": [{"doc_id": "D7"}]},
        }
    }
    return ToolResult(rows, Coverage({"year": 2099, "sport": "Fencing", "color": "gold"}, "noc", 3, 3, 3, "fixture"), summary)


class Stage2FastPathTests(unittest.TestCase):
    def test_compact_planner_schema_is_smaller_and_preserves_interface(self):
        full_sz = len(json.dumps(RETRIEVAL_TOOLS, separators=(",", ":")))
        compact_sz = len(json.dumps(COMPACT_RETRIEVAL_TOOLS, separators=(",", ":")))
        self.assertLess(compact_sz, full_sz)
        self.assertEqual(
            [t["function"]["name"] for t in RETRIEVAL_TOOLS],
            [t["function"]["name"] for t in COMPACT_RETRIEVAL_TOOLS],
        )
        for full_t, comp_t in zip(RETRIEVAL_TOOLS, COMPACT_RETRIEVAL_TOOLS, strict=True):
            f_props = full_t["function"]["parameters"]["properties"]
            c_props = comp_t["function"]["parameters"]["properties"]
            self.assertEqual(set(f_props), set(c_props))
            self.assertEqual(
                full_t["function"]["parameters"].get("additionalProperties"),
                comp_t["function"]["parameters"].get("additionalProperties"),
            )

    def test_fully_covered_event_field_and_ranking_with_ties_bypass_composition(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("s2-1", Path(tmp) / "req.jsonl")
            trace.graph_call("fixture", {}, lambda: [1])
            cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 30, 0, 30)
            model = ScriptedModel(trace, cfg, [])
            ledger = EvidenceLedger(question="What venue hosted the 2099 men's single sculls?")

            res = _event_result(venue="Grand Arena")
            obs = {"tool": "olympic_events", "rows": res.rows}
            ans = direct_answer(
                "olympic_events", res,
                {"projection_method": "events", "asks": ["venue of 2099 men's single sculls"], "outputs": ["venue"]},
                obs, ledger, trace=trace, model=model, skip_review=True,
            )
            self.assertIsNotNone(ans)
            self.assertEqual(ans["status"], "answered")
            self.assertEqual(ans["answer"], "Grand Arena")
            self.assertEqual(ans["citations"], ["SYN-EV-1"])
            self.assertEqual(model.calls, 0)

            # Ranking with ties
            ledger2 = EvidenceLedger(question="Rank the nations by 2099 fencing gold medals.")
            res2 = _medal_counts_tied_result()
            obs2 = {"tool": "olympic_medals", "rows": res2.rows}
            ans2 = direct_answer(
                "olympic_medals", res2,
                {"projection_method": "medal_counts", "asks": ["ranking of nations by gold medals"], "outputs": ["ranking"]},
                obs2, ledger2, trace=trace, model=model, skip_review=True,
            )
            self.assertIsNotNone(ans2)
            self.assertEqual(ans2["answer"], [
                {"rank": 1, "items": ["AAA", "BBB"], "count": 3},
                {"rank": 3, "items": ["CCC"], "count": 1},
            ])
            self.assertEqual(model.calls, 0)

    def test_valid_rows_omitting_requested_field_decline_fast_path_and_record_blocker(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("s2-2", Path(tmp) / "req.jsonl")
            trace.graph_call("fixture", {}, lambda: [1])
            cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 30, 0, 30)
            model = ScriptedModel(trace, cfg, [])
            ledger = EvidenceLedger(question="What was the winning mark in 2099 men's single sculls?")

            # Valid row, complete coverage, but winning_value is missing!
            res = _event_result(venue="Grand Arena", winning_value="")
            obs = {"tool": "olympic_events", "rows": res.rows}
            ans = direct_answer(
                "olympic_events", res,
                {"projection_method": "events", "asks": ["winning mark"], "outputs": ["winning_mark"]},
                obs, ledger, trace=trace, model=model, skip_review=True,
            )
            self.assertIsNone(ans)
            dp_steps = [s for s in trace.steps if s.get("tool") == "direct_projection"]
            self.assertTrue(dp_steps)
            self.assertFalse(dp_steps[-1]["passed"])
            self.assertEqual(dp_steps[-1]["blocker_code"], "missing_requested_field")

    def test_batch_projection_skip_review_and_cached_read_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("s2-3", Path(tmp) / "req.jsonl")
            cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 30, 0, 30)
            model = ScriptedModel(trace, cfg, [])
            structured = MagicMock()
            structured.events.side_effect = lambda scope: (
                trace.graph_call("events", {"year": scope.year}, lambda: [1]),
                _event_result(venue="Grand Arena", winning_value="1:42.10"),
            )[1]
            executor = ToolExecutor(trace, model, structured=structured, evidence=MagicMock())
            executor.skip_direct_review = True
            ledger = executor.new_ledger("What were the venue and winning mark of the 2099 rowing single sculls?")

            # First call reads from TigerGraph (1 graph call) without allow_direct
            args1 = json.dumps({"mode": "list", "year": 2099, "sport": "Rowing", "asks": ["venue"], "outputs": ["venue"]})
            _, _, rec1 = executor.execute("olympic_events", args1, ledger, allow_direct=False)
            self.assertEqual(trace.graph_calls, 1)

            # Second call with identical graph scope but different output reuses cached ToolResult (0 new graph calls!)
            args2 = json.dumps({"mode": "list", "year": 2099, "sport": "Rowing", "asks": ["winning mark"], "outputs": ["winning_mark"]})
            _, _, rec2 = executor.execute("olympic_events", args2, ledger, allow_direct=False)
            self.assertEqual(trace.graph_calls, 1)

            # Batch projection renders both in 0 extra LLM calls when skip_review=True
            batch = batch_projection([rec1, rec2], ledger, trace, model, skip_review=True)
            self.assertIsNotNone(batch)
            self.assertEqual(batch["status"], "answered")
            self.assertEqual(batch["answer"], {"venue": "Grand Arena", "winning mark": "1:42.10"})
            self.assertEqual(model.calls, 0)


if __name__ == "__main__":
    unittest.main()
