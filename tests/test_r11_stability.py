"""Synthetic regression tests for R11 stability: catalog canonicalization of equivalent plans,
deterministic independent tool execution order, conflict-aware lexical_first escalation, and
relevance-gated search enrichment."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from round2.corpus import stable_id
from round2.evidence_tools import EvidenceTools
from round2.executor import canonicalize_with_catalog
from round2.model import ModelSettings, ToolCall
from round2.tool_results import Coverage, ToolResult
from round2.tools import CorpusCatalog
from round2.trace import TraceRecorder
from round2.v5.agent import PlanComposeAgent
from test_composer import ScriptedModel, submit


class StabilityTests(unittest.TestCase):
    def setUp(self):
        self.catalog = CorpusCatalog(
            summer_years=(2004, 2024, 2028),
            winter_years=(2026,),
            sports=("Cycling", "Tennis", "Curling", "Cross-country skiing", "Rowing"),
            disciplines=("Cycling Track",),
        )

    def test_equivalent_sport_and_event_name_plans_canonicalize_identically(self):
        a = canonicalize_with_catalog(
            "olympic_medals",
            {"sport": "cycling", "event_name": "women's omnium", "year": 2028},
            self.catalog,
        )
        b = canonicalize_with_catalog(
            "olympic_medals",
            {"sport": "cycling track", "event_name": "Cycling Track Women's Omnium", "year": 2028},
            self.catalog,
        )
        self.assertEqual(a["sport"], "Cycling")
        self.assertEqual(b["sport"], "Cycling")
        self.assertEqual(a["event_name"].casefold(), b["event_name"].casefold())

        c = canonicalize_with_catalog(
            "olympic_medals",
            {"event_name": "Tennis Men's Singles", "year": 2004},
            self.catalog,
        )
        d = canonicalize_with_catalog(
            "olympic_medals",
            {"sport": "tennis", "event_name": "tennis men's singles", "year": 2004},
            self.catalog,
        )
        self.assertEqual(c["sport"], "Tennis")
        self.assertEqual(d["sport"], "Tennis")
        self.assertEqual(c["event_name"].casefold(), d["event_name"].casefold())

    def test_genuinely_different_scopes_remain_distinct(self):
        a = canonicalize_with_catalog(
            "olympic_events",
            {"sport": "Rowing", "event_name": "Men's single sculls", "year": 2024, "gender": "men"},
            self.catalog,
        )
        b = canonicalize_with_catalog(
            "olympic_events",
            {"sport": "Rowing", "event_name": "Women's single sculls", "year": 2028, "gender": "women"},
            self.catalog,
        )
        self.assertNotEqual(a, b)
        self.assertEqual(a["year"], 2024)
        self.assertEqual(b["year"], 2028)
        self.assertEqual(a["gender"], "men")
        self.assertEqual(b["gender"], "women")

    def test_independent_calls_execute_in_deterministic_order_regardless_of_plan_order(self):
        def run_order(calls_spec):
            with tempfile.TemporaryDirectory() as tmp:
                trace = TraceRecorder("ord", Path(tmp) / "req.jsonl", max_graph_calls=20)
                cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 20, 0, 20, followup_rounds=0)
                executed = []

                class MultiTurnModel(ScriptedModel):
                    def __init__(self):
                        super().__init__(trace, cfg, [submit([{"item": "x", "kind": "fact", "established": True, "value": "11.24", "support": ["o2.1"]}])])
                        self.step = 0

                    def chat_turn(self, name, messages, tools, **kwargs):
                        self.step += 1
                        if self.step == 1:
                            tcs = [ToolCall(f"c{i}", n, json.dumps(a)) for i, (n, a) in enumerate(calls_spec)]
                            raw = {"role": "assistant", "content": None, "tool_calls": [
                                {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments_raw}}
                                for tc in tcs
                            ]}
                            return SimpleNamespace(content=None, tool_calls=tcs, raw_message=raw,
                                                   input_tokens=10, output_tokens=5, ms=1)
                        return super().chat_turn(name, messages, tools, **kwargs)

                model = MultiTurnModel()
                structured = MagicMock()
                def fake_events(scope):
                    executed.append("events")
                    trace.graph_call("round2_events", {"year": scope.year}, lambda: [1])
                    return ToolResult([], Coverage({"year": scope.year}, "event", 0, 0, 0, "f"), {})
                structured.events.side_effect = fake_events
                evidence = MagicMock()
                def fake_search(query, **kwargs):
                    executed.append("search")
                    trace.graph_call("tg_hipporag_ppr", {"query": query}, lambda: [1])
                    return ToolResult(
                        [{"passage_id": "p", "doc_id": "D", "title": "T", "document_kind": "event",
                          "section": "body", "text": "Ana ran 11.24 seconds.", "scores": {}}],
                        Coverage({}, "passage", 1, 1, 1, "f"),
                    )
                evidence.hipporag_search.side_effect = fake_search
                agent = PlanComposeAgent(None, trace, model, structured=structured, evidence=evidence)
                agent.answer("test?")
                return executed

        c_ev = ("olympic_events", {"mode": "list", "year": 2024, "sport": "Rowing"})
        c_se = ("hipporag_search", {"query": "test query"})
        self.assertEqual(run_order([c_ev, c_se]), ["events", "search"])
        self.assertEqual(run_order([c_se, c_ev]), ["events", "search"])

    def test_enrich_ignores_low_rerank_tail_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("enr", Path(tmp) / "req.jsonl", max_graph_calls=20)
            ev = EvidenceTools(MagicMock(), trace, index_path=Path(tmp) / "missing.sqlite")
            ev.claim_events = MagicMock()
            ev._enrich_film_credits = MagicMock()
            selected = [
                {"doc_id": "EV1", "document_kind": "event", "section": "body", "title": "Tennis",
                 "scores": {"rrf": 0.03, "rerank": 0.92}},
                {"doc_id": "FILM_NOISE", "document_kind": "film", "section": "body", "title": "Random Film",
                 "scores": {"rrf": 0.01, "rerank": 0.01}},
                {"doc_id": "SRC_NOISE", "document_kind": "source_record", "section": "body", "title": "Unrelated LA28",
                 "scores": {"rrf": 0.01, "rerank": 0.004}},
            ]
            summary = {}
            ev._enrich_search_summary(selected, summary, max_calls=20)
            ev.claim_events.assert_not_called()
            ev._enrich_film_credits.assert_not_called()


if __name__ == "__main__":
    unittest.main()
