"""v4 composer fixes: the evidence cap, computations on list values, unattached failing context, and
the absence check before not_in_corpus.

Offline: scripted model turns, fake tools and a synthetic passage registry; no model or graph calls.
"""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock

from round2.composer import cap_observations
from round2.evidence_refs import check_item
from round2.ledger import _dumps
from round2.model import ModelSettings
from round2.react_agent import ReActAgent
from round2.tool_results import Coverage, ToolResult
from round2.trace import TraceRecorder

from test_composer import FILMS_CALL, QUESTION, ScriptedModel, submit
from test_rendering_v4 import VENUE_ITEM, VENUE_Q, Harness, context, fact


def claim_obs(prefix: str, n: int, text: str = "z" * 200) -> dict:
    """A hipporag_search observation whose bulk is a linked claim ledger (no top-level rows)."""
    return {"tool": "hipporag_search", "summary_ref": f"{prefix}.s",
            "linked_claim_ledger": {"summary": {"resolution_notes": ["note"]},
                                    "rows": [{"ref": f"{prefix}.c{i}", "value_text": text} for i in range(1, n + 1)]}}


class EvidenceCapTests(unittest.TestCase):
    def test_the_first_observation_is_never_omitted(self):
        only = claim_obs("o1", 400)
        self.assertGreater(len(_dumps(only)), 3000)
        self.assertEqual(cap_observations([("o1", only)], 3000), [only])
        # Over the cap with top-level rows too: whole, never clipped.
        rows = {"tool": "films", "rows": [{"ref": f"o1.{i}", "text": "y" * 300} for i in range(1, 50)]}
        later = {"tool": "films", "rows": [{"ref": "o2.1"}]}
        capped = cap_observations([("o1", rows), ("o2", later)], 3000)
        self.assertEqual(capped, [rows, {"ref_prefix": "o2", "omitted": True}])

    def test_a_later_observation_without_top_level_rows_clips_its_largest_list(self):
        small = {"tool": "films", "rows": [{"ref": "o1.1", "name": "Film A"}]}
        big = claim_obs("o2", 200)
        original = copy.deepcopy(big)
        capped = cap_observations([("o1", small), ("o2", big), ("o3", {"rows": [{"ref": "o3.1"}]})], 3000)
        self.assertLessEqual(len(_dumps(capped)), 3000)
        self.assertEqual(big, original, "the shown observation itself is not edited")
        self.assertEqual(capped[0], small)
        ledger = capped[1]["linked_claim_ledger"]
        self.assertTrue(ledger["rows_truncated"])
        kept = [r["ref"] for r in ledger["rows"]]
        self.assertTrue(kept)
        self.assertEqual(kept, [f"o2.c{i}" for i in range(1, len(kept) + 1)])
        self.assertEqual(ledger["rows"], original["linked_claim_ledger"]["rows"][:len(kept)])
        self.assertEqual((capped[1]["summary_ref"], ledger["summary"]), ("o2.s", {"resolution_notes": ["note"]}))
        self.assertNotIn("rows_truncated", capped[1])
        self.assertEqual(capped[2], {"ref_prefix": "o3", "omitted": True})

    def test_an_observation_with_no_list_is_still_omitted(self):
        small = {"tool": "films", "rows": [{"ref": "o1.1"}]}
        blob = {"tool": "films", "note": "n" * 5000}
        self.assertEqual(cap_observations([("o1", small), ("o2", blob)], 3000),
                         [small, {"ref_prefix": "o2", "omitted": True}])


class ComputationOnListTests(Harness):
    def test_a_computation_on_a_list_value_is_ignored(self):
        q = "Who registered for the heat?"
        item = fact("Registered", ["Lena Ortiz", "Mara Quist"], ["o1.3"], computation={"op": "count"})
        ledger = self.ledger(q)
        check = check_item(0, item, ledger.registry, q)
        self.assertTrue(check.ok, check.reasons)
        self.assertTrue(check.computation_ignored)
        self.assertIsNone(check.computed)
        self.assertEqual(check.docs, {"ENTRY"})
        ans = self.answer(q, [item])
        self.assertEqual(ans["status"], "answered")
        self.assertEqual(ans["citations"], ["ENTRY"])
        report, = self.step(ans, "validate_answer")["items"]
        self.assertTrue(report["computation_ignored"])
        # A dict value is checked the same way.
        as_dict = fact("Registered", {"athletes": ["Lena Ortiz", "Mara Quist"]}, ["o1.3"], computation={"op": "count"})
        self.assertTrue(check_item(0, as_dict, ledger.registry, q).computation_ignored)

    def test_a_computation_on_a_number_is_still_checked(self):
        q = "How many registration records are there?"
        ledger = self.ledger(q)
        wrong = check_item(0, fact("Records", 2, ["o1.3"], computation={"op": "count"}), ledger.registry, q)
        self.assertFalse(wrong.ok)
        self.assertFalse(wrong.computation_ignored)
        self.assertIn("count over the supporting rows is 1, not what `value` states", wrong.reasons)
        for value in (1, "1"):
            right = check_item(0, fact("Records", value, ["o1.3"], computation={"op": "count"}), ledger.registry, q)
            self.assertTrue(right.ok, right.reasons)
            self.assertEqual((right.computed, right.computation_ignored), ("1", False))


COVERAGE = context("Retrieval coverage caveat", "Retrieval found 7 venue sources.", ["o1.1"])


class UnattachedContextTests(Harness):
    def test_an_unattached_failing_context_item_is_dropped(self):
        ans = self.answer(VENUE_Q, [VENUE_ITEM, COVERAGE])
        self.assertEqual((ans["status"], ans["answer"], ans["citations"]), ("answered", "Carson Velodrome", ["FINAL"]))
        step = self.step(ans, "validate_answer")
        self.assertTrue(step["passed"])
        self.assertFalse(step["rebuilt"])
        dropped, = step["context_dropped"]
        self.assertEqual(dropped["item"], "Retrieval coverage caveat")
        self.assertTrue(any("7" in r for r in dropped["reasons"]))
        self.assertEqual([i["item"] for i in step["items"]], ["Track cycling final venue"])

    def test_an_attached_failing_qualifier_still_rejects(self):
        accepted, error, _ = self.submit(VENUE_Q, [VENUE_ITEM, {**COVERAGE, "qualifies": 0}])
        self.assertIsNone(accepted)
        self.assertIn("item 2 (Retrieval coverage caveat)", error)
        step = self.step({"trace": self.trace.steps}, "validate_answer")
        self.assertNotIn("context_dropped", step)

    def test_a_failing_asked_item_still_rejects(self):
        accepted, error, _ = self.submit(VENUE_Q, [fact("Venue", "Velodrome 9", ["o1.1"]), COVERAGE])
        self.assertIsNone(accepted)
        self.assertIn("item 1", error)
        self.assertNotIn("item 2", error)

    def test_the_final_attempt_is_unchanged(self):
        accepted, error, _ = self.submit(VENUE_Q, [VENUE_ITEM, COVERAGE], final_chance=True)
        self.assertIsNone(error)
        self.assertTrue(accepted["rebuilt"])
        step = self.step({"trace": self.trace.steps}, "validate_answer")
        self.assertNotIn("context_dropped", step)


ABSENT = submit([{"item": "Camera", "kind": "fact", "established": False, "value": None, "support": []}],
                status="not_in_corpus")


class AbsenceCheckTests(unittest.TestCase):
    # The mechanism is kept for the plan-first agent; the ReAct agent has it switched off.
    def setUp(self):
        import round2.composer as composer
        self._saved = composer.ABSENCE_CHECK_ENABLED
        composer.ABSENCE_CHECK_ENABLED = True
        self.addCleanup(setattr, composer, "ABSENCE_CHECK_ENABLED", self._saved)

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.log = Path(temp.name) / "requests.jsonl"

    def run_agent(self, turns, search_rows=()):
        trace = TraceRecorder("absence", self.log, max_graph_calls=10)
        cfg = ModelSettings("m", "https://example.invalid/v1", "k", 15, 10, 10, 0, 30, max_agent_turns=5,
                            composer=True)
        model = ScriptedModel(trace, cfg, turns)
        structured = MagicMock()
        structured.films.return_value = ToolResult(
            [{"id": "Q1", "doc_id": "Q1", "name": "Film A", "runtime": 120, "release_raw": "2001", "credits": [],
              "money": [], "references": [{"doc_id": "Q1"}]}], Coverage({}, "film", 1, 1, 1, "fixture"))
        evidence = MagicMock()
        found = ToolResult(list(search_rows), Coverage({}, "passage", len(search_rows), 50, len(search_rows), "fixture"),
                           {"low_confidence_hits": True})
        evidence.hipporag_search.side_effect = lambda **kw: trace.graph_call(
            "round2_hipporag", kw, lambda: found, row_count=lambda r: len(r.rows))
        agent = ReActAgent(None, trace, model, structured=structured, evidence=evidence)
        answer = agent.answer(QUESTION)
        self.assertEqual(model.turns, [], "every scripted turn is used")
        return answer, model, evidence, agent

    @staticmethod
    def steps(answer, tool):
        return [s for s in answer["trace"] if s["tool"] == tool]

    def test_one_broad_search_then_not_in_corpus_is_accepted(self):
        answer, model, evidence, _ = self.run_agent([FILMS_CALL, ABSENT, ABSENT])
        self.assertEqual([r["step"] for r in model.requests], ["agent_turn_1", "compose", "compose"])
        evidence.hipporag_search.assert_called_once()
        kwargs = evidence.hipporag_search.call_args.kwargs
        self.assertEqual((kwargs["query"], kwargs["limit"]), (QUESTION, 8))
        self.assertFalse(kwargs.get("document_kind") or kwargs.get("doc_ids"))
        check, = self.steps(answer, "absence_check")
        self.assertEqual((check["query"], check["rows"], check["ref_prefix"]), (QUESTION, 0, "o2"))
        # The search ran through the executor as a model call would: selected, traced, logged.
        select = [s for s in self.steps(answer, "select_tool") if s["tool_name"] == "hipporag_search"]
        self.assertEqual(len(select), 1)
        gsql, = [s for s in answer["trace"] if s["tigergraph"] and s.get("query") == "round2_hipporag"]
        logged = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertIn(gsql["step"], [r["step"] for r in logged if r.get("query") == "round2_hipporag"])
        # The second compose sees the search's observation after the turn-1 one, in a fresh request.
        retry = json.loads(model.requests[2]["messages"][1]["content"])
        self.assertEqual(len(model.requests[2]["messages"]), 2)
        self.assertEqual([o.get("tool") for o in retry["observations"]], ["films", "hipporag_search"])
        self.assertEqual(answer["status"], "not_in_corpus")
        self.assertFalse(self.steps(answer, "escalate_react"))
        self.assertFalse(self.steps(answer, "compose_rejected"))

    def test_sets_broad_search_done_and_registers_refs(self):
        rows = [{"passage_id": "p1", "doc_id": "D1", "title": "Doc", "document_kind": "source_record",
                 "section": "body", "text": "Film A was shot on 35 mm.", "references": [{"doc_id": "D1"}]}]
        camera = submit([{"item": "Camera format", "kind": "fact", "established": True, "value": "35 mm",
                          "support": ["o2.1"]}])
        answer, _, _, _ = self.run_agent([FILMS_CALL, ABSENT, camera], search_rows=rows)
        self.assertEqual(self.steps(answer, "absence_check")[0]["rows"], 1)
        self.assertEqual((answer["status"], answer["citations"]), ("answered", ["D1"]))

    def test_still_rejected_after_the_check_falls_back(self):
        bad = submit([{"item": "Runtime", "kind": "fact", "established": True, "value": 999, "support": ["o1.1"]}])
        good = submit([{"item": "Runtime", "kind": "fact", "established": True, "value": 120, "support": ["o1.1"]}])
        answer, model, evidence, _ = self.run_agent([FILMS_CALL, ABSENT, bad, good])
        self.assertEqual([r["step"] for r in model.requests], ["agent_turn_1", "compose", "compose", "agent_turn_2"])
        evidence.hipporag_search.assert_called_once()
        self.assertEqual(self.steps(answer, "escalate_react")[0]["reason"], "compose rejected after the absence check")
        self.assertEqual(answer["status"], "answered")


if __name__ == "__main__":
    unittest.main()
