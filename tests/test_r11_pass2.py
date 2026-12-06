"""Synthetic regression tests for R11 pass-2 improvements across RAG, GraphRAG, and Agentic GraphRAG."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from round2 import baselines, validator
from round2.ledger import EvidenceLedger
from round2.evidence_refs import DocClock, TimePolicy
from round2.trace import TraceRecorder
from round2.v5.agent import extract_plan_slots


class R11Pass2RegressionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.log = Path(self._tmp.name) / "tg.jsonl"
        self.log.touch()

    def test_graphrag_preserves_source_record_passages_alongside_claim_ledger(self):
        obs = {
            "rows": [
                {
                    "doc_id": "SYN-REC-1",
                    "title": "Official Decision",
                    "document_kind": "source_record",
                    "text": "Signed jury ruling confirming athlete X won bronze after photo finish.",
                    "start_offset": 0,
                    "end_offset": 70,
                },
                {
                    "doc_id": "SYN-REC-2",
                    "title": "Preliminary Note",
                    "document_kind": "source_record",
                    "text": "Draft v0.7 note listed athlete Y before the signed review.",
                    "start_offset": 0,
                    "end_offset": 58,
                },
            ],
            "summary": {
                "linked_claim_ledger": {
                    "rows": [
                        {
                            "doc_id": "SYN-REC-1",
                            "event_ids": ["E1"],
                            "topic_key": "bronze",
                            "population_scope": "final",
                            "disposition": "authoritative",
                            "value_text": "Athlete X",
                            "exact_quote": "athlete X won bronze",
                        },
                        {
                            "doc_id": "SYN-REC-2",
                            "event_ids": ["E1"],
                            "topic_key": "bronze",
                            "population_scope": "final",
                            "disposition": "superseded",
                            "value_text": "Athlete Y",
                            "exact_quote": "listed athlete Y",
                        },
                    ],
                    "summary": {
                        "verdicts": [
                            {
                                "event_ids": ["E1"],
                                "topic_key": "bronze",
                                "population_scope": "final",
                                "state": "established",
                                "supporting_doc_ids": ["SYN-REC-1"],
                            }
                        ]
                    },
                }
            },
        }
        payload = baselines.build_payload("Who won bronze after the review?", obs, graph_context=True)
        passage_docs = {p["doc_id"] for p in payload["passages"]}
        self.assertIn("SYN-REC-1", passage_docs)
        self.assertIn("SYN-REC-2", passage_docs)
        self.assertIn("linked_claim_ledger", payload["graph_context"])

    def test_extract_plan_slots_does_not_force_year_on_film_filter(self):
        tc_film = SimpleNamespace(
            name="films",
            arguments_raw=json.dumps({"title": "Sample Movie", "role": "director", "outputs": ["film_filter"], "asks": ["director of Sample Movie"]}),
        )
        tc_career = SimpleNamespace(
            name="athlete_results",
            arguments_raw=json.dumps({"person_name": "Jane Doe", "outputs": ["athlete_career"], "asks": ["Jane Doe Olympic medals"]}),
        )
        specs = extract_plan_slots([tc_film, tc_career])
        by_label = {s["label"]: s for s in specs}
        self.assertEqual(by_label["director of Sample Movie"]["required_fields"], ())
        self.assertEqual(by_label["Jane Doe Olympic medals"]["required_fields"], ("year", "event", "medal"))

    def _make_claim_ledger(self, *, question: str = "What is the official bronze medal verdict?",
                           disposition: str = "authoritative", state: str = "established",
                           topic_key: str = "bronze_medal", event_ids: list[str] | None = None,
                           value_text: str = "Athlete Alpha won the bronze medal per signed jury decision.",
                           policy: TimePolicy | None = None):
        clock = DocClock()
        clock.learn("DOC-AUTH", 1848028500)
        clock.learn("DOC-OLD", 1848024540)
        ledger = EvidenceLedger(question, clock=clock, policy=policy)
        ledger.broad_search_done = True
        ledger.tool_calls_executed = 1
        obs = {
            "rows": [
                {
                    "ref": "o1.1",
                    "doc_id": "DOC-AUTH",
                    "disposition": disposition,
                    "state": state,
                    "event_ids": list(event_ids or ["E1"]),
                    "topic_key": topic_key,
                    "supporting_doc_ids": ["DOC-AUTH"],
                    "value_text": value_text,
                    "exact_quote": value_text,
                }
            ]
        }
        n = ledger.registry.assign(obs)
        ledger.registry.register(n, obs)
        return ledger

    def test_authoritative_context_rejected_on_attempt0_and_promoted_on_final(self):
        trace = TraceRecorder("t-auth", self.log)
        ledger = self._make_claim_ledger(disposition="authoritative", state="established", topic_key="bronze_medal")
        raw = json.dumps({
            "status": "answered",
            "explanation": "Signed jury decision establishes Athlete Alpha won the bronze medal.",
            "requested_items": [
                {"request_id": "r1", "item": "official bronze medal verdict", "kind": "fact",
                 "established": False, "value": None, "support": []},
                {
                    "item": "official bronze medal result",
                    "kind": "context",
                    "qualifies": 0,
                    "established": True,
                    "value": "Athlete Alpha won the bronze medal per signed jury decision.",
                    "support": ["o1.1"],
                },
            ],
        })
        acc0, err0 = validator.validate_submission(ledger.question, raw, ledger, final_chance=False, trace=trace)
        self.assertIsNone(acc0)
        self.assertIn("kind='context'", err0 or "")

        acc1, err1 = validator.validate_submission(ledger.question, raw, ledger, final_chance=True, trace=trace)
        self.assertIsNone(err1)
        self.assertIsNotNone(acc1)
        self.assertEqual(acc1["status"], "answered")
        self.assertEqual(acc1["citations"], ["DOC-AUTH"])
        self.assertIn("Athlete Alpha", str(acc1["answer"]))

    def test_winner_background_does_not_recover_margin_and_announcer_slots(self):
        """Regression: authoritative claim establishing only who won must stay context and never
        turn unresolved winning-margin + announcer slots into 'answered'."""
        trace = TraceRecorder("t-margin-announcer", self.log)
        ledger = self._make_claim_ledger(
            question="What was the winning margin and who announced the verdict?",
            disposition="authoritative",
            state="established",
            topic_key="winner",
            value_text="Athlete Alpha won the final.",
        )
        raw = json.dumps({
            "status": "answered",
            "explanation": "Athlete Alpha won the final.",
            "requested_items": [
                {"request_id": "r1", "item": "winning margin", "kind": "fact",
                 "established": False, "value": None, "support": []},
                {"request_id": "r2", "item": "who announced the verdict", "kind": "fact",
                 "established": False, "value": None, "support": []},
                {
                    "item": "official winner",
                    "kind": "context",
                    "qualifies": 0,
                    "established": True,
                    "value": "Athlete Alpha won the final.",
                    "support": ["o1.1"],
                },
            ],
        })
        acc, err = validator.validate_submission(ledger.question, raw, ledger, final_chance=True, trace=trace)
        self.assertIsNone(err)
        self.assertIsNotNone(acc)
        self.assertEqual(acc["status"], "not_in_corpus")
        asked_checks = [c for c in acc["checks"] if c.item["kind"] != "context"]
        self.assertEqual([c.item["item"] for c in asked_checks], ["winning margin", "who announced the verdict"])
        self.assertTrue(all(not c.item["established"] for c in asked_checks))
        self.assertEqual(len(asked_checks[0].qualifiers), 1)
        self.assertEqual(asked_checks[0].qualifiers[0].item["kind"], "context")
        self.assertEqual(asked_checks[0].qualifiers[0].item["item"], "official winner")

    def test_multipart_recovers_only_resolved_slot_and_preserves_unresolved_slot(self):
        """Multi-part question where authoritative context resolves slot 1 (venue) but not slot 2 (announcer):
        recovers slot 1, preserves slot 2 as unresolved, and derives status='partial'."""
        trace = TraceRecorder("t-multipart", self.log)
        ledger = self._make_claim_ledger(
            question="What is the official venue assignment and who announced the verdict?",
            disposition="authoritative",
            state="established",
            topic_key="venue",
            value_text="Carson Velodrome is the official venue per v1.0.",
        )
        raw = json.dumps({
            "status": "answered",
            "explanation": "Carson Velodrome is the official venue per v1.0.",
            "requested_items": [
                {"request_id": "r1", "item": "official venue assignment", "kind": "fact",
                 "established": False, "value": None, "support": []},
                {"request_id": "r2", "item": "who announced the verdict", "kind": "fact",
                 "established": False, "value": None, "support": []},
                {
                    "item": "official venue",
                    "kind": "context",
                    "qualifies": 0,
                    "established": True,
                    "value": "Carson Velodrome is the official venue per v1.0.",
                    "support": ["o1.1"],
                },
            ],
        })
        acc0, err0 = validator.validate_submission(ledger.question, raw, ledger, final_chance=False, trace=trace)
        self.assertIsNone(acc0)
        self.assertIn("official venue assignment", err0 or "")

        acc1, err1 = validator.validate_submission(ledger.question, raw, ledger, final_chance=True, trace=trace)
        self.assertIsNone(err1)
        self.assertIsNotNone(acc1)
        self.assertEqual(acc1["status"], "partial")
        self.assertEqual(acc1["citations"], ["DOC-AUTH"])
        asked_checks = [c for c in acc1["checks"] if c.item["kind"] != "context"]
        self.assertEqual(len(asked_checks), 2)
        self.assertTrue(asked_checks[0].item["established"])
        self.assertEqual(asked_checks[0].item["kind"], "verdict")
        self.assertEqual(asked_checks[0].item["request_id"], "r1")
        self.assertFalse(asked_checks[1].item["established"])
        self.assertEqual(asked_checks[1].item["item"], "who announced the verdict")
        self.assertEqual(asked_checks[1].item["request_id"], "r2")
        self.assertIn("Carson Velodrome", str(acc1["answer"]))
        self.assertIn("who announced the verdict", str(acc1["answer"]))

    def test_genuine_abstention_and_ambiguous_or_hidden_or_wrong_event_claims_not_promoted(self):
        trace = TraceRecorder("t-abst", self.log)
        # 1. Ambiguous / provisional claim is NOT promoted
        ledger_amb = self._make_claim_ledger(disposition="provisional", state="ambiguous", topic_key="bronze_medal")
        raw = json.dumps({
            "status": "answered",
            "explanation": "Provisional note only.",
            "requested_items": [
                {"request_id": "r1", "item": "official bronze medal verdict", "kind": "fact",
                 "established": False, "value": None, "support": []},
                {
                    "item": "provisional bronze note",
                    "kind": "context",
                    "qualifies": 0,
                    "established": True,
                    "value": "Athlete Alpha won the bronze medal per signed jury decision.",
                    "support": ["o1.1"],
                },
            ],
        })
        acc, _ = validator.validate_submission(ledger_amb.question, raw, ledger_amb, final_chance=True, trace=trace)
        self.assertIsNotNone(acc)
        self.assertEqual(acc["status"], "not_in_corpus")

        # 2. Claimed not_in_corpus is NEVER overridden
        ledger_auth = self._make_claim_ledger(disposition="authoritative", state="established", topic_key="bronze_medal")
        raw_nic = json.dumps({
            "status": "not_in_corpus",
            "explanation": "Not established.",
            "requested_items": [
                {"request_id": "r1", "item": "official bronze medal verdict", "kind": "fact",
                 "established": False, "value": None, "support": []},
                {
                    "item": "background bronze note",
                    "kind": "context",
                    "qualifies": 0,
                    "established": True,
                    "value": "Athlete Alpha won the bronze medal per signed jury decision.",
                    "support": ["o1.1"],
                },
            ],
        })
        acc_nic, _ = validator.validate_submission(ledger_auth.question, raw_nic, ledger_auth, final_chance=True, trace=trace)
        self.assertEqual(acc_nic["status"], "not_in_corpus")

        # 3. Authoritative doc hidden by time policy is NOT promoted
        policy = TimePolicy(mode="known_by", at="2028-07-24T04:30:00+00:00", epoch=1848025800)
        ledger_hidden = self._make_claim_ledger(disposition="authoritative", state="established",
                                                topic_key="bronze_medal", policy=policy)
        acc_hid, _ = validator.validate_submission(ledger_hidden.question, raw, ledger_hidden, final_chance=True, trace=trace)
        self.assertEqual(acc_hid["status"], "not_in_corpus")

        # 4. Event scope mismatch is NOT promoted
        slot_reqs = {"r1": {"shape": "verdict", "required_fields": [], "label": "official bronze medal verdict",
                            "scope": {"event_id": "E_OTHER"}}}
        acc_ev, _ = validator.validate_submission(ledger_auth.question, raw, ledger_auth, final_chance=True,
                                                  trace=trace, slot_requirements=slot_reqs)
        self.assertEqual(acc_ev["status"], "not_in_corpus")

    def test_structured_medal_row_allows_word_medal_in_value(self):
        """Regression: structured athlete_results rows store medal color under `color` ('gold'),
        so values writing 'gold medal' must pass word grounding instead of dropping the slot."""
        trace = TraceRecorder("t-medal-word", self.log)
        ledger = EvidenceLedger("What team medals did Athlete Beta win?")
        ledger.tool_calls_executed = 1
        obs = {
            "rows": [
                {
                    "ref": "o1.1",
                    "doc_id": "DOC-TEAM",
                    "year": 2024,
                    "event_label": "Women's artistic team all-around",
                    "color": "gold",
                    "references": [{"doc_id": "DOC-TEAM"}],
                }
            ]
        }
        n = ledger.registry.assign(obs)
        ledger.registry.register(n, obs)
        raw = json.dumps({
            "status": "answered",
            "explanation": "Athlete Beta won gold in the 2024 women's artistic team all-around.",
            "requested_items": [
                {
                    "request_id": "r1",
                    "item": "Athlete Beta team medals",
                    "kind": "fact",
                    "established": True,
                    "value": [{"year": 2024, "event": "Women's artistic team all-around", "medal": "gold medal"}],
                    "support": ["o1.1"],
                }
            ],
        })
        acc, err = validator.validate_submission(ledger.question, raw, ledger, final_chance=False, trace=trace)
        self.assertIsNone(err)
        self.assertIsNotNone(acc)
        self.assertEqual(acc["status"], "answered")
        self.assertEqual(acc["citations"], ["DOC-TEAM"])


if __name__ == "__main__":
    unittest.main()
