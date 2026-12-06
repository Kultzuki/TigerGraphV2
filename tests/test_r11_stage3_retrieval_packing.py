"""Synthetic regression tests for Stage 3: graph-scoped / lexical-first passage retrieval
(skipping embedder/reranker on clear matches, escalating on weak matches or abstention)
and per-slot composer evidence packing."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from round2.composer import _focused_request
from round2.corpus import stable_id
from round2.evidence_tools import EvidenceTools
from round2.ledger import EvidenceLedger, ShownObservation
from round2.trace import TraceRecorder
from round2.v5.drafts import DraftBook


class Stage3RetrievalAndPackingTests(unittest.TestCase):
    def test_lexical_first_skips_embedder_and_reranker_on_strong_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "fake.sqlite"
            idx_path.write_bytes(b"placeholder")
            trace = TraceRecorder("s3-1", Path(tmp) / "req.jsonl")
            t1 = "Carson Velodrome final venue assignment v1.0 for women's omnium."
            t2 = "Long Beach Arena draft venue allocation v0.7 for women's omnium."
            p1 = stable_id("D1", 0, len(t1))
            p2 = stable_id("D2", 0, len(t2))
            marker = [{"v_id": "corpus", "attributes": {"id": "corpus", "corpus_sha256": "sha1", "verified": True}}]

            conn = MagicMock()
            conn.runInstalledQuery.return_value = [{
                "builds": marker,
                "rows": [
                    {"v_id": p1, "attributes": {"id": p1, "doc_id": "D1", "start_offset": 0, "end_offset": len(t1), "section": "body", "text": t1}},
                    {"v_id": p2, "attributes": {"id": p2, "doc_id": "D2", "start_offset": 0, "end_offset": len(t2), "section": "body", "text": t2}},
                ],
                "documents": [
                    {"v_id": "D1", "attributes": {"id": "D1", "title": "Final Venue", "kind": "event"}},
                    {"v_id": "D2", "attributes": {"id": "D2", "title": "Draft Venue", "kind": "event"}},
                ],
            }]
            embedder = MagicMock()
            reranker = MagicMock()
            ev = EvidenceTools(conn, trace, index_path=idx_path, embedder=embedder, reranker=reranker)
            cands = [SimpleNamespace(passage_id=p1, doc_id="D1"),
                     SimpleNamespace(passage_id=p2, doc_id="D2")]
            with patch("round2.evidence_tools.search_index", return_value=("sha1", cands, 2)):
                res = ev.hipporag_search("women's omnium venue", lexical_first=True, enrich=False)

        self.assertEqual(len(res.rows), 2)
        self.assertTrue(res.summary.get("lexical_first_hit"))
        embedder.embed_queries.assert_not_called()
        reranker.score.assert_not_called()
        self.assertTrue(any(s.get("tool") == "lexical_first_hit" for s in trace.steps))

    def test_slot_packing_retains_deciding_passages_for_each_slot_and_dedups_ledger_rows(self):
        question = "What was the winning venue and why was the final rescheduled?"
        ledger = EvidenceLedger(question=question)
        book = DraftBook()
        book.identify("official venue", shape="scalar")
        book.identify("reason final was rescheduled", shape="verdict")

        # 1. hipporag_search with attached linked_claim_ledger + duplicate covered_by_claim_ledger row
        search_obs = {
            "tool": "hipporag_search",
            "rows": [
                {"ref": "o1.1", "doc_id": "SRC_OFF", "text": "Duplicate quote already in ledger",
                 "covered_by_claim_ledger": True},
                {"ref": "o1.2", "doc_id": "ART_EV", "text": "Establishing event article summary."},
            ],
            "summary": {
                "linked_claim_events": [{"event_id": "E1", "doc_ids": ["ART_EV"]}],
                "linked_claim_ledger": {
                    "rows": [
                        {"ref": "o1.c1", "doc_id": "SRC_OFF", "disposition": "authoritative",
                         "exact_quote": "Final venue: Carson Velodrome."},
                        {"ref": "o1.c2", "doc_id": "SRC_RIVAL", "disposition": "provisional",
                         "exact_quote": "Draft venue: Long Beach Arena."},
                    ],
                    "summary": {"verdicts": [{"state": "established", "winning_value": "Carson Velodrome"}]},
                },
            },
        }
        # 2. Long document_passages with many filler passages + 1 deciding passage at the end
        filler_rows = [
            {"ref": f"o2.{i + 1}", "doc_id": "ART_EV", "passage_id": f"p{i}",
             "text": f"Routine background commentary paragraph {i}. " * 40}
            for i in range(18)
        ]
        filler_rows.append({
            "ref": "o2.19", "doc_id": "ART_EV", "passage_id": "p18",
            "text": "The final was rescheduled because of an extreme heat warning at Carson Velodrome.",
        })
        doc_obs = {"tool": "document_passages", "doc_id": "ART_EV", "title": "Event Article", "rows": filler_rows}

        for n, (tool, obs) in enumerate([("hipporag_search", search_obs), ("document_passages", doc_obs)], start=1):
            ledger.registry.register(n, obs)
            ledger.observations.append(ShownObservation(n, tool, obs, None))

        req = _focused_request(question, ledger, book, [])
        payload = json.loads(req[1]["content"])
        packed_str = json.dumps(payload["observations"])

        # Duplicate covered_by_claim_ledger row dropped, while deciding + rival ledger quotes kept!
        self.assertNotIn("Duplicate quote already in ledger", packed_str)
        self.assertIn("Final venue: Carson Velodrome.", packed_str)
        self.assertIn("Draft venue: Long Beach Arena.", packed_str)
        # Deciding passage for slot 2 (rescheduled) survived packing despite being at index 18!
        self.assertIn("extreme heat warning", packed_str)
        # Packed payload stayed compact (under ~22k chars vs 35k+ raw)
        self.assertLess(len(packed_str), 23000)


if __name__ == "__main__":
    unittest.main()
