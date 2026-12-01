"""Offline unit tests for evaluation/reproduce.py."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import reproduce  # noqa: E402


class ReproduceTests(unittest.TestCase):
    def test_helpers_and_compare_runs(self):
        self.assertEqual(reproduce.citation_jaccard(set(), set()), 1.0)
        self.assertEqual(reproduce.citation_jaccard({"Q1", "Q2"}, {"Q2", "Q3"}), 1 / 3)
        self.assertEqual(reproduce.normalize_answer_value("  hello\u00a0\u00a0world\u20101 "), "hello world-1")

        submitted = {
            "q1": {
                "qid": "q1",
                "status": "answered",
                "answer": "Alpha\u00a0Beta",
                "citations": ["D1", "D2"],
                "trace": [
                    {"step": 1, "tigergraph": True, "query": "round2_events", "params": {"year": 2024}},
                    {"step": 2, "tigergraph": False, "tool": "submit_answer"},
                ],
            },
            "q2": {
                "qid": "q2",
                "status": "partial",
                "answer": ["A", "B"],
                "citations": ["D3"],
                "trace": [
                    {"step": 1, "tigergraph": True, "query": "round2_events", "params": {"year": 2020}},
                ],
            },
        }
        rerun = {
            "q1": {
                "qid": "q1",
                "status": "answered",
                "answer": "Alpha Beta",
                "citations": ["D2", "D1"],
                "trace": [
                    {"step": 1, "tigergraph": True, "query": "round2_events", "params": {"year": 2024}},
                ],
            },
            "q2": {
                "qid": "q2",
                "status": "answered",
                "answer": ["A", "C"],
                "citations": ["D3", "D4"],
                "trace": [
                    {"step": 1, "tigergraph": True, "query": "round2_events", "params": {"year": 2024}},
                ],
            },
        }
        ordered = [{"qid": "q1", "question": "Q1?"}, {"qid": "q2", "question": "Q2?"}]
        card = reproduce.compare_runs(submitted, rerun, ordered)

        self.assertEqual(card["total_checked"], 2)
        self.assertEqual(card["status_exact_matches"], "1 / 2")
        self.assertEqual(card["tg_query_sequence_matches"], "1 / 2")
        self.assertEqual(card["citation_exact_matches"], "1 / 2")
        self.assertEqual(card["answer_exact_matches"], "1 / 2")
        self.assertEqual(card["mean_citation_jaccard"], 0.75)
        self.assertEqual(len(card["diffs"]), 1)
        self.assertEqual(card["diffs"][0]["qid"], "q2")

    def test_select_questions_and_run_reproduce_mocked(self):
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sub_path = tmp_dir / "submitted.jsonl"
            q_path = tmp_dir / "questions.jsonl"
            out_dir = tmp_dir / "out"

            questions = [{"qid": f"q{i}", "question": f"Question {i}?", "extra": 1} for i in range(1, 6)]
            submitted = [
                {
                    "qid": f"q{i}",
                    "status": "answered",
                    "answer": f"Ans {i}",
                    "citations": [f"D{i}"],
                    "trace": [{"step": 1, "tigergraph": True, "query": "round2_events", "params": {"year": 2024}}],
                }
                for i in range(1, 6)
            ]
            reproduce.write_jsonl(q_path, questions)
            reproduce.write_jsonl(sub_path, submitted)

            def fake_run_questions(_settings, subset_q_path: Path, rerun_ans_path: Path):
                selected_qs = reproduce.read_jsonl(subset_q_path)
                self.assertEqual(list(selected_qs[0].keys()), ["qid", "question"])
                by_id = {r["qid"]: r for r in submitted}
                reproduce.write_jsonl(rerun_ans_path, [by_id[q["qid"]] for q in selected_qs])
                return {
                    "metadata": str(out_dir / "run.json"),
                    "archived_answers": str(rerun_ans_path),
                    "elapsed_ms": 120,
                    "estimated_cost_usd": 0.001,
                }

            with (
                patch("reproduce.Settings.load", return_value=MagicMock()),
                patch("reproduce.run_questions", side_effect=fake_run_questions),
            ):
                card = reproduce.run_reproduce(sub_path, q_path, sample=2, seed=2028, out_dir=out_dir)

            self.assertEqual(card["total_checked"], 2)
            self.assertEqual(card["status_exact_matches"], "2 / 2")
            self.assertEqual(card["diffs"], [])
            self.assertTrue((out_dir / "scorecard.json").is_file())
            saved = json.loads((out_dir / "scorecard.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["total_checked"], 2)


if __name__ == "__main__":
    unittest.main()
