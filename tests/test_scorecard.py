"""Offline tests for evaluation/scorecard.py on tiny synthetic runs (no model or TigerGraph calls)."""
from __future__ import annotations

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import scorecard  # noqa: E402

QUESTIONS = [
    {"qid": "q1", "question": "?", "expected_status": "answered", "expected_facts": ["a"],
     "gold_doc_ids": ["d1", "d2"], "category": "A", "split": "tune"},
    {"qid": "q2", "question": "?", "expected_status": "not_in_corpus", "expected_facts": [],
     "gold_doc_ids": [], "category": "A", "split": "tune"},
    {"qid": "q3", "question": "?", "expected_status": "partial", "expected_facts": ["b"],
     "gold_doc_ids": ["d3"], "category": "B", "split": "holdout"},
    {"qid": "q4", "question": "?", "expected_status": "answered", "expected_facts": ["c"],
     "gold_doc_ids": ["d4"], "category": "B", "split": "holdout"},
]


def llm(tool, inp, out, cache=0):
    return {"tool": tool, "tigergraph": False, "input_tokens": inp, "output_tokens": out,
            "cache_hit_tokens": cache}


ANSWERS = [
    {"qid": "q1", "status": "answered", "answer": "x", "explanation": "", "citations": ["d1", "zz"],
     "input_tokens": 300, "output_tokens": 30, "latency_ms": 1000, "trace": [
         llm("agent_turn_1", 100, 10, 50),
         {"tool": "run_gsql", "tigergraph": True},
         llm("agent_turn_2_retry_1", 200, 20),
         {"tool": "direct_projection", "tigergraph": False, "passed": True},
     ]},
    {"qid": "q2", "status": "not_in_corpus", "answer": "", "explanation": "", "citations": [],
     "input_tokens": 100, "output_tokens": 5, "latency_ms": 3000, "trace": [
         llm("agent_turn_1", 100, 5, 100),
         {"tool": "submit_rejected", "tigergraph": False},
         {"tool": "submit_rejected", "tigergraph": False},
     ]},
    {"qid": "q3", "status": "not_in_corpus", "answer": "", "explanation": "", "citations": ["d3"],
     "input_tokens": 100, "output_tokens": 10, "latency_ms": 2000, "trace": [
         llm("agent_turn_1", 50, 5),
         {"tool": "direct_projection", "tigergraph": False, "passed": False},
         llm("review_projection", 50, 5, 50),
         {"tool": "run_gsql", "tigergraph": True},
         {"tool": "plan", "tigergraph": False, "input_tokens": 0},
     ]},
    {"qid": "qx", "status": "answered", "answer": "", "explanation": "", "citations": [],
     "input_tokens": 9999, "output_tokens": 9999, "latency_ms": 9999, "trace": []},
]

JUDGE = {"q1": {"qid": "q1", "score": 0.5}, "q2": {"qid": "q2", "score": 1.0},
         "q3": {"qid": "q3", "score": 0.8}, "q4": {"qid": "q4", "score": 0.0}}


def card(**kwargs):
    return scorecard.build_scorecard(QUESTIONS, ANSWERS, **kwargs)


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


class ScorecardMetricTests(unittest.TestCase):
    def test_step_type_normalises_agent_turns(self):
        self.assertEqual(scorecard.step_type("agent_turn_1"), "agent_turn")
        self.assertEqual(scorecard.step_type("agent_turn_12_retry_3"), "agent_turn")
        self.assertEqual(scorecard.step_type("review_projection"), "review_projection")
        self.assertEqual(scorecard.step_type("agent_turnover"), "agent_turnover")

    def test_missing_and_extra_answers(self):
        m = card()["metrics"]
        self.assertEqual(m["questions"], 4)
        self.assertEqual(m["answers"], 3)
        self.assertEqual(m["missing_answers"], ["q4"])
        self.assertEqual(m["extra_answers"], 1)

    def test_accuracy_from_judge_rows_and_skipped_without(self):
        acc = card(judge_rows=JUDGE, judge_source="j.json")["metrics"]["accuracy"]
        self.assertTrue(acc["available"])
        self.assertEqual(acc["judge_f1_pct"], 57.5)
        self.assertEqual(acc["fully_correct"], 1)
        self.assertEqual(acc["judged"], 4)
        partial = card(judge_rows={k: v for k, v in JUDGE.items() if k != "q4"})["metrics"]["accuracy"]
        self.assertEqual(partial["missing_judge"], ["q4"])
        self.assertAlmostEqual(partial["judge_f1_pct"], round(100 * 2.3 / 3, 2))
        none = card()
        self.assertFalse(none["metrics"]["accuracy"]["available"])
        self.assertIn("judge F1 skipped", scorecard.render(none))

    def test_status_confusion_and_not_in_corpus(self):
        m = card()["metrics"]
        self.assertEqual(m["status"]["correct"], 2)
        self.assertEqual(m["status"]["accuracy_pct"], 50.0)
        self.assertEqual(m["status"]["confusion"], {
            "answered": {"answered": 1, "missing": 1}, "partial": {"not_in_corpus": 1},
            "not_in_corpus": {"not_in_corpus": 1}})
        self.assertEqual(m["not_in_corpus"], {"gold": 1, "predicted": 2, "true_positive": 1,
                                              "precision": 0.5, "recall": 1.0})

    def test_citations_macro_over_rows_with_gold(self):
        cit = card()["metrics"]["citations"]
        self.assertEqual(cit, {"questions": 3, "precision": 0.75, "recall": 0.5, "exact": 1})

    def test_tokens_calls_latency_and_cache_share(self):
        m = card()["metrics"]
        self.assertEqual(m["tokens_per_q"]["input"], {"mean": 166.67, "p50": 100, "p95": 300})
        self.assertEqual(m["tokens_per_q"]["output"], {"mean": 15, "p50": 10, "p95": 30})
        self.assertEqual(m["tokens_per_q"]["total"]["mean"], 181.67)
        self.assertEqual(m["llm_calls_per_q"], 1.67)
        self.assertEqual(m["tigergraph_steps_per_q"], 0.67)
        self.assertEqual(m["cache_hit_share"], 0.4)
        self.assertEqual(m["latency_ms"], {"mean": 2000, "p50": 2000, "p95": 3000})

    def test_tokens_by_step_type(self):
        by = card()["metrics"]["tokens_by_step"]
        self.assertEqual(list(by), ["agent_turn", "review_projection"])
        self.assertEqual(by["agent_turn"]["calls"], 4)
        self.assertEqual(by["agent_turn"]["input_tokens"], 450)
        self.assertEqual(by["agent_turn"]["output_tokens"], 40)
        self.assertEqual(by["agent_turn"]["cache_hit_tokens"], 150)
        self.assertEqual(by["agent_turn"]["input_per_q"], 150.0)
        self.assertEqual(by["review_projection"]["calls"], 1)
        self.assertNotIn("plan", by)

    def test_path_rates(self):
        p = card()["metrics"]["paths"]
        self.assertEqual(p["fast_path"], {"questions": 1, "rate": 0.3333})
        self.assertEqual(p["submit_rejected"], {"questions": 1, "steps": 2, "rate": 0.3333})
        self.assertEqual(p["plan"], {"questions": 1, "steps": 1, "rate": 0.3333})
        for name in ("compose", "repair", "absence_check", "escalate_react"):
            self.assertEqual(p[name]["steps"], 0)

    def test_cost_only_from_manifest(self):
        self.assertIsNone(card()["metrics"]["cost"]["usd"])
        self.assertIn("cost $n/a", scorecard.render(card()))
        cost = card(manifest={"estimated_cost_usd": 0.03, "questions": 3})["metrics"]["cost"]
        self.assertEqual(cost["usd"], 0.03)
        self.assertEqual(cost["per_question"], 0.01)

    def test_category_and_split_breakdown(self):
        b = card(judge_rows=JUDGE)["breakdown"]
        expected = {"A": {"n": 2, "judge_f1_pct": 75.0, "status_accuracy_pct": 100.0, "tokens_per_q": 217.5},
                    "B": {"n": 2, "judge_f1_pct": 40.0, "status_accuracy_pct": 0.0, "tokens_per_q": 110.0}}
        self.assertEqual(b["category"], expected)
        self.assertEqual(b["split"], {"tune": expected["A"], "holdout": expected["B"]})

    def test_public_format_questions_have_no_breakdown(self):
        public = [{"qid": "q1", "question": "?", "status": "answered", "answer": ["a"], "gold_doc_ids": ["d1"]}]
        c = scorecard.build_scorecard(public, ANSWERS[:1])
        self.assertEqual(c["breakdown"], {})
        self.assertEqual(c["metrics"]["status"]["correct"], 1)
        self.assertEqual(c["metrics"]["extra_answers"], 0)


class ScorecardCliTests(unittest.TestCase):
    def test_cli_writes_default_json_and_compare_reports_moves(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            q = write_jsonl(d / "q.jsonl", QUESTIONS)
            a = write_jsonl(d / "answers.jsonl", ANSWERS)
            (d / "judge_a.json").write_text(json.dumps({"rows": list(JUDGE.values())}), encoding="utf-8")
            moved = {**JUDGE, "q1": {"qid": "q1", "score": 0.6}, "q2": {"qid": "q2", "score": 0.8},
                     "q3": {"qid": "q3", "score": 0.5}}
            (d / "judge_b.json").write_text(json.dumps({"rows": list(moved.values())}), encoding="utf-8")
            (d / "run.json").write_text(json.dumps({"estimated_cost_usd": 0.03, "questions": 3}), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(scorecard.main([str(q), str(a), "--judge-json", str(d / "judge_a.json"),
                                                 "--manifest", str(d / "run.json"), "--label", "a"]), 0)
                self.assertEqual(scorecard.main([str(q), str(a), "--judge-json", str(d / "judge_b.json"),
                                                 "--out", str(d / "b.json"), "--label", "b"]), 0)
            text = buf.getvalue()
            self.assertIn("judge F1 57.50%", text)
            self.assertIn("missing 1 ['q4']", text)
            card_a = json.loads((d / "scorecard.a.json").read_text(encoding="utf-8"))
            self.assertEqual(card_a["metrics"]["cost"]["usd"], 0.03)
            self.assertEqual(len(card_a["per_question"]), 4)
            self.assertTrue((d / "b.json").is_file())

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(scorecard.main(["--compare", str(d / "scorecard.a.json"), str(d / "b.json")]), 0)
            out = buf.getvalue()
            f1_line = next(line for line in out.splitlines() if "accuracy.judge_f1_pct" in line)
            self.assertEqual(f1_line.split()[1:], ["57.5", "47.5", "-10.0"])
            cost_line = next(line for line in out.splitlines() if line.strip().startswith("cost.usd"))
            self.assertIn("n/a", cost_line)
            self.assertIn("moved by >= 0.2: 2", out)
            self.assertIn("q2 1.00 -> 0.80", out)
            self.assertIn("q3 0.80 -> 0.50", out)
            self.assertNotIn("q1 0.50", out)

    def test_judge_json_and_judge_are_exclusive(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            scorecard.main(["q", "a", "--judge-json", "j", "--judge"])


if __name__ == "__main__":
    unittest.main()
