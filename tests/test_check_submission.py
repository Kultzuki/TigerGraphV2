"""Offline unit tests for evaluation/check_submission.py."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from check_submission import check_submission  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def _make_valid_bundle(tmp: Path) -> tuple[Path, Path, Path]:
    corpus_path = tmp / "corpus.jsonl"
    _write_jsonl(corpus_path, [
        {"doc_id": "DOC-1", "text": "Alice won gold in 2024."},
        {"doc_id": "DOC-2", "text": "Bob won silver in 2024."},
    ])
    corpus_sha = hashlib.sha256(corpus_path.read_bytes()).hexdigest()

    gold_path = tmp / "questions_public.jsonl"
    _write_jsonl(gold_path, [
        {"qid": "pub-1", "question": "Who won gold?", "status": "answered", "gold_doc_ids": ["DOC-1"]},
        {"qid": "pub-2", "question": "Who won 2036?", "status": "not_in_corpus", "gold_doc_ids": []},
    ])

    sub_dir = tmp / "submission"
    sub_dir.mkdir()

    def _make_answer(qid: str, status: str, answer: str, cits: list[str], ms_llm: int, ms_tg: int) -> tuple[dict, dict]:
        inv_id = str(uuid4())
        ts = "2026-12-01T10:00:00+00:00"
        tg_step = {
            "step": 2,
            "tool": "run_gsql",
            "tigergraph": True,
            "query": "round2_events",
            "params": {"year": 2024},
            "rows": 1,
            "invocation_id": inv_id,
            "timestamp": ts,
            "ms": ms_tg,
        }
        trace = [
            {
                "step": 1,
                "tool": "agent_turn_1",
                "tigergraph": False,
                "input_tokens": 500,
                "output_tokens": 40,
                "ms": ms_llm,
            },
            tg_step,
            {
                "step": 3,
                "tool": "verified_fact",
                "tigergraph": False,
                "request": "q",
                "supported": status != "not_in_corpus",
                "complete": status == "answered",
                "citations": cits,
                "ms": 0,
            },
        ]
        row = {
            "qid": qid,
            "status": status,
            "answer": answer,
            "explanation": "Grounded explanation.",
            "citations": cits,
            "input_tokens": 500,
            "output_tokens": 40,
            "latency_ms": ms_llm + ms_tg + 5,
            "trace": trace,
        }
        return row, {"qid": qid, **tg_step}

    pub1, log_p1 = _make_answer("pub-1", "answered", "Alice", ["DOC-1"], 100, 20)
    pub2, log_p2 = _make_answer("pub-2", "not_in_corpus", "Not in corpus.", [], 90, 15)
    hid1, log_h1 = _make_answer("hid-1", "answered", "Bob", ["DOC-2"], 110, 25)
    hid2, log_h2 = _make_answer("hid-2", "not_in_corpus", "Not in corpus.", [], 80, 10)

    _write_jsonl(sub_dir / "answers_public.jsonl", [pub1, pub2])
    _write_jsonl(sub_dir / "answers_hidden.jsonl", [hid1, hid2])
    _write_jsonl(sub_dir / "tigergraph_public.requests.jsonl", [log_p1, log_p2])
    _write_jsonl(sub_dir / "tigergraph_hidden.requests.jsonl", [log_h1, log_h2])

    (sub_dir / "graph_counts.json").write_text(json.dumps({
        "graph": "Round2V3",
        "engine_version": "4.2.6",
        "corpus_sha256": corpus_sha,
        "vertices": {
            "Document": 2,
            "Passage": 2,
            "EvidenceClaim": 1,
            "Event": 1,
            "EventSeries": 1,
            "Round2Build": 1,
            "Round2EvidenceBuild": 1,
            "Round2HippoBuild": 1,
        },
        "edges": {"DocumentHasPassage": 2},
        "verified_relationships": 2,
        "live_claim_readbacks": 1,
        "live_hipporag_check": {"returned_rows": 1},
    }), encoding="utf-8")

    (sub_dir / "metrics.json").write_text(json.dumps({
        "public": {
            "questions": 2,
            "accuracy_pct": 100.0,
            "accuracy_method": "Manual review",
            "not_in_corpus_answers": 1,
            "input_tokens_total": 1000,
            "output_tokens_total": 80,
            "tokens_per_question_avg": 540.0,
            "latency_ms_avg": 117.5,
            "latency_ms_p50": 117.5,
            "latency_ms_p95": 125,
            "llm_calls_per_question_avg": 1.0,
            "tigergraph_queries_per_question_avg": 1.0,
            "trace_steps_per_question_avg": 3.0,
            "answers_with_tigergraph_step": 2,
            "total_run_time_s": 0.3,
            "cost_usd_total": 0.001,
        },
        "hidden": {
            "questions": 2,
            "accuracy_pct": None,
            "not_in_corpus_answers": 1,
            "input_tokens_total": 1000,
            "output_tokens_total": 80,
            "tokens_per_question_avg": 540.0,
            "latency_ms_avg": 117.5,
            "latency_ms_p50": 117.5,
            "latency_ms_p95": 140,
            "llm_calls_per_question_avg": 1.0,
            "tigergraph_queries_per_question_avg": 1.0,
            "trace_steps_per_question_avg": 3.0,
            "answers_with_tigergraph_step": 2,
            "total_run_time_s": 0.3,
            "cost_usd_total": 0.001,
        },
    }), encoding="utf-8")

    manifest_common = {
        "source_sha256": "abc123",
        "source_commit": "deadbeef",
        "graph": "Round2V3",
        "model": "deepseek-flash",
        "provider": "deepseek",
        "thinking": False,
        "seed": 2028,
        "followups": True,
        "passage_rank": "diverse",
        "limits": {"max_agent_turns": 7},
    }
    (sub_dir / "public.run.json").write_text(json.dumps(manifest_common), encoding="utf-8")
    (sub_dir / "hidden.run.json").write_text(json.dumps(manifest_common), encoding="utf-8")

    return sub_dir, corpus_path, gold_path


class CheckSubmissionTests(unittest.TestCase):
    def test_valid_submission_passes(self):
        with TemporaryDirectory() as td:
            sub_dir, corpus_path, gold_path = _make_valid_bundle(Path(td))
            report = check_submission(sub_dir, corpus_path, public_gold_path=gold_path, expected_count=2)
            self.assertTrue(report["ok"], report["errors"])
            self.assertEqual(report["errors"], [])

    def test_catches_different_agent_and_reasoning_settings(self):
        with TemporaryDirectory() as td:
            sub_dir, corpus_path, gold_path = _make_valid_bundle(Path(td))
            for split, agent, effort in (("public", "v5", "low"), ("hidden", "v4", "high")):
                path = sub_dir / f"{split}.run.json"
                manifest = json.loads(path.read_text())
                path.write_text(json.dumps({**manifest, "agent": agent, "reasoning_effort": effort}))
            report = check_submission(sub_dir, corpus_path, public_gold_path=gold_path, expected_count=2)
            self.assertFalse(report["ok"])
            self.assertIn("mismatch on 'agent'", "\n".join(report["errors"]))
            self.assertIn("mismatch on 'reasoning_effort'", "\n".join(report["errors"]))

    def test_catches_null_answer_and_bad_citation(self):
        with TemporaryDirectory() as td:
            sub_dir, corpus_path, gold_path = _make_valid_bundle(Path(td))
            rows = [json.loads(l) for l in (sub_dir / "answers_public.jsonl").read_text().splitlines()]
            rows[0]["answer"] = None
            rows[0]["citations"] = ["UNKNOWN-DOC"]
            _write_jsonl(sub_dir / "answers_public.jsonl", rows)
            report = check_submission(sub_dir, corpus_path, public_gold_path=gold_path, expected_count=2)
            self.assertFalse(report["ok"])
            joined = "\n".join(report["errors"])
            self.assertIn("non-null", joined)
            self.assertIn("citations", joined)

    def test_catches_token_timing_and_request_log_mismatch(self):
        with TemporaryDirectory() as td:
            sub_dir, corpus_path, gold_path = _make_valid_bundle(Path(td))
            rows = [json.loads(l) for l in (sub_dir / "answers_hidden.jsonl").read_text().splitlines()]
            rows[0]["input_tokens"] = 999
            rows[0]["latency_ms"] = 10
            _write_jsonl(sub_dir / "answers_hidden.jsonl", rows)
            # Also tamper with request log timestamp
            logs = [json.loads(l) for l in (sub_dir / "tigergraph_hidden.requests.jsonl").read_text().splitlines()]
            logs[0]["timestamp"] = "2026-12-01T11:00:00+00:00"
            _write_jsonl(sub_dir / "tigergraph_hidden.requests.jsonl", logs)

            report = check_submission(sub_dir, corpus_path, public_gold_path=gold_path, expected_count=2)
            self.assertFalse(report["ok"])
            joined = "\n".join(report["errors"])
            self.assertIn("input_tokens", joined)
            self.assertIn("latency_ms", joined)
            self.assertIn("does not match", joined)

    def test_catches_non_null_hidden_accuracy_and_bad_tag(self):
        with TemporaryDirectory() as td:
            sub_dir, corpus_path, gold_path = _make_valid_bundle(Path(td))
            m = json.loads((sub_dir / "metrics.json").read_text())
            m["hidden"]["accuracy_pct"] = 95.0
            (sub_dir / "metrics.json").write_text(json.dumps(m), encoding="utf-8")

            report = check_submission(
                sub_dir,
                corpus_path,
                public_gold_path=gold_path,
                tag="nonexistent-tag-xyz",
                expected_count=2,
                repo_root=ROOT,
            )
            self.assertFalse(report["ok"])
            joined = "\n".join(report["errors"])
            self.assertIn("hidden.accuracy_pct", joined)
            self.assertIn("git tag", joined)


if __name__ == "__main__":
    unittest.main()
