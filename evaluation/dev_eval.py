"""Prepare, run, validate, and summarize the out-of-sample dev generalization benchmark."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from math import ceil
from pathlib import Path
from statistics import mean, median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from public_eval import evidence_stats, ratio, read_jsonl, validate_run, write_jsonl  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture",
        type=Path,
        default=ROOT / "tests/fixtures/dev_generalization.jsonl",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=ROOT / "hackathon-resources-round2/corpus.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs/dev-generalization",
    )
    parser.add_argument("--qid", action="append", default=[], help="Optional QID filter")
    parser.add_argument(
        "--skip-run",
        type=Path,
        default=None,
        help="Validate and summarize an existing run.json manifest instead of executing ./run.sh",
    )
    args = parser.parse_args(argv)

    fixture_rows = read_jsonl(args.fixture)
    if args.qid:
        selected = set(args.qid)
        fixture_rows = [r for r in fixture_rows if r["qid"] in selected]
        if not fixture_rows:
            raise ValueError(f"No fixture rows matched --qid {sorted(selected)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    questions_path = args.out_dir / "dev_questions.jsonl"
    answers_path = args.out_dir / "answers_dev.jsonl"
    run_meta_path = args.out_dir / "dev.run.json"

    if args.skip_run is None:
        write_jsonl(questions_path, [{"qid": r["qid"], "question": r["question"]} for r in fixture_rows])
        proc = subprocess.run(
            [str(ROOT / "run.sh"), str(questions_path), str(answers_path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            if proc.stdout:
                print(proc.stdout, file=sys.stderr)
            if proc.stderr:
                print(proc.stderr, file=sys.stderr)
            raise RuntimeError(f"./run.sh failed with exit code {proc.returncode}")
        run_meta_path.write_text(proc.stdout, encoding="utf-8")
        run_meta = json.loads(proc.stdout)
        manifest_path = Path(run_meta["metadata"])
    else:
        manifest_path = args.skip_run

    corpus = {row["doc_id"]: row["text"] for row in read_jsonl(args.corpus)}
    inputs, rows, _failure, manifest = validate_run(manifest_path, corpus)
    if [(r["qid"], r["question"]) for r in fixture_rows] != [(r["qid"], r["question"]) for r in inputs]:
        raise ValueError("Validated run inputs do not match the selected dev fixture questions.")

    answers_by_qid = {row["qid"]: row for row in rows}
    review_rows: list[dict[str, Any]] = []
    citation_rows: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []

    for frow in fixture_rows:
        qid = frow["qid"]
        ans = answers_by_qid[qid]
        expected_status = frow["expected_status"]
        predicted_status = ans["status"]
        status_match = predicted_status == expected_status

        expected_docs = set(frow.get("gold_doc_ids") or [])
        cited = set(ans["citations"])
        retrieved = {
            doc
            for step in ans["trace"]
            if "evidence_doc_ids" in step
            for doc in step["evidence_doc_ids"]
        }
        citation_rows.append({
            "gold_docs": len(expected_docs),
            "gold_cited": len(expected_docs & cited),
            "gold_retrieved": len(expected_docs & retrieved) if expected_docs else None,
        })

        review_entry = {
            "qid": qid,
            "category": frow.get("category", ""),
            "question": frow["question"],
            "expected_status": expected_status,
            "predicted_status": predicted_status,
            "status_match": status_match,
            "expected_facts": frow.get("expected_facts", []),
            "answer": ans["answer"],
            "explanation": ans["explanation"],
            "gold_doc_ids": sorted(expected_docs),
            "citations": ans["citations"],
            "missing_gold_citations": sorted(expected_docs - cited),
            "latency_ms": ans["latency_ms"],
            "input_tokens": ans["input_tokens"],
            "output_tokens": ans["output_tokens"],
        }
        review_rows.append(review_entry)
        if not status_match:
            mismatches.append({
                "qid": qid,
                "category": frow.get("category", ""),
                "expected_status": expected_status,
                "predicted_status": predicted_status,
                "question": frow["question"],
            })

    review_path = args.out_dir / "review.jsonl"
    write_jsonl(review_path, review_rows)

    n = len(rows)
    latencies = sorted(r["latency_ms"] for r in rows)
    status_correct = sum(1 for r in review_rows if r["status_match"])
    summary = {
        "total_questions": n,
        "validated_clean": True,
        "manifest": str(manifest_path),
        "status_correct": status_correct,
        "status_accuracy_pct": ratio(status_correct, n),
        "citations": evidence_stats(citation_rows, "gold_cited"),
        "retrieval": evidence_stats(citation_rows, "gold_retrieved"),
        "input_tokens_total": manifest["input_tokens"],
        "output_tokens_total": manifest["output_tokens"],
        "avg_tokens_per_question": round((manifest["input_tokens"] + manifest["output_tokens"]) / n, 1),
        "cache_hit_rate_pct": manifest.get("cache_hit_rate_pct", 0.0),
        "estimated_cost_usd": manifest.get("estimated_cost_usd", 0.0),
        "latency_ms_avg": round(mean(latencies), 1),
        "latency_ms_p50": median(latencies),
        "latency_ms_p95": latencies[ceil(0.95 * n) - 1],
        "model_calls_avg": round(manifest["model_calls"] / n, 2),
        "graph_calls_avg": round(manifest["graph_calls"] / n, 2),
        "status_mismatches": mismatches,
        "review_file": str(review_path),
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
