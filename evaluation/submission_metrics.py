"""Reconcile both final answer files and compute the submission metrics."""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
from subprocess import run

from public_eval import read_gold, read_jsonl, require, score, validate_run


def metrics(rows, manifest):
    count = len(rows)
    latency = sorted(row["latency_ms"] for row in rows)
    inputs = sum(row["input_tokens"] for row in rows)
    outputs = sum(row["output_tokens"] for row in rows)
    traces = [row["trace"] for row in rows]
    return {
        "questions": count, "accuracy_pct": None,
        "not_in_corpus_answers": sum(r["status"] == "not_in_corpus" for r in rows),
        "input_tokens_total": inputs, "output_tokens_total": outputs,
        "tokens_per_question_avg": (inputs + outputs) / count,
        "latency_ms_avg": mean(latency), "latency_ms_p50": median(latency),
        "latency_ms_p95": latency[ceil(0.95 * count) - 1],
        "llm_calls_per_question_avg": manifest["model_calls"] / count,
        "tigergraph_queries_per_question_avg": manifest["graph_calls"] / count,
        "trace_steps_per_question_avg": mean(map(len, traces)),
        "answers_with_tigergraph_step": sum(any(s["tigergraph"] for s in trace) for trace in traces),
        "total_run_time_s": manifest["elapsed_ms"] / 1000,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("corpus", "public_gold", "public_run", "hidden_run"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("adjudication", type=Path, nargs="?",
                        help="Manual adjudication JSONL (optional when --judge is given).")
    parser.add_argument("--judge", type=Path,
                        help="Score file from evaluation/judge_public.py; its accuracy replaces manual adjudication.")
    parser.add_argument("--public-cost-usd", type=float, required=True)
    parser.add_argument("--hidden-cost-usd", type=float, required=True)
    parser.add_argument("--tag", help="Verify both runs against this local Git tag.")
    args = parser.parse_args()
    require(min(args.public_cost_usd, args.hidden_cost_usd) >= 0, "Costs must be nonnegative.")
    corpus = {row["doc_id"]: row["text"] for row in read_jsonl(args.corpus)}
    results, manifests = {}, []
    for label, path, cost in (("public", args.public_run, args.public_cost_usd),
                              ("hidden", args.hidden_run, args.hidden_cost_usd)):
        inputs, rows, _, manifest = validate_run(path, corpus)
        require(len(rows) == 50, f"Expected 50 completed {label} answers.")
        results[label] = metrics(rows, manifest) | {"cost_usd_total": cost}
        manifests.append(manifest)
        if label == "public":
            gold = read_gold(args.public_gold)
            require([(r["qid"], r["question"]) for r in gold] == [(r["qid"], r["question"]) for r in inputs],
                    "Public inputs differ from the published questions.")
            if args.judge:
                judged = json.loads(args.judge.read_text(encoding="utf-8"))
                require(sorted(r["qid"] for r in judged["rows"]) == sorted(r["qid"] for r in rows)
                        and all(r["status"] == {a["qid"]: a["status"] for a in rows}[r["qid"]]
                                for r in judged["rows"]),
                        "The judge score file belongs to a different public answer file.")
                report = judged
            else:
                require(args.adjudication is not None, "Give an adjudication file or --judge.")
                report = score(gold, {row["qid"]: row for row in rows}, {}, [manifest],
                               read_jsonl(args.adjudication))
            results[label].update(accuracy_pct=report["accuracy_pct"], accuracy_method=report["accuracy_method"])
    for key in ("source_sha256", "graph", "model", "provider", "thinking", "seed", "followups", "passage_rank", "limits"):
        require(manifests[0][key] == manifests[1][key], f"Different {key} across the two runs.")
    require(manifests[0].get("source_commit") == manifests[1].get("source_commit"), "Different source commits.")
    if args.tag:
        revision = run(["git", "rev-parse", "--verify", f"refs/tags/{args.tag}^{{commit}}"],
                       cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        require(revision.returncode == 0 and revision.stdout.strip() == manifests[0].get("source_commit"),
                "The specified tag does not identify the clean source commit used by both runs.")
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
