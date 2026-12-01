"""Rerun selected questions against live TigerGraph and compare repeatability."""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from round2.config import Settings  # noqa: E402
from round2.grounding import normalize_typography  # noqa: E402
from round2.runner import run_questions  # noqa: E402


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def extract_tg_query_sequence(row: dict[str, Any]) -> list[list[Any]]:
    return [
        [step.get("query"), step.get("params")]
        for step in row.get("trace", [])
        if step.get("tigergraph")
    ]


def normalize_answer_value(value: Any) -> Any:
    value = normalize_typography(value)
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, list):
        return [normalize_answer_value(item) for item in value]
    if isinstance(value, dict):
        return {k: normalize_answer_value(v) for k, v in value.items()}
    return value


def citation_jaccard(submitted: set[str], rerun: set[str]) -> float:
    if not submitted and not rerun:
        return 1.0
    return len(submitted & rerun) / len(submitted | rerun)


def select_questions(
    questions: list[dict[str, Any]],
    submitted_by_qid: dict[str, dict[str, Any]],
    *,
    qids_arg: str | None = None,
    sample: int | None = None,
    seed: int = 2028,
) -> list[dict[str, Any]]:
    questions_by_qid = {row["qid"]: row for row in questions}
    if qids_arg:
        requested = [q.strip() for q in qids_arg.split(",") if q.strip()]
        if not requested:
            raise ValueError("--qids must contain at least one QID.")
        missing_q = [q for q in requested if q not in questions_by_qid]
        if missing_q:
            raise ValueError(f"Unknown QID(s) in --qids not found in questions file: {missing_q}")
        missing_sub = [q for q in requested if q not in submitted_by_qid]
        if missing_sub:
            raise ValueError(f"QID(s) in --qids not found in submitted answers: {missing_sub}")
        selected = [questions_by_qid[q] for q in requested]
    else:
        selected = [row for row in questions if row["qid"] in submitted_by_qid]
        if not selected:
            raise ValueError("No overlapping QIDs between submitted answers and questions file.")
        if sample is not None:
            if sample < 1:
                raise ValueError("--sample must be >= 1.")
            if sample < len(selected):
                rng = random.Random(seed)
                chosen_indices = set(rng.sample(range(len(selected)), sample))
                selected = [row for idx, row in enumerate(selected) if idx in chosen_indices]
    return [{"qid": row["qid"], "question": row["question"]} for row in selected]


def compare_runs(
    submitted_by_qid: dict[str, dict[str, Any]],
    rerun_by_qid: dict[str, dict[str, Any]],
    ordered_questions: list[dict[str, Any]],
) -> dict[str, Any]:
    total = len(ordered_questions)
    status_matches = 0
    tg_matches = 0
    citation_matches = 0
    answer_matches = 0
    jaccards: list[float] = []
    diffs: list[dict[str, Any]] = []

    for qrow in ordered_questions:
        qid = qrow["qid"]
        sub = submitted_by_qid[qid]
        live = rerun_by_qid[qid]

        sub_status = sub.get("status")
        live_status = live.get("status")
        status_match = sub_status == live_status

        sub_tg = extract_tg_query_sequence(sub)
        live_tg = extract_tg_query_sequence(live)
        tg_match = sub_tg == live_tg

        sub_cits = set(sub.get("citations") or [])
        live_cits = set(live.get("citations") or [])
        cit_match = sub_cits == live_cits
        jaccard = citation_jaccard(sub_cits, live_cits)

        sub_ans = normalize_answer_value(sub.get("answer"))
        live_ans = normalize_answer_value(live.get("answer"))
        ans_match = sub_ans == live_ans

        status_matches += int(status_match)
        tg_matches += int(tg_match)
        citation_matches += int(cit_match)
        answer_matches += int(ans_match)
        jaccards.append(jaccard)

        if not (status_match and tg_match and cit_match and ans_match):
            diffs.append({
                "qid": qid,
                "question": qrow["question"],
                "status_match": status_match,
                "tg_query_sequence_match": tg_match,
                "citation_exact_match": cit_match,
                "citation_jaccard": round(jaccard, 4),
                "answer_exact_match": ans_match,
                "submitted_status": sub_status,
                "rerun_status": live_status,
                "submitted_citations": sorted(sub_cits),
                "rerun_citations": sorted(live_cits),
                "submitted_answer": sub.get("answer"),
                "rerun_answer": live.get("answer"),
                "submitted_tg_queries": sub_tg,
                "rerun_tg_queries": live_tg,
            })

    return {
        "total_checked": total,
        "status_exact_matches": f"{status_matches} / {total}",
        "status_exact_match_count": status_matches,
        "tg_query_sequence_matches": f"{tg_matches} / {total}",
        "tg_query_sequence_match_count": tg_matches,
        "citation_exact_matches": f"{citation_matches} / {total}",
        "citation_exact_match_count": citation_matches,
        "mean_citation_jaccard": round(mean(jaccards), 4) if jaccards else 0.0,
        "answer_exact_matches": f"{answer_matches} / {total}",
        "answer_exact_match_count": answer_matches,
        "diffs": diffs,
    }


def run_reproduce(
    submitted_answers: Path,
    questions_file: Path,
    *,
    qids_arg: str | None = None,
    sample: int | None = None,
    seed: int = 2028,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    submitted_rows = read_jsonl(submitted_answers)
    submitted_by_qid = {row["qid"]: row for row in submitted_rows}
    question_rows = read_jsonl(questions_file)
    selected = select_questions(
        question_rows,
        submitted_by_qid,
        qids_arg=qids_arg,
        sample=sample,
        seed=seed,
    )

    if out_dir is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        out_dir = ROOT / "outputs" / "reproduce" / f"reproduce-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    subset_questions_path = out_dir / "questions.jsonl"
    rerun_answers_path = out_dir / "rerun_answers.jsonl"
    write_jsonl(subset_questions_path, selected)

    meta = run_questions(Settings.load(), subset_questions_path, rerun_answers_path)
    rerun_rows = read_jsonl(rerun_answers_path)
    rerun_by_qid = {row["qid"]: row for row in rerun_rows}

    scorecard = compare_runs(submitted_by_qid, rerun_by_qid, selected)
    scorecard.update({
        "submitted_answers": str(submitted_answers.resolve()),
        "questions_file": str(questions_file.resolve()),
        "rerun_manifest": meta["metadata"],
        "rerun_answers": meta["archived_answers"],
        "rerun_elapsed_ms": meta["elapsed_ms"],
        "rerun_estimated_cost_usd": meta["estimated_cost_usd"],
    })
    scorecard_path = out_dir / "scorecard.json"
    scorecard_path.write_text(json.dumps(scorecard, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return scorecard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submitted_answers", type=Path, help="Submitted answers JSONL path")
    parser.add_argument("questions", type=Path, help="Questions JSONL path")
    parser.add_argument("--qids", type=str, default=None, help="Comma-separated list of QIDs to rerun")
    parser.add_argument("--sample", type=int, default=None, help="Sample N questions deterministically")
    parser.add_argument("--seed", type=int, default=2028, help="Deterministic sampling seed (default: 2028)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory for rerun artifacts and scorecard.json")
    args = parser.parse_args(argv)

    scorecard = run_reproduce(
        args.submitted_answers,
        args.questions,
        qids_arg=args.qids,
        sample=args.sample,
        seed=args.seed,
        out_dir=args.out_dir,
    )
    print(json.dumps(scorecard, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
