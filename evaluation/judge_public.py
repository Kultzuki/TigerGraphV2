"""Re-runnable fact-level accuracy for the public set (an evaluator, outside the runtime package).

Usage:
  uv run --locked python evaluation/judge_public.py GOLD.jsonl ANSWERS.jsonl [--out score.json]
      [--cache evaluation/.judge_cache.jsonl | --no-cache]

Method (the `accuracy_method` written to metrics.json):
- not_in_corpus gold: 1 when the system also replied not_in_corpus, else 0.
- answerable gold: 0 when the system replied not_in_corpus. Otherwise an LLM judge (temperature 0)
  splits the published answer into atomic facts, marks each one present or absent in the system
  answer, and counts wrong extra items the system added.
  The judge is independent of the run's model: ROUND2_JUDGE_* settings (evaluation/judge_settings.py).
  Score = F1 of fact recall (present / gold facts) and precision (present / (present + extras)).
- accuracy_pct is the mean score over all questions. Status accuracy is reported separately.

The judge sees only the published answer, its note and the system's answer line, never the corpus.
Verdicts are cached by (judge model, prompt version, gold row, answer status, answer and explanation),
so unchanged answers are not re-judged; --no-cache bypasses the cache.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from round2.model import BuildModelClient  # noqa: E402

if str(ROOT / "evaluation") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation"))
from judge_settings import (DEFAULT_CACHE, JudgeCache, cache_key, judge_model_settings,  # noqa: E402
                            judge_usage, prompt_version)

METHOD = (
    "Fact-level F1 against the published answers: not_in_corpus questions score on status; a "
    "not_in_corpus reply to an answerable question scores 0; otherwise an independent LLM judge "
    "(ROUND2_JUDGE_MODEL, temperature 0) splits the published answer into atomic facts, marks each "
    "present or absent in the system answer and counts wrong extra items, and the question scores the F1 of fact "
    "recall and precision. Mean over the 50 public questions (evaluation/judge_public.py)."
)

INSTRUCTIONS = """You grade one answer from a question-answering system against the published answer.
Split the PUBLISHED answer (and its note, when it states required facts) into atomic facts: each
list item, each name, number, date, venue, year or causal reason is one fact. A list row such as
{athlete, event, years} is one fact that needs all its values. For each fact decide whether the
SYSTEM answer states it (same meaning; wording, formatting, ordering, units and equivalent date or
time formats do not matter; a number must match). Then count extra_wrong:
- statements that contradict the published answer or its note (a different winner, count, year,
  venue, reason or status of a source);
- when the question asks for a list or set (every event, all medals, which athletes), members the
  system lists that the published list does not contain.
Do NOT count correct supporting context that answers nothing extra: other medalists or scores
around a winner, dates, venues, explanations of why sources differ, citations and caveats. Be
strict on names and numbers, lenient on wording."""

SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"fact": {"type": "string"}, "present": {"type": "boolean"}},
                "required": ["fact", "present"],
                "additionalProperties": False,
            },
        },
        "extra_wrong": {"type": "integer"},
        "extra_items": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["facts", "extra_wrong", "extra_items"],
    "additionalProperties": False,
}


PROMPT_VERSION = prompt_version(INSTRUCTIONS, SCHEMA, METHOD)


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check(value: dict) -> dict:
    if not value["facts"] or value["extra_wrong"] < 0:
        raise ValueError("List at least one published fact and a non-negative extra count.")
    return value


def grade(client: BuildModelClient, gold: dict, answer: dict | None, cache: JudgeCache | None = None) -> dict:
    # Public rows carry `status`/`answer`; dev fixture rows carry `expected_status`/`expected_facts`.
    gold_status = gold.get("status") or gold.get("expected_status")
    status = answer["status"] if answer else None
    row = {"qid": gold["qid"], "gold_status": gold_status, "status": status,
           "status_ok": status == gold_status}
    if gold_status == "not_in_corpus":
        return {**row, "score": float(status == "not_in_corpus"), "method": "status"}
    if answer is None or status == "not_in_corpus":
        return {**row, "score": 0.0, "method": "abstained"}
    published = gold["answer"] if "answer" in gold else {"facts": gold.get("expected_facts") or []}
    data = {
        "question": gold["question"],
        "published_answer": published,
        "published_note": gold.get("note") or "",
        "system_answer": answer["answer"],
        "system_explanation": answer["explanation"],
    }
    cache = cache if cache is not None else JudgeCache(None, enabled=False)
    key = cache_key(judge_model=client.model_name, prompt_version=PROMPT_VERSION, gold=gold,
                    status=status, answer=answer["answer"], explanation=answer["explanation"])
    verdict = cache.ask(client, key, "grade_answer", INSTRUCTIONS, data, SCHEMA, check)
    present = sum(f["present"] for f in verdict["facts"])
    recall = present / len(verdict["facts"])
    precision = present / (present + verdict["extra_wrong"]) if present + verdict["extra_wrong"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {**row, "score": round(f1, 4), "method": "judge", "recall": round(recall, 4),
            "precision": round(precision, 4), "facts": verdict["facts"],
            "extra_wrong": verdict["extra_wrong"], "extra_items": verdict["extra_items"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gold", type=Path)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE,
                        help="Append-only verdict cache (default: evaluation/.judge_cache.jsonl).")
    parser.add_argument("--no-cache", action="store_true", help="Neither read nor write the verdict cache.")
    args = parser.parse_args()
    gold = read(args.gold)
    answers = {row["qid"]: row for row in read(args.answers)}
    client = BuildModelClient(judge_model_settings())
    cache = JudgeCache(args.cache, enabled=not args.no_cache)
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(lambda g: grade(client, g, answers.get(g["qid"]), cache), gold))
    result = {
        "questions": len(rows),
        "accuracy_pct": round(100 * mean(r["score"] for r in rows), 2),
        "status_correct": sum(r["status_ok"] for r in rows),
        "fully_correct": sum(r["score"] == 1.0 for r in rows),
        "judge_model": client.model_name,
        "accuracy_method": METHOD,
        "judge_usage": judge_usage(client, cache),
        "rows": rows,
    }
    text = json.dumps(result, indent=1, ensure_ascii=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
    for r in rows:
        if r["score"] < 1:
            missing = [f["fact"] for f in r.get("facts", ()) if not f["present"]]
            print(f"  {r['qid']} {r['score']:.2f} status {r['status']}/{r['gold_status']} "
                  f"missing {missing} extra {r.get('extra_items', [])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
