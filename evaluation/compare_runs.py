"""Compare two answer files question by question: status vs gold, tokens, turns, answer drift.

Usage: python evaluation/compare_runs.py BASE.jsonl NEW.jsonl [GOLD.jsonl]
Prints one line per question that changed, then totals. Reads only answer files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def read(path: Path) -> dict[str, dict]:
    return {row["qid"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if row}


def turns(row: dict) -> int:
    return sum(1 for step in row["trace"] if "input_tokens" in step)


def graph_queries(row: dict) -> list[str]:
    return [step["query"] for step in row["trace"] if step.get("tigergraph")]


def main() -> int:
    base, new = read(Path(sys.argv[1])), read(Path(sys.argv[2]))
    gold = read(Path(sys.argv[3])) if len(sys.argv) > 3 else {}
    totals = {"base_tokens": 0, "new_tokens": 0, "base_turns": 0, "new_turns": 0,
              "base_status_ok": 0, "new_status_ok": 0, "same_answer": 0, "same_citations": 0}
    for qid in sorted(base.keys() & new.keys()):
        b, n = base[qid], new[qid]
        bt, nt = b["input_tokens"] + b["output_tokens"], n["input_tokens"] + n["output_tokens"]
        totals["base_tokens"] += bt
        totals["new_tokens"] += nt
        totals["base_turns"] += turns(b)
        totals["new_turns"] += turns(n)
        same_answer = b["answer"] == n["answer"]
        same_cites = sorted(b["citations"]) == sorted(n["citations"])
        totals["same_answer"] += same_answer
        totals["same_citations"] += same_cites
        g = gold.get(qid, {}).get("status")
        totals["base_status_ok"] += b["status"] == g
        totals["new_status_ok"] += n["status"] == g
        flags = []
        if b["status"] != n["status"]:
            flags.append(f"status {b['status']}->{n['status']} (gold {g})")
        if not same_cites:
            flags.append(f"cites -{sorted(set(b['citations']) - set(n['citations']))} "
                         f"+{sorted(set(n['citations']) - set(b['citations']))}")
        if abs(nt - bt) > 2000 or flags:
            print(f"{qid} tokens {bt}->{nt} turns {turns(b)}->{turns(n)} {'; '.join(flags)}")
    print(json.dumps(totals, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
