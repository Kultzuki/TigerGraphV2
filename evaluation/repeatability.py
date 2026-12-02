"""Repeatability of two answer files from the same code: status, citations, query sequence, answer.

Usage: python evaluation/repeatability.py FIRST.jsonl SECOND.jsonl
The TigerGraph sequence compares query names and parameters in order; vector parameters are
compared by their logged digest.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def read(path: Path) -> dict[str, dict]:
    return {row["qid"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if row}


def queries(row: dict) -> list[tuple[str, str]]:
    return [(s["query"], json.dumps(s["params"], sort_keys=True)) for s in row["trace"] if s.get("tigergraph")]


def main() -> int:
    first, second = read(Path(sys.argv[1])), read(Path(sys.argv[2]))
    qids = sorted(first.keys() & second.keys())
    same = {
        "status": sum(first[q]["status"] == second[q]["status"] for q in qids),
        "citations": sum(sorted(first[q]["citations"]) == sorted(second[q]["citations"]) for q in qids),
        "tigergraph_sequence": sum(queries(first[q]) == queries(second[q]) for q in qids),
        "answer_text": sum(first[q]["answer"] == second[q]["answer"] for q in qids),
    }
    print(json.dumps({"questions": len(qids), **{k: f"{v} / {len(qids)}" for k, v in same.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
