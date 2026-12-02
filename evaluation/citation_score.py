"""Citation precision and recall of answer files against the public gold documents.

Usage: python evaluation/citation_score.py GOLD.jsonl ANSWERS.jsonl [ANSWERS2.jsonl ...]
Questions whose gold status is not_in_corpus with no gold documents are skipped.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def read(path: Path) -> dict[str, dict]:
    return {row["qid"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if row}


def main() -> int:
    gold = read(Path(sys.argv[1]))
    for name in sys.argv[2:]:
        answers = read(Path(name))
        precision, recall, misses = [], [], []
        for qid, g in sorted(gold.items()):
            expected = set(g.get("gold_doc_ids") or ())
            got = set(answers.get(qid, {}).get("citations") or ())
            if not expected:
                continue
            recall.append(len(expected & got) / len(expected))
            if got:
                precision.append(len(expected & got) / len(got))
            if expected != got:
                misses.append(f"{qid}: missing {sorted(expected - got)} extra {sorted(got - expected)}")
        print(f"{name}\n  precision {sum(precision) / len(precision):.4f}  recall {sum(recall) / len(recall):.4f}"
              f"  exact {len(recall) - len(misses)}/{len(recall)}")
        for line in misses:
            print("   ", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
