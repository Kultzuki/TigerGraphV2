"""Phase 3 live validation: V3 native tool-calling ReAct agent on Round2V3."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from round2.config import ROOT, Settings
from round2.model import ModelSettings
from round2.runner import run_questions

if str(ROOT / "evaluation") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation"))
from public_eval import read_jsonl, validate_run

LIVE_QUESTIONS = [
    {"qid": "p3-direct-film", "question": "What runtime in minutes does the corpus give for the film Swades?"},
    {"qid": "p3-list-events", "question": "List every archery event at the 2024 Summer Olympics."},
    {"qid": "p3-medal-counts", "question": "Which nation won the most wrestling gold medals at the 2024 Summer Olympics, and how many?"},
    {"qid": "p3-multihop-office", "question": "Who preceded Matt Blunt as governor of Missouri, and who had preceded that person?"},
    {"qid": "p3-claim-revision", "question": "Who officially placed third in the LA 2028 men's 100 metres after the jury reviewed the provisional scoreboard?"},
    {"qid": "p3-claim-cutoff", "question": "From records published by 21:09 PDT on 23 July 2028, who was provisionally shown in third place in the LA men's 100 metres final?"},
    {"qid": "p3-claim-partial", "question": "For Caleb Tolliver in the LA 2028 men's 10,000 metres, give his certified finish time and his certified 9,000 m split."},
    {"qid": "p3-hipporag-why", "question": "Noah Lyles and Kishane Thompson both recorded 9.79 in the 2024 men's 100 metres final. Why did Lyles get the gold?"},
    {"qid": "p3-table-inspector", "question": "In the 2024 Summer Olympics men's 400 metres Round 1 heats, how many athletes actually started (excluding DNS)?"},
    {"qid": "p3-not-in-corpus", "question": "What was the serial number of the camera used to film the opening scene of Swades?"},
]


def run_live() -> dict:
    settings = Settings.load()
    if settings.graph != "Round2V3":
        raise SystemExit(f"Refusing to run live Phase 3 validation on non-Round2V3 graph: {settings.graph}")
    model_cfg = ModelSettings.load()

    out_dir = ROOT / "outputs/phase3-validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    q_path = out_dir / "questions.jsonl"
    a_path = out_dir / "answers.jsonl"
    q_path.write_text("".join(json.dumps(q) + "\n" for q in LIVE_QUESTIONS), encoding="utf-8")

    meta = run_questions(settings, q_path, a_path)
    manifest_path = Path(meta["metadata"])
    corpus = {row["doc_id"]: row["text"] for row in read_jsonl(ROOT / "hackathon-resources-round2/corpus.jsonl")}
    _, rows, failure, manifest = validate_run(manifest_path, corpus)
    assert failure is None
    assert len(rows) == 10

    by_qid = {r["qid"]: r for r in rows}

    def text_blob(ans: dict) -> str:
        return json.dumps(ans["answer"], ensure_ascii=False) + " " + ans["explanation"]

    # 1. Direct film
    a1 = by_qid["p3-direct-film"]
    assert a1["status"] == "answered"
    assert "195" in text_blob(a1)
    assert "Q1759650" in a1["citations"]

    # 2. List events
    a2 = by_qid["p3-list-events"]
    assert a2["status"] == "answered"
    for d in ("Q117156624", "Q117156625", "Q117156626", "Q117156627", "Q117156628"):
        assert d in a2["citations"], f"p3-list-events missing {d}: {a2['citations']}"

    # 3. Medal counts
    a3 = by_qid["p3-medal-counts"]
    assert a3["status"] == "answered"
    assert ("JPN" in text_blob(a3) or "Japan" in text_blob(a3)) and "8" in text_blob(a3)

    # 4. Multi-hop office succession
    a4 = by_qid["p3-multihop-office"]
    assert a4["status"] == "answered"
    assert "Bob Holden" in text_blob(a4) and "Roger B. Wilson" in text_blob(a4)
    assert "Q714950" in a4["citations"] and "Q881141" in a4["citations"]

    # 5. Claim revision
    a5 = by_qid["p3-claim-revision"]
    assert a5["status"] == "answered"
    assert "Sipho Asante-Mensah" in text_blob(a5)
    assert "SYN-LA28-S031" in a5["citations"]

    # 6. Claim cutoff
    a6 = by_qid["p3-claim-cutoff"]
    assert a6["status"] == "answered"
    assert "Bouchardy" in text_blob(a6)
    assert "SYN-LA28-S011" in a6["citations"]

    # 7. Claim partial
    a7 = by_qid["p3-claim-partial"]
    assert a7["status"] == "partial"
    assert "26:28.42" in text_blob(a7)
    assert "SYN-LA28-S019" in a7["citations"]

    # 8. HippoRAG why
    a8 = by_qid["p3-hipporag-why"]
    assert a8["status"] == "answered"
    assert "Q116495917" in a8["citations"]
    assert any(w in text_blob(a8).lower() for w in ("9.784", "9.789", "five", "5 millisecond", "0.005"))

    # 9. Table Inspector
    a9 = by_qid["p3-table-inspector"]
    assert a9["status"] == "answered"
    assert "45" in text_blob(a9)
    assert "Q116495941" in a9["citations"]

    # 10. Not in corpus
    a10 = by_qid["p3-not-in-corpus"]
    assert a10["status"] == "not_in_corpus"
    assert a10["citations"] == []

    # Check bounds and compact query_vec logs
    for r in rows:
        turns = [s for s in r["trace"] if s["tool"].startswith("agent_turn_")]
        assert 1 <= len(turns) <= model_cfg.max_agent_turns
        assert any(s["tigergraph"] for s in r["trace"])

    log_lines = Path(manifest["request_log"]).read_text(encoding="utf-8").splitlines()
    for line in log_lines:
        rec = json.loads(line)
        qvec = rec.get("params", {}).get("query_vec")
        if qvec is not None:
            assert isinstance(qvec, dict) and "dim" in qvec and "sha256" in qvec

    report = {
        "graph": settings.graph,
        "model": manifest["model"],
        "agent": manifest["agent"],
        "questions": manifest["questions"],
        "statuses": manifest["statuses"],
        "input_tokens": manifest["input_tokens"],
        "output_tokens": manifest["output_tokens"],
        "model_calls": manifest["model_calls"],
        "graph_calls": manifest["graph_calls"],
        "elapsed_ms": manifest["elapsed_ms"],
        "per_question": [
            {
                "qid": r["qid"],
                "status": r["status"],
                "answer": r["answer"],
                "citations": r["citations"],
                "input_tokens": r["input_tokens"],
                "output_tokens": r["output_tokens"],
                "latency_ms": r["latency_ms"],
            }
            for r in rows
        ],
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved live Phase 3 validation report to {report_path}")
    print("All 10 live Phase 3 ReAct assertions PASSED!")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    run_live()


if __name__ == "__main__":
    main()
