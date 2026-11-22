"""Validate the live natural-language acceptance run, source spans, and accounting."""

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from round2.config import ROOT
from validate_phase3 import jsonl


def validate(path: Path):
    run = json.loads(path.read_text(encoding="utf-8"))
    answers, log = jsonl(Path(run["archived_answers"])), jsonl(Path(run["request_log"]))
    cases = {a["qid"]: a for a in answers}
    assert set(cases) == {"direct", "list", "revision", "partial", "unsupported", "narrative", "cutoff", "negative"}
    assert len(answers) == run["questions"] == len(cases)
    assert run["state"] == "complete" and run["statuses"] == dict(Counter(a["status"] for a in answers))
    assert run["statuses"] == {"answered": 6, "partial": 1, "not_in_corpus": 1}
    direct = cases["direct"]
    assert direct["answer"] == 195 and direct["citations"] == ["Q1759650"]
    listed = cases["list"]
    assert len(listed["answer"]) == 5
    assert set(listed["answer"]) == {"Men's individual", "Women's individual", "Men's team", "Women's team", "Mixed team"}
    assert listed["citations"] == [f"Q11715662{i}" for i in range(4, 9)]
    revision = cases["revision"]
    assert revision["answer"] == {"name": "Sipho Asante-Mensah", "noc": "RSA"}
    assert {f"SYN-LA28-S{i}" for i in ("011", "016", "031")} <= set(revision["citations"])
    assert "superseded" in revision["explanation"] and "stale" in revision["explanation"]
    partial = cases["partial"]
    assert partial["status"] == "partial" and "SYN-LA28-S019" in partial["citations"]
    assert sorted(str(f["value"]) for f in partial["answer"]) == ["26:28.42", "None"]
    assert cases["unsupported"]["status"] == "not_in_corpus" and cases["unsupported"]["citations"] == []
    narrative = cases["narrative"]
    assert narrative["citations"] == ["SYN-LA28-076"] and "coastal fog" in narrative["answer"]
    early = cases["cutoff"]
    assert early["answer"] == {"provisional": {"name": "Aurélien Bouchardy"}}
    assert early["citations"] == ["SYN-LA28-S011"]
    assert cases["negative"]["answer"] is False and "SYN-LA28-S009" in cases["negative"]["citations"]
    assert all(cases[k]["status"] == "answered" for k in ("direct", "list", "revision", "narrative", "cutoff", "negative"))

    # The subject and qualifier for the resolution must come from the preceding graph reads.
    history, = [s for s in revision["trace"] if s.get("query") == "round2_claim_history"]
    assert history["rows"] > 1 and history["params"]["predicate_key"] == ""
    resolved, = [s for s in revision["trace"] if s["tool"] == "resolve_source_authority"]
    assert resolved["predicate"] in ("finishing_place", "medalists")
    assert any(s["tool"] == "identify_predicate" for s in revision["trace"][history["step"]:resolved["step"]-1])
    searches = [s["arguments"] for s in cases["unsupported"]["trace"]
                if s["tool"] == "select_tool" and s["tool_name"] == "search_passages"]
    assert len(searches) >= 2 and searches[0] != searches[-1]

    corpus = {r["doc_id"]: r["text"] for r in jsonl(ROOT / "hackathon-resources-round2/corpus.jsonl")}
    logged = []
    model_calls = 0
    for a in answers:
        assert set(a) == {"qid", "status", "answer", "explanation", "citations", "input_tokens",
                          "output_tokens", "latency_ms", "trace"}
        trace = a["trace"]
        assert [s["step"] for s in trace] == list(range(1, len(trace) + 1))
        assert all(type(s["ms"]) is int and s["ms"] >= 0 for s in trace)
        assert a["latency_ms"] >= sum(s["ms"] for s in trace)
        for key in ("input_tokens", "output_tokens"):
            assert a[key] == sum(s.get(key, 0) for s in trace) > 0
        model_calls += sum("input_tokens" in s for s in trace)
        facts = [s for s in trace if s["tool"] == "verified_fact"]
        assert facts and a["citations"] == sorted({d for f in facts for d in f["citations"]})
        assert all(d in corpus for d in a["citations"])
        for s in trace:
            if s["tool"] == "verified_quote":
                quote = corpus[s["doc_id"]][s["start_offset"]:s["end_offset"]]
                assert quote and (quote == a["answer"] or isinstance(a["answer"], list)
                                  and any(isinstance(f, dict) and f.get("value") == quote for f in a["answer"]))
            if s["tool"] == "verified_claim_quote":
                quote = corpus[s["doc_id"]][s["start_offset"]:s["end_offset"]]
                assert quote and quote in a["explanation"] and s["doc_id"] in a["citations"]
        graph = [s for s in trace if s["tigergraph"]]
        assert graph
        for s in graph:
            assert UUID(s["invocation_id"]).version == 4 and datetime.fromisoformat(s["timestamp"]).tzinfo == UTC
            assert type(s["rows"]) is int and s["rows"] >= 0 and isinstance(s["params"], dict)
        logged.extend({"qid": a["qid"], **s} for s in graph)
    assert logged == log and len({s["invocation_id"] for s in log}) == len(log) == run["graph_calls"]
    assert model_calls == run["model_calls"]
    for key in ("input_tokens", "output_tokens"):
        assert run[key] == sum(a[key] for a in answers)
    print(f"Validated {len(answers)} answers, all three statuses, {model_calls} model calls and {len(log)} graph calls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    validate(parser.parse_args().manifest)
