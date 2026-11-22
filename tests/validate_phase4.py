"""Check live passage retrieval, claims, time scopes and the shared trace log."""

import argparse
import json
from pathlib import Path

from round2.config import ROOT
from validate_phase3 import check_evidence, check_trace, jsonl


def check_cases(answers: list[dict]) -> str:
    cases = {answer["qid"].removeprefix("phase4-"): answer for answer in answers}

    def rows(case):
        return cases[case]["answer"]["rows"]

    def check(case, state, value, sources, reason="best_supported_value"):
        answer = cases[case]
        resolved = answer["answer"]["summary"]["resolution"]
        assert (resolved["state"], resolved["value"], resolved["reason"]) == (state, value, reason), answer
        assert answer["status"] == ("not_in_corpus" if state == "unresolved" else "answered"), answer
        assert {row["doc_id"] for row in rows(case) if row["claim_id"] in resolved["evidence_claim_ids"]} == set(sources), answer

    passage, = rows("narrative")
    assert passage == rows("passage-readback")[0] and passage["section"] == "body"
    assert cases["narrative"]["citations"] == ["SYN-LA28-076"]
    search_step, fetch_step = cases["narrative"]["trace"][1:3]
    assert search_step["tool"] == "search_passage_index" and not search_step["tigergraph"]
    assert fetch_step["query"] == "round2_passages_by_id" and fetch_step["rows"] == 1
    assert fetch_step["params"]["passage_ids"] == [[passage["passage_id"]]]
    narrative, = [line for line in passage["text"].splitlines() if "coastal fog" in line]
    assert narrative == "The opening round was delayed by ninety minutes because coastal fog reduced visibility below the minimum required."

    check("revised-result", "resolved", {"name": "Sipho Asante-Mensah", "noc": "RSA"}, ["SYN-LA28-S031"])
    revision = {row["doc_id"]: row for row in rows("revised-result")}
    provisional, late, official = [revision[f"SYN-LA28-S{n:03}"] for n in (11, 16, 31)]
    assert (provisional["disposition"], late["disposition"], official["disposition"]) == ("superseded", "stale", "support")
    assert late["observed_at"] == provisional["observed_at"] == "2028-07-24T04:07:00+00:00"
    assert official["effective_from"] == "2028-07-24T05:15:00+00:00" < late["published_at"]
    assert any(link["relation"] == "supersedes" and link["related_id"] == provisional["claim_id"] for link in official["links"])
    assert any(link["relation"] == "based_on" and link["related_id"] == provisional["claim_id"] for link in late["links"])
    first = {"name": "Aurélien Bouchardy"}
    check("known-provisional", "provisional", first, ["SYN-LA28-S011"])
    assert cases["known-provisional"]["citations"] == ["SYN-LA28-S011"]
    check("known-before-publication", "unresolved", None, [], "no_claims")
    assert rows("known-before-publication") == []
    check("valid-before-publication", "provisional", first, ["SYN-LA28-S011"])

    check("unresolved-split", "unresolved", None, ["SYN-LA28-S019"], "value_unavailable")
    timing = {row["doc_id"]: row for row in rows("unresolved-split")}
    assert timing["SYN-LA28-S008"]["value"] is None and timing["SYN-LA28-S018"]["value"] == "23:43.10"
    assert timing["SYN-LA28-S018"]["disposition"] == "context_only"
    assert "no 9,000 m split can be certified" in timing["SYN-LA28-S019"]["references"][0]["text"]
    check("unresolved-pause", "unresolved", None, ["SYN-LA28-S028"], "value_unavailable")
    assert {r["value"] for r in rows("unresolved-pause")} == {11, 14, None}

    check("clock-valid-at", "resolved", "2028-07-16T01:32:00+00:00", ["SYN-LA28-S002"])
    check("clock-known-by", "unresolved", None, [], "no_claims")
    check("entries", "resolved", 42, ["SYN-LA28-S039"])
    check("starters", "resolved", 40, ["SYN-LA28-S004"])
    check("stale-ticket", "resolved", "2028-07-30T16:00:00+00:00", ["SYN-LA28-S034"])
    assert {row["doc_id"]: row["disposition"] for row in rows("stale-ticket")} == {
        "SYN-LA28-S029": "superseded", "SYN-LA28-S034": "support", "SYN-LA28-S036": "stale",
    }
    check("transfer-before-effective", "resolved", "DEN", ["SYN-LA28-S032"])
    check("transfer-in-effect", "resolved", "NOR", ["SYN-LA28-S032"])
    assert len(rows("document-history")) == 7 and cases["document-history"]["citations"] == ["SYN-LA28-S035"]
    return narrative


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="JSON manifest printed by run.sh --structured")
    parser.add_argument("--corpus", type=Path, default=ROOT / "hackathon-resources-round2/corpus.jsonl")
    args = parser.parse_args()
    run = json.loads(args.run.read_text(encoding="utf-8"))
    answers, log = jsonl(Path(run["answers"])), jsonl(Path(run["request_log"]))
    assert len(answers) == run["questions"] == 16
    narrative = check_cases(answers)
    # A cutoff can legitimately hide every source. Check those evidence-free responses separately.
    empty = [answer for answer in answers if not answer["answer"]["rows"]]
    for answer in empty:
        assert answer["citations"] == []
        assert answer["answer"]["coverage"]["gaps"][0]["references"] == []
    check_evidence(args.corpus, [answer for answer in answers if answer["answer"]["rows"]])
    check_trace(answers, log)
    print(f"Narrative answer from the original TigerGraph passage: {narrative}")
    print(f"Validated {len(answers)} live answers, their corpus evidence spans, and {len(log)} TigerGraph invocations.")


if __name__ == "__main__":
    main()
