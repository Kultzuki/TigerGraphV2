"""Validate the answers, evidence spans, and log from the live structured fixture run."""

import argparse
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from round2.config import ROOT
from round2.corpus import read_corpus


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def source_ids(row: dict) -> set[str]:
    return {ref["doc_id"] for ref in row["references"]}


def walk_refs(value: object) -> Iterator[dict]:
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "references":
                yield from item
            else:
                yield from walk_refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk_refs(item)


def check_evidence(path: Path, answers: list[dict]) -> None:
    corpus, _ = read_corpus(path)
    documents = {doc.id: doc for doc in corpus}
    fields = {field.id: (doc.id, field) for doc in corpus for box in doc.boxes for field in box.fields}
    passages = {passage.id: (doc.id, passage) for doc in corpus for passage in doc.passages()}
    for answer in answers:
        qid = answer["qid"]
        for row in answer["answer"]["rows"]:
            assert source_ids(row), (qid, row)
        for gap in answer["answer"]["coverage"]["gaps"]:
            assert source_ids(gap), (qid, gap)
        refs = list(walk_refs(answer["answer"]))
        assert answer["citations"] == sorted({ref["doc_id"] for ref in refs}), qid
        for ref in refs:
            doc_id = ref["doc_id"]
            text = documents[doc_id].text
            if "start_offset" in ref:
                start, end = ref["start_offset"], ref["end_offset"]
                assert 0 <= start <= end <= len(text) and text[start:end] == ref["text"], ref
                if "field_id" in ref:
                    owner, field = fields[ref["field_id"]]
                    assert (owner, field.start, field.end, field.key) == (doc_id, start, end, ref["field_key"]), ref
                if "passage_id" in ref:
                    owner, passage = passages[ref["passage_id"]]
                    assert owner == doc_id and passage.start <= start <= end <= passage.end, ref


def check_trace(answers: list[dict], log: list[dict]) -> None:
    expected = []
    for answer in answers:
        assert set(answer) == {"qid", "status", "answer", "explanation", "citations",
                               "input_tokens", "output_tokens", "latency_ms", "trace"}
        trace = answer["trace"]
        assert [step["step"] for step in trace] == list(range(1, len(trace) + 1)), answer["qid"]
        assert answer["input_tokens"] == answer["output_tokens"] == 0
        assert answer["latency_ms"] >= sum(step["ms"] for step in trace)
        assert all("error" not in step for step in trace)
        graph_steps = [step for step in trace if step["tigergraph"]]
        assert graph_steps, answer["qid"]
        for step in graph_steps:
            assert step["query"].startswith("round2_") and isinstance(step["params"], dict), step
            assert UUID(step["invocation_id"]).version == 4, step
            assert datetime.fromisoformat(step["timestamp"]).tzinfo == UTC, step
            assert type(step["rows"]) is int and step["rows"] >= 0, step
        expected.extend({"qid": answer["qid"], **step} for step in graph_steps)
    assert len({step["invocation_id"] for step in log}) == len(log) and log == expected


def check_cases(answers: list[dict]) -> None:
    expectations = {
        "phase3-events": ("answered", "event", 5, 5, 0),
        "phase3-medal-tie": ("answered", "event", 4, 2, 0),
        "phase3-event-counts": ("answered", "event", 5, 3, 0),
        "phase3-road-trend": ("answered", "event", 5, 5, 0),
        "phase3-keirin-gap": ("partial", "event", 3, 3, 2),
        "phase3-athlete-career": ("answered", "medal_award", 3, 3, 0),
        "phase3-film-path": ("answered", "film", 1, 1, 0),
        "phase3-film-budget": ("answered", "film", 1, 1, 0),
        "phase3-office-terms": ("partial", "office_term", 2, 2, 1),
        "phase3-team-award": ("answered", "event", 1, 1, 0),
        "phase3-empty": ("not_in_corpus", "event", 0, 0, 0),
        "phase3-crew": ("answered", "event", 1, 1, 0),
        "phase3-relay-athlete": ("answered", "medal_award", 1, 1, 0),
        "phase3-medley-trend": ("answered", "event", 2, 2, 0),
        "phase3-medley-trend-hyphen": ("answered", "event", 2, 2, 0),
        "phase3-relay-medal": ("answered", "event", 1, 1, 0),
        "phase3-producer": ("partial", "film", 1, 1, 1),
        "phase3-crew-trend": ("partial", "event", 2, 2, 1),
        "phase3-madison-athlete": ("answered", "medal_award", 1, 1, 0),
        "phase3-madison-roster": ("answered", "event", 1, 1, 0),
        "phase3-male-1988-boxing": ("answered", "event", 1, 1, 0),
        "phase3-mixed-470": ("answered", "event", 1, 1, 0),
        "phase3-cast": ("answered", "film", 1, 1, 0),
        "phase3-parliament": ("partial", "office_term", 3, 3, 1),
        "phase3-predecessors": ("answered", "office_term", 2, 2, 0),
        "phase3-incomplete-lookup": ("partial", "medal_award", 0, 0, 2),
    }
    assert [answer["qid"] for answer in answers] == list(expectations)
    values = {}
    for answer in answers:
        qid = answer["qid"]
        body = values[qid] = answer["answer"]
        scope = body["coverage"]
        actual = (answer["status"], scope["unit"], scope["matched"], scope["returned"], len(scope["gaps"]))
        assert actual == expectations[qid], (qid, actual)
        assert scope["matched"] == scope["scanned"] and scope["returned"] == len(body["rows"]), qid
        assert scope["scope"] and scope["basis"] and not scope["truncated"] and scope["next_offset"] is None, qid

    events = values["phase3-events"]["rows"]
    assert {(row["gender"], row["event_name"]): source_ids(row) for row in events} == {
        ("women", "individual"): {"Q117156624"}, ("women", "team"): {"Q117156625"},
        ("men", "individual"): {"Q117156626"}, ("men", "team"): {"Q117156627"},
        ("mixed", "team"): {"Q117156628"},
    }
    event_steps = [step for step in answers[0]["trace"] if step["tigergraph"]]
    size = event_steps[0]["params"]["page_size"]
    assert [(step["params"]["page_offset"], step["rows"]) for step in event_steps] == [
        (offset, min(size, 5 - offset)) for offset in range(0, 5, size)]

    medal = values["phase3-medal-tie"]
    assert [(row["noc_code"], row["count"], source_ids(row)) for row in medal["rows"]] == [
        ("AUS", 2, {"Q117156611", "Q117156612"}), ("JPN", 2, {"Q117156613", "Q117156614"}),
    ]
    peak = medal["summary"]["extrema"]
    assert peak["established"] and peak["maximum"]["value"] == 2 and peak["maximum"]["items"] == ["AUS", "JPN"]
    assert medal["summary"]["awards_counted"] == 4
    assert len({award for row in medal["rows"] for award in row["award_ids"]}) == 4
    groups = values["phase3-event-counts"]
    assert [(row["group"], row["count"]) for row in groups["rows"]] == [("men", 2), ("mixed", 1), ("women", 2)]
    assert groups["summary"]["extrema"]["maximum"]["items"] == ["men", "women"]

    trend = values["phase3-road-trend"]
    assert [(row["year"], row["value"], source_ids(row)) for row in trend["rows"]] == [
        (1996, 23, {"Q275887"}), (2000, 26, {"Q2526348"}), (2008, 29, {"Q727488"}),
        (2012, 30, {"Q916174"}), (2024, 27, {"Q117156494"}),
    ]
    extrema = trend["summary"]["series"][0]["extrema_by_unit"]["nation"]
    assert extrema["established"] and extrema["minimum"]["value"] == 23 and extrema["maximum"]["value"] == 30
    assert source_ids(extrema["maximum"]) == {"Q916174"}
    keirin = values["phase3-keirin-gap"]
    assert [(row["year"], row["value"]) for row in keirin["rows"]] == [(2012, 18), (2016, None), (2024, None)]
    assert {(gap["field"], gap["reason"], next(iter(source_ids(gap)))) for gap in keirin["coverage"]["gaps"]} == {
        ("competitors", "missing", "Q26263572"), ("competitors", "missing", "Q117156663"),
    }
    observed = keirin["summary"]["series"][0]["extrema_by_unit"]["competitors"]
    assert observed["maximum"]["value"] == 18 and not observed["established"]

    career = values["phase3-athlete-career"]
    assert [(row["year"], row["color"], source_ids(row)) for row in career["rows"]] == [
        (2004, "gold", {"Q2557677"}), (2008, "gold", {"Q847592"}), (2012, "bronze", {"Q1798873"}),
    ]
    assert all(row["references"][0]["text"] == "Yelena Isinbayeva" for row in career["rows"])
    assert career["summary"]["matched_events"] == 6
    assert career["summary"]["people"][0]["counts"] == {"gold": 2, "silver": 0, "bronze": 1}

    film = values["phase3-film-path"]["rows"][0]
    assert (film["id"], film["name"]) == ("Q843949", "Lagaan")
    link, = film["shared_credits"]
    assert (link["person_name"], link["anchor_role"], link["related_role"]) == (
        "Ashutosh Gowariker", "director", "director",
    )
    assert source_ids(link) == {"Q1759650", "Q843949"}
    film = values["phase3-film-budget"]["rows"][0]
    assert [credit["name"] for credit in film["credits"]] == ["Rajkumar Hirani"]
    budget = next(row for row in film["money"] if row["metric"] == "budget")
    assert (budget["currency"], budget["amount_min"], budget["amount_max"]) == ("INR", 100_000_000, 120_000_000)

    terms = values["phase3-office-terms"]
    assert [(row["slot"], row["office_name"], row["holder"]["name"]) for row in terms["rows"]] == [
        (2, "Prime Minister of Russia", "Vladimir Putin"), (3, "Prime Minister of Russia", "Vladimir Putin"),
    ]
    earlier = terms["rows"][1]
    assert earlier["office_basis"] == "inherited"
    assert [person["name"] for person in earlier["predecessors"]] == ["Sergei Stepashin"]
    assert [person["name"] for person in earlier["successors"]] == ["Mikhail Kasyanov"]
    assert source_ids(earlier["successors"][0]) == {"Q7747"}
    assert terms["coverage"]["gaps"][0]["reason"] == "unresolved_person"

    team, = values["phase3-team-award"]["rows"]
    assert (team["award_kind"], team["noc_code"], team["color"]) == ("team", "HUN", "gold")
    claim, = team["claims"]
    assert {recipient["name"] for recipient in claim["recipients"]} == {"Rudolf Dombi", "Roland Kökény"}
    assert all(source_ids(recipient) == {"Q303623"} for recipient in claim["recipients"])
    check_regressions(values)


def check_regressions(values: dict) -> None:
    def rows(case):
        return values["phase3-" + case]["rows"]

    for case, names in (
        ("crew", ["Lennart van Lierop", "Finn Florijn", "Tone Wieten", "Koen Metsemakers"]),
        ("relay-medal", ["Alexandra Burghardt", "Lisa Mayer", "Gina Lückenkemper", "Rebekka Haase", "Sophia Junk"]),
        ("madison-roster", ["Chiara Consonni", "Vittoria Guazzini"]),
    ):
        award, = rows(case)
        assert award["award_kind"] == "team"
        claim, = award["claims"]
        assert claim["roster_state"] == "parsed"
        assert [r["name"] for r in claim["recipients"]] == names
    for case, name, color in (("relay-athlete", "Sophia Junk", "bronze"),
                              ("madison-athlete", "Chiara Consonni", "gold")):
        award, = rows(case)
        assert award["color"] == color and [r["name"] for r in award["recipients"]] == [name]

    trend = rows("medley-trend")
    assert trend == rows("medley-trend-hyphen")
    assert len({r["series_id"] for r in trend}) == 1
    assert [(r["year"], r["value"], source_ids(r)) for r in trend] == [
        (2004, 16, {"Q3879579"}), (2024, 16, {"Q117156582"})]
    earlier, later = rows("crew-trend")
    assert (earlier["year"], earlier["value"], earlier["unit"]) == (2020, 40, "competitors")
    assert any("passage_id" in ref and "40 rowers" in ref["text"] for ref in earlier["references"])
    observation, = later["observations"]
    assert (later["year"], later["state"], observation["value"]) == (2024, "unknown_unit", 9)
    bound = values["phase3-crew-trend"]["summary"]["series"][0]["extrema_by_unit"]["competitors"]
    assert not bound["established"]

    for case, gender, doc in (("male-1988-boxing", "men", "Q10572462"), ("mixed-470", "mixed", "Q117156660")):
        event, = rows(case)
        assert event["gender"] == gender and source_ids(event) == {doc}
    cast = [c["name"] for c in rows("cast")[0]["credits"]]
    assert "Clifton Collins, Jr." in cast and "Jr." not in cast and "Clifton Collins" not in cast
    producer, = rows("producer")[0]["credits"]
    assert producer["state"] == "unresolved" and producer["person_id"] is None
    assert [r["slot"] for r in rows("parliament")] == [5, 4, 3]
    term = next(r for r in rows("predecessors") if r["slot"] == 3)
    assert {p["name"] for p in term["predecessors"]} == {"David Pryor", "Joe Purcell"}
    assert {p["name"]: p["qualifier"] for p in term["predecessors"]} == {"David Pryor": None, "Joe Purcell": "acting"}
    assert "Joe Purcell (acting)" in term["predecessor_raw"]
    gaps = values["phase3-incomplete-lookup"]["coverage"]["gaps"]
    assert all(gap["reason"] == "unresolved_roster" and source_ids(gap) == {"Q963453"} for gap in gaps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="JSON manifest printed by run.sh --structured")
    parser.add_argument("--corpus", type=Path, default=ROOT / "hackathon-resources-round2/corpus.jsonl")
    args = parser.parse_args()
    run = json.loads(args.run.read_text())
    answers, log = jsonl(Path(run["answers"])), jsonl(Path(run["request_log"]))
    assert len(answers) == run["questions"]
    check_cases(answers)
    check_evidence(args.corpus, answers)
    check_trace(answers, log)
    print(f"Validated {len(answers)} live answers, their corpus evidence spans, and {len(log)} TigerGraph invocations.")


if __name__ == "__main__":
    main()
