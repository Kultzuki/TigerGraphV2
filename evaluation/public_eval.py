"""Prepare, validate, and score public runs without importing the answer system."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta
from math import ceil
from pathlib import Path
from statistics import mean
from uuid import UUID


ANSWER_FIELDS = {"qid", "status", "answer", "explanation", "citations", "input_tokens",
                 "output_tokens", "latency_ms", "trace"}
STATUSES = {"answered", "partial", "not_in_corpus"}
ERRORS = {"ingestion", "entity_resolution", "scope", "retrieval", "authority",
          "verification", "formatting", "execution"}
TOKEN_FIELDS = ("input_tokens", "output_tokens")

# The distributed prose keys omit individual fact labels. Keep their
# adjudication rubrics here with the evaluator, outside the runtime package.
PROSE_FACTS = {
    "r2-pub-020": ["winner originally finished first", "disqualified for non-compliant shoes",
                   "post-event timing of the ruling", "reallocated gold", "reallocated silver",
                   "reallocated bronze"],
    "r2-pub-021": ["unsafe winds above 40 km/h", "first-day suspension lasted two hours"],
    "r2-pub-022": ["Romankov's absence followed the Soviet boycott"],
    "r2-pub-023": ["Lyles's unrounded time", "Thompson's unrounded time", "five-millisecond difference"],
    "r2-pub-024": ["six finalists had top-25 marks", "0.11-second spread in the field's best times",
                   "all eight ran sub-10 in the semifinals"],
    "r2-pub-039": ["athlete on the screen", "provisional status"],
    "r2-pub-040": ["official medalist and delegation", "effective date, time and timezone"],
    "r2-pub-041": ["the blog did not supersede the result", "blog repeated the provisional screen",
                   "signed jury decision and official result"],
    "r2-pub-043": ["directory did not establish the venue", "directory reused the superseded draft",
                   "signed assignment and actual venue"],
    "r2-pub-044": ["final venue at the cutoff", "July 1 signed allocation"],
    "r2-pub-047": ["42 refers to registered slots", "40 refers to confirmed starters",
                   "certificate and event article establish the distinction"],
    "r2-pub-050": ["no log entry does not prove no pause occurred", "occurrence remains unconfirmed",
                   "witness estimates remain unverified"],
}
# A named slot is a fact, even when several requested slots appear in a list.
ORDERED_SLOTS = {"r2-pub-018", "r2-pub-019"}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_gold(path):
    rows = read_jsonl(path)
    require(len(rows) == len({r["qid"] for r in rows}) == 50, "Expected 50 unique public questions.")
    require(all(r["status"] in STATUSES and isinstance(r["gold_doc_ids"], list) for r in rows),
            "Invalid public gold schema.")
    return rows


def prepare(gold, destination, selected=()):
    rows = read_gold(gold)
    require(set(selected) <= {r["qid"] for r in rows}, "Unknown public question ID.")
    write_jsonl(destination, ({k: r[k] for k in ("qid", "question")} for r in rows
                              if not selected or r["qid"] in selected))


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)


def check_trace(trace, qid, corpus, *, completed):
    graph = []
    totals = dict.fromkeys(TOKEN_FIELDS, 0)
    model = 0
    require(isinstance(trace, list) and trace, f"{qid}: missing trace.")
    for number, step in enumerate(trace, 1):
        require(step["step"] == number and type(step["tigergraph"]) is bool and step["tool"]
                and type(step["ms"]) is int and step["ms"] >= 0, f"{qid}: invalid step {number}.")
        if step["tigergraph"]:
            stamp = datetime.fromisoformat(step["timestamp"])
            require(UUID(step["invocation_id"]).version == 4 and stamp.utcoffset() == timedelta(0),
                    f"{qid}: invalid graph invocation identity.")
            require(step["query"] and isinstance(step["params"], dict)
                    and type(step["rows"]) is int and step["rows"] >= 0, f"{qid}: invalid graph step.")
            require(not completed or "error" not in step, f"{qid}: completed answer has a failed graph step.")
            graph.append({"qid": qid, **step})
        if any(key in step for key in TOKEN_FIELDS):
            model += 1
            for key in TOKEN_FIELDS:
                require(type(step[key]) is int and step[key] >= 0, f"{qid}: invalid token counts.")
                totals[key] += step[key]
        if step["tool"] in {"verified_quote", "verified_claim_quote"}:
            doc, start, end = (step[k] for k in ("doc_id", "start_offset", "end_offset"))
            require(doc in corpus and 0 <= start < end <= len(corpus[doc]), f"{qid}: invalid quote span.")
        require(set(step.get("evidence_doc_ids", [])) <= corpus.keys(), f"{qid}: unknown retrieved source.")
    return graph, totals, model


def validate_run(path, corpus, *, allow_failed=False):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    complete = manifest["state"] == "complete"
    require(complete or allow_failed and manifest["state"] == "failed", f"{path}: run did not complete.")
    inputs = read_jsonl(manifest["questions_file"])
    archived = Path(manifest["archived_answers"])
    rows = read_jsonl(archived) if complete else []
    require(complete or len(inputs) == 1 and manifest["failed_line"] == 1, f"{path}: invalid diagnostic slice.")
    require(len(rows) == manifest["questions"] and (not complete or len(rows) == len(inputs)),
            f"{path}: answer count mismatch.")
    graph, tokens, model_calls = [], Counter(), 0
    for question, row in zip(inputs, rows):
        qid = question["qid"]
        require(set(row) == ANSWER_FIELDS and row["qid"] == qid and row["status"] in STATUSES,
                f"{qid}: answer schema, status or order differs.")
        require(row["answer"] is not None and isinstance(row["explanation"], str) and row["explanation"].strip(),
                f"{qid}: missing answer or explanation.")
        citations = row["citations"]
        require(isinstance(citations, list) and all(isinstance(d, str) and d in corpus for d in citations)
                and len(set(citations)) == len(citations), f"{qid}: invalid citations.")
        trace = row["trace"]
        events, amounts, calls = check_trace(trace, qid, corpus, completed=True)
        answer_text = set(strings(row["answer"]))
        for step in trace:
            if step["tool"] == "verified_quote":
                quote = corpus[step["doc_id"]][step["start_offset"]:step["end_offset"]]
                require(quote in answer_text and step["doc_id"] in citations,
                        f"{qid}: verified quote is missing from the answer or its citations.")
            if step["tool"] == "verified_claim_quote":
                quote = corpus[step["doc_id"]][step["start_offset"]:step["end_offset"]]
                require(quote in row["explanation"] and step["doc_id"] in citations,
                        f"{qid}: verified claim quote is missing from the explanation or its citations.")
        require(events and calls, f"{qid}: no installed graph or model call.")
        require(type(row["latency_ms"]) is int and row["latency_ms"] >= sum(s["ms"] for s in trace),
                f"{qid}: inconsistent timing.")
        facts = [s for s in trace if s["tool"] == "verified_fact"]
        # A fact's rendered qualifiers carry their own documents (verified_fact.qualifiers[].citations).
        fact_docs = {d for f in facts for d in f["citations"]}
        fact_docs |= {d for f in facts for q in f.get("qualifiers") or () for d in q.get("citations") or ()}
        require(facts and set(citations) == fact_docs,
                f"{qid}: citations do not match verified facts.")
        for key in TOKEN_FIELDS:
            require(type(row[key]) is int and row[key] == amounts[key], f"{qid}: token sum mismatch.")
        graph.extend(events)
        tokens.update(amounts)
        model_calls += calls
    require(dict(Counter(r["status"] for r in rows)) == manifest["statuses"], f"{path}: status counts differ.")
    require(all(manifest[key] == tokens[key] for key in TOKEN_FIELDS)
            and manifest["model_calls"] == model_calls and manifest["graph_calls"] == len(graph),
            f"{path}: manifest totals differ.")
    require(type(manifest["elapsed_ms"]) is int and manifest["elapsed_ms"] >= sum(r["latency_ms"] for r in rows),
            f"{path}: run elapsed time is too short.")
    if complete:
        require(read_jsonl(manifest["answers"]) == rows, f"{path}: published and archived answers differ.")
        failure = None
    else:
        failure, = read_jsonl(path.parent / "failure.jsonl")
        qid = inputs[0]["qid"]
        require(failure["qid"] == qid, f"{path}: failure belongs to another question.")
        graph, _, _ = check_trace(failure["trace"], qid, corpus, completed=False)
    log = read_jsonl(manifest["request_log"])
    require(graph == log and len({s["invocation_id"] for s in log}) == len(log),
            f"{path}: requests do not reconcile with the trace.")
    return inputs, rows, failure, manifest


def load_run(path, corpus):
    paths = [path] if path.is_file() else sorted(path.glob("*/answers-run-*/run.json"))
    require(paths, f"{path}: no run manifests.")
    questions, answers, failures, metadata = {}, {}, {}, []
    for manifest in paths:
        inputs, rows, failure, run = validate_run(manifest, corpus, allow_failed=path.is_dir())
        for row in inputs:
            require(row["qid"] not in questions, f"{row['qid']}: duplicate input.")
            questions[row["qid"]] = row["question"]
        answers.update((r["qid"], r) for r in rows)
        if failure:
            failures[failure["qid"]] = failure
        metadata.append(run)
    return questions, answers, failures, metadata


def rubric(row):
    """Return fact units with optional membership in an exhaustive list."""
    answer = row["answer"]
    if answer is None:
        return []
    if row["qid"] in PROSE_FACTS:
        return [(label, None) for label in PROSE_FACTS[row["qid"]]]
    if not isinstance(answer, (list, dict)):
        return [(answer, None)]
    if isinstance(answer, list):
        return [({"position": i, "value": item} if row["qid"] in ORDERED_SLOTS else item, "answer")
                for i, item in enumerate(answer, 1)]
    return [({"field": key, "value": item}, key if isinstance(value, list) else None)
            for key, value in answer.items() for item in (value if isinstance(value, list) else [value])]


def fingerprint(row):
    fields = {k: row[k] for k in ("qid", "status", "answer", "explanation", "citations")}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def review(gold, answers, failures, selected):
    for row in gold:
        qid = row["qid"]
        if selected and qid not in selected:
            continue
        submission = answers.get(qid)
        candidate = ({k: submission[k] for k in ("status", "answer", "explanation", "citations")}
                     if submission else None)
        failure = failures.get(qid)
        print(json.dumps({"qid": qid, "question": row["question"], "gold_status": row["status"],
                          "gold_answer": row["answer"], "note": row.get("note"),
                          "facts": {i: label for i, (label, _) in enumerate(rubric(row), 1)},
                          "candidate": candidate, "fingerprint": fingerprint(submission) if candidate else None,
                          "error": failure["error"] if failure else None}, ensure_ascii=False))


def ratio(numerator, denominator):
    return round(100 * numerator / denominator, 2) if denominator else None


def evidence_stats(rows, name):
    labeled = [r for r in rows if r["gold_docs"] and r[name] is not None]
    multi = [r for r in labeled if r["gold_docs"] > 1]
    return {"labeled": len(labeled), "complete": sum(r[name] == r["gold_docs"] for r in labeled),
            "mean_recall_pct": round(mean(ratio(r[name], r["gold_docs"]) for r in labeled), 2) if labeled else None,
            "multi_document": len(multi), "multi_complete": sum(r[name] == r["gold_docs"] for r in multi),
            "multi_mean_recall_pct": round(mean(ratio(r[name], r["gold_docs"]) for r in multi), 2) if multi else None}


def score(gold, answers, failures, metadata, reviews):
    judged = {r["qid"]: r for r in reviews}
    require(len(judged) == len(reviews) and judged.keys() == answers.keys(),
            "Review each completed answer exactly once. Execution failures need no review.")
    rows = []
    for row in gold:
        qid = row["qid"]
        facts = rubric(row)
        review = judged.get(qid, {})
        submitted = answers.get(qid)
        received = set(review.get("hits", []))
        extras = review.get("extras", 0)
        supported_extras = review.get("supported_extras", 0)
        failure_type = review.get("category", "execution" if qid in failures else None)
        if submitted:
            require(review["fingerprint"] == fingerprint(submitted), f"{qid}: review belongs to a different answer.")
        require(received <= set(range(1, len(facts) + 1))
                and all(type(n) is int and n >= 0 for n in (extras, supported_extras)),
                f"{qid}: invalid fact numbers or extra count.")
        status_match = submitted is not None and row["status"] == submitted["status"]
        correct = status_match and len(received) == len(facts) and extras == supported_extras == 0
        require(correct and failure_type is None or not correct and failure_type in ERRORS,
                f"{qid}: use an error category for each failed verdict only.")
        list_items = {i for i, (_, group) in enumerate(facts, 1) if group}
        cited = set(submitted["citations"]) if submitted else set()
        expected = set(row["gold_doc_ids"])
        trace = submitted["trace"] if submitted else failures.get(qid, {}).get("trace", [])
        inspected = [s for s in trace if "evidence_doc_ids" in s]
        retrieved = {doc for step in inspected for doc in step["evidence_doc_ids"]}
        rows.append({"qid": qid, "status": submitted["status"] if submitted else None,
                     "gold_status": row["status"], "status_match": status_match, "fully_correct": correct,
                     "facts_correct": len(received), "facts": len(facts), "extra_incorrect": extras,
                     "supported_extras": supported_extras,
                     "list_items_correct": len(received & list_items), "list_items": len(list_items),
                     "exact_list": list_items <= received and extras == supported_extras == 0 if list_items else None,
                     "gold_docs": len(expected), "gold_cited": len(expected & cited),
                     "gold_retrieved": len(expected & retrieved) if inspected else None,
                     "category": failure_type, "note": review.get("note")})
    latencies = sorted(r["latency_ms"] for r in answers.values())
    abstentions = [r for r in rows if r["status"] == "not_in_corpus"]
    gold_abstentions = [r for r in rows if r["gold_status"] == "not_in_corpus"]
    lists = [r for r in rows if r["exact_list"] is not None]
    result = {"questions": len(rows), "completed": len(answers), "execution_failures": len(failures),
              "fully_correct": sum(r["fully_correct"] for r in rows),
              "accuracy_pct": ratio(sum(r["fully_correct"] for r in rows), len(rows)),
              "accuracy_method": ("Manual fact reconciliation against the published statuses and answer key, "
                                  "including complete lists, required qualifications, and extra items."),
              "status_correct": sum(r["status_match"] for r in rows),
              "facts_correct": sum(r["facts_correct"] for r in rows), "facts": sum(r["facts"] for r in rows),
              "extra_incorrect": sum(r["extra_incorrect"] for r in rows), "list_questions": len(lists),
              "supported_extras_outside_key": sum(r["supported_extras"] for r in rows),
              "exact_lists": sum(r["exact_list"] for r in lists),
              "correct_abstentions": sum(r["fully_correct"] for r in gold_abstentions),
              "gold_abstentions": len(gold_abstentions), "predicted_abstentions": len(abstentions),
              "failure_categories": dict(Counter(r["category"] for r in rows if r["category"])),
              "citations": evidence_stats(rows, "gold_cited"), "retrieval": evidence_stats(rows, "gold_retrieved"),
              "statuses": dict(Counter(r["status"] for r in answers.values())),
              "mean_latency_ms": round(mean(latencies), 1) if latencies else None,
              "p95_latency_ms": latencies[ceil(.95 * len(latencies)) - 1] if latencies else None,
              "model_calls": sum(r["model_calls"] for r in metadata),
              "graph_calls": sum(r["graph_calls"] for r in metadata),
              **{key + "_total": sum(r[key] for r in answers.values()) for key in TOKEN_FIELDS},
              "rows": rows}
    return result


def probe(gold, index, budget):
    # The evaluator alone compares these corpus-derived candidates with labeled IDs.
    from round2.passages import TERM, search_index

    stop = set("a an and are as at by did do does for from give had has have how in in its list of on or "
               "the them their that to was were what when where which who why will with would you".split())
    scores = {"bm25": [], "diverse": []}
    for row in read_gold(gold):
        words = dict.fromkeys(w for w in TERM.findall(row["question"].casefold()) if w not in stop)
        terms = " ".join(list(words)[:32])
        expected = set(row["gold_doc_ids"])
        for rank, ranked in scores.items():
            _, candidates, _ = search_index(index, terms, match="any", limit=budget, rank=rank)
            ranked.append({"gold_docs": len(expected),
                           "matches": len(expected & {c.doc_id for c in candidates})})
    return {"budget_passages": budget, **{name: evidence_stats(rows, "matches") for name, rows in scores.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_cmd = commands.add_parser("prepare")
    prepare_cmd.add_argument("gold", type=Path)
    prepare_cmd.add_argument("destination", type=Path)
    prepare_cmd.add_argument("--qid", action="append", default=[])
    probe_cmd = commands.add_parser("probe")
    probe_cmd.add_argument("gold", type=Path)
    probe_cmd.add_argument("index", type=Path)
    probe_cmd.add_argument("--budget", type=int, default=20)
    for name in ("validate", "review", "score"):
        command = commands.add_parser(name)
        command.add_argument("gold", type=Path)
        command.add_argument("corpus", type=Path)
        command.add_argument("run", type=Path, help="Completed manifest or a directory of isolated slices")
        command.add_argument("--subset", action="store_true", help="Score a matched experiment subset")
    commands.choices["review"].add_argument("--qid", action="append")
    commands.choices["score"].add_argument("reviews", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.gold, args.destination, args.qid)
        return
    if args.command == "probe":
        print(json.dumps(probe(args.gold, args.index, args.budget), indent=2))
        return
    gold = read_gold(args.gold)
    corpus = {row["doc_id"]: row["text"] for row in read_jsonl(args.corpus)}
    questions, answers, failures, metadata = load_run(args.run, corpus)
    if args.subset:
        gold = [row for row in gold if row["qid"] in questions]
    require(questions == {r["qid"]: r["question"] for r in gold}, "Run inputs differ from the public set.")
    if args.command == "validate":
        print(json.dumps({"questions": len(questions), "validated_answers": len(answers),
                          "execution_failures": len(failures), "run_manifests": len(metadata)}))
    elif args.command == "review":
        review(gold, answers, failures, args.qid)
    else:
        print(json.dumps(score(gold, answers, failures, metadata, read_jsonl(args.reviews)),
                         ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
