"""One scorecard for a run: accuracy, status, citations, tokens, calls, latency, paths and cost.

Usage:
  python evaluation/scorecard.py QUESTIONS.jsonl ANSWERS.jsonl [--judge-json PATH | --judge]
      [--manifest RUN.json] [--out PATH] [--label NAME]
  python evaluation/scorecard.py --compare A.json B.json

QUESTIONS may be the public format (status, answer, gold_doc_ids) or the dev format
(expected_status, expected_facts, gold_doc_ids, category, optional split). Only qids in QUESTIONS
are scored; questions without an answer are reported and count as wrong on status.

Accuracy comes from an existing judge_public.py output (--judge-json) or from judge_public's
grading run in-process with its verdict cache (--judge, makes judge model calls for uncached
verdicts). With neither, accuracy is skipped. Cost comes only from the run manifest
(run.json `estimated_cost_usd`, --manifest); without it cost is n/a.

The JSON goes to --out, default <answers dir>/scorecard[.label].json. --compare prints the
per-metric difference B - A and the questions whose judge score moved by at least 0.2.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import mean, median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "evaluation"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STATUSES = ("answered", "partial", "not_in_corpus")
PATH_STEPS = ("plan", "compose", "repair", "absence_check", "escalate_react")
SCORE_MOVE = 0.2
_AGENT_TURN = re.compile(r"^agent_turn_\d+(?:_retry_\d+)?$")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def gold_status(row: dict) -> str | None:
    return row.get("status") or row.get("expected_status")


def step_type(tool: str) -> str:
    """Group LLM steps: agent_turn_N and agent_turn_N_retry_M are one type."""
    return "agent_turn" if _AGENT_TURN.match(tool or "") else (tool or "?")


def llm_steps(answer: dict) -> list[dict]:
    return [s for s in answer.get("trace") or () if (s.get("input_tokens") or 0) > 0]


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile, as check_submission.py and dev_eval.py compute p95."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(ceil(p * len(ordered)) - 1, 0)]


def summary(values: list[float]) -> dict:
    """Mean, median and nearest-rank p95: the submission metrics' convention (check_submission.py)."""
    return {"mean": round(mean(values), 2) if values else None,
            "p50": median(values) if values else None, "p95": percentile(values, 0.95)}


def ratio(num: float, den: float, digits: int = 4) -> float | None:
    return round(num / den, digits) if den else None


def citation_scores(questions: list[dict], answers: dict[str, dict]) -> dict:
    """Macro citation precision and recall against gold_doc_ids, as evaluation/citation_score.py.

    Only questions with gold documents count. Recall averages over those; precision averages over
    those whose answer cites at least one document (citation_score.py's convention)."""
    precision, recall, exact = [], [], 0
    for q in questions:
        expected = set(q.get("gold_doc_ids") or ())
        if not expected:
            continue
        got = set((answers.get(q["qid"]) or {}).get("citations") or ())
        recall.append(len(expected & got) / len(expected))
        if got:
            precision.append(len(expected & got) / len(got))
        exact += expected == got
    return {"questions": len(recall),
            "precision": round(mean(precision), 4) if precision else None,
            "recall": round(mean(recall), 4) if recall else None,
            "exact": exact}


def question_stats(answer: dict) -> dict:
    trace = answer.get("trace") or []
    steps = llm_steps(answer)
    tools = Counter(s.get("tool") for s in trace)
    in_tok = answer.get("input_tokens")
    out_tok = answer.get("output_tokens")
    return {
        "input_tokens": in_tok if in_tok is not None else sum(s["input_tokens"] for s in steps),
        "output_tokens": out_tok if out_tok is not None else sum(s.get("output_tokens") or 0 for s in steps),
        "latency_ms": answer.get("latency_ms"),
        "llm_calls": len(steps),
        "tigergraph_steps": sum(1 for s in trace if s.get("tigergraph")),
        "fast_path": any(s.get("tool") == "direct_projection" and s.get("passed") is True for s in trace),
        "submit_rejected": tools.get("submit_rejected", 0),
        **{f"{name}_steps": tools.get(name, 0) for name in PATH_STEPS},
    }


def judge_rows_from_file(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"] if isinstance(data, dict) else data
    return {r["qid"]: r for r in rows}


def judge_in_process(questions: list[dict], answers: dict[str, dict]) -> tuple[dict[str, dict], dict]:
    """Grade with judge_public.grade and its verdict cache (model calls for uncached verdicts)."""
    from concurrent.futures import ThreadPoolExecutor

    import judge_public
    from judge_settings import DEFAULT_CACHE, JudgeCache, judge_model_settings, judge_usage
    from round2.model import BuildModelClient

    client = BuildModelClient(judge_model_settings())
    cache = JudgeCache(DEFAULT_CACHE)
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(lambda g: judge_public.grade(client, g, answers.get(g["qid"]), cache), questions))
    return {r["qid"]: r for r in rows}, {"judge_model": client.model_name,
                                         "judge_usage": judge_usage(client, cache)}


def _group(per_question: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in per_question:
        if row.get(key) is not None:
            groups[str(row[key])].append(row)
    out = {}
    for name, rows in sorted(groups.items()):
        scores = [r["score"] for r in rows if r["score"] is not None]
        tokens = [r["input_tokens"] + r["output_tokens"] for r in rows if r["answered"]]
        out[name] = {
            "n": len(rows),
            "judge_f1_pct": round(100 * mean(scores), 2) if scores else None,
            "status_accuracy_pct": round(100 * sum(r["status_ok"] for r in rows) / len(rows), 2),
            "tokens_per_q": round(mean(tokens), 1) if tokens else None,
        }
    return out


def build_scorecard(questions: list[dict], answer_rows: list[dict], *,
                    judge_rows: dict[str, dict] | None = None, judge_source: str | None = None,
                    manifest: dict | None = None, label: str | None = None) -> dict:
    qids = [q["qid"] for q in questions]
    answers = {a["qid"]: a for a in answer_rows}
    missing = [qid for qid in qids if qid not in answers]
    extra = sorted(set(answers) - set(qids))

    per_question, confusion = [], {g: Counter() for g in STATUSES}
    step_totals: dict[str, Counter] = defaultdict(Counter)
    missing_judge = []
    for q in questions:
        qid, gold = q["qid"], gold_status(q)
        answer = answers.get(qid)
        predicted = answer["status"] if answer else "missing"
        confusion.setdefault(gold, Counter())[predicted] += 1
        score = None
        if judge_rows is not None:
            if qid in judge_rows:
                score = float(judge_rows[qid]["score"])
            else:
                missing_judge.append(qid)
        row = {"qid": qid, "category": q.get("category"), "split": q.get("split"),
               "gold_status": gold, "status": predicted, "status_ok": predicted == gold,
               "score": score, "answered": answer is not None}
        if answer is not None:
            row.update(question_stats(answer))
            for s in llm_steps(answer):
                t = step_totals[step_type(s.get("tool"))]
                t["calls"] += 1
                t["input_tokens"] += s.get("input_tokens") or 0
                t["output_tokens"] += s.get("output_tokens") or 0
                t["cache_hit_tokens"] += s.get("cache_hit_tokens") or 0
        else:
            row.update({"input_tokens": 0, "output_tokens": 0, "latency_ms": None, "llm_calls": 0,
                        "tigergraph_steps": 0, "fast_path": False, "submit_rejected": 0,
                        **{f"{name}_steps": 0 for name in PATH_STEPS}})
        per_question.append(row)

    n = len(per_question)
    present = [r for r in per_question if r["answered"]]
    m = len(present)

    if judge_rows is None:
        accuracy = {"available": False, "source": None}
    else:
        scores = [r["score"] for r in per_question if r["score"] is not None]
        accuracy = {"available": True, "source": judge_source, "judged": len(scores),
                    "judge_f1_pct": round(100 * mean(scores), 2) if scores else None,
                    "fully_correct": sum(s == 1.0 for s in scores), "missing_judge": missing_judge}

    status_correct = sum(r["status_ok"] for r in per_question)
    nic_gold = sum(r["gold_status"] == "not_in_corpus" for r in per_question)
    nic_pred = sum(r["status"] == "not_in_corpus" for r in per_question)
    nic_tp = sum(r["gold_status"] == r["status"] == "not_in_corpus" for r in per_question)

    llm_input = sum(t["input_tokens"] for t in step_totals.values())
    llm_cache = sum(t["cache_hit_tokens"] for t in step_totals.values())
    by_step = {
        name: {**dict(t), "input_per_q": ratio(t["input_tokens"], m, 1),
               "output_per_q": ratio(t["output_tokens"], m, 1)}
        for name, t in sorted(step_totals.items(), key=lambda kv: -kv[1]["input_tokens"])
    }

    paths = {
        "fast_path": {"questions": sum(r["fast_path"] for r in present),
                      "rate": ratio(sum(r["fast_path"] for r in present), m)},
        "submit_rejected": {"questions": sum(r["submit_rejected"] > 0 for r in present),
                            "steps": sum(r["submit_rejected"] for r in present),
                            "rate": ratio(sum(r["submit_rejected"] > 0 for r in present), m)},
    }
    for name in PATH_STEPS:
        hit = sum(r[f"{name}_steps"] > 0 for r in present)
        paths[name] = {"questions": hit, "steps": sum(r[f"{name}_steps"] for r in present),
                       "rate": ratio(hit, m)}

    cost = {"usd": None, "per_question": None, "source": None}
    if manifest is not None and manifest.get("estimated_cost_usd") is not None:
        usd = float(manifest["estimated_cost_usd"])
        run_q = manifest.get("questions") or m
        cost = {"usd": usd, "per_question": ratio(usd, run_q, 6), "source": "manifest",
                "manifest_questions": manifest.get("questions")}

    metrics = {
        "questions": n,
        "answers": m,
        "missing_answers": missing,
        "extra_answers": len(extra),
        "accuracy": accuracy,
        "status": {"correct": status_correct, "accuracy_pct": round(100 * status_correct / n, 2) if n else None,
                   "confusion": {g: dict(c) for g, c in confusion.items()}},
        "not_in_corpus": {"gold": nic_gold, "predicted": nic_pred, "true_positive": nic_tp,
                          "precision": ratio(nic_tp, nic_pred), "recall": ratio(nic_tp, nic_gold)},
        "citations": citation_scores(questions, answers),
        "tokens_per_q": {
            "input": summary([r["input_tokens"] for r in present]),
            "output": summary([r["output_tokens"] for r in present]),
            "total": summary([r["input_tokens"] + r["output_tokens"] for r in present]),
        },
        "tokens_by_step": by_step,
        "llm_calls_per_q": ratio(sum(r["llm_calls"] for r in present), m, 2),
        "tigergraph_steps_per_q": ratio(sum(r["tigergraph_steps"] for r in present), m, 2),
        "cache_hit_share": ratio(llm_cache, llm_input),
        "latency_ms": summary([r["latency_ms"] for r in present if r["latency_ms"] is not None]),
        "paths": paths,
        "cost": cost,
    }
    breakdown = {}
    if any(r["category"] is not None for r in per_question):
        breakdown["category"] = _group(per_question, "category")
    if any(r["split"] is not None for r in per_question):
        breakdown["split"] = _group(per_question, "split")
    return {"label": label, "metrics": metrics, "breakdown": breakdown,
            "per_question": [{k: r[k] for k in ("qid", "category", "split", "gold_status", "status",
                                                 "score", "input_tokens", "output_tokens", "latency_ms",
                                                 "llm_calls", "tigergraph_steps", "fast_path",
                                                 "submit_rejected")} for r in per_question]}


def _fmt(value: Any, spec: str = "") -> str:
    if value is None:
        return "n/a"
    return format(value, spec) if spec else str(value)


def render(card: dict) -> str:
    mt = card["metrics"]
    acc, st, nic, cit = mt["accuracy"], mt["status"], mt["not_in_corpus"], mt["citations"]
    tok, lat, paths = mt["tokens_per_q"], mt["latency_ms"], mt["paths"]
    lines = [f"scorecard {card.get('label') or ''}".rstrip(),
             f"  questions {mt['questions']}  answers {mt['answers']}  missing {len(mt['missing_answers'])}"
             + (f" {mt['missing_answers']}" if mt["missing_answers"] else "")]
    if acc["available"]:
        lines.append(f"  judge F1 {_fmt(acc['judge_f1_pct'], '.2f')}%  fully correct {acc['fully_correct']}"
                     f"/{acc['judged']}" + (f"  not judged {acc['missing_judge']}" if acc["missing_judge"] else ""))
    else:
        lines.append("  judge F1 skipped (no --judge-json or --judge)")
    lines.append(f"  status {st['correct']}/{mt['questions']} ({_fmt(st['accuracy_pct'], '.2f')}%)"
                 f"  not_in_corpus P {_fmt(nic['precision'], '.3f')} R {_fmt(nic['recall'], '.3f')}"
                 f" (gold {nic['gold']}, predicted {nic['predicted']})")
    preds = sorted({p for c in st["confusion"].values() for p in c},
                   key=lambda p: (STATUSES.index(p) if p in STATUSES else 9, p))
    lines.append("  confusion gold\\pred " + " ".join(f"{p[:13]:>13}" for p in preds))
    for g, c in st["confusion"].items():
        if c:
            lines.append(f"    {g:<17}" + " " + " ".join(f"{c.get(p, 0):>13}" for p in preds))
    lines.append(f"  citations P {_fmt(cit['precision'], '.3f')} R {_fmt(cit['recall'], '.3f')}"
                 f"  exact {cit['exact']}/{cit['questions']}")
    for name in ("input", "output", "total"):
        t = tok[name]
        lines.append(f"  tokens/q {name:<6} mean {_fmt(t['mean'], ',.0f'):>8}  p50 {_fmt(t['p50'], ','):>8}"
                     f"  p95 {_fmt(t['p95'], ','):>8}")
    lines.append(f"  LLM calls/q {_fmt(mt['llm_calls_per_q'])}  TigerGraph steps/q {_fmt(mt['tigergraph_steps_per_q'])}"
                 f"  cache-hit share {_fmt(mt['cache_hit_share'] and 100 * mt['cache_hit_share'], '.1f')}%")
    lines.append("  by step type        calls   input/q  output/q   cache-hit")
    for name, t in mt["tokens_by_step"].items():
        lines.append(f"    {name:<16} {t['calls']:>6} {_fmt(t['input_per_q'], ',.0f'):>9} "
                     f"{_fmt(t['output_per_q'], ',.0f'):>9} {t['cache_hit_tokens']:>11,}")
    lines.append(f"  latency ms p50 {_fmt(lat['p50'])}  p95 {_fmt(lat['p95'])}  mean {_fmt(lat['mean'], '.0f')}")
    lines.append(f"  fast path {paths['fast_path']['questions']}/{mt['answers']}"
                 f"  submit_rejected {paths['submit_rejected']['questions']} q / {paths['submit_rejected']['steps']} steps"
                 "  " + "  ".join(f"{n} {paths[n]['steps']}" for n in PATH_STEPS))
    cost = mt["cost"]
    lines.append(f"  cost ${_fmt(cost['usd'], '.4f')}" + (f"  (${cost['per_question']:.5f}/q, manifest)"
                                                         if cost["usd"] is not None else " (no --manifest)"))
    for key, groups in card.get("breakdown", {}).items():
        lines.append(f"  by {key:<22}   n  judge F1  status%  tokens/q")
        for name, g in groups.items():
            lines.append(f"    {name[:24]:<24} {g['n']:>3} {_fmt(g['judge_f1_pct'], '.1f'):>9} "
                         f"{_fmt(g['status_accuracy_pct'], '.1f'):>8} {_fmt(g['tokens_per_q'], ',.0f'):>9}")
    return "\n".join(lines)


def flatten(value: Any, prefix: str = "") -> dict[str, float | None]:
    """Numeric leaves of a metrics dict by dotted key; None (n/a) is kept, lists and text are not."""
    out: dict[str, float | None] = {}
    if isinstance(value, dict):
        for k, v in value.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(value, bool):
        pass
    elif value is None or isinstance(value, (int, float)):
        out[prefix] = value
    return out


def compare(a: dict, b: dict) -> str:
    fa, fb = flatten(a["metrics"]), flatten(b["metrics"])
    la, lb = a.get("label") or "A", b.get("label") or "B"
    lines = [f"compare {la} -> {lb}", f"  {'metric':<52} {la:>12} {lb:>12} {'B-A':>12}"]
    for key in [*fa, *(k for k in fb if k not in fa)]:
        va, vb = fa.get(key), fb.get(key)
        delta = round(vb - va, 6) if va is not None and vb is not None else None
        lines.append(f"  {key:<52} {_fmt(va):>12} {_fmt(vb):>12} {_fmt(delta):>12}")
    sa = {r["qid"]: r.get("score") for r in a.get("per_question", ())}
    sb = {r["qid"]: r.get("score") for r in b.get("per_question", ())}
    moved = [(q, sa[q], sb[q]) for q in sa if q in sb and sa[q] is not None and sb[q] is not None
             and abs(sb[q] - sa[q]) >= SCORE_MOVE - 1e-9]
    lines.append(f"  judge score moved by >= {SCORE_MOVE}: {len(moved)}")
    for qid, x, y in sorted(moved):
        lines.append(f"    {qid} {x:.2f} -> {y:.2f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("questions", type=Path, nargs="?")
    parser.add_argument("answers", type=Path, nargs="?")
    judge = parser.add_mutually_exclusive_group()
    judge.add_argument("--judge-json", type=Path, help="judge_public.py output to read scores from.")
    judge.add_argument("--judge", action="store_true",
                       help="Grade in-process with judge_public (cached; calls the judge model when uncached).")
    parser.add_argument("--manifest", type=Path, help="run.json of the run, for cost.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("A.json", "B.json"))
    args = parser.parse_args(argv)

    if args.compare:
        a, b = (json.loads(p.read_text(encoding="utf-8")) for p in args.compare)
        print(compare(a, b))
        return 0
    if not (args.questions and args.answers):
        parser.error("QUESTIONS and ANSWERS are required (or use --compare A.json B.json)")

    questions = read_jsonl(args.questions)
    answer_rows = read_jsonl(args.answers)
    judge_rows, judge_source, judge_meta = None, None, None
    if args.judge_json:
        judge_rows, judge_source = judge_rows_from_file(args.judge_json), str(args.judge_json)
    elif args.judge:
        judge_rows, judge_meta = judge_in_process(questions, {a["qid"]: a for a in answer_rows})
        judge_source = "judge_public (in-process)"
    manifest = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest else None
    card = build_scorecard(questions, answer_rows, judge_rows=judge_rows, judge_source=judge_source,
                           manifest=manifest, label=args.label)
    card["inputs"] = {"questions": str(args.questions), "answers": str(args.answers),
                      "manifest": str(args.manifest) if args.manifest else None}
    if judge_meta:
        card["metrics"]["accuracy"].update(judge_meta)
    out = args.out or args.answers.parent / (f"scorecard.{args.label}.json" if args.label else "scorecard.json")
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(render(card))
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
