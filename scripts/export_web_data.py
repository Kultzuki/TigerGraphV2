"""Export the data the web app reads: graph constellation, recorded runs, metrics, claim ledger.

Usage: uv run --locked python scripts/export_web_data.py [--no-claims]

Writes web/public/data/{site,graph,claims}.json and web/public/data/runs/{public,hidden,dev}.json.
The constellation and runs need no TigerGraph. The claim ledger snapshots are resolved live on
TigerGraph (the same code path as /api/claims); pass --no-claims when the graph is not running.
Everything here is presentation: nothing is imported by the answering system.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from round2.claim_build import build_claim_layer  # noqa: E402
from round2.config import CLAIM_CACHE_DIR  # noqa: E402
from round2.corpus import read_corpus  # noqa: E402
from round2.dataset import CorpusModel  # noqa: E402

OUT = ROOT / "web" / "public" / "data"
SUBMISSION = ROOT / "submission" / "round2"
RESOURCES = ROOT / "hackathon-resources-round2"
DEV_FIXTURE = ROOT / "tests" / "fixtures" / "dev_generalization.jsonl"
DEV_RUN = ROOT / "outputs" / "v37f-dev55"
REPO_URL = "https://github.com/Kultzuki/TigerGraphV2"
TAG = "round2-submission-v3.7"
GOLDEN = math.pi * (3 - math.sqrt(5))

NODE_KINDS = ["event", "la28", "series", "film", "person", "source", "claim", "other"]
EDGE_KINDS = ["series", "about", "source", "succession", "director",
              "supersedes", "repeats", "corroborates", "contradicts", "clarifies"]
LINEAGE = {"ClaimSupersedes": "supersedes", "ClaimRepeats": "repeats", "ClaimCorroborates": "corroborates",
           "ClaimContradicts": "contradicts", "ClaimClarifies": "clarifies"}
EXAMPLE_GROUPS = (
    ("Sources disagree", ("la28_", "temporal_cutoff")),
    ("Olympics", ("olympic_", "repeat_champions", "relative_edition", "paraphrased_event", "near_miss_partial")),
    ("Films & offices", ("film_", "office_")),
    ("Tables", ("table_",)),
    ("Not in corpus", ("unanswerable", "near_miss_trap")),
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({len(text) / 1024:.0f} KB)")


# --------------------------------------------------------------------------------------------
# Constellation layout: clusters packed on a golden-angle spiral, items inside each cluster on
# a phyllotaxis, the editions of an event series on a small ring around it. Deterministic.
# --------------------------------------------------------------------------------------------


class Cluster:
    def __init__(self, key: str, label: str, kind: str, spacing: float) -> None:
        self.key, self.label, self.kind, self.spacing = key, label, kind, spacing
        self.items: list[tuple[str, dict[str, Any]]] = []
        self.x = self.y = 0.0

    @property
    def radius(self) -> float:
        return self.spacing * math.sqrt(max(1, len(self.items))) + 10


def pack(clusters: list[Cluster], *, center_key: str) -> None:
    placed: list[Cluster] = []
    order = sorted(clusters, key=lambda c: (c.key != center_key, -c.radius, c.key))
    for index, cluster in enumerate(order):
        if not placed:
            cluster.x = cluster.y = 0.0
            placed.append(cluster)
            continue
        angle = index * GOLDEN * 2.3
        distance = placed[0].radius + cluster.radius + 24
        while True:
            x, y = math.cos(angle) * distance, math.sin(angle) * distance
            if all(math.hypot(x - o.x, y - o.y) > o.radius + cluster.radius + 26 for o in placed):
                break
            distance += 6
            angle += 0.045
        cluster.x, cluster.y = x, y
        placed.append(cluster)


def phyllotaxis(n: int, spacing: float) -> list[tuple[float, float]]:
    return [(math.cos(i * GOLDEN) * spacing * math.sqrt(i + 0.6), math.sin(i * GOLDEN) * spacing * math.sqrt(i + 0.6))
            for i in range(n)]


def build_graph(documents: list[Any]) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    corpus = CorpusModel(documents).graph
    schema_sha = hashlib.sha256((ROOT / "graph/evidence_schema.gsql").read_bytes()).hexdigest()
    claims, _ = build_claim_layer(documents, corpus, CLAIM_CACHE_DIR, schema_sha)
    V, E = corpus.vertices, corpus.edges
    docs = V["Document"]
    titles = {doc_id: str(attrs.get("title") or doc_id) for doc_id, attrs in docs.items()}
    games = V["GamesEdition"]
    record_doc = {record: doc for doc, record in E.get("DocumentHasRecord", ())}
    event_doc = {event: record_doc.get(record, record) for event, record in E.get("EventHasRecord", ())}
    events = V["Event"]
    series = V["EventSeries"]
    series_events: dict[str, list[str]] = defaultdict(list)
    for s_id, e_id in E.get("SeriesHasEvent", ()):
        series_events[s_id].append(e_id)

    rng = random.Random(2028)
    nodes: list[dict[str, Any]] = []
    index: dict[str, int] = {}
    groups: list[dict[str, Any]] = []

    def add(key: str, kind: str, x: float, y: float, r: float, label: str, sub: str, doc: str, group: int) -> int:
        index[key] = len(nodes)
        nodes.append({"key": key, "k": NODE_KINDS.index(kind), "x": round(x, 1), "y": round(y, 1), "r": r,
                      "label": label, "sub": sub, "doc": doc, "g": group})
        return index[key]

    # Sports: one cluster per sport and season, items = event series, editions on a ring.
    clusters: dict[str, Cluster] = {}
    for s_id, attrs in series.items():
        key = f"sport:{attrs.get('season')}:{attrs.get('sport')}"
        if key not in clusters:
            label = str(attrs.get("sport") or "").replace("-", " ").title()
            clusters[key] = Cluster(key, label, "summer" if attrs.get("season") == "Summer" else "winter", 11.5)
        clusters[key].items.append((s_id, attrs))
    films = Cluster("films", "Films", "film", 8.5)
    film_year: dict[str, int] = {}
    for f_id, attrs in V.get("Film", {}).items():
        raw = str(attrs.get("release_raw") or "")
        film_year[f_id] = int(raw[:4]) if raw[:4].isdigit() else 0
        films.items.append((f_id, attrs))
    films.items.sort(key=lambda item: (film_year[item[0]], item[0]))
    people = Cluster("people", "Officeholders", "person", 9.5)
    office_of: dict[str, str] = {}
    office_name = {o_id: str(a.get("name") or "") for o_id, a in V.get("Office", {}).items()}
    term_office = {term: office for office, term in E.get("OfficeHasTerm", ())}
    for person, term in E.get("PersonHasTerm", ()):
        office_of.setdefault(person, office_name.get(term_office.get(term, ""), ""))
    person_docs = [doc_id for doc_id, a in docs.items() if a.get("kind") == "person"]
    people.items = sorted(((d, {}) for d in person_docs), key=lambda item: (office_of.get(item[0], "~"), item[0]))
    sources = Cluster("sources", "LA 2028 source records", "source", 30.0)
    source_docs = sorted(d for d, a in docs.items() if a.get("kind") == "source_record")
    sources.items = [(d, {}) for d in source_docs]
    other = Cluster("other", "Reference articles", "other", 9.0)
    other.items = [(d, {}) for d, a in sorted(docs.items()) if a.get("kind") in {"other", "games"}]

    all_clusters = [*clusters.values(), films, people, sources, other]
    pack(all_clusters, center_key="sources")

    for cluster in all_clusters:
        group = len(groups)
        groups.append({"key": cluster.key, "label": cluster.label, "kind": cluster.kind,
                       "x": round(cluster.x, 1), "y": round(cluster.y, 1), "r": round(cluster.radius, 1)})
        if cluster.key.startswith("sport:"):
            cluster.items.sort(key=lambda item: (-len(series_events[item[0]]), str(item[1].get("event_name")), item[0]))
            for (s_id, attrs), (dx, dy) in zip(cluster.items, phyllotaxis(len(cluster.items), cluster.spacing)):
                sx, sy = cluster.x + dx, cluster.y + dy
                gender = str(attrs.get("gender") or "")
                name = f"{gender.title() + ' ' if gender not in ('', 'unspecified') else ''}{attrs.get('event_name')}"
                add(f"s:{s_id}", "series", sx, sy, 1.9, name, f"{cluster.label} · event series", "", group)
                editions = sorted(series_events[s_id], key=lambda e: str(events[e].get("games_id")))
                for i, e_id in enumerate(editions):
                    ev = events[e_id]
                    g = games.get(str(ev.get("games_id")), {})
                    angle = (i / max(1, len(editions))) * 2 * math.pi + rng.random() * 0.3
                    ring = 4.2 + (len(editions) > 8) * 1.2
                    synthetic = str(ev.get("synthetic")) == "True" or ev.get("synthetic") is True
                    doc = event_doc.get(e_id, "")
                    add(doc or f"e:{e_id}", "la28" if synthetic else "event", sx + math.cos(angle) * ring,
                        sy + math.sin(angle) * ring, 1.25 if not synthetic else 1.6, titles.get(doc, name),
                        str(g.get("name") or ""), doc, group)
        elif cluster.key == "sources":
            ring = phyllotaxis(len(cluster.items), cluster.spacing)
            for (doc_id, _), (dx, dy) in zip(cluster.items, ring):
                add(doc_id, "source", cluster.x + dx, cluster.y + dy, 3.4, titles[doc_id], "LA 2028 source record",
                    doc_id, group)
        else:
            kind = {"films": "film", "people": "person", "other": "other"}[cluster.key]
            for (item_id, attrs), (dx, dy) in zip(cluster.items, phyllotaxis(len(cluster.items), cluster.spacing)):
                if kind == "film":
                    doc = str(attrs.get("doc_id") or item_id)
                    sub = f"Film · {film_year[item_id]}" if film_year[item_id] else "Film"
                elif kind == "person":
                    doc, sub = item_id, office_of.get(item_id) or "Biography"
                else:
                    doc, sub = item_id, "Reference article"
                add(doc, kind, cluster.x + dx, cluster.y + dy, 1.7 if kind != "person" else 1.9,
                    titles.get(doc, str(attrs.get("name") or doc)), sub, doc, group)

    # Claims orbit their source record.
    claim_rows = claims.vertices.get("EvidenceClaim", {})
    by_doc: dict[str, list[str]] = defaultdict(list)
    for c_id, attrs in claim_rows.items():
        by_doc[str(attrs.get("doc_id"))].append(c_id)
    source_group = next(i for i, g in enumerate(groups) if g["key"] == "sources")
    for doc_id, c_ids in by_doc.items():
        if doc_id not in index:
            continue
        sx, sy = nodes[index[doc_id]]["x"], nodes[index[doc_id]]["y"]
        for i, c_id in enumerate(sorted(c_ids, key=lambda c: (str(claim_rows[c].get("published_at")), c))):
            angle = (i / len(c_ids)) * 2 * math.pi + 0.4
            attrs = claim_rows[c_id]
            add(f"c:{c_id}", "claim", sx + math.cos(angle) * 9.5, sy + math.sin(angle) * 9.5, 1.3,
                str(attrs.get("claim_summary") or ""), f"{attrs.get('source_class')} · {attrs.get('topic_key')}",
                doc_id, source_group)

    edges: list[tuple[int, int, int]] = []

    def link(a: str, b: str, kind: str) -> None:
        if a in index and b in index and a != b:
            edges.append((index[a], index[b], EDGE_KINDS.index(kind)))

    for s_id, e_ids in series_events.items():
        for e_id in e_ids:
            link(f"s:{s_id}", event_doc.get(e_id) or f"e:{e_id}", "series")
    for doc_id, c_id in claims.edges.get("DocumentHasEvidenceClaim", ()):
        link(doc_id, f"c:{c_id}", "source")
    for e_id, c_id in claims.edges.get("EventHasEvidenceClaim", ()):
        link(f"c:{c_id}", event_doc.get(e_id) or f"e:{e_id}", "about")
    for edge, kind in LINEAGE.items():
        for a, b in claims.edges.get(edge, ()):
            link(f"c:{a}", f"c:{b}", kind)
    term_person = {term: person for person, term in E.get("PersonHasTerm", ())}
    for term, person in E.get("TermHasPredecessor", ()):
        link(person, term_person.get(term, ""), "succession")
    credits = V.get("FilmCredit", {})
    credit_person = dict(E.get("CreditIsPerson", ()))
    director_films: dict[str, list[str]] = defaultdict(list)
    for film, credit in E.get("FilmHasCredit", ()):
        if credits.get(credit, {}).get("role") == "director" and credit in credit_person:
            director_films[credit_person[credit]].append(film)
    film_doc = {f_id: str(a.get("doc_id") or f_id) for f_id, a in V.get("Film", {}).items()}
    for film_ids in director_films.values():
        ordered = sorted(set(film_ids), key=lambda f: (film_year.get(f, 0), f))
        for a, b in zip(ordered, ordered[1:]):
            link(film_doc[a], film_doc[b], "director")

    graph = {
        "kinds": NODE_KINDS,
        "edge_kinds": EDGE_KINDS,
        "groups": groups,
        "nodes": {
            "key": [n["key"] for n in nodes],
            "k": [n["k"] for n in nodes],
            "x": [n["x"] for n in nodes],
            "y": [n["y"] for n in nodes],
            "r": [n["r"] for n in nodes],
            "label": [n["label"] for n in nodes],
            "sub": [n["sub"] for n in nodes],
            "doc": [n["doc"] for n in nodes],
            "g": [n["g"] for n in nodes],
        },
        "edges": {"s": [a for a, _, _ in edges], "t": [b for _, b, _ in edges], "k": [k for _, _, k in edges]},
    }
    claim_info = {"event_doc": event_doc, "titles": titles, "source_docs": source_docs}
    return graph, titles, claim_info


# --------------------------------------------------------------------------------------------
# Runs, metrics and examples
# --------------------------------------------------------------------------------------------


# Trace steps added in v3.7. The app reads validate_answer items/passed/rebuilt/dropped_*,
# submit_rejected reason, set/apply_time_policy mode/at/implicit/policy/withheld_docs,
# coverage_check outputs/asks/gaps/complete/editions_*, graph_cache_hit query/rows. v3.6 runs have
# none of them; every field is optional in the app.
V37_STEPS = ("validate_answer", "submit_rejected", "set_time_policy", "apply_time_policy", "coverage_check",
             "graph_cache_hit")
V37_LIST_FIELDS = ("items", "answer_problems", "withheld_docs", "excluded_docs", "outputs", "asks", "gaps",
                   "dropped", "dropped_items", "dropped_sentences", "dropped_explanation_sentences")


def trace_steps(trace: Any) -> list[dict[str, Any]]:
    """Keep every field of every step; default only what the app indexes on (step, tool, tigergraph,
    ms), and drop null list fields of the v3.7 steps so the app's fallbacks apply."""
    steps: list[dict[str, Any]] = []
    for index, step in enumerate(trace if isinstance(trace, list) else (), start=1):
        if not isinstance(step, dict):
            continue
        out = dict(step)
        out["step"] = step.get("step", index)
        out["tool"] = str(step.get("tool") or "unknown")
        out["tigergraph"] = bool(step.get("tigergraph"))
        out["ms"] = step["ms"] if isinstance(step.get("ms"), (int, float)) else 0
        if out["tool"] in V37_STEPS:
            for key in V37_LIST_FIELDS:
                if key in out and not isinstance(out[key], list):
                    if out[key] is None:
                        del out[key]
                    else:
                        out[key] = [out[key]]
            if "items" in out:
                out["items"] = [item for item in out["items"] if isinstance(item, dict)]
        steps.append(out)
    return steps


def export_runs(titles: dict[str, str]) -> dict[str, Any]:
    public_q = {r["qid"]: r for r in read_jsonl(RESOURCES / "questions_public.jsonl")}
    hidden_q = {r["qid"]: r for r in read_jsonl(RESOURCES / "questions_hidden.jsonl")}
    dev_q = {r["qid"]: r for r in read_jsonl(DEV_FIXTURE)}
    judged = {
        "public": {r["qid"]: r for r in json.loads((SUBMISSION / "public.judge.json").read_text())["rows"]},
        "dev": {r["qid"]: r for r in json.loads((DEV_RUN / "judge.json").read_text())["rows"]}
        if (DEV_RUN / "judge.json").is_file() else {},
    }
    sources = {
        "public": (SUBMISSION / "answers_public.jsonl", SUBMISSION / "public.run.json", public_q),
        "hidden": (SUBMISSION / "answers_hidden.jsonl", SUBMISSION / "hidden.run.json", hidden_q),
        "dev": (DEV_RUN / "answers_dev.jsonl", DEV_RUN / "dev.run.json", dev_q),
    }
    summary: dict[str, Any] = {}
    for split, (answers_path, run_path, questions) in sources.items():
        if not answers_path.is_file():
            continue
        run = json.loads(run_path.read_text()) if run_path.is_file() else {}
        rows = []
        new_steps: dict[str, int] = defaultdict(int)
        for row in read_jsonl(answers_path):
            q = questions.get(row["qid"], {})
            trace = trace_steps(row.get("trace"))
            for step in trace:
                if step["tool"] in V37_STEPS:
                    new_steps[step["tool"]] += 1
            out = {**row, "question": q.get("question", ""), "trace": trace,
                   "citations": row.get("citations") or [], "input_tokens": row.get("input_tokens") or 0,
                   "output_tokens": row.get("output_tokens") or 0, "latency_ms": row.get("latency_ms") or 0}
            if split == "public":
                out["gold"] = {k: q.get(k) for k in ("status", "answer", "note", "gold_doc_ids")}
            elif split == "dev":
                out["gold"] = {"status": q.get("expected_status"), "answer": q.get("expected_facts"),
                               "note": q.get("category", ""), "gold_doc_ids": q.get("gold_doc_ids")}
            if row["qid"] in judged.get(split, {}):
                j = judged[split][row["qid"]]
                out["judge"] = {k: j.get(k) for k in ("score", "method", "facts", "extra_items")}
            rows.append(out)
        meta = {k: run.get(k) for k in ("model", "graph", "seed", "source_commit", "source_sha256", "started_at",
                                        "elapsed_ms", "model_calls", "graph_calls", "estimated_cost_usd",
                                        "cache_hit_rate_pct", "statuses", "limits", "pricing_usd_per_m")}
        write(OUT / "runs" / f"{split}.json", {"split": split, "meta": meta, "rows": rows})
        print(f"  {split}: {len(rows)} answers from {answers_path.relative_to(ROOT)}; v3.7 steps: "
              + (", ".join(f"{k} {v}" for k, v in sorted(new_steps.items())) or "none"))
        summary[split] = {"questions": len(rows), "meta": meta}
    return summary


def examples() -> list[dict[str, Any]]:
    dev = read_jsonl(DEV_FIXTURE)
    groups = []
    for label, prefixes in EXAMPLE_GROUPS:
        items = [{"qid": r["qid"], "split": "dev", "question": r["question"]}
                 for r in dev if r["category"].startswith(prefixes)]
        groups.append({"label": label, "items": items})
    public = [{"qid": r["qid"], "split": "public", "question": r["question"]}
              for r in read_jsonl(RESOURCES / "questions_public.jsonl")]
    groups.append({"label": "Public set", "items": public})
    return groups


def site(run_summary: dict[str, Any]) -> dict[str, Any]:
    metrics = json.loads((SUBMISSION / "metrics.json").read_text())
    counts = json.loads((SUBMISSION / "graph_counts.json").read_text())
    judge_public = json.loads((SUBMISSION / "public.judge.json").read_text())
    judge_dev = json.loads((DEV_RUN / "judge.json").read_text()) if (DEV_RUN / "judge.json").is_file() else {}
    dev_summary = json.loads((DEV_RUN / "summary.json").read_text()) if (DEV_RUN / "summary.json").is_file() else {}
    gold = {r["qid"]: set(r.get("gold_doc_ids") or ()) for r in read_jsonl(RESOURCES / "questions_public.jsonl")}
    answers = {r["qid"]: set(r["citations"]) for r in read_jsonl(SUBMISSION / "answers_public.jsonl")}
    labeled = [q for q in gold if gold[q]]
    recall = sum(len(gold[q] & answers.get(q, set())) / len(gold[q]) for q in labeled) / len(labeled)
    cited = [q for q in labeled if answers.get(q)]
    precision = sum(len(gold[q] & answers[q]) / len(answers[q]) for q in cited) / len(cited)
    vertices = {k: v for k, v in counts["vertices"].items() if v and not k.startswith("Round2")}
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "name": "Meridian",
        "repo": REPO_URL,
        "tag": TAG,
        "commit": (run_summary.get("public", {}).get("meta") or {}).get("source_commit"),
        "model": (run_summary.get("public", {}).get("meta") or {}).get("model"),
        "graph": {
            "name": counts.get("graph"), "engine": counts.get("engine_version"),
            "vertices": vertices, "edges": counts["edges"],
            "total_vertices": sum(vertices.values()), "total_edges": sum(counts["edges"].values()),
            "verified_relationships": counts.get("verified_relationships"),
            "corpus_sha256": counts.get("corpus_sha256"),
        },
        "metrics": metrics,
        "public_quality": {
            "accuracy_pct": judge_public["accuracy_pct"], "status_correct": judge_public["status_correct"],
            "fully_correct": judge_public["fully_correct"], "citation_precision": round(precision, 4),
            "citation_recall": round(recall, 4),
        },
        "dev": {
            "questions": dev_summary.get("total_questions"), "accuracy_pct": judge_dev.get("accuracy_pct"),
            "status_correct": dev_summary.get("status_correct"),
            "citation_recall_pct": (dev_summary.get("citations") or {}).get("mean_recall_pct"),
            "tokens_per_question_avg": dev_summary.get("avg_tokens_per_question"),
            "latency_ms_p50": dev_summary.get("latency_ms_p50"), "latency_ms_p95": dev_summary.get("latency_ms_p95"),
            "cost_usd_total": dev_summary.get("estimated_cost_usd"),
        },
        "repeatability": {"status": "50 / 50", "citations": "47 / 50", "tigergraph_sequence": "41 / 50",
                          "answer_text": "26 / 50"},
        "accuracy_method": metrics["public"].get("accuracy_method"),
        "runs": {split: s["questions"] for split, s in run_summary.items()},
        "examples": examples(),
    }


# --------------------------------------------------------------------------------------------
# Claim ledger snapshots (resolved on TigerGraph through ConsoleService.get_claims)
# --------------------------------------------------------------------------------------------


CLAIM_FIELDS = ("claim_id", "doc_id", "topic_key", "claim_summary", "population_scope", "value_text",
                "source_name", "source_class", "modality", "published_at", "effective_from", "effective_until",
                "tier", "disposition", "exact_quote")


VERDICT_FIELDS = ("topic_key", "population_scope", "state", "value_text", "highest_tier", "supporting_doc_ids")


def ledger_snapshot(evidence: Any, source_docs: list[str], *, mode: str, at: str | None) -> dict[str, Any]:
    """Resolve the whole LA 2028 claim ledger through the agent's own get_claim_ledger tool."""
    result = evidence.get_claim_ledger(doc_ids=source_docs, mode=mode, at=at)
    return {
        "at": result.summary.get("at"),
        "dispositions": {row["claim_id"]: row["disposition"] for row in result.rows},
        "verdicts": [{k: v.get(k) for k in VERDICT_FIELDS} for v in result.summary.get("verdicts") or ()],
        # The app draws the authority order from the lanes; the note repeats it for every record.
        "notes": [n for n in result.summary.get("resolution_notes") or () if not n.startswith("Authority order")],
        "rows": result.rows,
    }


def export_claims(claim_info: dict[str, Any]) -> None:
    from round2.config import Settings
    from round2.evidence_tools import EvidenceTools
    from round2.graph import connect
    from round2.trace import TraceRecorder

    titles: dict[str, str] = claim_info["titles"]
    event_doc: dict[str, str] = claim_info["event_doc"]
    source_docs: list[str] = claim_info["source_docs"]
    log = OUT.parent.parent / ".export-ledger.requests.jsonl"
    with connect(Settings.load()) as conn:
        evidence = EvidenceTools(conn, TraceRecorder("export-ledger", log))
        current = ledger_snapshot(evidence, source_docs, mode="current", at=None)
        points = sorted({str(r["published_at"]) for r in current["rows"] if r.get("published_at")})
        snapshots = []
        for at in points:
            snap = ledger_snapshot(evidence, source_docs, mode="known_by", at=at)
            snapshots.append({k: snap[k] for k in ("at", "dispositions", "verdicts", "notes")})
    log.unlink(missing_ok=True)

    claims, edges = [], []
    groups: dict[str, set[str]] = defaultdict(set)
    for row in current["rows"]:
        docs = sorted({event_doc.get(e, "") for e in row.get("event_ids") or ()} - {""})
        claims.append({**{k: row.get(k) for k in CLAIM_FIELDS}, "event_docs": docs})
        for doc in docs or ["unlinked"]:
            groups[doc].add(row["claim_id"])
        for link in row.get("links") or ():
            edges.append({"source": row["claim_id"], "target": link["related_id"], "relation": link["relation"]})
    def event_label(doc: str) -> str:
        title = titles.get(doc, "")
        if not title:
            return "Claims with no linked event"
        head, _, tail = title.partition(" – ")
        sport = head.split(" at the ")[0]
        return f"{sport} · {tail}" if tail else title

    events = sorted(
        ({"doc": doc, "label": event_label(doc), "title": titles.get(doc, "Claims with no linked event"),
          "claim_ids": sorted(ids)} for doc, ids in groups.items()),
        key=lambda e: (-len(e["claim_ids"]), e["label"]),
    )
    write(OUT / "claims.json", {
        "events": events,
        "claims": claims,
        "edges": edges,
        "current": {k: current[k] for k in ("verdicts", "notes")},
        "snapshots": snapshots,
        "titles": {doc: titles.get(doc, doc) for doc in {*source_docs, *(e["doc"] for e in events)}},
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-claims", action="store_true", help="Skip the claim ledger (needs TigerGraph).")
    args = parser.parse_args()
    documents, _ = read_corpus(RESOURCES / "corpus.jsonl")
    graph, titles, claim_info = build_graph(documents)
    write(OUT / "graph.json", graph)
    summary = export_runs(titles)
    write(OUT / "site.json", site(summary))
    if not args.no_claims:
        export_claims(claim_info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
