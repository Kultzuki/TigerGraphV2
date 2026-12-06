"""Export the data the web app reads: graph constellation, recorded runs, metrics, claim ledger.

Usage: uv run --locked python scripts/export_web_data.py [--no-claims]

Writes web/public/data/{site,graph,claims}.json and the public (submission/round2) and dev holdout
(outputs/v4-final/holdout, when present) run recordings, plus the three-pipeline comparison from
submission/round2/pipelines/summary.json. Hidden-set answers are never exported.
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
from statistics import mean, median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from round2.claim_build import build_claim_layer  # noqa: E402
from round2.config import CLAIM_CACHE_DIR  # noqa: E402
from round2.corpus import read_corpus  # noqa: E402
from round2.dataset import CorpusModel  # noqa: E402

OUT = ROOT / "web" / "public" / "data"
SUBMISSION = ROOT / "submission" / "round2"
# RAG, GraphRAG and Agentic GraphRAG on the public 50 (src/round2/baselines.py, ./run_baseline.sh).
PIPELINES = SUBMISSION / "pipelines" / "summary.json"
RESOURCES = ROOT / "hackathon-resources-round2"
DEV_FIXTURE = ROOT / "tests" / "fixtures" / "dev_v2_holdout.jsonl"
# The v4 dev holdout run (outputs/ is not committed). When it is absent the committed dev data
# (runs/dev.json, the dev block and dev examples of site.json) is kept as it is.
DEV_RUN = ROOT / "outputs" / "v4-final" / "holdout"
DEV_LABEL = "Dev holdout (40)"
REPO_URL = "https://github.com/Kultzuki/TigerGraphV2"
TAG = "round2-submission-v5.0"
VERSION = "v5.0"
# Display names for the model ids and hosts in the run manifests.
MODEL_NAMES = {
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast": "DeepSeek V4.1 Flash 1017 Fast",
}
HOST_NAMES = {
    "generativelanguage.googleapis.com": "Google Gemini API",
    "inference.baseten.co": "Baseten",
}
GOLDEN = math.pi * (3 - math.sqrt(5))

NODE_KINDS = ["event", "la28", "series", "film", "person", "source", "claim", "other"]
EDGE_KINDS = ["series", "about", "source", "succession", "director",
              "supersedes", "repeats", "corroborates", "contradicts", "clarifies"]
LINEAGE = {"ClaimSupersedes": "supersedes", "ClaimRepeats": "repeats", "ClaimCorroborates": "corroborates",
           "ClaimContradicts": "contradicts", "ClaimClarifies": "clarifies"}
# Category prefixes of tests/fixtures/dev_v2_holdout.jsonl.
EXAMPLE_GROUPS = (
    ("Sources disagree", ("la28_", "revised_results")),
    ("Olympics", ("athlete_career", "trend_across_games", "count_compare", "complete_list", "edition_near_miss",
                  "indirect_evidence")),
    ("Films & offices", ("films", "officeholders")),
    ("Article details", ("short_factual", "why_article_text")),
    ("Not in corpus", ("not_in_corpus", "partial")),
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


def edges_of(store: dict[str, Any], name: str) -> list[tuple[str, ...]]:
    """An edge list in sorted order: the graph stores some edge collections as sets, whose order
    changes with the string hash seed, and the layout must not."""
    return sorted(tuple(map(str, e)) for e in store.get(name, ()))


def build_graph(documents: list[Any]) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    corpus = CorpusModel(documents).graph
    schema_sha = hashlib.sha256((ROOT / "graph/evidence_schema.gsql").read_bytes()).hexdigest()
    claims, _ = build_claim_layer(documents, corpus, CLAIM_CACHE_DIR, schema_sha)
    V, E = corpus.vertices, corpus.edges
    docs = V["Document"]
    titles = {doc_id: str(attrs.get("title") or doc_id) for doc_id, attrs in docs.items()}
    games = V["GamesEdition"]
    record_doc = {record: doc for doc, record in edges_of(E, "DocumentHasRecord")}
    event_doc = {event: record_doc.get(record, record) for event, record in edges_of(E, "EventHasRecord")}
    events = V["Event"]
    series = V["EventSeries"]
    series_events: dict[str, list[str]] = defaultdict(list)
    for s_id, e_id in edges_of(E, "SeriesHasEvent"):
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
    term_office = {term: office for office, term in edges_of(E, "OfficeHasTerm")}
    for person, term in edges_of(E, "PersonHasTerm"):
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
    for doc_id, c_id in edges_of(claims.edges, "DocumentHasEvidenceClaim"):
        link(doc_id, f"c:{c_id}", "source")
    for e_id, c_id in edges_of(claims.edges, "EventHasEvidenceClaim"):
        link(f"c:{c_id}", event_doc.get(e_id) or f"e:{e_id}", "about")
    for edge, kind in LINEAGE.items():
        for a, b in edges_of(claims.edges, edge):
            link(f"c:{a}", f"c:{b}", kind)
    term_person = {term: person for person, term in edges_of(E, "PersonHasTerm")}
    for term, person in edges_of(E, "TermHasPredecessor"):
        link(person, term_person.get(term, ""), "succession")
    credits = V.get("FilmCredit", {})
    credit_person = dict(edges_of(E, "CreditIsPerson"))
    director_films: dict[str, list[str]] = defaultdict(list)
    for film, credit in edges_of(E, "FilmHasCredit"):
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


# Trace steps the app renders with their own fields. v3.7 added the checks (validate_answer,
# submit_rejected, set/apply_time_policy, coverage_check, graph_cache_hit). v4 adds the composer
# (compose and review_projection are LLM steps; compose_rejected reason/attempt; escalate_react
# reason/needs), absence_check query/rows, rate_limit_wait wait_ms and model_backoff error; LLM steps
# carry served_model, ratelimit, reasoning_tokens and cache_hit_tokens; validate_answer adds
# demoted_premise, qualifies_ignored, context_dropped and per-item computation_ignored; verified_fact
# adds qualifiers [{item, value, citations}]. Every field is optional in the app.
CHECK_STEPS = ("validate_answer", "submit_rejected", "set_time_policy", "apply_time_policy", "coverage_check",
               "graph_cache_hit", "verified_fact", "escalate_react", "compose_rejected", "absence_check")
NEW_STEPS = (*CHECK_STEPS, "compose", "review_projection", "rate_limit_wait", "model_backoff")
LIST_FIELDS = ("items", "answer_problems", "withheld_docs", "excluded_docs", "outputs", "asks", "gaps",
               "dropped", "dropped_items", "dropped_sentences", "dropped_explanation_sentences",
               "answer_text_ignored", "explanation_dropped", "demoted_premise", "qualifies_ignored",
               "context_dropped", "qualifiers", "needs")
# Lists of objects: keep the object entries only.
OBJECT_LISTS = ("items", "qualifiers", "needs", "qualifies_ignored", "context_dropped")
RUN_META = ("model", "model_host", "agent", "graph", "seed", "source_commit", "source_sha256", "started_at",
            "elapsed_ms", "model_calls", "graph_calls", "estimated_cost_usd", "cache_hit_rate_pct",
            "cache_hit_tokens", "statuses", "limits", "pricing_usd_per_m", "session_affinity", "rate_limits",
            "served_models", "pacing_wait_ms", "rate_limit_wait_ms")


def trace_steps(trace: Any) -> list[dict[str, Any]]:
    """Keep every field of every step; default only what the app indexes on (step, tool, tigergraph,
    ms), and normalise the list fields of the check steps so the app's fallbacks apply."""
    steps: list[dict[str, Any]] = []
    for index, step in enumerate(trace if isinstance(trace, list) else (), start=1):
        if not isinstance(step, dict):
            continue
        out = dict(step)
        out["step"] = step.get("step", index)
        out["tool"] = str(step.get("tool") or "unknown")
        out["tigergraph"] = bool(step.get("tigergraph"))
        out["ms"] = step["ms"] if isinstance(step.get("ms"), (int, float)) else 0
        if out["tool"] in CHECK_STEPS:
            for key in LIST_FIELDS:
                if key in out and not isinstance(out[key], list):
                    if out[key] is None:
                        del out[key]
                    else:
                        out[key] = [out[key]]
            for key in OBJECT_LISTS:
                if key in out:
                    out[key] = [item for item in out[key] if isinstance(item, dict)]
        steps.append(out)
    return steps


def model_label(meta: dict[str, Any]) -> str | None:
    model = meta.get("model")
    if not model:
        return None
    name = MODEL_NAMES.get(model, str(model))
    host = HOST_NAMES.get(str(meta.get("model_host") or ""), meta.get("model_host"))
    return f"{name} on {host}" if host else name


def run_file(path: Path) -> Path | None:
    """The run manifest: <dir>/run.json, else the newest answers-run-*/run.json beside the answers."""
    if (path / "run.json").is_file():
        return path / "run.json"
    found = sorted(path.glob("answers-run-*/run.json"), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def dev_available() -> bool:
    return (DEV_RUN / "answers.jsonl").is_file() and DEV_FIXTURE.is_file()


def export_runs(titles: dict[str, str]) -> dict[str, Any]:
    public_q = {r["qid"]: r for r in read_jsonl(RESOURCES / "questions_public.jsonl")}
    sources: dict[str, tuple[Path, Path | None, Path, dict[str, Any]]] = {
        "public": (SUBMISSION / "answers_public.jsonl", SUBMISSION / "public.run.json", SUBMISSION / "public.judge.json",
                   public_q),
    }
    if dev_available():
        dev_q = {r["qid"]: r for r in read_jsonl(DEV_FIXTURE)}
        sources["dev"] = (DEV_RUN / "answers.jsonl", run_file(DEV_RUN), DEV_RUN / "judge.json", dev_q)
    else:
        print(f"  dev: {DEV_RUN.relative_to(ROOT)} not found; keeping the committed runs/dev.json")
    summary: dict[str, Any] = {}
    for split, (answers_path, run_path, judge_path, questions) in sources.items():
        if not answers_path.is_file():
            continue
        run = json.loads(run_path.read_text()) if run_path and run_path.is_file() else {}
        judged = {r["qid"]: r for r in json.loads(judge_path.read_text())["rows"]} if judge_path.is_file() else {}
        rows = []
        new_steps: dict[str, int] = defaultdict(int)
        for row in read_jsonl(answers_path):
            q = questions.get(row["qid"], {})
            trace = trace_steps(row.get("trace"))
            for step in trace:
                if step["tool"] in NEW_STEPS:
                    new_steps[step["tool"]] += 1
            out = {**row, "question": q.get("question", ""), "trace": trace,
                   "citations": row.get("citations") or [], "input_tokens": row.get("input_tokens") or 0,
                   "output_tokens": row.get("output_tokens") or 0, "latency_ms": row.get("latency_ms") or 0}
            if split == "public":
                out["gold"] = {k: q.get(k) for k in ("status", "answer", "note", "gold_doc_ids")}
            else:
                out["gold"] = {"status": q.get("expected_status"), "answer": q.get("expected_facts"),
                               "note": q.get("category", ""), "gold_doc_ids": q.get("gold_doc_ids")}
            if row["qid"] in judged:
                j = judged[row["qid"]]
                out["judge"] = {k: j.get(k) for k in ("score", "method", "facts", "extra_items")}
            rows.append(out)
        meta = {k: run.get(k) for k in RUN_META if k in run}
        meta["model_label"] = model_label(run)
        if split == "dev":
            meta["label"] = DEV_LABEL
        write(OUT / "runs" / f"{split}.json", {"split": split, "meta": meta, "rows": rows})
        print(f"  {split}: {len(rows)} answers from {answers_path.relative_to(ROOT)}; v3.7/v4 steps: "
              + (", ".join(f"{k} {v}" for k, v in sorted(new_steps.items())) or "none"))
        summary[split] = {"questions": len(rows), "meta": meta, "rows": rows,
                          "judge": json.loads(judge_path.read_text()) if judge_path.is_file() else {}}
    return summary


def examples(dev_run: bool, previous: dict[str, Any]) -> list[dict[str, Any]]:
    if dev_run:
        dev = read_jsonl(DEV_FIXTURE)
        groups = []
        for label, prefixes in EXAMPLE_GROUPS:
            items = [{"qid": r["qid"], "split": "dev", "question": r["question"]}
                     for r in dev if str(r.get("category", "")).startswith(prefixes)]
            if items:
                groups.append({"label": label, "items": items})
    else:
        # Keep the dev examples that match the committed runs/dev.json.
        groups = [g for g in previous.get("examples") or () if all(i.get("split") == "dev" for i in g["items"])]
    public = [{"qid": r["qid"], "split": "public", "question": r["question"]}
              for r in read_jsonl(RESOURCES / "questions_public.jsonl")]
    groups.append({"label": "Public set", "items": public})
    return groups


def dev_block(run: dict[str, Any]) -> dict[str, Any]:
    """Headline dev numbers, recomputed from the dev answers the same way as submission metrics."""
    rows, judge, meta = run["rows"], run["judge"], run["meta"]
    count = len(rows)
    latency = sorted(r["latency_ms"] for r in rows)
    labeled = [r for r in rows if (r.get("gold") or {}).get("gold_doc_ids")]
    recall = [len(set(r["gold"]["gold_doc_ids"]) & set(r["citations"])) / len(set(r["gold"]["gold_doc_ids"]))
              for r in labeled]
    return {
        "label": DEV_LABEL, "questions": count, "accuracy_pct": judge.get("accuracy_pct"),
        "status_correct": judge.get("status_correct"),
        "fully_correct": judge.get("fully_correct"),
        "citation_recall_pct": round(100 * mean(recall), 2) if recall else None,
        "tokens_per_question_avg": round(sum(r["input_tokens"] + r["output_tokens"] for r in rows) / count, 2),
        "latency_ms_p50": median(latency), "latency_ms_p95": latency[math.ceil(0.95 * count) - 1],
        "cost_usd_total": meta.get("estimated_cost_usd"),
    }


def pipelines_block(previous: dict[str, Any]) -> dict[str, Any] | None:
    """RAG, GraphRAG and Agentic GraphRAG on the public 50, copied from pipelines/summary.json.

    Each pipeline keeps its summary.json name and fields; `_method` becomes the note. When the
    file is absent, the block already in site.json is kept.
    """
    if not PIPELINES.is_file():
        print(f"  pipelines: {PIPELINES.relative_to(ROOT)} not found; keeping the committed block")
        return previous.get("pipelines")
    summary = json.loads(PIPELINES.read_text())
    results = {name: entry for name, entry in summary.items() if not name.startswith("_") and isinstance(entry, dict)}
    note = summary.get("_method")
    print(f"  pipelines: {len(results)} from {PIPELINES.relative_to(ROOT)}")
    return {"source": str(PIPELINES.relative_to(ROOT)), "note": note if isinstance(note, str) else None,
            "results": results}


def site(run_summary: dict[str, Any]) -> dict[str, Any]:
    previous = json.loads((OUT / "site.json").read_text()) if (OUT / "site.json").is_file() else {}
    metrics = json.loads((SUBMISSION / "metrics.json").read_text())
    counts = json.loads((SUBMISSION / "graph_counts.json").read_text())
    judge_public = json.loads((SUBMISSION / "public.judge.json").read_text())
    gold = {r["qid"]: set(r.get("gold_doc_ids") or ()) for r in read_jsonl(RESOURCES / "questions_public.jsonl")}
    answers = {r["qid"]: set(r["citations"]) for r in read_jsonl(SUBMISSION / "answers_public.jsonl")}
    labeled = [q for q in gold if gold[q]]
    recall = sum(len(gold[q] & answers.get(q, set())) / len(gold[q]) for q in labeled) / len(labeled)
    cited = [q for q in labeled if answers.get(q)]
    precision = sum(len(gold[q] & answers[q]) / len(answers[q]) for q in cited) / len(cited)
    vertices = {k: v for k, v in counts["vertices"].items() if v and not k.startswith("Round2")}
    public_meta = run_summary.get("public", {}).get("meta") or {}
    dev_run = "dev" in run_summary
    runs = {split: s["questions"] for split, s in run_summary.items()}
    if not dev_run and (previous.get("runs") or {}).get("dev"):
        runs["dev"] = previous["runs"]["dev"]
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "name": "Meridian",
        "repo": REPO_URL,
        "tag": TAG,
        "version": VERSION,
        "commit": public_meta.get("source_commit"),
        "model": public_meta.get("model"),
        "model_label": public_meta.get("model_label"),
        "model_host": public_meta.get("model_host"),
        "agent": public_meta.get("agent"),
        "judge_model": judge_public.get("judge_model"),
        "graph": {
            "name": counts.get("graph"), "engine": counts.get("engine_version"),
            "vertices": vertices, "edges": counts["edges"],
            "total_vertices": sum(vertices.values()), "total_edges": sum(counts["edges"].values()),
            "verified_relationships": counts.get("verified_relationships"),
            "corpus_sha256": counts.get("corpus_sha256"),
        },
        # Hidden-set material stays in the submission bundle; the site shows public and dev only.
        "metrics": {split: m for split, m in metrics.items() if split != "hidden"},
        "public_quality": {
            "accuracy_pct": judge_public["accuracy_pct"], "status_correct": judge_public["status_correct"],
            "fully_correct": judge_public["fully_correct"], "citation_precision": round(precision, 4),
            "citation_recall": round(recall, 4),
        },
        "dev": dev_block(run_summary["dev"]) if dev_run else previous.get("dev"),
        "accuracy_method": metrics["public"].get("accuracy_method"),
        "pipelines": pipelines_block(previous),
        "runs": runs,
        "examples": examples(dev_run, previous),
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
