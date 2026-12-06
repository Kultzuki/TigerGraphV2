"""Automated Round 2 submission bundle verifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timedelta
from math import ceil
from pathlib import Path
from statistics import mean, median
from typing import Any
from uuid import UUID

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from public_eval import ANSWER_FIELDS, STATUSES, TOKEN_FIELDS, read_gold, read_jsonl, strings  # noqa: E402

REQUIRED_SUBMISSION_FILES = (
    "answers_public.jsonl",
    "answers_hidden.jsonl",
    "metrics.json",
    "graph_counts.json",
    "tigergraph_public.requests.jsonl",
    "tigergraph_hidden.requests.jsonl",
)

MANIFEST_PARITY_KEYS = (
    "source_sha256",
    "source_commit",
    "graph",
    "agent",
    "model",
    "model_host",
    "provider",
    "temperature",
    "thinking",
    "thinking_param",
    "reasoning_effort",
    "seed",
    "followups",
    "followup_rounds",
    "passage_rank",
    "session_affinity",
    "limits",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _approx_equal(actual: Any, expected: float, eps: float = 1e-6) -> bool:
    return isinstance(actual, (int, float)) and not isinstance(actual, bool) and abs(float(actual) - expected) <= eps


def _validate_graph_counts(
    submission_dir: Path,
    corpus_sha: str,
    errors: list[str],
) -> dict[str, Any]:
    path = submission_dir / "graph_counts.json"
    try:
        gc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"graph_counts.json: failed to parse JSON ({exc})")
        return {}
    if not isinstance(gc, dict):
        errors.append("graph_counts.json: root must be a JSON object.")
        return {}

    for key in ("graph", "engine_version", "corpus_sha256"):
        if not isinstance(gc.get(key), str) or not gc[key].strip():
            errors.append(f"graph_counts.json: missing or empty '{key}'.")

    if gc.get("corpus_sha256") and gc["corpus_sha256"] != corpus_sha:
        errors.append(
            f"graph_counts.json: corpus_sha256 mismatch ({gc['corpus_sha256']} != {corpus_sha})."
        )

    vertices = gc.get("vertices")
    edges = gc.get("edges")
    if not isinstance(vertices, dict) or not vertices:
        errors.append("graph_counts.json: missing or empty 'vertices' map.")
    else:
        for vtype in ("Document", "Passage", "EvidenceClaim", "Event", "EventSeries"):
            val = vertices.get(vtype)
            if type(val) is not int or val <= 0:
                errors.append(f"graph_counts.json: expected positive int for vertices[{vtype!r}], got {val!r}.")
        for marker in ("Round2Build", "Round2EvidenceBuild", "Round2HippoBuild"):
            val = vertices.get(marker)
            if val != 1:
                errors.append(f"graph_counts.json: expected vertices[{marker!r}] == 1, got {val!r}.")

    if not isinstance(edges, dict) or not edges:
        errors.append("graph_counts.json: missing or empty 'edges' map.")
    else:
        if any(type(v) is not int or v < 0 for v in edges.values()):
            errors.append("graph_counts.json: all edge counts must be non-negative integers.")
        else:
            edge_sum = sum(edges.values())
            verified_rel = gc.get("verified_relationships")
            if type(verified_rel) is not int or verified_rel != edge_sum:
                errors.append(
                    f"graph_counts.json: verified_relationships ({verified_rel!r}) != sum(edges) ({edge_sum})."
                )

    if type(gc.get("live_claim_readbacks")) is not int or gc["live_claim_readbacks"] <= 0:
        errors.append(f"graph_counts.json: live_claim_readbacks must be positive int, got {gc.get('live_claim_readbacks')!r}.")
    if not isinstance(gc.get("live_hipporag_check"), dict) or not gc["live_hipporag_check"]:
        errors.append("graph_counts.json: missing or empty 'live_hipporag_check'.")

    return {
        "graph": gc.get("graph"),
        "engine_version": gc.get("engine_version"),
        "documents": vertices.get("Document") if isinstance(vertices, dict) else None,
        "passages": vertices.get("Passage") if isinstance(vertices, dict) else None,
        "evidence_claims": vertices.get("EvidenceClaim") if isinstance(vertices, dict) else None,
        "verified_relationships": gc.get("verified_relationships"),
    }


def _validate_split(
    split: str,
    answers_path: Path,
    request_log_path: Path,
    corpus: dict[str, str],
    *,
    expected_count: int,
    expected_qids: list[str] | None,
    errors: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        rows = read_jsonl(answers_path)
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"{split}: failed to read {answers_path.name} ({exc})")
        return [], {}

    if len(rows) != expected_count:
        errors.append(f"{split}: expected {expected_count} answers, got {len(rows)}.")

    seen_qids: set[str] = set()
    ordered_qids: list[str] = []
    tg_events: list[dict[str, Any]] = []
    total_model_calls = 0
    total_tg_calls = 0
    answers_with_tg = 0

    for idx, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            errors.append(f"{split}: line {idx} is not a JSON object.")
            continue
        qid = row.get("qid")
        if not isinstance(qid, str) or not qid.strip():
            errors.append(f"{split}: line {idx} has missing/invalid qid.")
            qid = f"line-{idx}"
        else:
            if qid in seen_qids:
                errors.append(f"{split}: duplicate qid {qid!r}.")
            seen_qids.add(qid)
            ordered_qids.append(qid)

        if set(row.keys()) != ANSWER_FIELDS:
            missing = sorted(ANSWER_FIELDS - set(row.keys()))
            extra = sorted(set(row.keys()) - ANSWER_FIELDS)
            errors.append(f"{split}/{qid}: schema keys mismatch (missing={missing}, extra={extra}).")
            continue

        if row["status"] not in STATUSES:
            errors.append(f"{split}/{qid}: invalid status {row['status']!r}.")
        if row["answer"] is None or (isinstance(row["answer"], str) and not row["answer"].strip()):
            errors.append(f"{split}/{qid}: answer must be non-null and non-empty.")
        if not isinstance(row["explanation"], str) or not row["explanation"].strip():
            errors.append(f"{split}/{qid}: explanation must be a non-empty string.")

        citations = row["citations"]
        if (
            not isinstance(citations, list)
            or any(not isinstance(d, str) or d not in corpus for d in citations)
            or len(set(citations)) != len(citations)
        ):
            errors.append(f"{split}/{qid}: invalid or unknown citations {citations!r}.")

        trace = row["trace"]
        if not isinstance(trace, list) or not trace:
            errors.append(f"{split}/{qid}: missing or empty trace.")
            continue

        step_ms_sum = 0
        row_tg_steps = 0
        row_llm_steps = 0
        row_tokens = dict.fromkeys(TOKEN_FIELDS, 0)
        verified_facts: list[dict[str, Any]] = []
        answer_strings = set(strings(row["answer"]))

        for expected_step, step in enumerate(trace, 1):
            if not isinstance(step, dict):
                errors.append(f"{split}/{qid}: trace step {expected_step} is not an object.")
                continue
            if (
                step.get("step") != expected_step
                or type(step.get("tigergraph")) is not bool
                or not isinstance(step.get("tool"), str)
                or not step["tool"].strip()
                or type(step.get("ms")) is not int
                or step["ms"] < 0
            ):
                errors.append(f"{split}/{qid}: invalid trace step {expected_step}.")
                continue
            step_ms_sum += step["ms"]

            if step["tigergraph"]:
                row_tg_steps += 1
                try:
                    inv = UUID(str(step.get("invocation_id", "")))
                    if inv.version != 4:
                        raise ValueError("not UUIDv4")
                except ValueError:
                    errors.append(f"{split}/{qid}: step {expected_step} has invalid UUIDv4 invocation_id.")
                try:
                    ts = datetime.fromisoformat(str(step.get("timestamp", "")))
                    if ts.utcoffset() != timedelta(0):
                        raise ValueError("not UTC")
                except ValueError:
                    errors.append(f"{split}/{qid}: step {expected_step} has invalid UTC timestamp.")
                if (
                    not isinstance(step.get("query"), str)
                    or not step["query"].strip()
                    or not isinstance(step.get("params"), dict)
                    or type(step.get("rows")) is not int
                    or step["rows"] < 0
                ):
                    errors.append(f"{split}/{qid}: step {expected_step} has invalid TigerGraph fields.")
                if "error" in step:
                    errors.append(f"{split}/{qid}: step {expected_step} contains an error in completed trace.")
                tg_events.append({"qid": qid, **step})

            if any(k in step for k in TOKEN_FIELDS):
                row_llm_steps += 1
                for k in TOKEN_FIELDS:
                    val = step.get(k)
                    if type(val) is not int or val < 0:
                        errors.append(f"{split}/{qid}: step {expected_step} has invalid {k}.")
                    else:
                        row_tokens[k] += val

            if step["tool"] in {"verified_quote", "verified_claim_quote"}:
                doc_id = step.get("doc_id")
                start = step.get("start_offset")
                end = step.get("end_offset")
                if (
                    not isinstance(doc_id, str)
                    or doc_id not in corpus
                    or type(start) is not int
                    or type(end) is not int
                    or not (0 <= start < end <= len(corpus[doc_id]))
                ):
                    errors.append(f"{split}/{qid}: step {expected_step} has invalid quote span.")
                else:
                    quote = corpus[doc_id][start:end]
                    if step["tool"] == "verified_quote" and (quote not in answer_strings or doc_id not in citations):
                        errors.append(f"{split}/{qid}: verified_quote missing from answer or citations.")
                    if step["tool"] == "verified_claim_quote" and (
                        quote not in row["explanation"] or doc_id not in citations
                    ):
                        errors.append(f"{split}/{qid}: verified_claim_quote missing from explanation or citations.")

            if "evidence_doc_ids" in step:
                ev_docs = step["evidence_doc_ids"]
                if not isinstance(ev_docs, list) or not (set(ev_docs) <= corpus.keys()):
                    errors.append(f"{split}/{qid}: step {expected_step} has unknown evidence_doc_ids.")

            if step["tool"] == "verified_fact":
                verified_facts.append(step)

        if row_tg_steps < 1:
            errors.append(f"{split}/{qid}: missing TigerGraph trace step.")
        else:
            answers_with_tg += 1
        if row_llm_steps < 1:
            errors.append(f"{split}/{qid}: missing LLM trace step.")

        for k in TOKEN_FIELDS:
            if type(row[k]) is not int or row[k] != row_tokens[k]:
                errors.append(f"{split}/{qid}: {k} ({row[k]!r}) != trace sum ({row_tokens[k]}).")

        if type(row["latency_ms"]) is not int or row["latency_ms"] < step_ms_sum:
            errors.append(
                f"{split}/{qid}: latency_ms ({row['latency_ms']!r}) < sum(step.ms) ({step_ms_sum})."
            )

        if not verified_facts:
            errors.append(f"{split}/{qid}: missing verified_fact trace step.")
        else:
            fact_cits = {d for f in verified_facts for d in (f.get("citations") or ())}
            # Rendered qualifiers of a fact carry their own documents (verified_fact.qualifiers[].citations).
            fact_cits |= {d for f in verified_facts for q in (f.get("qualifiers") or ()) for d in (q.get("citations") or ())}
            if set(citations) != fact_cits:
                errors.append(
                    f"{split}/{qid}: citations {sorted(citations)} != verified_fact union {sorted(fact_cits)}."
                )

        total_model_calls += row_llm_steps
        total_tg_calls += row_tg_steps

    if expected_qids is not None and ordered_qids != expected_qids:
        errors.append(f"{split}: ordered QIDs do not match expected gold question list.")

    # 1-to-1 request log reconciliation
    try:
        log_entries = read_jsonl(request_log_path)
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"{split}: failed to read {request_log_path.name} ({exc})")
        log_entries = []

    if log_entries != tg_events:
        errors.append(
            f"{split}: {request_log_path.name} ({len(log_entries)} entries) does not match "
            f"trace TigerGraph steps ({len(tg_events)} entries) 1-to-1."
        )
    inv_ids = [e.get("invocation_id") for e in log_entries if isinstance(e, dict)]
    if len(set(inv_ids)) != len(inv_ids):
        errors.append(f"{split}: duplicate invocation_id found in {request_log_path.name}.")

    stats: dict[str, Any] = {}
    if rows:
        count = len(rows)
        latencies = sorted(r["latency_ms"] for r in rows if type(r.get("latency_ms")) is int)
        in_tot = sum(r["input_tokens"] for r in rows if type(r.get("input_tokens")) is int)
        out_tot = sum(r["output_tokens"] for r in rows if type(r.get("output_tokens")) is int)
        stats = {
            "questions": count,
            "not_in_corpus_answers": sum(1 for r in rows if r.get("status") == "not_in_corpus"),
            "input_tokens_total": in_tot,
            "output_tokens_total": out_tot,
            "tokens_per_question_avg": (in_tot + out_tot) / count,
            "latency_ms_avg": mean(latencies) if latencies else 0.0,
            "latency_ms_p50": median(latencies) if latencies else 0.0,
            "latency_ms_p95": latencies[ceil(0.95 * len(latencies)) - 1] if latencies else 0,
            "llm_calls_per_question_avg": total_model_calls / count,
            "tigergraph_queries_per_question_avg": total_tg_calls / count,
            "trace_steps_per_question_avg": mean(len(r.get("trace") or ()) for r in rows),
            "answers_with_tigergraph_step": answers_with_tg,
            "sum_latency_ms": sum(latencies),
            "request_log_entries": len(log_entries),
        }
    return rows, stats


def _validate_metrics(
    submission_dir: Path,
    computed_by_split: dict[str, dict[str, Any]],
    errors: list[str],
) -> dict[str, Any]:
    path = submission_dir / "metrics.json"
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"metrics.json: failed to parse JSON ({exc})")
        return {}
    if not isinstance(m, dict):
        errors.append("metrics.json: root must be a JSON object.")
        return {}

    for split in ("public", "hidden"):
        if not isinstance(m.get(split), dict):
            errors.append(f"metrics.json: missing '{split}' object.")
            continue
        sec = m[split]
        comp = computed_by_split.get(split) or {}

        if split == "hidden":
            if sec.get("accuracy_pct") is not None:
                errors.append(f"metrics.json: hidden.accuracy_pct must be null, got {sec.get('accuracy_pct')!r}.")
        else:
            acc = sec.get("accuracy_pct")
            if not isinstance(acc, (int, float)) or isinstance(acc, bool) or not (0.0 <= float(acc) <= 100.0):
                errors.append(f"metrics.json: public.accuracy_pct must be in [0, 100], got {acc!r}.")
            if not isinstance(sec.get("accuracy_method"), str) or not sec["accuracy_method"].strip():
                errors.append("metrics.json: public.accuracy_method must be a non-empty string.")

        int_fields = (
            "questions",
            "not_in_corpus_answers",
            "input_tokens_total",
            "output_tokens_total",
            "answers_with_tigergraph_step",
        )
        for field in int_fields:
            if field in comp and sec.get(field) != comp[field]:
                errors.append(f"metrics.json: {split}.{field} ({sec.get(field)!r}) != recomputed ({comp[field]!r}).")

        float_fields = (
            "tokens_per_question_avg",
            "latency_ms_avg",
            "latency_ms_p50",
            "latency_ms_p95",
            "llm_calls_per_question_avg",
            "tigergraph_queries_per_question_avg",
            "trace_steps_per_question_avg",
        )
        for field in float_fields:
            if field in comp and not _approx_equal(sec.get(field), float(comp[field])):
                errors.append(
                    f"metrics.json: {split}.{field} ({sec.get(field)!r}) != recomputed ({comp[field]!r})."
                )

        cost = sec.get("cost_usd_total")
        if not isinstance(cost, (int, float)) or isinstance(cost, bool) or float(cost) < 0:
            errors.append(f"metrics.json: {split}.cost_usd_total must be non-negative, got {cost!r}.")

        run_s = sec.get("total_run_time_s")
        min_s = comp.get("sum_latency_ms", 0) / 1000.0
        if not isinstance(run_s, (int, float)) or isinstance(run_s, bool) or float(run_s) < min_s - 1e-6:
            errors.append(
                f"metrics.json: {split}.total_run_time_s ({run_s!r}) < sum(latency_ms)/1000 ({min_s:.3f})."
            )

    return m


def _validate_manifests_and_tag(
    submission_dir: Path,
    tag: str | None,
    repo_root: Path,
    errors: list[str],
) -> dict[str, Any]:
    pub_path = submission_dir / "public.run.json"
    hid_path = submission_dir / "hidden.run.json"
    info: dict[str, Any] = {"manifests_present": pub_path.is_file() and hid_path.is_file()}

    pub_meta = hid_meta = None
    if pub_path.is_file() and hid_path.is_file():
        try:
            pub_meta = json.loads(pub_path.read_text(encoding="utf-8"))
            hid_meta = json.loads(hid_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"manifests: failed to parse run.json ({exc})")
            return info
        for key in MANIFEST_PARITY_KEYS:
            if pub_meta.get(key) != hid_meta.get(key):
                errors.append(
                    f"manifests: mismatch on {key!r} (public={pub_meta.get(key)!r}, hidden={hid_meta.get(key)!r})."
                )
        info["source_commit"] = pub_meta.get("source_commit")
        info["model"] = pub_meta.get("model")
        info["graph"] = pub_meta.get("graph")

    if tag:
        proc = subprocess.run(
            ["git", "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            errors.append(f"tag: git tag {tag!r} does not exist in {repo_root}.")
        else:
            tag_commit = proc.stdout.strip()
            info["tag"] = tag
            info["tag_commit"] = tag_commit
            if pub_meta is None or hid_meta is None:
                errors.append(f"tag: cannot verify tag {tag!r} without public.run.json and hidden.run.json.")
            else:
                if pub_meta.get("source_commit") != tag_commit or hid_meta.get("source_commit") != tag_commit:
                    errors.append(
                        f"tag: {tag!r} resolves to {tag_commit}, but manifests recorded "
                        f"public={pub_meta.get('source_commit')!r}, hidden={hid_meta.get('source_commit')!r}."
                    )
    return info


def check_submission(
    submission_dir: Path,
    corpus_path: Path,
    *,
    public_gold_path: Path | None = None,
    tag: str | None = None,
    expected_count: int = 50,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Verify every Round 2 brief format and reconciliation rule on a submission directory."""
    errors: list[str] = []
    sub_dir = Path(submission_dir)
    if not sub_dir.is_dir():
        return {"ok": False, "submission_dir": str(sub_dir), "errors": [f"Directory not found: {sub_dir}"], "checks": {}}

    missing_files = [name for name in REQUIRED_SUBMISSION_FILES if not (sub_dir / name).is_file()]
    if missing_files:
        errors.append(f"Missing required submission files: {missing_files}")
        return {"ok": False, "submission_dir": str(sub_dir), "errors": errors, "checks": {"missing_files": missing_files}}

    corpus_rows = read_jsonl(corpus_path)
    corpus = {row["doc_id"]: row["text"] for row in corpus_rows}
    corpus_sha = _sha256_file(corpus_path)

    expected_pub_qids: list[str] | None = None
    if public_gold_path is not None and public_gold_path.is_file():
        gold_rows = read_gold(public_gold_path) if expected_count == 50 else read_jsonl(public_gold_path)
        expected_pub_qids = [r["qid"] for r in gold_rows]

    gc_summary = _validate_graph_counts(sub_dir, corpus_sha, errors)

    computed: dict[str, dict[str, Any]] = {}
    for split in ("public", "hidden"):
        _, stats = _validate_split(
            split,
            sub_dir / f"answers_{split}.jsonl",
            sub_dir / f"tigergraph_{split}.requests.jsonl",
            corpus,
            expected_count=expected_count,
            expected_qids=expected_pub_qids if split == "public" else None,
            errors=errors,
        )
        computed[split] = stats

    _validate_metrics(sub_dir, computed, errors)
    manifest_info = _validate_manifests_and_tag(sub_dir, tag, repo_root or ROOT, errors)

    return {
        "ok": len(errors) == 0,
        "submission_dir": str(sub_dir),
        "errors": errors,
        "checks": {
            "graph_counts": gc_summary,
            "public": computed.get("public", {}),
            "hidden": computed.get("hidden", {}),
            "manifests": manifest_info,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission_dir", type=Path, help="Path to submission directory")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=ROOT / "hackathon-resources-round2/corpus.jsonl",
    )
    parser.add_argument(
        "--public-gold",
        type=Path,
        default=ROOT / "hackathon-resources-round2/questions_public.jsonl",
    )
    parser.add_argument("--tag", type=str, default=None, help="Verify manifests against this local Git tag")
    parser.add_argument("--expected-count", type=int, default=50, help="Expected answers per split (default: 50)")
    args = parser.parse_args(argv)

    pub_gold = args.public_gold if args.public_gold.is_file() else None
    report = check_submission(
        args.submission_dir,
        args.corpus,
        public_gold_path=pub_gold,
        tag=args.tag,
        expected_count=args.expected_count,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
