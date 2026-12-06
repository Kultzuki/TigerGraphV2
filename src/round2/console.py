"""Live single-question runner and zero-dependency stdlib web console for Round 2."""

from __future__ import annotations

import json
import re
import sys
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import mkdtemp
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from pyTigerGraph.common.exception import TigerGraphException
from requests.exceptions import RequestException

from .claim_resolution import build_resolution_notes, cutoff, resolve_ledger
from .config import ROOT, LocalModelSettings, Settings
from .evidence_tools import EvidenceTools
from .graph import GraphError, connect
from .grounding import normalize_typography
from .local_models import warmup_local_models
from .model import AgentError, Model, ModelSettings
from .ratelimit import RateLimiter
from .agents import agent_class
from .react_agent import ReActAgent
from .source_records import EDGE_TO_RELATION
from .tools import CorpusCatalog, load_corpus_catalog
from .trace import GraphCallLimit, TraceRecorder

STATIC_HTML_PATH = Path(__file__).resolve().parent / "static" / "console.html"
MAX_REQUEST_BODY_BYTES = 2 * 1024 * 1024
CLAIM_LINEAGE_EDGE_TYPES = (
    "ClaimClarifies",
    "ClaimContradicts",
    "ClaimCorroborates",
    "ClaimRepeats",
    "ClaimSupersedes",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _sanitize_qid(qid: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", qid.strip()).strip(".-")
    return cleaned[:48] or "live"


def compute_answer_metrics(record: dict[str, Any], cfg: ModelSettings) -> dict[str, Any]:
    """Compute cache-hit rate and estimated USD cost for a single answer record."""
    input_tokens = int(record.get("input_tokens") or 0)
    output_tokens = int(record.get("output_tokens") or 0)
    cache_hit_tokens = sum(
        int(step.get("cache_hit_tokens") or 0)
        for step in (record.get("trace") or ())
        if isinstance(step, dict)
    )
    cache_miss_tokens = max(0, input_tokens - cache_hit_tokens)
    cache_hit_rate_pct = round(100.0 * cache_hit_tokens / input_tokens, 2) if input_tokens > 0 else 0.0
    estimated_cost_usd = round(
        (
            cache_miss_tokens * cfg.input_price_per_m
            + cache_hit_tokens * cfg.cache_hit_price_per_m
            + output_tokens * cfg.output_price_per_m
        )
        / 1_000_000,
        6,
    )
    return {
        "cache_hit_tokens": cache_hit_tokens,
        "cache_miss_tokens": cache_miss_tokens,
        "cache_hit_rate_pct": cache_hit_rate_pct,
        "estimated_cost_usd": estimated_cost_usd,
    }


def build_proof_audit(record: dict[str, Any]) -> dict[str, Any]:
    """Summarize proof, grounding, direct-projection, table, and timing telemetry from a trace."""
    trace = [s for s in (record.get("trace") or ()) if isinstance(s, dict)]
    req_log = [e for e in (record.get("request_log_entries") or ()) if isinstance(e, dict)]

    direct_projections = [
        {"step": s.get("step"), "tool_name": s.get("tool_name"), "view": s.get("view"), "passed": bool(s.get("passed"))}
        for s in trace
        if s.get("tool") == "direct_projection"
    ]
    table_inspections = [
        {"step": s.get("step"), "doc_id": s.get("doc_id"), "mode": s.get("mode"), "ms": int(s.get("ms") or 0)}
        for s in trace
        if s.get("tool") == "inspect_tables"
    ]
    grounding_checks = [
        {
            "step": s.get("step"),
            "passed": bool(s.get("passed")),
            "ungrounded_numbers": list(s.get("ungrounded_numbers") or ()),
            "ungrounded_names": list(s.get("ungrounded_names") or ()),
        }
        for s in trace
        if s.get("tool") == "grounding_check"
    ]
    event_series_calls = [
        {"step": s.get("step"), "rows": int(s.get("rows") or 0), "ms": int(s.get("ms") or 0)}
        for s in trace
        if s.get("tigergraph") and s.get("query") == "tg_event_series_search"
    ]
    rerank_steps = [s for s in trace if s.get("tool") == "rerank_passages"]
    verified_facts = [s for s in trace if s.get("tool") == "verified_fact"]
    fact_cits = {d for f in verified_facts for d in (f.get("citations") or ()) if isinstance(d, str)}
    ans_cits = {d for d in (record.get("citations") or ()) if isinstance(d, str)}

    tg_steps = [s for s in trace if s.get("tigergraph")]
    tg_ms = sum(int(s.get("ms") or 0) for s in tg_steps)
    llm_ms = sum(int(s.get("ms") or 0) for s in trace if "input_tokens" in s)
    local_ms = sum(
        int(s.get("ms") or 0)
        for s in trace
        if s.get("tool") in {"embed_query", "rerank_passages", "hipporag_lexical_seeds"}
    )
    tg_inv_ids = [s.get("invocation_id") for s in tg_steps if s.get("invocation_id")]
    log_inv_ids = [e.get("invocation_id") for e in req_log if e.get("invocation_id")]

    return {
        "direct_projection_hit": any(dp["passed"] for dp in direct_projections),
        "direct_projections": direct_projections,
        "table_inspections": table_inspections,
        "grounding_checks": grounding_checks,
        "grounding_all_passed": all(g["passed"] for g in grounding_checks) if grounding_checks else True,
        "event_series_calls": event_series_calls,
        "rerank_calls": len(rerank_steps),
        "verified_fact_count": len(verified_facts),
        "citation_union_match": ans_cits == fact_cits if verified_facts else False,
        "request_log_1to1_match": (tg_inv_ids == log_inv_ids) if req_log else None,
        "tg_query_count": len(tg_steps),
        "llm_call_count": sum(1 for s in trace if "input_tokens" in s),
        "latency_breakdown_ms": {
            "tigergraph": tg_ms,
            "llm": llm_ms,
            "local_models": local_ms,
            "total": int(record.get("latency_ms") or 0),
        },
    }


def run_live_ask(
    settings: Settings,
    question: str,
    *,
    qid: str = "live-001",
    cfg: ModelSettings | None = None,
    log_root: Path | None = None,
    connect_fn: Callable[[Settings], Any] = connect,
    catalog_loader: Callable[[Any], CorpusCatalog] = load_corpus_catalog,
    model_cls: type[Model] = Model,
    agent_cls: type[ReActAgent] | None = None,
    catalog: CorpusCatalog | None = None,
    session_id: str | None = None,
    limiter: RateLimiter | None = None,
) -> dict[str, Any]:
    """Run one question live against TigerGraph and return the full 9-field record + metrics."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a nonempty string.")
    if not isinstance(qid, str) or not qid.strip():
        raise ValueError("qid must be a nonempty string.")

    question_text = question.strip()
    qid_text = qid.strip()
    model_cfg = cfg if cfg is not None else ModelSettings.load()
    out_root = log_root if log_root is not None else (ROOT / "outputs" / "live-ask")
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"{_sanitize_qid(qid_text)}-", dir=out_root)).resolve()
    request_log = run_dir / "tigergraph.requests.jsonl"
    request_log.touch()

    with connect_fn(settings) as conn:
        # Load catalog outside TraceRecorder so tigergraph.requests.jsonl matches trace steps 1-to-1.
        resolved_catalog = catalog if catalog is not None else catalog_loader(conn)
        trace = TraceRecorder(qid_text, request_log, max_graph_calls=model_cfg.max_graph_calls)
        if isinstance(model_cls, type) and issubclass(model_cls, Model):
            # One affinity value per invocation unless the caller (the console server) shares its own.
            model = model_cls(model_cfg, trace, session_id=session_id or uuid4().hex, limiter=limiter)
        else:
            model = model_cls(model_cfg, trace)
        cls = agent_cls or agent_class(model_cfg)
        record = cls(conn, trace, model, catalog=resolved_catalog).answer(question_text)

    (run_dir / "answer.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    metrics = compute_answer_metrics(record, model_cfg)
    request_log_entries = _read_jsonl(request_log)
    payload = {
        **record,
        **metrics,
        "request_log": str(request_log),
        "request_log_entries": request_log_entries,
        "model": model_cfg.model,
        "graph": settings.graph,
    }
    payload["proof_audit"] = build_proof_audit(payload)
    return payload


def _format_answer_value(answer: Any) -> str:
    if isinstance(answer, (list, dict)):
        return json.dumps(answer, ensure_ascii=False, indent=2)
    return str(answer)


def _trace_step_label(step: dict[str, Any]) -> str:
    if step.get("tigergraph"):
        return str(step.get("query") or step.get("tool") or "run_gsql")
    tool = str(step.get("tool") or "")
    if tool in {"select_tool", "inspect_coverage", "tool_error"} and step.get("tool_name"):
        return f"{tool}({step['tool_name']})"
    return tool


def format_ask_report(payload: dict[str, Any]) -> str:
    """Format a live-ask response as a clean terminal report with trace table and cost footer."""
    lines: list[str] = [
        f"=== Round 2 Live Ask [{payload.get('qid', 'live-001')}] | graph={payload.get('graph', '')} | model={payload.get('model', '')} ===",
        f"Status:      {payload.get('status', '')}",
        "Answer:",
        *[f"  {line}" for line in _format_answer_value(payload.get("answer")).splitlines()],
        f"Explanation: {payload.get('explanation', '')}",
        f"Citations:   {', '.join(payload.get('citations') or ()) or '(none)'}",
        "",
        "Trace:",
    ]

    headers = ("#", "tool/query", "TG?", "rows", "ms", "in_tok", "out_tok", "cache_hit")
    table_rows: list[tuple[str, ...]] = []
    for step in payload.get("trace") or ():
        if not isinstance(step, dict):
            continue
        is_tg = bool(step.get("tigergraph"))
        table_rows.append((
            str(step.get("step", "")),
            _trace_step_label(step),
            "yes" if is_tg else "no",
            str(step.get("rows", "")) if is_tg else "-",
            str(step.get("ms", 0)),
            str(step.get("input_tokens", "-")) if "input_tokens" in step else "-",
            str(step.get("output_tokens", "-")) if "output_tokens" in step else "-",
            str(step.get("cache_hit_tokens", "-")) if "cache_hit_tokens" in step else "-",
        ))

    widths = [
        max([len(h), *(len(r[idx]) for r in table_rows)])
        for idx, h in enumerate(headers)
    ]

    def _fmt_row(cols: tuple[str, ...]) -> str:
        formatted = []
        for idx, val in enumerate(cols):
            if idx in {1, 2}:
                formatted.append(val.ljust(widths[idx]))
            else:
                formatted.append(val.rjust(widths[idx]))
        return "  " + "  ".join(formatted)

    lines.append(_fmt_row(headers))
    lines.append("  " + "  ".join("-" * w for w in widths))
    for row in table_rows:
        lines.append(_fmt_row(row))

    in_tok = int(payload.get("input_tokens") or 0)
    out_tok = int(payload.get("output_tokens") or 0)
    cache_pct = float(payload.get("cache_hit_rate_pct") or 0.0)
    cost = float(payload.get("estimated_cost_usd") or 0.0)
    latency = int(payload.get("latency_ms") or 0)
    lines.extend([
        "",
        f"Latency: {latency} ms | Tokens: {in_tok} in / {out_tok} out | "
        f"Cache Hit: {cache_pct:.2f}% | Est. Cost: ${cost:.6f}",
        f"Request Log: {payload.get('request_log', '')}",
    ])
    return "\n".join(lines)


def extract_tg_query_sequence(row: dict[str, Any]) -> list[list[Any]]:
    return [
        [step.get("query"), step.get("params")]
        for step in (row.get("trace") or ())
        if isinstance(step, dict) and step.get("tigergraph")
    ]


def normalize_answer_value(value: Any) -> Any:
    value = normalize_typography(value)
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, list):
        return [normalize_answer_value(item) for item in value]
    if isinstance(value, dict):
        return {k: normalize_answer_value(v) for k, v in value.items()}
    return value


def citation_jaccard(submitted: set[str], live: set[str]) -> float:
    if not submitted and not live:
        return 1.0
    return len(submitted & live) / len(submitted | live)


def compute_reproduce_diff(submitted: dict[str, Any], live: dict[str, Any]) -> dict[str, Any]:
    """Compare a submitted Round 2 record against a fresh live rerun."""
    sub_cits = {c for c in (submitted.get("citations") or ()) if isinstance(c, str)}
    live_cits = {c for c in (live.get("citations") or ()) if isinstance(c, str)}
    sub_tg = extract_tg_query_sequence(submitted)
    live_tg = extract_tg_query_sequence(live)

    sub_lat = int(submitted.get("latency_ms") or 0)
    live_lat = int(live.get("latency_ms") or 0)
    sub_in = int(submitted.get("input_tokens") or 0)
    live_in = int(live.get("input_tokens") or 0)
    sub_out = int(submitted.get("output_tokens") or 0)
    live_out = int(live.get("output_tokens") or 0)

    return {
        "status_match": submitted.get("status") == live.get("status"),
        "citation_match": sub_cits == live_cits,
        "citation_jaccard": round(citation_jaccard(sub_cits, live_cits), 4),
        "tg_query_sequence_match": sub_tg == live_tg,
        "answer_match": normalize_answer_value(submitted.get("answer")) == normalize_answer_value(live.get("answer")),
        "submitted_citations": sorted(sub_cits),
        "live_citations": sorted(live_cits),
        "citations_only_in_submitted": sorted(sub_cits - live_cits),
        "citations_only_in_live": sorted(live_cits - sub_cits),
        "submitted_tg_queries": sub_tg,
        "live_tg_queries": live_tg,
        "latency_ms": {"submitted": sub_lat, "live": live_lat, "delta": live_lat - sub_lat},
        "input_tokens": {"submitted": sub_in, "live": live_in, "delta": live_in - sub_in},
        "output_tokens": {"submitted": sub_out, "live": live_out, "delta": live_out - sub_out},
        "total_tokens": {
            "submitted": sub_in + sub_out,
            "live": live_in + live_out,
            "delta": (live_in + live_out) - (sub_in + sub_out),
        },
    }


def safe_model_config(
    settings: Settings,
    cfg: ModelSettings,
    local_cfg: LocalModelSettings | None = None,
) -> dict[str, Any]:
    """Return an explicit non-secret allowlist of active runtime configuration."""
    payload: dict[str, Any] = {
        "graph": settings.graph,
        "model": cfg.model,
        "provider_host": urlsplit(cfg.url).hostname or "",
        "seed": cfg.seed,
        "thinking": cfg.thinking,
        "followups": cfg.followups,
        "passage_rank": cfg.passage_rank,
        "temperature": cfg.temperature,
        "limits": {
            "max_agent_turns": cfg.max_agent_turns,
            "max_model_calls": cfg.max_model_calls,
            "max_tool_calls": cfg.max_tool_calls,
            "max_graph_calls": cfg.max_graph_calls,
            "retries": cfg.retries,
            "timeout": cfg.timeout,
        },
        "pricing_usd_per_m": {
            "input": cfg.input_price_per_m,
            "cache_hit": cfg.cache_hit_price_per_m,
            "output": cfg.output_price_per_m,
        },
    }
    if local_cfg is not None:
        payload["local_models"] = {
            "embed_provider": local_cfg.embed_provider,
            "embed_model": local_cfg.embed_model,
            "embed_dim": local_cfg.embed_dim,
            "rerank_model": local_cfg.rerank_model,
            "device": local_cfg.device,
        }
    return payload


def _submission_sort_key(path: Path) -> tuple[tuple[int, ...], str]:
    nums = tuple(int(part) for part in re.findall(r"\d+", path.name))
    return (nums, path.name)


def _sanitized_run_meta(run_meta: dict[str, Any]) -> dict[str, Any]:
    allowed = (
        "graph",
        "model",
        "seed",
        "provider",
        "agent",
        "thinking",
        "followups",
        "passage_rank",
        "limits",
        "started_at",
        "questions",
        "statuses",
        "input_tokens",
        "cache_hit_tokens",
        "cache_miss_tokens",
        "cache_hit_rate_pct",
        "output_tokens",
        "pricing_usd_per_m",
        "estimated_cost_usd",
        "model_calls",
        "graph_calls",
        "state",
        "elapsed_ms",
        "source_commit",
        "source_sha256",
    )
    return {k: run_meta[k] for k in allowed if k in run_meta}


def _find_split_run_meta(sub_dir: Path, split: str) -> dict[str, Any]:
    direct = sub_dir / f"{split}.run.json"
    candidates = [direct] if direct.is_file() else sorted(sub_dir.glob(f"answers_{split}-run-*/run.json"))
    for path in reversed(candidates):
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                continue
    return {}


def _load_split_questions(sub_dir: Path, split: str, run_meta: dict[str, Any]) -> dict[str, str]:
    candidates: list[Path] = []
    q_file = run_meta.get("questions_file")
    if isinstance(q_file, str) and q_file.strip():
        candidates.append(Path(q_file))
    candidates.append(sub_dir / f"{split}_questions.jsonl")
    for path in candidates:
        if path.is_file():
            questions: dict[str, str] = {}
            for row in _read_jsonl(path):
                qid = row.get("qid")
                question = row.get("question")
                if isinstance(qid, str) and isinstance(question, str):
                    questions[qid] = question
            if questions:
                return questions
    return {}


def _load_split_request_logs(sub_dir: Path, split: str, run_meta: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    candidates: list[Path] = [sub_dir / f"tigergraph_{split}.requests.jsonl"]
    req_log = run_meta.get("request_log")
    if isinstance(req_log, str) and req_log.strip():
        candidates.append(Path(req_log))
    for path in candidates:
        if path.is_file():
            grouped: dict[str, list[dict[str, Any]]] = {}
            for entry in _read_jsonl(path):
                qid = entry.get("qid")
                if isinstance(qid, str):
                    grouped.setdefault(qid, []).append(entry)
            return grouped
    return {}


def discover_submissions(outputs_dir: Path, *, include_hidden: bool = False) -> list[dict[str, Any]]:
    """Discover recorded submission directories (and dev runs) under outputs/."""
    if not outputs_dir.is_dir():
        return []
    sub_dirs = sorted(
        (p for p in outputs_dir.iterdir() if p.is_dir() and p.name.startswith("submission-round2-")),
        key=_submission_sort_key,
        reverse=True,
    )
    dev_dirs = sorted(
        (
            p for p in outputs_dir.iterdir()
            if p.is_dir()
            and not p.name.startswith("submission-round2-")
            and (p / "answers_dev.jsonl").is_file()
        ),
        key=_submission_sort_key,
        reverse=True,
    )
    submissions: list[dict[str, Any]] = []
    for sub_dir in (*sub_dirs, *dev_dirs):
        metrics = None
        for mname in ("metrics.json", "summary.json"):
            metrics_path = sub_dir / mname
            if metrics_path.is_file():
                try:
                    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                    if isinstance(metrics, dict) and not include_hidden:
                        metrics = {k: v for k, v in metrics.items() if k != "hidden"}
                    break
                except (OSError, json.JSONDecodeError):
                    metrics = None

        splits: dict[str, Any] = {}
        for split in (("public", "hidden", "dev") if include_hidden else ("public", "dev")):
            answers_path = sub_dir / f"answers_{split}.jsonl"
            if not answers_path.is_file():
                continue
            raw_meta = _find_split_run_meta(sub_dir, split)
            questions_by_qid = _load_split_questions(sub_dir, split, raw_meta)
            req_logs_by_qid = _load_split_request_logs(sub_dir, split, raw_meta)
            rows: list[dict[str, Any]] = []
            for row in _read_jsonl(answers_path):
                qid = row.get("qid")
                trace = row.get("trace") or []
                in_tok = int(row.get("input_tokens") or 0)
                cache_hit = sum(
                    int(step.get("cache_hit_tokens") or 0)
                    for step in trace
                    if isinstance(step, dict)
                )
                enriched = {
                    **row,
                    "question": questions_by_qid.get(qid, ""),
                    "request_log_entries": req_logs_by_qid.get(qid, []),
                    "cache_hit_tokens": cache_hit,
                    "cache_hit_rate_pct": round(100.0 * cache_hit / in_tok, 2) if in_tok > 0 else 0.0,
                    "tg_query_count": sum(1 for step in trace if isinstance(step, dict) and step.get("tigergraph")),
                    "llm_call_count": sum(
                        1 for step in trace if isinstance(step, dict) and "input_tokens" in step
                    ),
                }
                enriched["proof_audit"] = build_proof_audit(enriched)
                rows.append(enriched)
            splits[split] = {
                "meta": _sanitized_run_meta(raw_meta),
                "rows": rows,
            }

        if splits or metrics is not None:
            submissions.append({
                "id": sub_dir.name,
                "metrics": metrics,
                "splits": splits,
            })
    return submissions


class ConsoleService:
    """Thread-safe service backing the Round 2 live judging console."""

    def __init__(
        self,
        settings: Settings,
        model_settings: ModelSettings,
        local_model_settings: LocalModelSettings | None = None,
        *,
        outputs_dir: Path | None = None,
        static_html_path: Path | None = None,
        connect_fn: Callable[[Settings], Any] = connect,
        catalog_loader: Callable[[Any], CorpusCatalog] = load_corpus_catalog,
        model_cls: type[Model] = Model,
        agent_cls: type[ReActAgent] | None = None,
        evidence_cls: type[EvidenceTools] = EvidenceTools,
    ) -> None:
        self.settings = settings
        self.model_settings = model_settings
        self.local_model_settings = local_model_settings
        self.outputs_dir = outputs_dir if outputs_dir is not None else (ROOT / "outputs")
        self.static_html_path = static_html_path if static_html_path is not None else STATIC_HTML_PATH
        self.connect_fn = connect_fn
        self.catalog_loader = catalog_loader
        self.model_cls = model_cls
        self.agent_cls = agent_cls
        self.evidence_cls = evidence_cls
        self._catalog_lock = threading.Lock()
        self._catalog_cache: CorpusCatalog | None = None
        # One affinity value and one shared rate limiter per server start.
        self.session_id = uuid4().hex
        self.limiter = RateLimiter.from_settings(model_settings)

    def _get_catalog(self, conn: Any, *, refresh: bool = False) -> CorpusCatalog:
        with self._catalog_lock:
            if self._catalog_cache is None or refresh:
                self._catalog_cache = self.catalog_loader(conn)
            return self._catalog_cache

    def _latest_metrics(self) -> dict[str, Any] | None:
        if not self.outputs_dir.is_dir():
            return None
        sub_dirs = sorted(
            (p for p in self.outputs_dir.iterdir() if p.is_dir() and p.name.startswith("submission-round2-")),
            key=_submission_sort_key,
            reverse=True,
        )
        for sub_dir in sub_dirs:
            metrics_path = sub_dir / "metrics.json"
            if metrics_path.is_file():
                try:
                    return {
                        "id": sub_dir.name,
                        "metrics": json.loads(metrics_path.read_text(encoding="utf-8")),
                    }
                except (OSError, json.JSONDecodeError):
                    continue
        return None

    def get_stats(self, *, refresh: bool = False) -> dict[str, Any]:
        with self.connect_fn(self.settings) as conn:
            raw_vertices = conn.getVertexCount("*", realtime=True)
            vertices = {
                str(k): int(v)
                for k, v in sorted((raw_vertices or {}).items())
                if isinstance(v, (int, float))
            }
            edges = self._fetch_edge_counts(conn)
            try:
                engine_version = conn.getVer()
            except Exception:
                engine_version = None
            catalog = self._get_catalog(conn, refresh=refresh)

        highlights = {
            "total_vertices": sum(vertices.values()),
            "total_edges": sum(edges.values()),
            "documents": vertices.get("Document", 0),
            "passages": vertices.get("Passage", 0),
            "event_series": vertices.get("EventSeries", 0),
            "evidence_claims": vertices.get("EvidenceClaim", 0),
            "claim_lineage_edges": sum(edges.get(name, 0) for name in CLAIM_LINEAGE_EDGE_TYPES),
            "hipporag_mention_edges": sum(
                count for name, count in edges.items() if name.startswith("PassageMentions")
            ),
            "vector_indexes": ["Passage.emb", "EventSeries.emb"],
        }
        return {
            "graph": {
                "name": self.settings.graph,
                "engine_version": engine_version,
                **highlights,
            },
            "vertices": vertices,
            "edges": edges,
            "catalog": {
                "summer_years": list(catalog.summer_years),
                "winter_years": list(catalog.winter_years),
                "sports": list(catalog.sports),
                "disciplines": list(catalog.disciplines),
            },
            "model_config": safe_model_config(self.settings, self.model_settings, self.local_model_settings),
            "latest_submission": self._latest_metrics(),
        }

    def _fetch_edge_counts(self, conn: Any) -> dict[str, int]:
        try:
            res = conn.runInstalledQuery("round2_edge_counts", params={}, timeout=30_000)
            if isinstance(res, list) and res and isinstance(res[0], dict) and isinstance(res[0].get("rows"), list):
                return {
                    str(row["edge_type"]): int(row["edge_count"])
                    for row in sorted(res[0]["rows"], key=lambda r: str(r.get("edge_type", "")))
                    if isinstance(row, dict) and row.get("edge_type") is not None
                }
        except Exception:
            pass
        raw_edges = conn.getEdgeCount("*")
        return {
            str(k): int(v)
            for k, v in sorted((raw_edges or {}).items())
            if isinstance(v, (int, float))
        }

    def get_runs(self) -> dict[str, Any]:
        return {"submissions": discover_submissions(self.outputs_dir)}

    def get_claims(
        self,
        *,
        doc_id: str = "",
        topic: str = "",
        mode: str = "current",
        at: str | None = None,
    ) -> dict[str, Any]:
        """Fetch live EvidenceClaim vertices, 5 lineage edge types, and bi-temporal resolution from TigerGraph."""
        resolved_mode = (mode or "current").strip()
        resolved_at = at.strip() if isinstance(at, str) and at.strip() else None
        cutoff_iso, cutoff_epoch = cutoff(resolved_mode, resolved_at)

        with self.connect_fn(self.settings) as conn:
            raw_claims = conn.getVertices("EvidenceClaim", limit=500) or []
            all_docs: list[str] = []
            topics_by_doc: dict[str, set[str]] = {}
            dates_by_topic: dict[str, list[str]] = {}
            docs_by_topic: dict[str, set[str]] = {}
            count_by_topic: dict[str, int] = {}

            for item in raw_claims:
                attrs = item.get("attributes") if isinstance(item, dict) else None
                if not isinstance(attrs, dict):
                    continue
                d_id = str(attrs.get("doc_id") or "")
                t_key = str(attrs.get("topic_key") or "general")
                pub = str(attrs.get("published_at") or "")
                if d_id:
                    all_docs.append(d_id)
                    topics_by_doc.setdefault(d_id, set()).add(t_key)
                    docs_by_topic.setdefault(t_key, set()).add(d_id)
                count_by_topic[t_key] = count_by_topic.get(t_key, 0) + 1
                if pub:
                    dates_by_topic.setdefault(t_key, []).append(pub)

            clusters = [
                {
                    "id": t_key,
                    "label": t_key.replace("_", " ").replace("-", " ").title(),
                    "doc_ids": sorted(docs_by_topic.get(t_key, ())),
                    "claim_count": count_by_topic.get(t_key, 0),
                    "min_published_at": min(dates_by_topic.get(t_key, ("",))),
                    "max_published_at": max(dates_by_topic.get(t_key, ("",))),
                }
                for t_key in sorted(count_by_topic)
            ]

            seed_docs = [doc_id.strip()] if doc_id.strip() else (
                sorted(docs_by_topic.get(topic.strip(), ())) if topic.strip() else sorted(set(all_docs))
            )
            seeds = [[d, "Document"] for d in seed_docs]
            payload: dict[str, Any] = {}
            if seeds:
                res = conn.runInstalledQuery(
                    "tg_claim_ledger",
                    {
                        "seeds": seeds,
                        "topic_filter": topic.strip() if topic.strip() else "",
                        "known_cutoff": -1,
                        "expand_cluster": True,
                    },
                    timeout=30_000,
                )
                if isinstance(res, list) and res and isinstance(res[0], dict):
                    payload = res[0]

        raw_rows = payload.get("rows") or []
        raw_links = payload.get("links") or []
        links_by_claim: dict[str, list[dict[str, Any]]] = {}
        edges_out: list[dict[str, Any]] = []
        for link in raw_links:
            if not isinstance(link, dict):
                continue
            src = str(link.get("claim_id") or "")
            tgt = str(link.get("related_id") or "")
            edge_type = str(link.get("relation") or "")
            rel = EDGE_TO_RELATION.get(edge_type, edge_type.lower())
            tgt_doc = str(link.get("related_doc_id") or "")
            if src and tgt:
                links_by_claim.setdefault(src, []).append({
                    "relation": rel,
                    "related_id": tgt,
                    "doc_id": tgt_doc,
                })
                edges_out.append({
                    "source": src,
                    "target": tgt,
                    "relation": rel,
                    "edge_type": edge_type,
                    "target_doc_id": tgt_doc,
                })

        all_claims: list[dict[str, Any]] = []
        timeline_set: set[str] = set()
        for v in raw_rows:
            if not isinstance(v, dict):
                continue
            cid = str(v.get("v_id") or "")
            attrs = v.get("attributes") if isinstance(v.get("attributes"), dict) else {}
            pub_at = str(attrs.get("published_at") or "")
            eff_from = str(attrs.get("effective_from") or "")
            if pub_at:
                timeline_set.add(pub_at)
            if eff_from and "T" in eff_from:
                timeline_set.add(eff_from)
            all_claims.append({
                "claim_id": cid,
                "doc_id": str(attrs.get("doc_id") or ""),
                "passage_id": str(attrs.get("passage_id") or ""),
                "topic_key": str(attrs.get("topic_key") or ""),
                "claim_summary": str(attrs.get("claim_summary") or ""),
                "population_scope": str(attrs.get("population_scope") or ""),
                "value_text": str(attrs.get("value_text") or ""),
                "source_name": str(attrs.get("source_name") or ""),
                "source_class": str(attrs.get("source_class") or ""),
                "modality": str(attrs.get("modality") or ""),
                "published_at": pub_at,
                "published_epoch": int(attrs.get("published_epoch") or 0),
                "observed_at": str(attrs.get("observed_at") or ""),
                "effective_from": eff_from,
                "effective_until": str(attrs.get("effective_until") or ""),
                "valid_from_epoch": int(attrs.get("valid_from_epoch") if attrs.get("valid_from_epoch") is not None else -1),
                "valid_until_epoch": int(attrs.get("valid_until_epoch") if attrs.get("valid_until_epoch") is not None else -1),
                "exact_quote": str(attrs.get("exact_quote") or ""),
                "links": links_by_claim.get(cid, []),
            })

        excluded_docs: set[str] = set()
        if resolved_mode in {"known_by", "valid_at"} and cutoff_epoch >= 0:
            active_claims = []
            for c in all_claims:
                if c["published_epoch"] <= cutoff_epoch:
                    active_claims.append(c)
                else:
                    if c["doc_id"]:
                        excluded_docs.add(c["doc_id"])
        else:
            active_claims = list(all_claims)

        resolved_rows, verdicts = resolve_ledger(
            [dict(c) for c in active_claims],
            mode=resolved_mode,
            at=resolved_at,
        )
        notes = build_resolution_notes(resolved_rows, verdicts, mode=resolved_mode, at=resolved_at)
        resolved_by_id = {r["claim_id"]: r for r in resolved_rows}

        nodes_out: list[dict[str, Any]] = []
        for c in all_claims:
            res_c = resolved_by_id.get(c["claim_id"])
            nodes_out.append({
                "claim_id": c["claim_id"],
                "doc_id": c["doc_id"],
                "topic_key": c["topic_key"],
                "claim_summary": c["claim_summary"],
                "population_scope": c["population_scope"],
                "value_text": c["value_text"],
                "source_name": c["source_name"],
                "source_class": c["source_class"],
                "modality": c["modality"],
                "published_at": c["published_at"],
                "published_epoch": c["published_epoch"],
                "effective_from": c["effective_from"],
                "effective_until": c["effective_until"],
                "exact_quote": c["exact_quote"],
                "tier": int(res_c.get("tier", 0)) if res_c else 0,
                "disposition": str(res_c.get("disposition", "excluded_by_cutoff")) if res_c else "excluded_by_cutoff",
                "visible_at_cutoff": res_c is not None,
            })

        return {
            "mode": resolved_mode,
            "at": resolved_at,
            "cutoff_iso": cutoff_iso,
            "clusters": clusters,
            "nodes": nodes_out,
            "edges": edges_out,
            "verdicts": verdicts,
            "resolution_notes": notes,
            "excluded_by_cutoff_doc_ids": sorted(excluded_docs),
            "timeline_points": sorted(timeline_set),
        }

    def explore_hipporag(self, body: dict[str, Any]) -> dict[str, Any]:
        """Run live HippoRAG 2 PPR + optional EventSeries.emb search against TigerGraph."""
        if not isinstance(body, dict):
            raise ValueError("Request body must be a JSON object.")
        query = body.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Request body must include a nonempty 'query' string.")
        limit = max(1, min(int(body.get("limit") or 8), 16))
        document_kind = str(body.get("document_kind") or "").strip()
        lexical_only = bool(body.get("lexical_only", False))
        include_series = bool(body.get("include_series", True))

        out_root = self.outputs_dir / "live-ask" / "explore"
        out_root.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix="hippo-", dir=out_root)).resolve()
        request_log = run_dir / "tigergraph.requests.jsonl"
        request_log.touch()

        with self.connect_fn(self.settings) as conn:
            trace = TraceRecorder("explore-hipporag", request_log, max_graph_calls=12)
            ev = self.evidence_cls(conn, trace, local_cfg=self.local_model_settings)
            result = ev.hipporag_search(
                query.strip(),
                document_kind=document_kind,
                limit=limit,
                lexical_only=lexical_only,
            )
            series_hits: list[dict[str, Any]] = []
            if include_series:
                try:
                    series_hits = ev.search_event_series(
                        query.strip(),
                        sport=str(body.get("sport") or ""),
                        season=str(body.get("season") or ""),
                        gender=str(body.get("gender") or ""),
                        top_k=5,
                    )
                except (GraphError, ValueError, RuntimeError):
                    series_hits = []

        summary = result.summary or {}
        tg_steps = _read_jsonl(request_log)
        passages = [
            {
                "passage_id": r.get("passage_id"),
                "doc_id": r.get("doc_id"),
                "title": r.get("title"),
                "section": r.get("section"),
                "document_kind": r.get("document_kind"),
                "scores": r.get("scores") or {},
                "text": str(r.get("text") or "")[:450],
            }
            for r in result.rows
        ]
        return {
            "query": query.strip(),
            "passages": passages,
            "bridge_entities": list(summary.get("bridge_entities") or ()),
            "rerank_status": {
                "reranked": bool(summary.get("reranked", False)),
                "rerank_skipped_confident": bool(summary.get("rerank_skipped_confident", False)),
                "low_confidence_hits": bool(summary.get("low_confidence_hits", False)),
                "ppr_candidates": int(summary.get("ppr_candidates") or 0),
                "vector_seeds": int(summary.get("vector_seeds") or 0),
                "lexical_seeds": int(summary.get("lexical_seeds") or 0),
            },
            "linked_claim_events": list(summary.get("linked_claim_events") or ()),
            "linked_film_credits": list(summary.get("linked_film_credits") or ()),
            "event_series_suggestions": series_hits,
            "tg_steps": tg_steps,
        }

    def explore_event_series(self, body: dict[str, Any]) -> dict[str, Any]:
        """Run live EventSeries.emb HNSW semantic search against TigerGraph."""
        if not isinstance(body, dict):
            raise ValueError("Request body must be a JSON object.")
        query = body.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Request body must include a nonempty 'query' string.")
        top_k = max(1, min(int(body.get("top_k") or 6), 10))

        out_root = self.outputs_dir / "live-ask" / "explore"
        out_root.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix="series-", dir=out_root)).resolve()
        request_log = run_dir / "tigergraph.requests.jsonl"
        request_log.touch()

        with self.connect_fn(self.settings) as conn:
            trace = TraceRecorder("explore-series", request_log, max_graph_calls=6)
            ev = self.evidence_cls(conn, trace, local_cfg=self.local_model_settings)
            suggestions = ev.search_event_series(
                query.strip(),
                sport=str(body.get("sport") or ""),
                season=str(body.get("season") or ""),
                gender=str(body.get("gender") or ""),
                top_k=top_k,
            )
        return {
            "query": query.strip(),
            "suggestions": suggestions,
            "tg_steps": _read_jsonl(request_log),
        }

    def handle_ask(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("Request body must be a JSON object.")
        question = body.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Request body must include a nonempty 'question' string.")
        raw_qid = body.get("qid")
        if raw_qid is not None and (not isinstance(raw_qid, str) or not raw_qid.strip()):
            raise ValueError("If provided, 'qid' must be a nonempty string.")
        qid = raw_qid.strip() if isinstance(raw_qid, str) else f"live-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"

        with self._catalog_lock:
            cached_catalog = self._catalog_cache
        return run_live_ask(
            self.settings,
            question,
            qid=qid,
            cfg=self.model_settings,
            log_root=self.outputs_dir / "live-ask",
            connect_fn=self.connect_fn,
            catalog_loader=self.catalog_loader,
            model_cls=self.model_cls,
            agent_cls=self.agent_cls,
            catalog=cached_catalog,
            session_id=self.session_id,
            limiter=self.limiter,
        )

    def handle_reproduce(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("Request body must be a JSON object.")
        question = body.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Request body must include a nonempty 'question' string.")
        submitted = body.get("submitted")
        if not isinstance(submitted, dict):
            raise ValueError("Request body must include a 'submitted' object.")
        raw_qid = body.get("qid") or submitted.get("qid") or "reproduce-001"
        if not isinstance(raw_qid, str) or not raw_qid.strip():
            raise ValueError("qid must be a nonempty string.")
        qid = raw_qid.strip()

        with self._catalog_lock:
            cached_catalog = self._catalog_cache
        live = run_live_ask(
            self.settings,
            question,
            qid=qid,
            cfg=self.model_settings,
            log_root=self.outputs_dir / "live-ask" / "reproduce",
            connect_fn=self.connect_fn,
            catalog_loader=self.catalog_loader,
            model_cls=self.model_cls,
            agent_cls=self.agent_cls,
            catalog=cached_catalog,
            session_id=self.session_id,
            limiter=self.limiter,
        )
        diff = compute_reproduce_diff(submitted, live)
        return {
            "qid": qid,
            "question": question.strip(),
            "submitted": submitted,
            "live": live,
            "diff": diff,
        }


def make_server(
    service: ConsoleService,
    host: str = "127.0.0.1",
    port: int = 8710,
    *,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    """Create a stdlib ThreadingHTTPServer bound to ConsoleService."""

    class ConsoleHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            if not quiet:
                super().log_message(format, *args)

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", body)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise ValueError("Missing Content-Length header.")
            try:
                length = int(raw_len)
            except ValueError:
                raise ValueError("Invalid Content-Length header.") from None
            if length <= 0 or length > MAX_REQUEST_BODY_BYTES:
                raise ValueError("Request body must be between 1 byte and 2 MiB.")
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSON request body: {exc}") from None
            if not isinstance(data, dict):
                raise ValueError("Request body must be a JSON object.")
            return data

        def _handle_error(self, exc: Exception) -> None:
            if isinstance(exc, ValueError):
                self._send_json(400, {"error": str(exc)})
            elif isinstance(exc, (RequestException, TigerGraphException)):
                response = getattr(exc, "response", None)
                status = f" (HTTP {response.status_code})" if response is not None else ""
                self._send_json(502, {"error": f"TigerGraph request failed ({type(exc).__name__}{status})."})
            elif isinstance(exc, (AgentError, GraphCallLimit, GraphError)):
                self._send_json(500, {"error": str(exc)})
            else:
                self._send_json(500, {"error": f"Unexpected server error ({type(exc).__name__})."})

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            try:
                if parsed.path in {"/", "/index.html"}:
                    html = service.static_html_path.read_bytes()
                    self._send_bytes(200, "text/html; charset=utf-8", html)
                    return
                if parsed.path == "/api/stats":
                    refresh = "refresh=1" in parsed.query or "refresh=true" in parsed.query.lower()
                    self._send_json(200, service.get_stats(refresh=refresh))
                    return
                if parsed.path == "/api/runs":
                    self._send_json(200, service.get_runs())
                    return
                if parsed.path == "/api/claims":
                    qs = parse_qs(parsed.query)
                    self._send_json(
                        200,
                        service.get_claims(
                            doc_id=(qs.get("doc_id") or [""])[0],
                            topic=(qs.get("topic") or [""])[0],
                            mode=(qs.get("mode") or ["current"])[0],
                            at=(qs.get("at") or [None])[0],
                        ),
                    )
                    return
                self._send_json(404, {"error": "Not found"})
            except Exception as exc:
                self._handle_error(exc)

        def do_POST(self) -> None:
            parsed = urlsplit(self.path)
            try:
                if parsed.path == "/api/ask":
                    body = self._read_json_body()
                    self._send_json(200, service.handle_ask(body))
                    return
                if parsed.path == "/api/reproduce":
                    body = self._read_json_body()
                    self._send_json(200, service.handle_reproduce(body))
                    return
                if parsed.path == "/api/explore/hipporag":
                    body = self._read_json_body()
                    self._send_json(200, service.explore_hipporag(body))
                    return
                if parsed.path == "/api/explore/event_series":
                    body = self._read_json_body()
                    self._send_json(200, service.explore_event_series(body))
                    return
                self._send_json(404, {"error": "Not found"})
            except Exception as exc:
                self._handle_error(exc)

    return ThreadingHTTPServer((host, port), ConsoleHandler)


def serve_console(settings: Settings, *, host: str = "127.0.0.1", port: int = 8710) -> int:
    """Start the local live judging web console until interrupted."""
    model_cfg = ModelSettings.load()
    try:
        local_cfg: LocalModelSettings | None = LocalModelSettings.load()
    except Exception:
        local_cfg = None
    service = ConsoleService(settings, model_cfg, local_cfg)
    with connect(settings) as conn:
        service._get_catalog(conn)
    warmup_local_models(local_cfg)
    server = make_server(service, host=host, port=port)
    actual_host, actual_port = server.server_address[:2]
    print(
        f"Round 2 Live Console listening on http://{actual_host}:{actual_port} "
        f"(graph={settings.graph}, model={model_cfg.model})",
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
