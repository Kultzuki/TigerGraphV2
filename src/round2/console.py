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
from urllib.parse import urlsplit

from pyTigerGraph.common.exception import TigerGraphException
from requests.exceptions import RequestException

from .config import ROOT, LocalModelSettings, Settings
from .graph import GraphError, connect
from .grounding import normalize_typography
from .local_models import warmup_local_models
from .model import AgentError, Model, ModelSettings
from .react_agent import ReActAgent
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
    agent_cls: type[ReActAgent] = ReActAgent,
    catalog: CorpusCatalog | None = None,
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
        model = model_cls(model_cfg, trace)
        record = agent_cls(conn, trace, model, catalog=resolved_catalog).answer(question_text)

    (run_dir / "answer.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    metrics = compute_answer_metrics(record, model_cfg)
    request_log_entries = _read_jsonl(request_log)
    return {
        **record,
        **metrics,
        "request_log": str(request_log),
        "request_log_entries": request_log_entries,
        "model": model_cfg.model,
        "graph": settings.graph,
    }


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


def discover_submissions(outputs_dir: Path) -> list[dict[str, Any]]:
    """Discover recorded submission directories under outputs/submission-round2-*."""
    if not outputs_dir.is_dir():
        return []
    sub_dirs = sorted(
        (p for p in outputs_dir.iterdir() if p.is_dir() and p.name.startswith("submission-round2-")),
        key=_submission_sort_key,
        reverse=True,
    )
    submissions: list[dict[str, Any]] = []
    for sub_dir in sub_dirs:
        metrics = None
        metrics_path = sub_dir / "metrics.json"
        if metrics_path.is_file():
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                metrics = None

        splits: dict[str, Any] = {}
        for split in ("public", "hidden"):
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
                rows.append({
                    **row,
                    "question": questions_by_qid.get(qid, ""),
                    "request_log_entries": req_logs_by_qid.get(qid, []),
                    "cache_hit_tokens": cache_hit,
                    "cache_hit_rate_pct": round(100.0 * cache_hit / in_tok, 2) if in_tok > 0 else 0.0,
                    "tg_query_count": sum(1 for step in trace if isinstance(step, dict) and step.get("tigergraph")),
                    "llm_call_count": sum(
                        1 for step in trace if isinstance(step, dict) and "input_tokens" in step
                    ),
                })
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
        agent_cls: type[ReActAgent] = ReActAgent,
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
        self._catalog_lock = threading.Lock()
        self._catalog_cache: CorpusCatalog | None = None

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
            "evidence_claims": vertices.get("EvidenceClaim", 0),
            "claim_lineage_edges": sum(edges.get(name, 0) for name in CLAIM_LINEAGE_EDGE_TYPES),
            "hipporag_mention_edges": sum(
                count for name, count in edges.items() if name.startswith("PassageMentions")
            ),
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
