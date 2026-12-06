"""Run each input question in isolation and publish answers only for a completed run."""

import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfile
from subprocess import TimeoutExpired, run
from tempfile import mkdtemp
from time import perf_counter_ns
from urllib.parse import urlsplit
from uuid import uuid4

from .config import ROOT
from .graph import connect
from .local_models import warmup_local_models
from .model import Model, ModelSettings
from .ratelimit import RateLimiter
from .agents import agent_class, agent_name as configured_agent_name
from .react_agent import ReActAgent as Agent
from .tools import load_corpus_catalog
from .trace import TraceRecorder, append_jsonl, elapsed_ms


# Room a question needs before its latency clock starts: a few model calls of a typical size.
PACING_REQUESTS = 3
PACING_TOKENS = 12_000
SOURCE_ROOTS = ("src/round2", "graph", "uv.lock", "pyproject.toml", "build.sh", "run.sh")


def source_digest():
    digest = hashlib.sha256()
    py_files = [p for p in (ROOT / "src/round2").rglob("*.py") if "__pycache__" not in p.parts]
    gsql_files = [p for p in (ROOT / "graph").rglob("*.gsql")]
    for path in sorted([*py_files, *gsql_files, *(ROOT / name for name in SOURCE_ROOTS[2:])]):
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def source_commit() -> str | None:
    """Record a commit only when every runtime source belongs to that checkout."""
    try:
        status = run(["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=all", "--", *SOURCE_ROOTS],
                     cwd=ROOT, capture_output=True, text=True, timeout=5)
        if status.returncode or status.stdout:
            return None
        head = run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        return head.stdout.strip() if head.returncode == 0 else None
    except (OSError, TimeoutExpired):
        return None


def _absorb_steps(meta: dict, steps: list[dict]) -> None:
    """Add one question's provider provenance, rate-limit headers and limiter waits to the manifest."""
    limits = meta["rate_limits"]
    for step in steps:
        if step.get("tool") == "rate_limit_wait":
            meta["rate_limit_wait_ms"] += int(step.get("ms", 0))
        served = step.get("served_model")
        if isinstance(served, str):
            meta["served_models"][served] += 1
        observed = step.get("ratelimit")
        if not isinstance(observed, dict):
            continue
        for key, field, pick in (("limit_requests", "observed_limit_requests", max),
                                 ("limit_tokens", "observed_limit_tokens", max),
                                 ("remaining_requests", "observed_min_remaining_requests", min),
                                 ("remaining_tokens", "observed_min_remaining_tokens", min)):
            value = observed.get(key)
            if type(value) is int:
                limits[field] = value if limits[field] is None else pick(limits[field], value)


def _default_agent(conn, trace, model, catalog):
    cls = Agent if getattr(model.settings, "agent", "v4") == "v4" else agent_class(model.settings)
    return cls(conn, trace, model, catalog=catalog)


def run_questions(settings, questions: Path, answers: Path, *,
                  agent_factory=None, agent_name: str | None = None):
    """`agent_factory(conn, trace, model, catalog)` returns an object whose `.answer(question)` gives
    one answer line; the default is the ROUND2_AGENT agent (v5) that ./run.sh uses."""
    make_agent = agent_factory or _default_agent
    cfg = ModelSettings.load()
    if agent_name is None:
        agent_name = configured_agent_name(cfg)
    # One affinity value per run, so the provider can reuse the shared prompt prefix across questions.
    session_id = uuid4().hex
    limiter = RateLimiter.from_settings(cfg)
    answers.parent.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=f"{answers.stem}-run-", dir=answers.parent)).resolve()
    manifest = directory / "run.json"
    log = directory / "tigergraph.requests.jsonl"
    log.touch()
    staged = directory / "answers.in-progress.jsonl"
    print(f"Run metadata: {manifest}", file=sys.stderr, flush=True)
    start = perf_counter_ns()
    archived = directory / "answers.jsonl"
    meta = {"answers": str(answers.resolve()), "archived_answers": str(archived),
            "request_log": str(log), "metadata": str(manifest), "source_sha256": source_digest(),
            "source_commit": source_commit(),
            "questions_file": str(questions.resolve()), "graph": settings.graph,
            "model": cfg.model, "seed": cfg.seed, "provider": "chat_completions",
            "model_host": urlsplit(cfg.url).hostname, "temperature": cfg.temperature,
            "reasoning_effort": cfg.reasoning_effort or None, "thinking_param": cfg.thinking_param,
            "agent": agent_name,
            "session_affinity": cfg.session_affinity, "session_id": session_id,
            "rate_limits": {"rpm": cfg.rpm, "tpm": cfg.tpm,
                            "observed_limit_requests": None, "observed_limit_tokens": None,
                            "observed_min_remaining_requests": None, "observed_min_remaining_tokens": None},
            "served_models": Counter(), "pacing_wait_ms": 0, "rate_limit_wait_ms": 0,
            "thinking": cfg.thinking, "followups": cfg.followups, "followup_rounds": cfg.followup_rounds,
            "passage_rank": cfg.passage_rank,
            "limits": {"agent_turns": cfg.max_agent_turns,
                       "model_calls": cfg.max_model_calls, "tool_calls": cfg.max_tool_calls,
                       "graph_calls": cfg.max_graph_calls, "model_retries": cfg.retries, "timeout_s": cfg.timeout},
            "started_at": datetime.now(UTC).isoformat(), "questions": 0, "statuses": Counter(),
            "input_tokens": 0, "cache_hit_tokens": 0, "cache_miss_tokens": 0,
            "cache_hit_rate_pct": 0.0, "output_tokens": 0,
            "pricing_usd_per_m": {
                "input": cfg.input_price_per_m,
                "cache_hit": cfg.cache_hit_price_per_m,
                "output": cfg.output_price_per_m,
            },
            "estimated_cost_usd": 0.0,
            "model_calls": 0, "graph_calls": 0}
    seen = set()
    try:
        with connect(settings) as conn, questions.open(encoding="utf-8") as stream:
            catalog = load_corpus_catalog(conn)
            warmup_local_models()
            for line_number, line in enumerate(stream, 1):
                trace = None
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError("Expected an object.")
                    qid, question = record.get("qid"), record.get("question")
                    if not isinstance(qid, str) or not qid.strip() or qid in seen:
                        raise ValueError("Each qid must be nonempty and unique.")
                    if not isinstance(question, str) or not question.strip():
                        raise ValueError("Expected nonempty question text.")
                    seen.add(qid)
                    # Pace before the TraceRecorder exists: its constructor starts the latency clock.
                    waited = limiter.wait_until_available(requests=PACING_REQUESTS, tokens=PACING_TOKENS)
                    meta["pacing_wait_ms"] += int(round(waited * 1000))
                    trace = TraceRecorder(qid, log, max_graph_calls=cfg.max_graph_calls)
                    model = Model(cfg, trace, session_id=session_id, limiter=limiter)
                    answer = make_agent(conn, trace, model, catalog).answer(question)
                    append_jsonl(staged, answer)
                    meta["questions"] += 1
                    meta["statuses"][answer["status"]] += 1
                    meta["model_calls"] += model.calls
                    meta["graph_calls"] += trace.graph_calls
                    for key in ("input_tokens", "output_tokens"):
                        meta[key] += answer[key]
                    meta["cache_hit_tokens"] += sum(step.get("cache_hit_tokens", 0) for step in trace.steps)
                    _absorb_steps(meta, trace.steps)
                except Exception as exc:
                    if trace is not None:
                        _absorb_steps(meta, trace.steps)
                        append_jsonl(directory / "failure.jsonl", {"qid": trace.qid, "error": type(exc).__name__,
                                                                   "trace": trace.steps})
                    meta["failed_line"] = line_number
                    raise
        if not seen:
            raise ValueError(f"{questions} is empty.")
        if source_digest() != meta["source_sha256"]:
            raise ValueError("The runtime sources changed during this run.")
        copyfile(staged, archived)
        staged.replace(answers)
        meta["state"] = "complete"
    except Exception:
        meta["state"] = "failed"
        raise
    finally:
        meta["cache_miss_tokens"] = max(0, meta["input_tokens"] - meta["cache_hit_tokens"])
        meta["cache_hit_rate_pct"] = (
            round(100.0 * meta["cache_hit_tokens"] / meta["input_tokens"], 2)
            if meta["input_tokens"] > 0
            else 0.0
        )
        meta["estimated_cost_usd"] = round(
            (
                meta["cache_miss_tokens"] * cfg.input_price_per_m
                + meta["cache_hit_tokens"] * cfg.cache_hit_price_per_m
                + meta["output_tokens"] * cfg.output_price_per_m
            ) / 1_000_000,
            6,
        )
        meta["elapsed_ms"] = elapsed_ms(start)
        manifest.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta
