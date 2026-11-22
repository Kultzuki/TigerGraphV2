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

from .agent import Agent
from .config import ROOT
from .graph import connect
from .model import Model, ModelSettings
from .trace import TraceRecorder, append_jsonl, elapsed_ms


SOURCE_ROOTS = ("src/round2", "graph", "uv.lock", "pyproject.toml", "build.sh", "run.sh")


def source_digest():
    digest = hashlib.sha256()
    for path in sorted([*(ROOT / "src/round2").glob("*.py"), *(ROOT / "graph").glob("*.gsql"),
                        *(ROOT / name for name in SOURCE_ROOTS[2:])]):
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


def run_questions(settings, questions: Path, answers: Path):
    cfg = ModelSettings.load()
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
            "thinking": cfg.thinking, "followups": cfg.followups,
            "passage_rank": cfg.passage_rank,
            "limits": {"model_calls": cfg.max_model_calls, "tool_calls": cfg.max_tool_calls,
                       "graph_calls": cfg.max_graph_calls, "model_retries": cfg.retries, "timeout_s": cfg.timeout},
            "started_at": datetime.now(UTC).isoformat(), "questions": 0, "statuses": Counter(),
            "input_tokens": 0, "output_tokens": 0, "model_calls": 0, "graph_calls": 0}
    seen = set()
    try:
        with connect(settings) as conn, questions.open(encoding="utf-8") as stream:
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
                    trace = TraceRecorder(qid, log, max_graph_calls=cfg.max_graph_calls)
                    model = Model(cfg, trace)
                    answer = Agent(conn, trace, model).answer(question)
                    append_jsonl(staged, answer)
                    meta["questions"] += 1
                    meta["statuses"][answer["status"]] += 1
                    meta["model_calls"] += model.calls
                    meta["graph_calls"] += trace.graph_calls
                    for key in ("input_tokens", "output_tokens"):
                        meta[key] += answer[key]
                except Exception as exc:
                    if trace is not None:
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
        meta["elapsed_ms"] = elapsed_ms(start)
        manifest.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta
