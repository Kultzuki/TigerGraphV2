"""Record operations at their call sites and serialize the Round 2 answer format."""

import json
from collections.abc import Callable, Iterator, Sized
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns
from typing import TypeVar
from uuid import uuid4

GraphResponse = TypeVar("GraphResponse", bound=Sized)


class GraphCallLimit(RuntimeError):
    pass


def elapsed_ms(start_ns: int) -> int:
    return (perf_counter_ns() - start_ns) // 1_000_000


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


@dataclass
class Usage:
    """Set usage from the provider as soon as a call (including a retry) reports it."""

    counts: tuple[int, int] | None = None
    reasoning_tokens: int | None = None
    cache_hit_tokens: int | None = None
    # Provenance from the provider's response: the model that answered, its build, and rate-limit headers.
    served_model: str | None = None
    system_fingerprint: str | None = None
    ratelimit: dict[str, int] | None = None

    def report(self, input_tokens: int, output_tokens: int) -> None:
        if any(type(n) is not int or n < 0 for n in (input_tokens, output_tokens)):
            raise ValueError("Token counts must be nonnegative integers.")
        self.counts = (input_tokens, output_tokens)


class TraceRecorder:
    def __init__(self, qid: str, request_log: Path, *, max_graph_calls: int | None = None):
        self.qid = qid
        self.request_log = request_log
        self.steps: list[dict] = []
        self.start_ns = perf_counter_ns()
        self.max_graph_calls = max_graph_calls
        self.graph_calls = 0
        # (query, canonical params) -> (step index, response) for every request already sent this
        # question, so an identical wire request is served from here instead of hitting TigerGraph.
        self._request_cache: dict[str, tuple[int, object]] = {}

    @contextmanager
    def _step(self, tool: str, tigergraph: bool, **fields) -> Iterator[dict]:
        start = perf_counter_ns()
        step = {"step": len(self.steps) + 1, "tool": tool, "tigergraph": tigergraph, **fields}
        self.steps.append(step)
        try:
            yield step
        except Exception as exc:
            # Provider errors may contain headers or response bodies. Keep the error class.
            step["error"] = type(exc).__name__
            raise
        finally:
            step["ms"] = elapsed_ms(start)
            if tigergraph:
                append_jsonl(self.request_log, {"qid": self.qid, **step})

    @contextmanager
    def stage(self, tool: str, **fields) -> Iterator[None]:
        with self._step(tool, False, **fields):
            yield

    def graph_call(self, query: str, params: dict, fetch: Callable[[], GraphResponse],
                   row_count: Callable[[GraphResponse], int] = len,
                   *, logged_params: dict | None = None) -> GraphResponse:
        recorded = deepcopy(params if logged_params is None else logged_params)
        cache_key = json.dumps({"query": query, "params": recorded},
                               sort_keys=True, ensure_ascii=False, default=str)
        hit = self._request_cache.get(cache_key)
        if hit is not None:
            # Identical request already sent this question. Reuse the earlier response without a new
            # TigerGraph call; this step is not tigergraph and is not written to the request log.
            prior_step, response = hit
            with self._step("graph_cache_hit", False, query=query, params=recorded,
                            rows=row_count(response), reuses_step=prior_step):
                pass
            return deepcopy(response)
        if self.max_graph_calls is not None and self.graph_calls >= self.max_graph_calls:
            with self.stage("graph_call_limit"):
                raise GraphCallLimit("Question reached ROUND2_MAX_GRAPH_CALLS.")
        self.graph_calls += 1
        with self._step("run_gsql", True, query=query, params=recorded, rows=0,
                        invocation_id=str(uuid4()), timestamp=datetime.now(UTC).isoformat()) as step:
            response = fetch()
            step["rows"] = row_count(response)
            self._request_cache[cache_key] = (step["step"], response)
            return response

    @contextmanager
    def llm_call(self, tool: str) -> Iterator[Usage]:
        usage = Usage()
        with self._step(tool, False) as step:
            try:
                yield usage
                if usage.counts is None:
                    raise ValueError("Provider usage is missing from a completed LLM call.")
            finally:
                for key in ("served_model", "system_fingerprint", "ratelimit"):
                    value = getattr(usage, key)
                    if value is not None:
                        step[key] = deepcopy(value)
                if usage.counts is None:
                    step["usage_reported"] = False
                    # No reported usage to add to the answer's totals for this attempt.
                    step["input_tokens"] = step["output_tokens"] = 0
                else:
                    step["input_tokens"], step["output_tokens"] = usage.counts
                    if usage.reasoning_tokens is not None:
                        step["reasoning_tokens"] = usage.reasoning_tokens
                    if usage.cache_hit_tokens is not None:
                        step["cache_hit_tokens"] = usage.cache_hit_tokens

    def answer(self, status: str, answer: object, explanation: str, citations: list[str]) -> dict:
        if status not in {"answered", "partial", "not_in_corpus"}:
            raise ValueError("Invalid Round 2 answer status.")
        return {
            "qid": self.qid, "status": status, "answer": answer, "explanation": explanation,
            "citations": list(citations),
            "input_tokens": sum(step.get("input_tokens", 0) for step in self.steps),
            "output_tokens": sum(step.get("output_tokens", 0) for step in self.steps),
            "latency_ms": elapsed_ms(self.start_ns), "trace": deepcopy(self.steps),
        }
