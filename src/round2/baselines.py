"""Single-retrieval, single-LLM-call baselines for comparison with the agentic pipeline.

`rag`: TigerGraph HNSW vector search over passages only. With lex_top_k=0 no lexical seeds are
sent, and with num_iters=0 tg_hipporag_ppr skips the PageRank loop, so each passage's score is its
normalised vector similarity and the ranking is the vector-search order; reranking and the linked
claim/film enrichment are off.
`graphrag`: the full hipporag_search defaults (vector + lexical seeds, Personalized PageRank over the
mention graph, cross-encoder rerank, linked claim ledger and film credits).

Both make one retrieval and one forced function call and write the same answer line as the agent.
"""

import json
from typing import Any

from .evidence_tools import EvidenceTools
from .model import array, obj, text
from .tool_schemas import format_tool_observation

PIPELINES: dict[str, dict[str, Any]] = {
    "rag": {"limit": 8, "lex_top_k": 0, "num_iters": 0, "rerank": False, "enrich": False},
    "graphrag": {"limit": 8},
}
AGENT_NAMES = {name: f"baseline_{name}" for name in PIPELINES}
PAYLOAD_CHARS = 12_000
FALLBACK_CITATIONS = 3
ANSWER_MAX_TOKENS = 900
GRAPH_CONTEXT_KEYS = ("linked_claim_ledger", "linked_claim_events", "linked_film_credits")
DOC_REF_KEYS = ("doc_id", "doc_ids", "source_doc_ids", "supporting_doc_ids")

ANSWER_SCHEMA = obj(
    status=text("answered", "partial", "not_in_corpus"),
    answer=text(),
    explanation=text(),
    citations=array(text()),
)

INSTRUCTIONS = (
    "Answer the question using only the passages provided (and graph_context when present). "
    "Do not use outside knowledge. Cite in `citations` the doc_id of every passage or graph_context "
    "entry you used. Use status `not_in_corpus` when the passages do not contain the answer, "
    "`partial` when they answer only part of the question, and `answered` otherwise. Keep the answer "
    "complete and concise, and give a short explanation of how the passages support it."
)


def _size(data: dict) -> int:
    return len(json.dumps(data, ensure_ascii=False, separators=(",", ":")))


def _doc_refs(value: Any, found: list[str]) -> None:
    """Collect document IDs referenced anywhere in `value`, in first-seen order."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "doc_id" and isinstance(item, str) and item:
                found.append(item)
            elif key in DOC_REF_KEYS and isinstance(item, list):
                found.extend(d for d in item if isinstance(d, str) and d)
            else:
                _doc_refs(item, found)
    elif isinstance(value, list):
        for item in value:
            _doc_refs(item, found)


def _passage_rows(obs: dict) -> list[dict]:
    rows = []
    for row in obs.get("rows") or ():
        entry = {"doc_id": row["doc_id"], "title": row.get("title", ""), "text": row.get("text", "")}
        if row.get("covered_by_claim_ledger"):
            entry["covered_by_claim_ledger"] = True
        rows.append(entry)
    return rows


def _fit_graph_context(data: dict, context: dict, cap: int) -> dict | None:
    """Add as much of `context` as fits in `cap`; ledger claim rows are dropped from the end first."""
    context = json.loads(json.dumps(context, ensure_ascii=False))
    while context:
        if _size({**data, "graph_context": context}) <= cap:
            return context
        ledger = context.get("linked_claim_ledger")
        if isinstance(ledger, dict) and ledger.get("rows"):
            ledger["rows"].pop()
            continue
        context.pop(next(reversed(context)))
    return None


def build_payload(question: str, obs: dict, *, graph_context: bool, cap: int = PAYLOAD_CHARS) -> dict:
    data: dict[str, Any] = {"question": question, "passages": []}
    for row in _passage_rows(obs):
        candidate = {**data, "passages": [*data["passages"], row]}
        if _size(candidate) <= cap:
            data = candidate
            continue
        def clipped_row(excerpt: str) -> dict:
            return {**row, "text": excerpt, "text_truncated": True}

        room = cap - _size({**data, "passages": [*data["passages"], clipped_row("")]})
        if room > 40:
            # json.dumps can grow escaped characters; trim until the clipped row fits.
            excerpt = row["text"][:room]
            while excerpt and _size({**data, "passages": [*data["passages"], clipped_row(excerpt)]}) > cap:
                excerpt = excerpt[:-max(1, len(excerpt) // 10)]
            if excerpt:
                data = {**data, "passages": [*data["passages"], clipped_row(excerpt)]}
        break
    if graph_context:
        summary = obs.get("summary") or {}
        context = {key: summary[key] for key in GRAPH_CONTEXT_KEYS if summary.get(key)}
        fitted = _fit_graph_context(data, context, cap) if context else None
        if fitted:
            data["graph_context"] = fitted
    return data


class BaselinePipeline:
    """One hipporag_search, one forced `answer` call, citations restricted to what was shown."""

    def __init__(self, conn, trace, model, *, pipeline: str, catalog=None, evidence: EvidenceTools | None = None):
        if pipeline not in PIPELINES:
            raise ValueError(f"Unknown baseline pipeline {pipeline!r}; choose one of {sorted(PIPELINES)}.")
        self.pipeline = pipeline
        self.trace = trace
        self.model = model
        self.catalog = catalog
        self.evidence = evidence if evidence is not None else EvidenceTools(conn, trace)

    def answer(self, question: str) -> dict:
        params = PIPELINES[self.pipeline]
        result = self.evidence.hipporag_search(question.strip()[:1024], **params)
        obs = format_tool_observation("hipporag_search", result)
        data = build_payload(question, obs, graph_context=self.pipeline == "graphrag")

        retrieved = list(dict.fromkeys(row["doc_id"] for row in result.rows))
        shown: list[str] = []
        _doc_refs(data.get("passages"), shown)
        _doc_refs(data.get("graph_context"), shown)
        allowed = set(retrieved) | set(shown)

        reply = self.model.ask("answer", INSTRUCTIONS, data, ANSWER_SCHEMA, max_tokens=ANSWER_MAX_TOKENS)
        status = reply["status"]
        proposed = list(dict.fromkeys(c.strip() for c in reply["citations"] if isinstance(c, str) and c.strip()))
        citations = [c for c in proposed if c in allowed]
        dropped = [c for c in proposed if c not in allowed]
        fallback = False
        if not citations and status != "not_in_corpus" and retrieved:
            citations = retrieved[:FALLBACK_CITATIONS]
            fallback = True
        explanation = reply["explanation"].strip() or "Answered from the retrieved passages."
        with self.trace.stage("baseline_answer", pipeline=self.pipeline, status=status,
                              retrieved_doc_ids=retrieved, passages=len(data["passages"]),
                              graph_context="graph_context" in data, payload_chars=_size(data),
                              citations=citations, dropped_citations=dropped, fallback_citations=fallback):
            pass
        return self.trace.answer(status, reply["answer"], explanation, citations)


def baseline_factory(pipeline: str):
    """An agent factory for runner.run_questions."""
    if pipeline not in PIPELINES:
        raise ValueError(f"Unknown baseline pipeline {pipeline!r}; choose one of {sorted(PIPELINES)}.")

    def make(conn, trace, model, catalog):
        return BaselinePipeline(conn, trace, model, pipeline=pipeline, catalog=catalog)

    return make
