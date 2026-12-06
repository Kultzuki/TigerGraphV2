"""Per-question evidence state: the ledger, the observations shown, and JSON helpers."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any

from .evidence_refs import DocClock, EvidenceRegistry, TimePolicy, element_docs, stated_date_years
from .grounding import contains_literal
from .tool_results import ToolResult


@dataclass
class ShownObservation:
    """An observation as produced (with refs, before the time policy) and where it sits in the chat."""

    n: int
    tool: str
    raw: dict[str, Any]
    resolved_under: TimePolicy | None
    message_index: int | None = None
    projection: tuple[ToolResult, dict] | None = None


@dataclass
class EvidenceLedger:
    question: str = ""
    has_evidence: bool = False
    # Counted before dispatch (budget); tool_calls_succeeded counts calls whose result came back.
    tool_calls_executed: int = 0
    tool_calls_succeeded: int = 0
    cache: dict[str, tuple[ToolResult, set[str]]] = field(default_factory=dict)
    tools_used: set[str] = field(default_factory=set)
    has_authoritative_unavailability: bool = False
    shown_passage_ids: set[str] = field(default_factory=set)
    hipporag_calls: int = 0
    broad_search_done: bool = False  # a hipporag_search ran without document_kind or doc_ids
    cache_filters: dict[str, Any] = field(default_factory=dict)
    registry: EvidenceRegistry = field(default_factory=EvidenceRegistry)
    clock: DocClock = field(default_factory=DocClock)
    policy: TimePolicy | None = None
    observations: list[ShownObservation] = field(default_factory=list)
    validation_rejections: int = 0
    last_rejected_submit: str | None = None  # arguments_raw of the last submission validation rejected
    # A tool hit ROUND2_MAX_GRAPH_CALLS mid-call; the next model turn must submit.
    graph_budget_exhausted: bool = False
    # Documents the time policy hid from some observation.
    withheld: set[str] = field(default_factory=set)


def _json_safe(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _logged_args(raw_args: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in raw_args.items() if v is not None}


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _evidence_years(ledger: EvidenceLedger) -> set[str]:
    """Years that typed evidence shown in this question dates: the publication and validity times of
    the dated sources shown, and the full calendar dates (day, month, year) their rows state.

    Ids, epochs, counts and code-computed summaries date nothing, so an unrelated row that merely
    contains the digits of a year cannot authorize an instant in it.
    """
    years: set[str] = set()
    for doc in ledger.registry.docs():
        stamps = [ledger.clock.published.get(doc, -1),
                  *(t for window in ledger.clock.validity.get(doc, ()) for t in window)]
        years.update(datetime.fromtimestamp(t, UTC).strftime("%Y") for t in stamps if isinstance(t, int) and t > 0)
    for ref, entry in ledger.registry.items.items():
        if entry.is_row:
            years |= stated_date_years(entry.text)
            if isinstance(entry.element, dict):
                for key in ("published_at", "observed_at", "effective_from", "effective_until"):
                    value = entry.element.get(key)
                    if isinstance(value, str) and value[:4].isdigit():
                        years.add(value[:4])
    return years


def _ungrounded_year(policy: TimePolicy, raw_at: Any, ledger: EvidenceLedger) -> str | None:
    """The proposed instant's year unless the question states it literally or typed evidence dates it."""
    years = [y for y in (raw_at.strip()[:4] if isinstance(raw_at, str) else "", policy.at[:4]) if y.isdigit()]
    if any(contains_literal(ledger.question, y) for y in years):
        return None
    dated = _evidence_years(ledger)
    if any(y in dated for y in years):
        return None
    return years[0] if years else policy.at[:4]


def _inject_row_docs(obs: dict[str, Any]) -> None:
    """Rows of single-document observations (passages, tables) carry their document id."""
    doc = obs.get("doc_id")
    summary = obs.get("summary")
    if not isinstance(doc, str) and isinstance(summary, dict) and isinstance(summary.get("doc_id"), str):
        doc = summary["doc_id"]
    if not isinstance(doc, str) or not doc:
        return
    for row in obs.get("rows") or ():
        if isinstance(row, dict) and not element_docs(row):
            row["doc_id"] = doc
