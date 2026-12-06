"""Evidence expansion: code retrieval between the plan and the composition (no model call).

Search returns passage excerpts. When the top-ranked articles of a search are excerpted, code reads
their full passages with document_passages, so the composer sees the whole text a reason, figure
or time comes from. The choice uses only the search results (rank, score, document kind, whether a
passage was cut), never the question's wording.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from ..ledger import EvidenceLedger
from ..trace import TraceRecorder

# Articles read in full per question, and the share of the top score a hit needs to be read.
EXPAND_DOCS = 2
EXPAND_MIN_SHARE = 0.5
# Passages read per article (document_passages `limit`).
EXPAND_PASSAGES = 12
SEARCH_TOOLS = frozenset({"hipporag_search"})


def _read_docs(ledger: EvidenceLedger) -> set[str]:
    """Documents already read in full this question."""
    docs: set[str] = set()
    for record in ledger.observations:
        if record.tool == "document_passages" and isinstance(record.raw, dict):
            doc = record.raw.get("doc_id")
            if isinstance(doc, str):
                docs.add(doc)
    return docs


def _linked_event_targets(ledger: EvidenceLedger, already: set[str], limit: int = 1) -> list[str]:
    """Establishing event article(s) linked to a search's claim events when not already retrieved."""
    seen_in_rows: set[str] = set()
    candidates: list[str] = []
    for record in ledger.observations:
        if record.tool not in SEARCH_TOOLS or not isinstance(record.raw, dict):
            continue
        for row in record.raw.get("rows") or ():
            if isinstance(row, dict) and isinstance(row.get("doc_id"), str):
                seen_in_rows.add(row["doc_id"])
        summary = record.raw.get("summary")
        if not isinstance(summary, dict):
            continue
        events = summary.get("linked_claim_events") or ()
        if not (1 <= len(events) <= 2):
            continue
        for ev in events:
            if not isinstance(ev, dict):
                continue
            for doc_id in ev.get("doc_ids") or ():
                if isinstance(doc_id, str) and doc_id and doc_id not in already and doc_id not in candidates:
                    candidates.append(doc_id)
    return [d for d in candidates if d not in seen_in_rows][:limit]


def passage_targets(ledger: EvidenceLedger, limit: int = EXPAND_DOCS) -> list[str]:
    """Top-ranked, excerpted, non-record documents of this question's searches, plus any unretrieved
    establishing event article linked to a claim cluster."""
    already = _read_docs(ledger)
    scores: dict[str, float] = {}
    for record in ledger.observations:
        if record.tool not in SEARCH_TOOLS or not isinstance(record.raw, dict):
            continue
        rows = [r for r in record.raw.get("rows") or () if isinstance(r, dict)]
        top = max((float(r.get("score") or 0) for r in rows), default=0.0)
        for row in rows:
            doc = row.get("doc_id")
            score = float(row.get("score") or 0)
            if (not isinstance(doc, str) or doc in already or not row.get("text_truncated")
                    or row.get("document_kind") == "source_record" or row.get("covered_by_claim_ledger")
                    or (top > 0 and score < EXPAND_MIN_SHARE * top)):
                continue
            scores[doc] = max(scores.get(doc, 0.0), score)
    targets = [d for d, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]]
    for doc_id in _linked_event_targets(ledger, already | set(targets), limit=1):
        if len(targets) < limit:
            targets.append(doc_id)
    return targets


def _claim_ledger_targets(ledger: EvidenceLedger) -> list[str]:
    """Uniquely linked event(s) with claim_count > 0 from structured lookups not yet fetched as a claim ledger."""
    if any(r.tool == "get_claim_ledger" for r in ledger.observations):
        return []
    for r in ledger.observations:
        if r.tool == "hipporag_search" and isinstance(r.raw, dict):
            if isinstance((r.raw.get("summary") or {}).get("linked_claim_ledger"), dict):
                return []
    event_ids: list[str] = []
    for record in ledger.observations:
        if record.tool not in {"olympic_events", "olympic_medals"} or not isinstance(record.raw, dict):
            continue
        rows = [row for row in (record.raw.get("rows") or ()) if isinstance(row, dict)]
        claim_rows = [row for row in rows if (row.get("claim_count") or 0) > 0 and isinstance(row.get("id"), str)]
        if len(claim_rows) == 1 and claim_rows[0]["id"] not in event_ids:
            event_ids.append(claim_rows[0]["id"])
    return event_ids[:2]


def _requested_event_docs(ledger: EvidenceLedger) -> tuple[list[str], bool]:
    docs = []
    needs_search = False
    for record in ledger.observations:
        obs = record.raw
        if record.tool != "olympic_events" or not obs.get("read_event_evidence"):
            continue
        rows = obs.get("rows") or ()
        coverage = obs.get("coverage") or {}
        if len(rows) != 1 or coverage.get("truncated") or coverage.get("gaps") or not rows[0].get("doc_ids"):
            needs_search = True
            continue
        visible = [d for d in rows[0]["doc_ids"] if isinstance(d, str) and ledger.clock.visible(d, ledger.policy)]
        needs_search |= not visible
        docs.extend(visible)
    return list(dict.fromkeys(docs)), needs_search


def _ledger_event_docs(ledger: EvidenceLedger, already: set[str], limit: int = 1) -> list[str]:
    """Establishing event article(s) for a focused claim ledger (1–2 events), when visible."""
    docs: list[str] = []
    for record in ledger.observations:
        if record.tool != "get_claim_ledger" or not isinstance(record.raw, dict):
            continue
        summary = record.raw.get("summary")
        if not isinstance(summary, dict):
            continue
        events = summary.get("events") or ()
        if not (1 <= len(events) <= 2):
            continue
        for ev in events:
            if not isinstance(ev, dict):
                continue
            for doc_id in ev.get("doc_ids") or ():
                if (
                    isinstance(doc_id, str)
                    and doc_id
                    and doc_id not in already
                    and doc_id not in docs
                    and ledger.clock.visible(doc_id, ledger.policy)
                ):
                    docs.append(doc_id)
    return docs[:limit]


def expand(ledger: EvidenceLedger, executor: Any, trace: TraceRecorder) -> list[tuple[str, Any]]:
    """Read the target documents in full and follow uniquely linked claim events; returns (ref prefix,
    shown observation) pairs for the composer."""
    out: list[tuple[str, Any]] = []
    claim_events = _claim_ledger_targets(ledger)
    if claim_events and not ledger.graph_budget_exhausted:
        args: dict[str, Any] = {"event_ids": claim_events}
        if ledger.policy is not None:
            args["mode"] = ledger.policy.mode
            if ledger.policy.at:
                args["at"] = ledger.policy.at
        obs, _, record = executor.execute("get_claim_ledger", json.dumps(args), ledger, messages=None)
        if record is not None:
            out.append((f"o{record.n}", obs))
    requested, needs_search = _requested_event_docs(ledger)
    already = _read_docs(ledger)
    ledger_docs = _ledger_event_docs(ledger, already | set(requested), limit=1)
    targets = list(dict.fromkeys([*(doc for doc in requested if doc not in already), *ledger_docs, *passage_targets(ledger)]))
    for doc in targets:
        if ledger.graph_budget_exhausted:
            break
        args = {"doc_id": doc, "limit": EXPAND_PASSAGES}
        obs, _, record = executor.execute("document_passages", json.dumps(args), ledger, messages=None)
        if record is not None:
            out.append((f"o{record.n}", obs))
    if needs_search and not ledger.broad_search_done and not ledger.graph_budget_exhausted:
        obs, _, record = executor.execute("hipporag_search", json.dumps({"query": ledger.question, "limit": 8}),
                                          ledger, messages=None)
        if record is not None:
            out.append((f"o{record.n}", obs))
    with trace.stage("expand_evidence", read_docs=targets, claim_events=claim_events,
                     observations=[p for p, _ in out]):
        pass
    return out


def expansion_digest(extra: Sequence[tuple[str, Any]]) -> str:
    """One line per code-read document, for follow-up rounds (which see digests, not full text)."""
    lines = []
    for prefix, obs in extra:
        if isinstance(obs, dict):
            lines.append(f"{prefix}: full passages of {obs.get('doc_id')} ({obs.get('title')})")
    return ("Code also read in full: " + "; ".join(lines) + ".") if lines else ""
