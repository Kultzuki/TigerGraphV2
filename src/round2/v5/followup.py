"""Follow-up retrieval rounds with compact context (v5).

After the first retrieval turn and a composition that did not settle, the model runs at most
FOLLOWUP_ROUNDS retrieval turns. Each turn sees the question, a short digest of every observation
retrieved so far (refs, documents, titles and the start of each row) and what the last composition
was missing, instead of the full conversation. The composer then composes from the full
observations, which the ledger and the agent's message list keep unchanged, so validation and
citations still use every row. The model never submits in these turns; the composer does.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from ..ledger import EvidenceLedger, _dumps

# Retrieval turns after the first composition; the last composition settles what the evidence supports.
FOLLOWUP_ROUNDS = 1
# Characters of one observation's digest, and of one row's snippet inside it.
DIGEST_CHARS = 1800
ROW_SNIPPET_CHARS = 180
DIGEST_ROWS = 10
_ROW_KEYS = ("ref", "doc_id", "doc_ids", "title", "source_doc_id", "event_label", "label", "name", "year")


def _snippet(row: Any) -> Any:
    if not isinstance(row, dict):
        return _dumps(row)[:ROW_SNIPPET_CHARS]
    head = {k: row[k] for k in _ROW_KEYS if k in row and row[k] not in (None, "", [])}
    rest = {k: v for k, v in row.items() if k not in head}
    text = rest.pop("text", None)
    body = (text if isinstance(text, str) else "") or _dumps(rest)
    head["gist"] = body[:ROW_SNIPPET_CHARS] + ("…" if len(body) > ROW_SNIPPET_CHARS else "")
    return head


def digest_observation(obs: Any) -> Any:
    """A short stand-in for an observation the model has already seen: its refs, documents and the
    start of each row. Code keeps the full observation for the composer."""
    if not isinstance(obs, dict):
        text = obs if isinstance(obs, str) else _dumps(obs)
        return text[:DIGEST_CHARS]
    if "error" in obs:
        return {"error": str(obs["error"])[:300]}
    out: dict[str, Any] = {"digest": True}
    for key in ("tool", "mode", "summary_ref"):
        if key in obs:
            out[key] = obs[key]
    rows = obs.get("rows")
    if isinstance(rows, list):
        out["rows_total"] = len(rows)
        out["rows"] = [_snippet(r) for r in rows[:DIGEST_ROWS]]
    summary = {k: v for k, v in obs.items() if k not in ("rows", "tool", "mode", "summary_ref", "coverage")}
    if summary:
        out["summary_gist"] = _dumps(summary)[:600]
    coverage = obs.get("coverage")
    if isinstance(coverage, dict) and coverage.get("gaps"):
        out["gaps"] = _dumps(coverage["gaps"])[:300]
    text = _dumps(out)
    while len(text) > DIGEST_CHARS and out.get("rows"):
        out["rows"] = out["rows"][:-1]
        text = _dumps(out)
    return out


def compact_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The conversation with every tool result replaced by its digest (assistant tool calls, and so
    thought signatures, unchanged), and earlier follow-up notes dropped."""
    out: list[dict[str, Any]] = []
    for i, message in enumerate(messages):
        role = message.get("role")
        if role == "tool":
            content = message.get("content")
            try:
                obs = json.loads(content) if isinstance(content, str) else content
            except json.JSONDecodeError:
                obs = content
            out.append({**message, "content": _dumps(digest_observation(obs))})
        elif role == "user" and i > 1:
            continue  # follow-up notes and corrections of earlier turns
        else:
            out.append(message)
    return out


def followup_note(missing: Sequence[str], established: Sequence[str], round_no: int, rounds: int,
                  expanded: str = "", *, unresolved_slots: dict[str, dict[str, Any]] | None = None) -> str:
    """The instruction for one retrieval round: what is still missing, what is already supported."""
    lines = [f"Retrieval round {round_no} of {rounds}. Earlier observations are shown as digests; code keeps "
             "them in full for the answer, so do not fetch them again."]
    if expanded:
        lines.append(expanded)
    if established:
        lines.append("Already supported: " + "; ".join(e[:120] for e in established[:8]) + ".")
    if unresolved_slots:
        slot_lines = []
        for sid, info in list(unresolved_slots.items())[:6]:
            scope_str = f" scope={_dumps(info['scope'])[:120]}" if info.get("scope") else ""
            slot_lines.append(f"- {sid} [{info.get('shape', 'scalar')}]: {info.get('label', '')[:200]}{scope_str}")
        lines.append("Unresolved requested slots:\n" + "\n".join(slot_lines))
    if missing:
        lines.append("Still missing or rejected:\n" + "\n".join(f"- {m[:400]}" for m in missing[:6]))
    lines.append("Call the retrieval tools (several in one turn if useful) that can find what is missing: another "
                 "phrasing, the event, person or film lookup, document_passages of a cited document, "
                 "inspect_tables, get_claim_ledger with ids, or a corpus-wide hipporag_search. Do not call "
                 "submit_answer; code composes the answer after this round.")
    return "\n".join(lines)


def established_items(submission: dict[str, Any] | None) -> list[str]:
    if not submission:
        return []
    return [f"{c.item.get('item')}: {c.item.get('value')}" for c in submission.get("checks") or ()
            if c.item.get("kind") != "context" and c.ok and c.item.get("established")]


def has_new_evidence(ledger: EvidenceLedger, before: int) -> bool:
    return len(ledger.observations) > before
