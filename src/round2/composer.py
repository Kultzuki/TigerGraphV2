"""Compose the answer after turn 1 from the observations, instead of a second ReAct turn.

One forced submit_answer call sees a short static prompt and the question's shown observations, with
no retrieval tool schemas and no conversation history. It is validated like any submission and
retried once with the reasons; when it asks for more evidence (`needs`) or still fails, the ReAct
loop continues from turn 2 with its own messages unchanged. When the only obstacle is that
not_in_corpus needs a corpus-wide search, code runs that one search and composes once more instead.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import validator
from .ledger import EvidenceLedger, _dumps
from .model import BILLING_ERROR, AgentError, Model, ToolCall
from .prompts import COMPOSER_PROMPT
from .tool_schemas import SUBMIT_ANSWER_TOOL
from .trace import TraceRecorder

if TYPE_CHECKING:
    from .executor import ToolExecutor

# Serialized size cap of the observations sent to the composer.
COMPOSER_EVIDENCE_CHARS = 48000
# Results of the corpus-wide search code runs before composing not_in_corpus.
ABSENCE_CHECK_LIMIT = 8
COMPOSER_MAX_TOKENS = 1200
# The code-run absence check is kept for the plan-first agent; in the ReAct agent a narrow
# not_in_corpus goes back to the loop, which retrieves further.
ABSENCE_CHECK_ENABLED = False
# Model calls that must remain before composing: two compose calls still leave the fallback a turn.
MIN_CALLS_TO_COMPOSE = 4
NOTE_KEYS = ("fast_path_note", "catalog_note", "scope_note", "policy_note")
# Start of the validator's refusal of not_in_corpus when no corpus-wide search ran; the composer
# then runs one corpus-wide search in code (absence check) and composes again. Prefer the
# validator's own constant once it exports one.
NARROW_NOT_IN_CORPUS = getattr(
    validator, "NARROW_NOT_IN_CORPUS", "Cannot declare status='not_in_corpus' after only narrow lookups"
)
_FORCED_SUBMIT = {"type": "function", "function": {"name": "submit_answer"}}
_NEEDS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "description": "Only when the observations lack something the question requires: what is missing and why.",
    "items": {
        "type": "object",
        "properties": {"what": {"type": "string"}, "why": {"type": "string"}},
        "required": ["what", "why"],
    },
}


def compose_tool() -> dict[str, Any]:
    """SUBMIT_ANSWER_TOOL plus an optional `needs` list, built at call time from the current schema."""
    tool = copy.deepcopy(SUBMIT_ANSWER_TOOL)
    tool["function"]["parameters"]["properties"]["needs"] = copy.deepcopy(_NEEDS_SCHEMA)
    return tool


def declared_asks(tool_calls: Sequence[ToolCall]) -> list[str]:
    """The `asks` given in a turn's tool-call arguments, in order, each once."""
    asks: list[str] = []
    for tc in tool_calls:
        try:
            args = json.loads(tc.arguments_raw) if tc.arguments_raw.strip() else {}
        except json.JSONDecodeError:
            continue
        raw = args.get("asks") if isinstance(args, dict) else None
        raw = [raw] if isinstance(raw, str) else raw
        if isinstance(raw, list):
            asks.extend(a.strip() for a in raw if isinstance(a, str) and a.strip() and a.strip() not in asks)
    return asks


def shown_observations(messages: Sequence[dict[str, Any]], ledger: EvidenceLedger) -> list[tuple[str, Any]]:
    """(ref prefix, observation) for each tool message, in order, as the message carries it now (after
    the time policy). The prefix is "" for tool results that are not numbered observations."""
    prefixes = {r.message_index: f"o{r.n}" for r in ledger.observations if r.message_index is not None}
    shown: list[tuple[str, Any]] = []
    for i, message in enumerate(messages):
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        try:
            obs = json.loads(content) if isinstance(content, str) else content
        except json.JSONDecodeError:
            obs = content
        shown.append((prefixes.get(i, ""), obs))
    return shown


def _omitted(prefix: str) -> dict[str, Any]:
    return {"ref_prefix": prefix, "omitted": True} if prefix else {"omitted": True}


def _largest_list(obs: dict[str, Any]) -> tuple[str, ...] | None:
    """Key path (through nested dicts) of the observation's largest nonempty list, by serialized size."""
    best: tuple[int, tuple[str, ...]] | None = None
    stack: list[tuple[tuple[str, ...], dict[str, Any]]] = [((), obs)]
    while stack:
        path, node = stack.pop()
        for key, value in node.items():
            if isinstance(value, list) and value:
                size = len(_dumps(value))
                if best is None or size > best[0]:
                    best = (size, (*path, key))
            elif isinstance(value, dict):
                stack.append(((*path, key), value))
    return best[1] if best else None


def _clip(obs: Any, budget: int) -> Any | None:
    """The observation with the leading entries of one list that fit `budget` characters, entries (and
    their refs) unchanged, and `<key>_truncated` beside that list: its top-level `rows` when it has
    any, else its largest list field (e.g. `linked_claim_ledger.rows`). None if nothing can be clipped
    or even the emptied observation does not fit."""
    if not isinstance(obs, dict):
        return None
    rows = obs.get("rows")
    path = ("rows",) if isinstance(rows, list) and rows else _largest_list(obs)
    if path is None:
        return None
    head = dict(obs)
    parent = head
    for key in path[:-1]:  # copy the dicts on the path, so `obs` itself is never edited
        parent[key] = dict(parent[key])
        parent = parent[key]
    entries = parent[path[-1]]
    parent[path[-1]] = []
    parent[f"{path[-1]}_truncated"] = True
    total = len(_dumps(head))
    kept: list[Any] = []
    for entry in entries:
        extra = len(_dumps(entry)) + (1 if kept else 0)
        if total + extra > budget:
            break
        kept.append(entry)
        total += extra
    parent[path[-1]] = kept
    return head if total <= budget else None


def cap_observations(shown: Sequence[tuple[str, Any]], limit: int = COMPOSER_EVIDENCE_CHARS) -> list[Any]:
    """Whole observations in order while the serialized list fits `limit`. The first observation is
    always whole, even alone over the limit (the composer never sees less of it than the ReAct turn 2
    would). A later one that crosses the limit is clipped to the leading entries that fit (see _clip,
    refs unchanged); when it cannot be, and for every one after it, it is marked omitted."""
    out: list[Any] = []
    used = 2  # the list's brackets
    for i, (prefix, obs) in enumerate(shown):
        sep = 1 if out else 0
        size = len(_dumps(obs)) + sep
        if i == 0 or used + size <= limit:
            out.append(obs)
            used += size
            continue
        tail = [_omitted(p) for p, _ in shown[i + 1:]]
        clipped = _clip(obs, limit - used - sep - sum(len(_dumps(m)) + 1 for m in tail))
        out.append(clipped if clipped is not None else _omitted(prefix))
        out.extend(tail)
        break
    return out


def compose_payload(question: str, asks: Sequence[str], ledger: EvidenceLedger,
                    shown: Sequence[tuple[str, Any]]) -> str:
    notes = [obs[k] for _, obs in shown if isinstance(obs, dict) for k in NOTE_KEYS
             if isinstance(obs.get(k), str) and obs[k]]
    payload: dict[str, Any] = {"question": question}
    if asks:
        payload["asks"] = list(asks)
    if ledger.policy is not None:
        payload["time_policy"] = ledger.policy.describe()
    payload["observations"] = cap_observations(shown)
    payload["notes"] = notes
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


@dataclass
class ComposeResult:
    """`accepted` is the validated submission to finalize; otherwise `fallback` says why the loop resumes."""
    accepted: dict[str, Any] | None = None
    fallback: str = ""
    needs: list[Any] = field(default_factory=list)
    # Asked results the composition left unestablished, or the validator's reasons; they guide the
    # next retrieval round.
    missing: list[str] = field(default_factory=list)


def _needs(arguments_raw: str) -> list[Any]:
    try:
        args = json.loads(arguments_raw) if arguments_raw.strip() else {}
    except json.JSONDecodeError:
        return []
    needs = args.get("needs") if isinstance(args, dict) else None
    return [n for n in needs if n] if isinstance(needs, list) else []


def absence_check(question: str, ledger: EvidenceLedger, executor: ToolExecutor, *,
                  trace: TraceRecorder) -> tuple[str, Any] | None:
    """One corpus-wide hipporag_search for the question text, run through the executor exactly as a
    model call would run (trace, request log, ledger and refs); returns its (ref prefix, shown
    observation), or None when it did not run."""
    query = question.strip()
    args = {"query": query, "limit": ABSENCE_CHECK_LIMIT}
    obs, _, record = executor.execute("hipporag_search", json.dumps(args, ensure_ascii=False), ledger, messages=None)
    rows = obs.get("rows") if isinstance(obs, dict) else None
    with trace.stage("absence_check", query=query, rows=len(rows) if isinstance(rows, list) else 0,
                     **({"ref_prefix": f"o{record.n}"} if record is not None else {}),
                     **({"error": obs["error"]} if record is None and isinstance(obs, dict) and "error" in obs else {})):
        pass
    if record is None or not ledger.broad_search_done:
        return None
    return f"o{record.n}", obs


def _request(question: str, asks: Sequence[str], ledger: EvidenceLedger,
             shown: Sequence[tuple[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": COMPOSER_PROMPT},
        {"role": "user", "content": compose_payload(question, asks, ledger, shown)},
    ]


def compose(question: str, messages: Sequence[dict[str, Any]], ledger: EvidenceLedger, asks: Sequence[str], *,
            model: Model, trace: TraceRecorder, executor: ToolExecutor | None = None,
            settle_any: bool = False) -> ComposeResult:
    """Up to two compose calls (the second with the first's rejection, or after an absence check);
    never edits `messages`."""
    shown = shown_observations(messages, ledger)
    request = _request(question, asks, ledger, shown)
    tools = [compose_tool()]
    # A failed composition leaves the ReAct loop's validation state as it found it.
    saved = (ledger.validation_rejections, ledger.last_rejected_submit)
    result = ComposeResult()
    checked: tuple[str, Any] | None = None
    for attempt in range(2):
        try:
            turn = model.chat_turn("compose", request, tools, tool_choice=_FORCED_SUBMIT,
                                   max_tokens=COMPOSER_MAX_TOKENS)
        except AgentError as exc:  # DecisionError included: invalid output after the model's retries
            if str(exc) == BILLING_ERROR:
                raise
            result = ComposeResult(fallback=f"compose call failed: {exc}")
            break
        submits = [tc for tc in turn.tool_calls if tc.name == "submit_answer"]
        if not submits:
            result = ComposeResult(fallback="compose returned no submit_answer call")
            break
        submit = submits[-1]
        needs = _needs(submit.arguments_raw)
        if needs:
            result = ComposeResult(fallback="needs", needs=needs)
            break
        accepted, error = validator.validate_submission(question, submit.arguments_raw, ledger,
                                                        final_chance=False, trace=trace)
        if accepted is not None:
            if accepted.get("status") == "answered" or checked is not None or settle_any:
                return ComposeResult(accepted=accepted)
            # An asked result the evidence so far does not establish may still be in the corpus: one
            # more retrieval round looks for it before settling.
            missing = [c.item["item"] for c in accepted.get("checks") or ()
                       if c.item.get("kind") != "context" and not (c.ok and c.item.get("established"))]
            result = ComposeResult(fallback=f"composer derived {accepted.get('status')}; retrieval continues",
                                   missing=missing)
            break
        error = error or "rejected"
        if NARROW_NOT_IN_CORPUS in error and not (ledger.broad_search_done or ledger.has_authoritative_unavailability):
            result = ComposeResult(fallback="not_in_corpus needs a corpus-wide search",
                                   missing=["a corpus-wide hipporag_search (no document_kind, no doc_ids)"])
            # Code runs the corpus-wide search and the second attempt composes with its result added.
            checked = (absence_check(question, ledger, executor, trace=trace)
                       if ABSENCE_CHECK_ENABLED and attempt == 0 and executor is not None else None)
            if checked is None:
                break
            shown = [*shown, checked]
            request = _request(question, asks, ledger, shown)
            continue
        with trace.stage("compose_rejected", attempt=attempt + 1, reason=error):
            pass
        result = ComposeResult(fallback="compose rejected after the absence check" if checked else
                               "compose rejected twice", missing=[error[:600]])
        # The shared prefix (system, payload) stays identical, so the retry is served from cache. Each
        # tool call is answered, as chat APIs require before the next user turn.
        request = [
            *request,
            turn.raw_message,
            *({"role": "tool", "tool_call_id": tc.id,
               "content": "Validation failed; fix and resubmit:\n" + error} for tc in turn.tool_calls),
        ]
    ledger.validation_rejections, ledger.last_rejected_submit = saved
    with trace.stage("escalate_react", reason=result.fallback, **({"needs": result.needs} if result.needs else {})):
        pass
    return result


def repair_message(result: ComposeResult) -> str:
    """The user message that starts a retrieval round after a composition that could not settle."""
    wanted = [f"{n.get('what')} ({n.get('why')})" if isinstance(n, dict) else str(n) for n in result.needs]
    wanted += result.missing
    lines = "\n".join(f"- {w}" for w in wanted[:8]) or "- the asked results above are not yet established"
    return ("The answer could not be settled from the evidence so far. Retrieve what is missing with "
            "retrieval tools (another phrasing, the event or person article, document_passages, "
            "inspect_tables, get_claim_ledger, or a corpus-wide hipporag_search); do not submit yet:\n" + lines)
