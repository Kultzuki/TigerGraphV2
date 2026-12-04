"""Compose the answer after turn 1 from the observations, instead of a second ReAct turn.

One forced submit_answer call sees a short static prompt and the question's shown observations, with
no retrieval tool schemas and no conversation history. It is validated like any submission and
retried once with the reasons; when it asks for more evidence (`needs`) or still fails, the ReAct
loop continues from turn 2 with its own messages unchanged.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from . import validator
from .ledger import EvidenceLedger, _dumps
from .model import BILLING_ERROR, AgentError, Model, ToolCall
from .prompts import COMPOSER_PROMPT
from .tool_schemas import SUBMIT_ANSWER_TOOL
from .trace import TraceRecorder

# Serialized size cap of the observations sent to the composer.
COMPOSER_EVIDENCE_CHARS = 16000
COMPOSER_MAX_TOKENS = 1200
# Model calls that must remain before composing: two compose calls still leave the fallback a turn.
MIN_CALLS_TO_COMPOSE = 4
NOTE_KEYS = ("fast_path_note", "catalog_note", "scope_note", "policy_note")
# Start of the validator's refusal of not_in_corpus when no corpus-wide search ran; the composer
# cannot search, so that refusal sends the question back to the ReAct loop. Prefer the validator's
# own constant once it exports one.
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


def cap_observations(shown: Sequence[tuple[str, Any]], limit: int = COMPOSER_EVIDENCE_CHARS) -> list[Any]:
    """Whole observations in order while the serialized list fits `limit`; the one that crosses it keeps
    its leading rows (refs unchanged) and `rows_truncated`; later ones are marked omitted."""
    out: list[Any] = []
    used = 2  # the list's brackets
    for i, (prefix, obs) in enumerate(shown):
        sep = 1 if out else 0
        size = len(_dumps(obs)) + sep
        if used + size <= limit:
            out.append(obs)
            used += size
            continue
        rows = obs.get("rows") if isinstance(obs, dict) else None
        if isinstance(rows, list) and rows:
            head = {**obs, "rows": [], "rows_truncated": True}
            total = used + sep + len(_dumps(head))
            kept: list[Any] = []
            for row in rows:
                extra = len(_dumps(row)) + (1 if kept else 0)
                if total + extra > limit:
                    break
                kept.append(row)
                total += extra
            head["rows"] = kept
            out.append(head if total <= limit else _omitted(prefix))
        else:
            out.append(_omitted(prefix))
        out.extend(_omitted(p) for p, _ in shown[i + 1:])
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


def _needs(arguments_raw: str) -> list[Any]:
    try:
        args = json.loads(arguments_raw) if arguments_raw.strip() else {}
    except json.JSONDecodeError:
        return []
    needs = args.get("needs") if isinstance(args, dict) else None
    return [n for n in needs if n] if isinstance(needs, list) else []


def compose(question: str, messages: Sequence[dict[str, Any]], ledger: EvidenceLedger, asks: Sequence[str], *,
            model: Model, trace: TraceRecorder) -> ComposeResult:
    """Up to two compose calls (the second with the first's rejection); never edits `messages`."""
    request: list[dict[str, Any]] = [
        {"role": "system", "content": COMPOSER_PROMPT},
        {"role": "user", "content": compose_payload(question, asks, ledger, shown_observations(messages, ledger))},
    ]
    tools = [compose_tool()]
    # A failed composition leaves the ReAct loop's validation state as it found it.
    saved = (ledger.validation_rejections, ledger.last_rejected_submit)
    result = ComposeResult()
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
            return ComposeResult(accepted=accepted)
        error = error or "rejected"
        if NARROW_NOT_IN_CORPUS in error and not (ledger.broad_search_done or ledger.has_authoritative_unavailability):
            result = ComposeResult(fallback="not_in_corpus needs a corpus-wide search")
            break
        with trace.stage("compose_rejected", attempt=attempt + 1, reason=error):
            pass
        result = ComposeResult(fallback="compose rejected twice")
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
