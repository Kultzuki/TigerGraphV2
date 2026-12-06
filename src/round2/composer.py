"""Answer composer: after the first retrieval turn, one call writes submit_answer from the shown
observations (no retrieval tool schemas, compact evidence), with one retry on a validation failure.
Only a fully established answer is settled here; a partial or not_in_corpus result, `needs`, a second
rejection, or a narrow not_in_corpus refusal hands the question back to the ReAct loop with its
messages unchanged. The code-run absence check exists but is switched off (ABSENCE_CHECK_ENABLED).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import validator
from .evidence_refs import apply_policy
from .grounding import content_words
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
# Models that always think (Gemini 3.x) count thinking inside max_tokens; this leaves room for it.
COMPOSER_THINKING_HEADROOM = 6000


def composer_max_tokens(model: Any) -> int:
    settings = getattr(model, "settings", None)
    return COMPOSER_MAX_TOKENS + (COMPOSER_THINKING_HEADROOM if getattr(settings, "thinking", False) else 0)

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
    """SUBMIT_ANSWER_TOOL plus an optional `needs` list, built at call time from the current schema.
    The free-text `answer` is left out: code renders the answer from the validated items, so the
    model's own answer text was never shown and only cost output tokens."""
    tool = copy.deepcopy(SUBMIT_ANSWER_TOOL)
    params = tool["function"]["parameters"]
    params["properties"].pop("answer", None)
    params["required"] = [k for k in params.get("required", []) if k != "answer"]
    params["properties"]["needs"] = copy.deepcopy(_NEEDS_SCHEMA)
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
    # A validated submission that did not settle (partial or not_in_corpus while retrieval may still
    # find more); the agent keeps the best one so a later round never loses facts already supported.
    candidate: dict[str, Any] | None = None


def established_count(submission: dict[str, Any] | None) -> int:
    """Asked items a validated submission establishes."""
    if not submission:
        return 0
    return sum(1 for c in submission.get("checks") or ()
               if c.item.get("kind") != "context" and c.ok and c.item.get("established"))


def better_submission(current: dict[str, Any] | None, new: dict[str, Any] | None) -> dict[str, Any] | None:
    """The submission with more established asked items; a tie goes to the newer one (more evidence)."""
    if new is None:
        return current
    if current is None:
        return new
    return current if established_count(current) > established_count(new) else new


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


def _refs(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("ref", "summary_ref") and isinstance(value, str):
                yield value
            else:
                yield from _refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _refs(value)


def _v5_observation(obs, room, wanted, slot_word_sets: Sequence[set[str]] = ()):
    """Remove low-relevance list entries while retaining original row refs and per-slot deciding
    passages (plus lead/infobox passages). A clipped aggregate cannot be cited as a complete summary."""
    if len(_dumps(obs)) <= room:
        return obs
    if not isinstance(obs, dict):
        return None
    view = copy.deepcopy(obs)
    view.pop("summary_ref", None)
    view["truncated_for_composition"] = True
    is_doc_passages = view.get("tool") == "document_passages" or ("doc_id" in view and "rows" in view and "title" in view)
    # Only trim lists of evidence entries. Never cut a cell, a quote or its locator.
    while len(_dumps(view)) > room:
        path = _largest_list(view)
        if not path:
            return None
        parent = view
        for key in path[:-1]:
            parent = parent[key]
        rows = parent[path[-1]]
        if not rows:
            return None

        def _row_score(idx: int) -> tuple[int, int, int, int]:
            row_words = set(content_words(_dumps(rows[idx])))
            # Per-slot max overlap ensures every unresolved slot keeps its deciding passage(s).
            best_slot = max((len(sw.intersection(row_words)) for sw in slot_word_sets), default=0)
            total_overlap = len(wanted.intersection(row_words))
            lead_bonus = 1 if (is_doc_passages and idx < 2) else 0
            return (lead_bonus, best_slot, total_overlap, -idx)

        order = sorted(range(len(rows)), key=_row_score)
        remove = set(order[:max(1, len(rows) // 4)])
        parent[path[-1]] = [row for i, row in enumerate(rows) if i not in remove]
    return view


_STRUCTURED_TOOLS = frozenset({
    "olympic_events", "olympic_medals", "athlete_results", "films", "office_succession",
    "get_claim_ledger", "inspect_tables",
})


def _document_texts(observations):
    texts = {}
    for tool, obs in observations:
        if tool != "document_passages" or not isinstance(obs, dict) or not obs.get("doc_id"):
            continue
        for row in obs.get("rows") or ():
            if isinstance(row, dict) and row.get("passage_id") and row.get("text") and not row.get("already_shown"):
                texts.setdefault((obs["doc_id"], row["passage_id"]), []).append(row["text"])
    return texts


def _passage_replaced(row, texts):
    return (isinstance(row, dict) and isinstance(row.get("text"), str) and bool(row["text"].strip())
            and any(row["text"].strip() in text for text in texts.get((row.get("doc_id"), row.get("passage_id")), ())))


def _focused_request(question, ledger, book, errors):
    book.refresh(ledger)
    pending = {k: v for k, v in book.labels.items() if k not in book.facts}
    unresolved_slots = book.unresolved_slots() if hasattr(book, "unresolved_slots") else {}
    slot_word_sets = [
        set(content_words(f"{info.get('label', '')} {_dumps(info.get('scope', {}))}"))
        for info in unresolved_slots.values()
    ]
    if not slot_word_sets:
        slot_word_sets = [set(content_words(question))]
    wanted = set(content_words(" ".join([*pending.values(), *errors]) or question)) | set().union(*slot_word_sets)
    has_newer = len(ledger.observations) > book.last_observation
    visible = [apply_policy(r.raw, ledger.clock, ledger.policy, resolved_under=r.resolved_under)[0]
               for r in ledger.observations]
    document_texts = _document_texts((r.tool, view) for r, view in zip(ledger.observations, visible))
    observations = []
    for record, view in zip(ledger.observations, visible):
        if record.n <= book.last_observation and has_newer and (book.facts or wanted):
            # Across follow-up rounds, keep older prose rows only when relevant to unresolved requests;
            # also retain an excerpt when its expanded replacement may be trimmed below.
            if record.tool not in _STRUCTURED_TOOLS:
                rows = [r for r in view.get("rows", []) if wanted.intersection(content_words(_dumps(r)))
                        or (record.tool == "hipporag_search" and _passage_replaced(r, document_texts))]
                if not rows and not wanted.intersection(content_words(_dumps(view.get("summary", {})))):
                    continue
                view = {**view, "rows": rows}
        observations.append((record.tool, view))
    # Reserve budget for dispute/cutoff claim ledgers, structured tables, and linked event articles
    # before packing background passages; emit packed observations in original chronological order.
    linked_event_docs: set[str] = set()
    for _, obs in observations:
        if isinstance(obs, dict):
            for ev in (obs.get("summary") or {}).get("linked_claim_events") or ():
                if isinstance(ev, dict):
                    linked_event_docs.update(d for d in (ev.get("doc_ids") or ()) if isinstance(d, str))

    def _priority(item: tuple[int, str, Any]) -> tuple[int, int]:
        idx, tool, obs = item
        if tool == "get_claim_ledger" or (
            isinstance(obs, dict) and isinstance((obs.get("summary") or {}).get("linked_claim_ledger"), dict)
        ):
            return (0, idx)
        if tool in _STRUCTURED_TOOLS:
            return (1, idx)
        if tool == "document_passages" and isinstance(obs, dict) and obs.get("doc_id") in linked_event_docs:
            return (2, idx)
        return (3, idx)

    remaining = 20000 if not book.last_observation else 14000
    indexed = [(i, tool, obs) for i, (tool, obs) in enumerate(observations)]
    # Drop duplicate source_record prose rows already covered by an attached linked_claim_ledger
    # (retaining the full ledger with deciding quotes, rival sources, and effective times/cutoffs).
    for pos_idx, (i, tool, obs) in enumerate(indexed):
        if (tool == "hipporag_search" and isinstance(obs, dict)
                and isinstance((obs.get("summary") or {}).get("linked_claim_ledger"), dict)):
            raw_rows = obs.get("rows") or ()
            kept_rows = [r for r in raw_rows if not (isinstance(r, dict) and r.get("covered_by_claim_ledger"))]
            if len(kept_rows) != len(raw_rows):
                indexed[pos_idx] = (i, tool, {**obs, "rows": kept_rows})
    # Set aside space for excerpts before a large table or ledger can exhaust the prose budget.
    # Return that evidence only when its equivalent expanded text did not survive packing.
    reserve = min(3500, remaining // 4)
    backups = {}
    for i, tool, obs in indexed:
        if tool != "hipporag_search" or not isinstance(obs, dict):
            continue
        backup = {"rows": [], "truncated_for_composition": True}
        for row in obs.get("rows") or ():
            if not _passage_replaced(row, document_texts):
                continue
            candidate = {**backup, "rows": [*backup["rows"], row]}
            if len(_dumps(candidate)) < reserve:
                backup = candidate
        if backup["rows"]:
            backups[i] = backup
            reserve -= len(_dumps(backup)) + 1
            remaining -= len(_dumps(backup)) + 1
    order = sorted(indexed, key=_priority)
    sizes = {i: len(_dumps(obs)) for i, _, obs in indexed}
    packed_by_idx: dict[int, Any] = {}
    for pos, (i, tool, obs) in enumerate(order):
        rest = sum(sizes[j] for j, _, _ in order[pos + 1:])
        if tool in _STRUCTURED_TOOLS and sizes[i] <= 24000:
            view = obs
        elif sizes[i] + rest <= remaining:
            view = obs
        else:
            denom = max(1, sizes[i] + rest)
            room = max(remaining // (len(order) - pos), int(remaining * sizes[i] / denom))
            view = _v5_observation(obs, room, wanted, slot_word_sets)
        if view:
            remaining = max(0, remaining - len(_dumps(view)) - 1)
            packed_by_idx[i] = view
    packed_texts = _document_texts((observations[i][0], obs) for i, obs in packed_by_idx.items())
    for i, tool, original in indexed:
        if tool != "hipporag_search" or not isinstance(original, dict):
            continue
        view = packed_by_idx.get(i, {"rows": [], "truncated_for_composition": True})
        rows = [r for r in view.get("rows", ()) if not _passage_replaced(r, packed_texts)]
        rows.extend(r for r in backups.get(i, {}).get("rows", ())
                    if r not in rows and not _passage_replaced(r, packed_texts))
        if i in packed_by_idx or rows:
            packed_by_idx[i] = {**view, "rows": rows}
    packed = [packed_by_idx[i] for i in range(len(observations)) if i in packed_by_idx]
    book.shown_refs.update(_refs(packed))
    book.last_observation = len(ledger.observations)
    unresolved = book.unresolved_slots() if hasattr(book, "unresolved_slots") else pending
    data = {"question": question, "unresolved_requests": unresolved,
            "verified": {key: item["value"] for key, (item, _) in book.facts.items()},
            "observations": packed}
    if errors:
        data["validation_feedback"] = errors
    if ledger.policy:
        data["time_policy"] = ledger.policy.describe()
    instruction = (" Use the supplied request_id for each planned result and match its expected shape "
                   "(scalar, list, comparison, trend, verdict) and any listed required_fields for every entry "
                   "(never answer a list slot with a bare count or bare names when event/year/medal fields are "
                   "required). Return only unresolved or corrected facts; "
                   "entity resolution, article identification, and premises belong in kind='context', never "
                   "as answered requested facts. Code retains and revalidates verified facts. Include any "
                   "further results requested by the question. Preserve lists as separate JSON array entries "
                   "(including team rosters and tied winners), even when an aggregate is available. For trends "
                   "with requested extrema, emit both the peak and trough explicitly (using min/max computation "
                   "with field and return_field='year', citing all comparable edition rows to retain ties). "
                   "Include the deciding source's stated reason, effective date/cutoff, or factual basis beside "
                   "each authoritative value, and attach any relevant competing, provisional, or unconfirmed "
                   "account as a kind='context' qualifier (`qualifies`) on that slot. Use established=false "
                   "for an outcome the sources leave unconfirmed and name each missing part.")
    return [{"role": "system", "content": COMPOSER_PROMPT + instruction},
            {"role": "user", "content": _dumps(data)}]


def _request(question: str, asks: Sequence[str], ledger: EvidenceLedger,
             shown: Sequence[tuple[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": COMPOSER_PROMPT},
        {"role": "user", "content": compose_payload(question, asks, ledger, shown)},
    ]


def compose(question: str, messages: Sequence[dict[str, Any]], ledger: EvidenceLedger, asks: Sequence[str], *,
            model: Model, trace: TraceRecorder, executor: ToolExecutor | None = None,
            settle_any: bool = False, book=None, extra: Sequence[tuple[str, Any]] = ()) -> ComposeResult:
    """Up to two compose calls (the second with the first's rejection, or after an absence check);
    never edits `messages`. `extra` holds (ref prefix, observation) pairs code retrieved outside the
    chat (evidence expansion); they are shown after the chat's own observations."""
    shown = [*shown_observations(messages, ledger), *extra]
    request = (_focused_request(question, ledger, book, []) if book is not None
               else _request(question, asks, ledger, shown))
    tools = [compose_tool()]
    if book is not None:
        props = tools[0]["function"]["parameters"]["properties"]
        props["requested_items"]["items"]["properties"]["request_id"] = {"type": "string"}
        props["requested_items"]["items"]["properties"]["computation"]["properties"]["return_field"] = {
            "type": "string", "enum": ["year"],
        }
    # A failed composition leaves the ReAct loop's validation state as it found it.
    saved = (ledger.validation_rejections, ledger.last_rejected_submit)
    result = ComposeResult()
    checked: tuple[str, Any] | None = None
    for attempt in range(2):
        try:
            turn = model.chat_turn("compose", request, tools, tool_choice=_FORCED_SUBMIT,
                                   max_tokens=composer_max_tokens(model))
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
        if needs and not settle_any and book is None:  # a settling composition answers from what it has
            result = ComposeResult(fallback="needs", needs=needs)
            break
        # The second attempt is validated as final: its supported items stand (verdicts trimmed to
        # their supported sentences); it settles only when every asked item still holds (answered).
        raw = submit.arguments_raw
        if book is not None:
            try:
                patch = json.loads(raw)
            except (ValueError, TypeError):
                patch = {}
            items = patch.get("requested_items") if isinstance(patch, dict) else None
            if (isinstance(items, list) and items and all(isinstance(i, dict) and isinstance(i.get("item"), str)
                    and isinstance(i.get("support", []), list) for i in items)):
                merged = book.assemble(items, ledger)
                if merged:
                    raw = _dumps({**patch, "requested_items": merged})
        slot_reqs = book.slot_requirements() if (book is not None and hasattr(book, "slot_requirements")) else None
        accepted, error = validator.validate_submission(question, raw, ledger,
                                                        final_chance=attempt == 1 and checked is None,
                                                        trace=trace, slot_requirements=slot_reqs)
        if accepted is not None:
            if book is not None:
                book.remember(accepted)
                if needs and not settle_any:
                    return ComposeResult(candidate=accepted, needs=needs, fallback="needs")
            if accepted.get("status") == "answered" or checked is not None or settle_any:
                return ComposeResult(accepted=accepted)
            # An asked result the evidence so far does not establish may still be in the corpus: one
            # more retrieval round looks for it before settling.
            missing = [c.item["item"] for c in accepted.get("checks") or ()
                       if c.item.get("kind") != "context" and not (c.ok and c.item.get("established"))]
            result = ComposeResult(fallback=f"composer derived {accepted.get('status')}; retrieval continues",
                                   missing=missing, candidate=accepted)
            break
        error = error or "rejected"
        if NARROW_NOT_IN_CORPUS in error and not ledger.broad_search_done:
            result = ComposeResult(fallback="not_in_corpus needs a corpus-wide search",
                                   missing=["a corpus-wide hipporag_search (no document_kind, no doc_ids)"])
            # Code runs the corpus-wide search and the second attempt composes with its result added;
            # always so when this composition settles (no retrieval round follows to run it).
            checked = (absence_check(question, ledger, executor, trace=trace)
                       if (ABSENCE_CHECK_ENABLED or settle_any) and attempt == 0 and executor is not None
                       else None)
            if checked is None:
                break
            shown = [*shown, checked]
            request = (_focused_request(question, ledger, book, []) if book is not None
                       else _request(question, asks, ledger, shown))
            continue
        with trace.stage("compose_rejected", attempt=attempt + 1, reason=error):
            pass
        result = ComposeResult(fallback="compose rejected after the absence check" if checked else
                               "compose rejected twice", missing=[error[:600]])
        if book is not None:
            salvage, _ = validator.validate_submission(question, raw, ledger, final_chance=True, trace=trace,
                                                       slot_requirements=slot_reqs)
            if salvage is not None:
                book.remember(salvage)
                result.candidate = salvage
        # Keep the shared prefix (system, payload) identical on in-round validation retries so the
        # model sees the full evidence + its prior attempt, and the provider serves it from cache.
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


def validator_feedback(result: ComposeResult) -> str:
    """What a composition that did not settle was missing or why code rejected it, so the next turn
    retrieves what is missing or avoids the same mistakes instead of repeating them."""
    lines = "\n".join(f"- {m}" for m in result.missing[:6])
    return ("A draft answer from the observations so far did not settle:\n" + lines
            + "\nRetrieve what is missing if needed, then submit with values written as the rows state them.")


def repair_message(result: ComposeResult) -> str:
    """The user message that starts a retrieval round after a composition that could not settle."""
    wanted = [f"{n.get('what')} ({n.get('why')})" if isinstance(n, dict) else str(n) for n in result.needs]
    wanted += result.missing
    lines = "\n".join(f"- {w}" for w in wanted[:8]) or "- the asked results above are not yet established"
    return ("The answer could not be settled from the evidence so far. Retrieve what is missing with "
            "retrieval tools (another phrasing, the event or person article, document_passages, "
            "inspect_tables, get_claim_ledger, or a corpus-wide hipporag_search); do not submit yet:\n" + lines)
