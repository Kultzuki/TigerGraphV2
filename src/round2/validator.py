"""Submission validation (each item against its refs), JSON repair, and the final answer record."""

from __future__ import annotations

import json
import re
from typing import Any

from .evidence_refs import (
    ItemCheck,
    answer_problems,
    as_unestablished,
    trim_verdict,
    check_item,
    compose_from_items,
    element_docs,
    explain_from_items,
    grounded_sentences,
    rendered_qualifiers,
)
from .evidence_tools import EvidenceTools
from .grounding import contains_literal, normalize_typography
from .ledger import EvidenceLedger
from .trace import TraceRecorder

# Validation rejections the model may fix before the next submission is final (trimmed to the
# items that pass, never accepted unchecked).
MAX_VALIDATION_RETRIES = 2
INVALID_SUBMIT_JSON = "Invalid JSON for submit_answer"
# Conservativeness order of statuses: dropped items never raise a status.
STATUS_RANK = {"not_in_corpus": 0, "partial": 1, "answered": 2}
_ANSWER_KEY = re.compile(r'"answer"\s*:\s*')
_NEXT_TOP_KEY = re.compile(r'\s*,\s*"(?:explanation|requested_items|status|citations)"\s*:')
_NUMBER_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                 "sixteen seventeen eighteen nineteen twenty").split()


def _repair_answer(raw: str, error_pos: int) -> tuple[dict[str, Any], str] | None:
    """submit_answer arguments whose `answer` value is not JSON: blank that value (up to the next
    top-level key) when the parse error lies inside it. Returns (payload, the unparsable span)."""
    key = _ANSWER_KEY.search(raw)
    if key is None or error_pos < key.end():
        return None
    begin = key.end()
    ends = [m.start() for m in _NEXT_TOP_KEY.finditer(raw, begin)]
    tail = raw.rstrip()
    if tail.endswith("}"):
        ends.append(len(tail) - 1)  # `answer` was the last key
    for end in ends:
        if error_pos > end:
            continue
        try:
            payload = json.loads(raw[:begin] + '""' + raw[end:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload, raw[begin:end]
    return None



# Locators the model may quote in its explanation (refs like o2.3, hex ids, snake_case tool/field names):
# they are not facts, so they are removed before the explanation is checked against the evidence.
_LOCATOR_PAREN = re.compile(r"\s*\([^()]*(?:\bo\d+\.(?:\d+|s|[cmx]\d+)\b|\b[0-9a-f]{16,}\b|\b[a-z]+_[a-z_]+\b)[^()]*\)")
_LOCATOR_TOKEN = re.compile(r"\b(?:o\d+\.(?:\d+|s|[cmx]\d+)|[0-9a-f]{16,})\b")


def strip_locators(text: str) -> str:
    text = _LOCATOR_PAREN.sub("", text)
    text = _LOCATOR_TOKEN.sub("", text)
    return re.sub(r"\s{2,}", " ", re.sub(r"\s+([,.;:])", r"\1", text)).strip()

def _bare_number(value: Any) -> tuple[str, str] | None:
    """(digits, number word or "") of a value that is only a number: 2, 2.0, "2", "two"; else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number: float = value
    elif isinstance(value, str):
        text = value.strip().rstrip(".").strip().casefold()
        if text in _NUMBER_WORDS[1:]:
            number = _NUMBER_WORDS.index(text)
        elif text.isascii() and text.isdigit() and len(text) <= 6:
            number = int(text)
        else:
            return None
    else:
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    if float(number).is_integer():
        n = int(number)
        return str(n), (_NUMBER_WORDS[n] if 1 <= n < len(_NUMBER_WORDS) else "")
    return f"{number:g}", ""


def _restates_question(value: Any, question: str) -> bool:
    """Whether a bare-number value is a number the question itself states (as digits or as a word)."""
    number = _bare_number(value)
    if number is None:
        return False
    digits, word = number
    return contains_literal(question, digits) or bool(word and contains_literal(question.casefold(), word))


def _demote_premises(checks: list[ItemCheck], question: str) -> list[str]:
    """Treat established asked facts that only restate a number of the question as context.

    A count the question already states ("which two ...": 2) is its premise, not an asked result,
    so it does not make the answer partial. Never demotes every asked item. Returns the labels.
    """
    asked = [c for c in checks if c.item["kind"] != "context"]
    premises = [c for c in asked if c.item["kind"] == "fact" and c.item["established"]
                and _restates_question(c.item.get("value"), question)]
    if not premises or len(premises) == len(asked):
        return []
    for c in premises:
        c.item = {**c.item, "kind": "context"}
    return [c.item["item"] for c in premises]


def _attach_qualifiers(checks: list[ItemCheck]) -> list[dict[str, Any]]:
    """Attach each context item to the asked item its `qualifies` index names; return the ignored ones.

    `qualifies` is never a rejection reason: on a non-context item, or naming no asked item, it is
    ignored. Only validated, established context items are rendered (see rendered_qualifiers).
    """
    ignored: list[dict[str, Any]] = []
    for position, c in enumerate(checks):
        target = c.item.get("qualifies")
        if target is None:
            continue
        reason = ""
        if c.item["kind"] != "context":
            reason = "only a context item can qualify an asked item"
        elif type(target) is not int or not 0 <= target < len(checks) or target == position:
            reason = "qualifies must be the 0-based index of another requested item"
        elif checks[target].item["kind"] not in ("fact", "verdict"):
            reason = "qualifies must name an asked (fact or verdict) item"
        elif not c.item["established"]:
            reason = "a context item that is not established is not rendered"
        if reason:
            ignored.append({"item": c.item["item"], "qualifies": target, "reason": reason})
        else:
            checks[target].qualifiers.append(c)
    return ignored


def _pooled_people(check: ItemCheck, ledger: EvidenceLedger) -> str | None:
    """Why an item's award rows pool different people that one athlete_results name matched, if they do.

    Ownership comes from the tool's own rows (recipients[].person_id), matched to the rows shown.
    """
    tools = {f"o{r.n}": r.tool for r in ledger.observations}
    shown = [ledger.registry.items[s] for s in check.item.get("support") or ()
             if isinstance(s, str) and s in ledger.registry.items and ledger.registry.items[s].is_row
             and tools.get(s.split(".", 1)[0]) == "athlete_results"]
    if len(shown) < 2:
        return None
    lookups = [res for key, (res, _) in ledger.cache.items()
               if json.loads(key).get("tool") == "athlete_results"
               and any(g.reason == "ambiguous_person" for g in res.coverage.gaps)]
    if not lookups:
        return None
    fields = ("year", "season", "sport", "event_label", "event_format", "color")

    def signature(row: dict[str, Any]) -> tuple[str, ...]:
        return tuple(str(row.get(k) or "") for k in fields)

    owners: dict[str, set[str]] = {e.ref: set() for e in shown}
    people: dict[str, dict[str, Any]] = {}
    for res in lookups:
        candidates = {p.get("id"): p.get("name", "") for p in res.summary.get("people", ()) if isinstance(p, dict)}
        for e in shown:
            el = e.element if isinstance(e.element, dict) else {}
            owners[e.ref].update(p for p in (el.get("person_id"), *(el.get("person_ids") or ())) if p in candidates)
        for raw in res.rows:
            if not isinstance(raw, dict):
                continue
            recipients = [r for r in raw.get("recipients") or () if isinstance(r, dict)]
            pids = {r.get("person_id") for r in recipients if r.get("person_id") in candidates}
            for pid in pids:
                info = people.setdefault(pid, {"name": candidates[pid], "nocs": set(), "sports": set()})
                info["nocs"].update(r["noc_code"] for r in recipients if r.get("person_id") == pid and r.get("noc_code"))
                if raw.get("sport"):
                    info["sports"].add(str(raw["sport"]))
            for e in shown:
                if (isinstance(e.element, dict) and signature(e.element) == signature(raw)
                        and element_docs(e.element) <= element_docs(raw)):
                    owners[e.ref].update(pids)
    owned = [o for o in owners.values() if o]
    if len(owned) < 2 or set.intersection(*owned):
        return None
    described = []
    for pid in sorted(set().union(*owned)):
        info = people.get(pid, {"name": "?", "nocs": set(), "sports": set()})
        refs = ", ".join(ref for ref, o in owners.items() if pid in o)
        described.append(f"{info['name']} ({'/'.join(sorted(info['nocs'])) or 'NOC not stated'}, "
                         f"{'/'.join(sorted(info['sports'])) or 'sport not stated'}; person_id {pid}): {refs}")
    return ("support pools award rows of different people with the same name: " + "; ".join(described)
            + ". Use only the rows of the person the question asks about (or rerun athlete_results with person_id).")


def validate_submission(
    question: str,
    raw_args_str: str,
    ledger: EvidenceLedger,
    *,
    final_chance: bool,
    trace: TraceRecorder,
) -> tuple[dict[str, Any] | None, str | None]:
    unparsed: dict[str, Any] = {}
    try:
        payload = json.loads(raw_args_str) if raw_args_str.strip() else {}
    except json.JSONDecodeError as exc:
        # A non-JSON `answer` value is blanked and the answer rebuilt from the validated items.
        repaired = _repair_answer(raw_args_str, exc.pos)
        if repaired is None:
            return None, f"{INVALID_SUBMIT_JSON}: {exc}"
        payload, span = repaired
        unparsed = {"answer_unparsed": True, "answer_unparsed_span": span[:160]}
    if not isinstance(payload, dict):
        return None, "submit_answer arguments must be a JSON object."
    if ledger.tool_calls_executed == 0 and not final_chance:
        return None, "Query TigerGraph tools before answering. Never answer from memory."

    explanation = payload.get("explanation")
    explanation = strip_locators(explanation) if isinstance(explanation, str) else ""
    if not explanation and not final_chance:
        return None, "explanation must be a nonempty string."

    items = payload.get("requested_items")
    if (
        not isinstance(items, list)
        or not items
        or any(
            not isinstance(it, dict)
            or not isinstance(it.get("item"), str)
            or not it["item"].strip()
            or it.get("kind") not in {"fact", "verdict", "context"}
            or type(it.get("established")) is not bool
            or not isinstance(it.get("support", []), list)
            for it in items
        )
    ):
        return None, (
            "requested_items must be a nonempty list of {item, kind ('fact'|'verdict'|'context'), "
            "established (bool), value, support (list of refs), computation (optional)} objects."
        )
    if not any(it["kind"] != "context" for it in items):
        return None, "List at least one asked fact or verdict in requested_items (context items support it)."

    checks = [check_item(i, it, ledger.registry, question) for i, it in enumerate(items)]
    if final_chance:
        # Last attempt: a verdict keeps its supported sentences, and a value its own typed evidence
        # records as unavailable is reported as missing, never as an established value.
        checks = [trim_verdict(c, ledger.registry, question) if not c.ok else c for c in checks]
        checks = [as_unestablished(c, ledger.registry) if c.item["established"] and c.unavailable else c
                  for c in checks]
    for c in checks:
        pooled = _pooled_people(c, ledger) if c.item["established"] else None
        if pooled:
            c.ok = False
            c.reasons.append(pooled)
        # The time policy applies to the final citations too, whatever an entry still names.
        hidden = sorted(d for d in c.docs if not ledger.clock.visible(d, ledger.policy))
        if hidden:
            c.docs -= set(hidden)
            if c.item["established"] and not c.docs:
                c.ok = False
                c.reasons.append(f"its sources {hidden} are not available under the time policy "
                                 f"({ledger.policy.describe()})")
    # Before status derivation: a count that restates the question is context, and context items
    # attach to the asked item they qualify (positions in `checks` are the submitted indexes).
    demoted = _demote_premises(checks, question)
    qualifies_ignored = _attach_qualifiers(checks)
    # A failing context item that qualifies no asked item would never be rendered or cited, so it is
    # dropped instead of rejecting the submission. One that does qualify still rejects, so the model
    # can fix the qualifier; the final attempt keeps today's handling of every failing item.
    attached = {id(q) for c in checks for q in c.qualifiers}
    dropped = [] if final_chance else [c for c in checks if c.item["kind"] == "context" and not c.ok
                                       and id(c) not in attached]
    if dropped:
        gone = {id(c) for c in dropped}
        checks = [c for c in checks if id(c) not in gone]
    notes = {**({"demoted_premise": demoted} if demoted else {}),
             **({"qualifies_ignored": qualifies_ignored} if qualifies_ignored else {}),
             **({"context_dropped": [{"item": c.item["item"], "reasons": list(c.reasons)} for c in dropped]}
                if dropped else {})}
    answer = payload.get("answer")
    if unparsed:
        answer = compose_from_items(checks)
    elif answer is None or answer == "":
        answer = explanation
    failing = [c for c in checks if not c.ok]
    # The emitted answer is rendered from the validated items, so the model's own answer text is
    # never shown: its unsupported numbers and names are recorded, not argued over.
    ignored = [] if unparsed else answer_problems(answer, question, checks)
    problems: list[str] = []
    asked = [c for c in checks if c.item["kind"] != "context"]
    kept = [c for c in asked if c.ok and c.item["established"]]
    derived = "answered" if len(kept) == len(asked) else ("partial" if kept else "not_in_corpus")
    # Status follows the validated asked items; a more conservative claim (the model judging that an
    # asked result is missing) stands, a more optimistic one does not.
    claimed = payload.get("status")
    status = derived if claimed not in STATUS_RANK else min(claimed, derived, key=STATUS_RANK.__getitem__)

    report = [
        {"item": c.item["item"], "kind": c.item["kind"], "established": c.item["established"], "ok": c.ok,
         "support": list(c.item.get("support") or ()), **({"reasons": c.reasons} if c.reasons else {}),
         **({"qualifies": c.item["qualifies"]} if c.item.get("qualifies") is not None else {}),
         **({"computation_ignored": True} if c.computation_ignored else {})}
        for c in checks
    ]
    statuses = {"status": status, "claimed_status": claimed, "derived_status": derived}
    if (failing or problems) and not final_chance:
        ledger.validation_rejections += 1
        with trace.stage("validate_answer", passed=False, final=False, items=report, answer_problems=problems,
                              **statuses, **unparsed, **notes):
            pass
        lines = [f"- item {c.index + 1} ({c.item['item'][:80]}): {'; '.join(c.reasons)}" for c in failing]
        if problems:
            lines.append(f"- answer: {', '.join(problems)} are not stated by any validated item's support; "
                         "attach them to an item (kind 'context' if not asked) or remove them.")
        return None, ("Validation failed; nothing was accepted. Fix and resubmit (support must be refs shown "
                      "above; write values exactly as those rows state them):\n" + "\n".join(lines))

    # Only a corpus-wide search (no document_kind, no doc_ids) shows that something is absent.
    if status == "not_in_corpus" and not final_chance and not (
        ledger.broad_search_done or ledger.has_authoritative_unavailability
    ):
        return None, (
            ("" if claimed == "not_in_corpus" else "No asked item is established, so status is 'not_in_corpus'. ")
            + "Cannot declare status='not_in_corpus' after only narrow lookups (structured tools, or a "
            "hipporag_search restricted by document_kind or doc_ids). Run hipporag_search without "
            "document_kind and doc_ids (hybrid or lexical_only=true) first to check the full corpus."
        )

    # Emit only the requested items. Unasked background can aid reasoning without becoming an
    # uncited assertion in the answer or explanation.
    answer = compose_from_items(asked)
    # Every row and summary currently shown (the registry holds them after the time policy).
    shown = [e for e in ledger.registry.items.values()
             if all(ledger.clock.visible(d, ledger.policy) for d in e.docs)]
    sentences, explanation_dropped, explanation_docs = grounded_sentences(explanation, asked, question, shown)
    explanation = explain_from_items(asked, sentences, policy=ledger.policy, withheld=sorted(ledger.withheld))
    rebuilt = bool(failing or problems)
    with trace.stage("validate_answer", passed=not rebuilt, final=final_chance, rebuilt=rebuilt,
                          **statuses, items=report, answer_problems=problems, **unparsed, **notes,
                          **({"answer_text_ignored": ignored} if ignored else {}),
                          **({"explanation_dropped": explanation_dropped} if explanation_dropped else {})):
        pass

    # The documents behind the explanation's own figures and names are cited as well; _finalize
    # records them in a verified_fact step, so citations stay the union of verified facts.
    # A rendered qualifier's documents are cited with the item it qualifies.
    citations = sorted({d for c in asked if c.ok for d in c.docs}
                       | {d for c in asked for q in rendered_qualifiers(c) for d in q.docs} | explanation_docs)
    return {
        "status": status,
        "answer": answer,
        "explanation": explanation or "Answered from the cited TigerGraph rows.",
        "citations": citations,
        "checks": asked,
        "rebuilt": rebuilt,
    }, None


def finalize(question: str, submission: dict[str, Any], ledger: EvidenceLedger, *, turns: int,
             trace: TraceRecorder, evidence: EvidenceTools) -> dict[str, Any]:
    status = submission["status"]
    answer = normalize_typography(submission["answer"])
    explanation = normalize_typography(submission["explanation"])
    citations: list[str] = submission["citations"]
    checks: list[ItemCheck] = submission["checks"]

    if trace.graph_calls == 0:
        evidence.verify_index()

    citation_set = set(citations)
    covered: set[str] = set()
    for c in checks:
        item_docs = sorted(d for d in c.docs if d in citation_set) if c.ok else []
        covered.update(item_docs)
        qualifiers = [{"item": q.item["item"], "value": q.item.get("value"),
                       "citations": sorted(d for d in q.docs if d in citation_set)} for q in rendered_qualifiers(c)]
        covered.update(d for q in qualifiers for d in q["citations"])
        with trace.stage(
            "verified_fact",
            request=c.item["item"],
            kind=c.item["kind"],
            value=c.item.get("value"),
            support=list(c.item.get("support") or ()),
            **({"computation": c.item["computation"]} if c.item.get("computation") else {}),
            **({"computed": c.computed} if c.computed else {}),
            validated=c.ok,
            supported=bool(item_docs and c.ok and c.item["established"]),
            complete=bool(item_docs and c.ok and c.item["established"]) and status == "answered",
            reason="; ".join(c.reasons) if c.reasons else explanation,
            citations=item_docs,
            **({"qualifiers": qualifiers} if qualifiers else {}),
        ):
            pass
    remaining = sorted(citation_set - covered)
    if remaining:
        with trace.stage(
            "verified_fact",
            request=question,
            supported=status != "not_in_corpus",
            complete=status == "answered",
            reason=explanation,
            citations=remaining,
        ):
            pass
    with trace.stage(
        "verify_answer",
        status=status,
        citations=len(citations),
        turns=turns,
        tool_calls=ledger.tool_calls_executed,
        rebuilt=bool(submission.get("rebuilt")),
        **({"time_policy": ledger.policy.describe()} if ledger.policy else {}),
    ):
        pass
    return trace.answer(status, answer, explanation, citations)
