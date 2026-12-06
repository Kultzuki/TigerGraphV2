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
from .grounding import contains_literal, content_words, normalize_typography
from .ledger import EvidenceLedger
from .trace import TraceRecorder

# Validation rejections the model may fix before the next submission is final (trimmed to the
# items that pass, never accepted unchecked).
MAX_VALIDATION_RETRIES = 2
# Before the final attempt a failing verdict is cut to its supported sentences when they are at least
# this share of it; a smaller remainder goes back to the model to fix.
VERDICT_TRIM_SHARE = 0.5
INVALID_SUBMIT_JSON = "Invalid JSON for submit_answer"
# A fact value that states only an absence (read from the model's own value, never the question).
_ABSENT_VALUE = re.compile(
    r"^\s*(?:none|null|n/?a|nil|unknown|no (?:data|record|value|result)s?|not (?:available|recorded|"
    r"certified|stated|established|confirmed|reported|known|in the corpus))\b", re.IGNORECASE)
_NO_DATA_VALUE = re.compile(r"^\s*(?:no (?:data|records?|values?|results?)|unknown|n/?a|not in the corpus)\b",
                            re.IGNORECASE)
# A verdict that explicitly reports uncertainty cannot establish the underlying outcome.
_UNDECIDED_VERDICT_VALUE = re.compile(
    r"^\s*(?:no\s*\(\s*unconfirmed or unavailable\s*\)|unconfirmed or unavailable\b|"
    r"(?:the (?:check|review) )?(?:could |can )?neither confirm nor rule out\b)", re.IGNORECASE,
)
_FACT_CLAUSE_BOUNDARY = re.compile(
    r"[;,!?]|\.(?:\s|$)|\b(?:but|although|even though|whereas|while)\b|"
    r"\b(?:(?<!\d )and|and(?! \d))\b",  # Keep jointly reported figures in the same clause.
    re.IGNORECASE,
)
_UNCERTAIN_FINDING = re.compile(
    r"[^:]*\b(?:neither confirm nor rule out|(?:could|can) not (?:confirm|determine|verify) (?:whether|if)|"
    r"(?:could|can) not be (?:confirmed|verified)|(?:remains?|is|are|was|were) unconfirmed)\b[^:]*",
    re.IGNORECASE,
)
_MISSING_RECORD = re.compile(
    r"(?:[^:]+\b(?:contains?|records?|shows?|lists?|has|have) no (?:\w+ )*(?:entry|record|result)s?\b[^:]*|"
    r"no (?:\w+ )+(?:was|were|is|are) (?:recorded|confirmed|verified|established))",
    re.IGNORECASE,
)
# Conservativeness order of statuses: dropped items never raise a status.
STATUS_RANK = {"not_in_corpus": 0, "partial": 1, "answered": 2}
_ANSWER_KEY = re.compile(r'"answer"\s*:\s*')
_NEXT_TOP_KEY = re.compile(r'\s*,\s*"(?:explanation|requested_items|status|citations)"\s*:')
_NUMBER_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                 "sixteen seventeen eighteen nineteen twenty").split()


def _unestablished_value(item: dict[str, Any], ledger: EvidenceLedger) -> bool:
    kind, value = item["kind"], item.get("value")
    if not isinstance(value, str):
        return False
    if kind == "verdict":
        return bool(_NO_DATA_VALUE.match(value) or _UNDECIDED_VERDICT_VALUE.match(value))
    if kind != "fact":
        return False
    if _ABSENT_VALUE.match(value):
        return True
    # One source can document an unsuccessful check without establishing its underlying outcome.
    # Across different sources the same wording can report competing accounts and their caveats.
    clauses = [part.strip() for part in _FACT_CLAUSE_BOUNDARY.split(value) if part.strip()]
    if not any(_UNCERTAIN_FINDING.fullmatch(part) for part in clauses) or any(
        not (_UNCERTAIN_FINDING.fullmatch(part) or _MISSING_RECORD.fullmatch(part)) for part in clauses
    ):
        return False
    entries = [ledger.registry.items.get(ref.strip()) for ref in item.get("support", ()) if isinstance(ref, str)]
    return bool(entries) and all(entry is not None for entry in entries) and len({
        doc for entry in entries if entry is not None for doc in entry.docs
    }) == 1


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
_SOURCE_ASIDE = re.compile(r"\s*(?:\(([^()]*)\)|\[([^\[\]]*)\])")
_SOURCE_LABEL = re.compile(r"^\s*(?:sources?|documents?|refs?)\s*:\s*", re.IGNORECASE)


def strip_locators(text: str) -> str:
    text = _LOCATOR_PAREN.sub("", text)
    text = _LOCATOR_TOKEN.sub("", text)
    return re.sub(r"\s{2,}", " ", re.sub(r"\s+([,.;:])", r"\1", text)).strip()


def _strip_document_asides(value: str, docs: set[str]) -> str:
    """Remove inline citation-only groups while preserving prose and meaningful parentheticals."""
    def replace(match: re.Match[str]) -> str:
        body = _SOURCE_LABEL.sub("", next(g for g in match.groups() if g is not None))
        ids = {part.strip() for part in re.split(r"[,;]", body)}
        return "" if ids <= docs else match.group()

    return _SOURCE_ASIDE.sub(replace, value).strip()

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


def _retrieved_doc_identifiers(ledger: EvidenceLedger) -> set[str]:
    """Normalized document titles and doc_ids present in the current evidence registry."""
    ids: set[str] = set()
    for entry in ledger.registry.items.values():
        for doc in entry.docs:
            ids.add(doc.strip().casefold())
        el = entry.element
        if isinstance(el, dict):
            title = el.get("title")
            if isinstance(title, str) and title.strip():
                ids.add(title.strip().casefold())
    for record in ledger.observations:
        raw = record.raw
        if isinstance(raw, dict):
            title = raw.get("title")
            if isinstance(title, str) and title.strip():
                ids.add(title.strip().casefold())
            for row in raw.get("rows") or ():
                if isinstance(row, dict):
                    t = row.get("title")
                    if isinstance(t, str) and t.strip():
                        ids.add(t.strip().casefold())
    return ids


def _demote_locator_context(checks: list[ItemCheck], question: str, ledger: EvidenceLedger) -> list[str]:
    """Demote established asked items that only identify a retrieved article/document already named
    by the question when another asked item is unestablished.

    Prevents entity/article resolution from turning an unavailable requested result into 'partial',
    while preserving genuine partial answers (where a requested fact is new information).
    """
    asked = [c for c in checks if c.item["kind"] != "context"]
    if len(asked) < 2 or not any(not (c.ok and c.item["established"]) for c in asked):
        return []
    doc_ids = _retrieved_doc_identifiers(ledger)
    if not doc_ids:
        return []
    q_words = set(content_words(question))
    q_lower = question.casefold()
    demoted: list[ItemCheck] = []
    for c in asked:
        if c.item["kind"] != "fact" or not (c.ok and c.item["established"]):
            continue
        val = c.item.get("value")
        if not isinstance(val, str):
            continue
        norm_val = val.strip().casefold()
        if norm_val not in doc_ids:
            continue
        val_words = set(content_words(val))
        # Every distinctive content word of the article title is already stated in the question
        # (or the value is a bare doc_id), so this item is entity/article resolution, not a new answer.
        if not val_words or all(w in q_words or contains_literal(q_lower, w) for w in val_words):
            demoted.append(c)
    if not demoted or len(demoted) == len(asked):
        return []
    for c in demoted:
        c.item = {**c.item, "kind": "context"}
    return [c.item["item"] for c in demoted]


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


_YEAR_4_RE = re.compile(r"\b(?:18|19|20)\d{2}\b")
_MEDAL_WORD_RE = re.compile(r"\b(?:gold|silver|bronze)\b", re.IGNORECASE)
_FIELD_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "year": ("year", "years", "edition", "date"),
    "years": ("years", "year", "editions"),
    "event": ("event", "event_label", "event_name", "category", "discipline"),
    "medal": ("medal", "color"),
    "athlete": ("athlete", "name", "recipient", "recipients", "winner", "gold"),
    "recipients": ("recipients", "athlete", "name", "winner", "gold"),
    "title": ("title", "film", "name"),
    "count": ("count", "total", "value"),
    "value": ("value", "count", "nations", "competitors", "teams", "winning_mark"),
    "rank": ("rank",),
    "items": ("items", "noc", "noc_code", "event", "athlete", "name"),
}


def _entry_has_required_field(entry: Any, req_field: str, item_label: str = "") -> bool:
    """Check whether a single list entry (dict or string) supplies `req_field`."""
    rf = req_field.casefold()
    if isinstance(entry, dict):
        aliases = _FIELD_KEY_ALIASES.get(rf, (rf,))
        for k in aliases:
            if k in entry and entry[k] not in (None, "", []):
                return True
        text = json.dumps(entry, ensure_ascii=False)
    elif isinstance(entry, str):
        text = entry.strip()
    else:
        return False
    if not text:
        return False
    if rf in ("year", "years"):
        return bool(_YEAR_4_RE.search(text))
    if rf == "medal":
        return bool(_MEDAL_WORD_RE.search(text))
    if rf in ("count", "value", "rank"):
        return any(ch.isdigit() for ch in text)
    if rf == "event":
        # A bare repetition of the item label (e.g. item="Karl Berg", value="Karl Berg")
        # or a bare 1-2 word name with no digits/punctuation lacks an event.
        if item_label and text.casefold() == item_label.strip().casefold():
            return False
        words = text.split()
        if len(words) <= 2 and not any(ch.isdigit() for ch in text):
            return False
        return True
    # athlete, name, recipients, title, items
    return _bare_number(text) is None


_GENERIC_SLOT_WORDS = frozenset({
    "official", "final", "current", "authoritative", "verified", "certified", "signed",
    "result", "results", "verdict", "ruling", "decision", "status", "outcome", "answer",
    "record", "records", "report", "reported", "event", "events", "claim", "claims",
    "question", "asked", "requested", "detail", "details", "information", "fact", "facts",
    "assignment", "determination", "confirmation", "resolution", "standing", "standings",
})
_YEAR_TOKEN_RE = re.compile(r"\b(?:18|19|20)\d{2}\b")


def _visible_authoritative_elements(check: ItemCheck, ledger: EvidenceLedger) -> list[dict[str, Any]]:
    """Visible authoritative claim or established verdict elements cited by `check`."""
    if not (check.ok and check.item.get("established") and check.docs):
        return []
    if _unestablished_value(check.item, ledger):
        return []
    auth_els: list[dict[str, Any]] = []
    for ref in check.item.get("support") or ():
        entry = ledger.registry.items.get(ref) if isinstance(ref, str) else None
        if entry is None or not isinstance(entry.element, dict):
            continue
        el = entry.element
        if el.get("state") in {"ambiguous", "unconfirmed", "unavailable", "no_data"}:
            return []
        if el.get("disposition") in {"unconfirmed", "retracted"}:
            return []
        if el.get("disposition") == "authoritative" or el.get("state") == "established":
            el_docs = set(el.get("supporting_doc_ids") or ())
            if isinstance(el.get("doc_id"), str) and el["doc_id"]:
                el_docs.add(el["doc_id"])
            if not el_docs or (el_docs & check.docs):
                auth_els.append(el)
    if not auth_els:
        return []
    # Reject if any claim-ledger verdict for the same (event_ids, topic_key, population_scope) is unresolved/ambiguous.
    auth_groups = {
        (tuple(sorted(str(e) for e in (el.get("event_ids") or ()))),
         str(el.get("topic_key") or "").strip().casefold(),
         str(el.get("population_scope") or "").strip().casefold())
        for el in auth_els
        if el.get("topic_key")
    }
    if auth_groups:
        for entry in ledger.registry.items.values():
            el = entry.element
            if not isinstance(el, dict) or el.get("state") not in {"ambiguous", "unconfirmed", "unavailable", "no_data"}:
                continue
            grp = (
                tuple(sorted(str(e) for e in (el.get("event_ids") or ()))),
                str(el.get("topic_key") or "").strip().casefold(),
                str(el.get("population_scope") or "").strip().casefold(),
            )
            if grp in auth_groups:
                return []
    return auth_els


def _authoritative_context_resolves_slot(
    slot_check: ItemCheck,
    qual_check: ItemCheck,
    ledger: EvidenceLedger,
    slot_req: dict[str, Any] | None = None,
) -> bool:
    """Whether a validated, established context item genuinely resolves `slot_check` under the
    correct event, topic, and time policy (never promoting a background/premise fact)."""
    auth_els = _visible_authoritative_elements(qual_check, ledger)
    if not auth_els:
        return False
    if slot_req:
        if slot_req.get("shape") == "list" and slot_req.get("required_fields"):
            return False
        scope = slot_req.get("scope") if isinstance(slot_req.get("scope"), dict) else {}
        if scope.get("event_id"):
            ev_id = str(scope["event_id"])
            if not any(ev_id in (el.get("event_ids") or ()) for el in auth_els):
                return False
        if scope.get("doc_id"):
            doc_id = str(scope["doc_id"])
            if doc_id not in qual_check.docs and not any(doc_id == el.get("doc_id") for el in auth_els):
                return False
        if scope.get("year") is not None:
            year_str = str(scope["year"])
            ev_years = set(_YEAR_TOKEN_RE.findall(str(qual_check.item.get("value") or "")))
            for el in auth_els:
                ev_years.update(_YEAR_TOKEN_RE.findall(str(el.get("value_text") or "")))
                ev_years.update(_YEAR_TOKEN_RE.findall(str(el.get("exact_quote") or "")))
            if ev_years and year_str not in ev_years:
                return False

    slot_label = str(slot_check.item.get("item") or "")
    slot_years = set(_YEAR_TOKEN_RE.findall(slot_label))
    if slot_years:
        ev_years = set(_YEAR_TOKEN_RE.findall(str(qual_check.item.get("value") or "")))
        for el in auth_els:
            ev_years.update(_YEAR_TOKEN_RE.findall(str(el.get("value_text") or "")))
            ev_years.update(_YEAR_TOKEN_RE.findall(str(el.get("exact_quote") or "")))
        if ev_years and not (slot_years & ev_years):
            return False

    slot_words = set(content_words(slot_label)) - _GENERIC_SLOT_WORDS
    if not slot_words:
        return False
    topic_words: set[str] = set()
    claim_text_words: set[str] = set(content_words(str(qual_check.item.get("item") or "")))
    claim_text_words.update(content_words(str(qual_check.item.get("value") or "")))
    for el in auth_els:
        tk = str(el.get("topic_key") or "").replace("_", " ")
        ps = str(el.get("population_scope") or "").replace("_", " ")
        topic_words.update(content_words(tk))
        topic_words.update(content_words(ps))
        claim_text_words.update(content_words(str(el.get("value_text") or "")))
        claim_text_words.update(content_words(str(el.get("exact_quote") or "")))
    topic_words -= _GENERIC_SLOT_WORDS
    claim_text_words |= topic_words
    if not topic_words or not (slot_words & topic_words):
        return False
    covered = slot_words & claim_text_words
    if len(slot_words) <= 2:
        return covered == slot_words
    return len(covered) / len(slot_words) >= 0.6


def _slot_req_for_check(check: ItemCheck, slot_requirements: dict[str, dict[str, Any]] | None) -> dict[str, Any] | None:
    if not slot_requirements:
        return None
    rid = check.item.get("request_id")
    sreq = slot_requirements.get(rid) if isinstance(rid, str) else None
    if sreq is None and len(slot_requirements) == 1:
        sreq = next(iter(slot_requirements.values()))
    return sreq


def _check_slot_requirements(check: ItemCheck, slot_req: dict[str, Any] | None) -> list[str]:
    """Verify that an established asked item satisfies its typed slot's shape and required_fields."""
    if not slot_req or not check.item.get("established") or check.item.get("kind") == "context":
        return []
    shape = slot_req.get("shape", "scalar")
    req_fields = [f for f in (slot_req.get("required_fields") or ()) if isinstance(f, str) and f.strip()]
    if shape != "list" or not req_fields:
        return []
    val = check.item.get("value")
    if _bare_number(val) is not None:
        return [f"slot requires list entries with fields {req_fields}, not a bare count; "
                "list each matching entry with those fields from the retrieved rows above"]
    # Unwrap common dict wrapper (e.g. {"awards": [...]} or {"rows": [...]}) if present.
    entries: list[Any]
    if isinstance(val, list):
        entries = val
    elif isinstance(val, dict):
        nested = next((v for v in val.values() if isinstance(v, list) and v), None)
        entries = nested if nested is not None else [val]
    else:
        entries = [val]
    if not entries:
        return [f"slot requires nonempty list entries with fields {req_fields}"]
    item_label = str(check.item.get("item") or "")
    missing: list[str] = []
    for rf in req_fields:
        if not all(_entry_has_required_field(e, rf, item_label) for e in entries):
            missing.append(rf)
    if missing:
        return [f"list entry is missing required field(s) {missing} (required: {req_fields}); "
                "include those fields for every entry from the retrieved rows above"]
    return []


def validate_submission(
    question: str,
    raw_args_str: str,
    ledger: EvidenceLedger,
    *,
    final_chance: bool,
    trace: TraceRecorder,
    slot_requirements: dict[str, dict[str, Any]] | None = None,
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

    evidence_docs = ledger.registry.docs()
    explanation = payload.get("explanation")
    explanation = (strip_locators(_strip_document_asides(explanation, evidence_docs))
                   if isinstance(explanation, str) else "")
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

    items = [{**item, "value": _strip_document_asides(item["value"], evidence_docs)}
             if isinstance(item.get("value"), str) else item for item in items]
    # A missing result can be an unestablished fact while supporting a decisive verdict.
    items = [{**it, "established": False}
             if it["established"] and _unestablished_value(it, ledger)
             else it for it in items]
    checks = [check_item(i, it, ledger.registry, question) for i, it in enumerate(items)]
    if not final_chance:
        # A verdict whose supported sentences are most of it keeps them now instead of costing a turn.
        checks = [trim_verdict(c, ledger.registry, question, min_share=VERDICT_TRIM_SHARE) if not c.ok else c
                  for c in checks]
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
        # Enforce typed slot required_fields (e.g. career/repeat-winner entries must carry event/year/medal,
        # not a bare count or bare name). Scalar/count slots and names-only rosters have no required_fields.
        if slot_requirements and c.item["established"] and c.item["kind"] != "context":
            rid = c.item.get("request_id")
            sreq = slot_requirements.get(rid) if isinstance(rid, str) else None
            if sreq is None and len(slot_requirements) == 1:
                # Composer split a single typed list slot into per-entry items: apply the single slot's spec.
                sreq = next(iter(slot_requirements.values()))
            slot_errs = _check_slot_requirements(c, sreq)
            if slot_errs:
                c.ok = False
                c.reasons.extend(slot_errs)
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
    demoted_locators = _demote_locator_context(checks, question, ledger)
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
             **({"demoted_locator": demoted_locators} if demoted_locators else {}),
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
    claimed = payload.get("status")
    promoted_auth_verdicts: list[str] = []
    if claimed != "not_in_corpus":
        recovered_pairs: list[tuple[ItemCheck, ItemCheck]] = []
        used_quals: set[int] = set()
        for c in asked:
            if c.ok and c.item["established"]:
                continue
            sreq = _slot_req_for_check(c, slot_requirements)
            for q in c.qualifiers:
                if id(q) in used_quals:
                    continue
                if _authoritative_context_resolves_slot(c, q, ledger, sreq):
                    recovered_pairs.append((c, q))
                    used_quals.add(id(q))
                    break
        if recovered_pairs:
            if not final_chance:
                slot_names = ", ".join(c.item["item"][:60] for c, _ in recovered_pairs)
                problems.append(
                    f"authoritative claim/verdict evidence was placed in kind='context' while leaving "
                    f"requested item(s) ({slot_names}) unresolved; put the authoritative resolution in "
                    f"each resolved verdict item (established=true) and keep unresolved items explicit"
                )
            else:
                promoted_by_slot = {id(c): q for c, q in recovered_pairs}
                promoted_qual_ids = {id(q) for _, q in recovered_pairs}
                new_checks: list[ItemCheck] = []
                for chk in checks:
                    if id(chk) in promoted_qual_ids:
                        continue
                    if id(chk) in promoted_by_slot:
                        q = promoted_by_slot[id(chk)]
                        promoted_item = {**q.item, "kind": "verdict"}
                        promoted_item.pop("qualifies", None)
                        if isinstance(chk.item.get("request_id"), str) and "request_id" not in promoted_item:
                            promoted_item["request_id"] = chk.item["request_id"]
                        q.item = promoted_item
                        q.qualifiers = [other for other in chk.qualifiers if id(other) not in promoted_qual_ids]
                        promoted_auth_verdicts.append(q.item["item"])
                        new_checks.append(q)
                    else:
                        if chk.qualifiers:
                            chk.qualifiers = [other for other in chk.qualifiers if id(other) not in promoted_qual_ids]
                        new_checks.append(chk)
                checks = new_checks
                asked = [c for c in checks if c.item["kind"] != "context"]
                kept = [c for c in asked if c.ok and c.item["established"]]
                notes["promoted_authoritative_verdict"] = promoted_auth_verdicts
    derived = "answered" if len(kept) == len(asked) else ("partial" if kept else "not_in_corpus")
    # Status follows the validated asked items; a more conservative claim (the model judging that an
    # asked result is missing) can downgrade answered->partial, but never to not_in_corpus when
    # established facts survived validation.
    if kept and claimed == "not_in_corpus":
        status = "partial"
    else:
        status = derived if claimed not in STATUS_RANK else min(claimed, derived, key=STATUS_RANK.__getitem__)

    report = [
        {"item": c.item["item"], "kind": c.item["kind"], "established": c.item["established"], "ok": c.ok,
         "support": list(c.item.get("support") or ()), **({"reasons": c.reasons} if c.reasons else {}),
         **({"qualifies": c.item["qualifies"]} if c.item.get("qualifies") is not None else {}),
         **({"computation_ignored": True} if c.computation_ignored else {}),
         **({"paraphrased": c.paraphrased} if c.paraphrased else {})}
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

    # Only a corpus-wide search (no document_kind, no doc_ids) shows that something is absent, or an
    # authoritative unavailability record the absent item itself cites (another topic's gap proves
    # nothing about the asked result).
    absence_cited = ledger.has_authoritative_unavailability and bool(asked) and all(
        c.docs for c in asked if not c.item["established"])
    if status == "not_in_corpus" and not final_chance and not (ledger.broad_search_done or absence_cited):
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
            **({"request_id": c.item["request_id"]} if c.item.get("request_id") else {}),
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
    gaps = {gap.reason for result, _ in ledger.cache.values() for gap in result.coverage.gaps}
    if status != "answered":
        if any("ambiguous" in gap for gap in gaps):
            reason = "ambiguous_scope"
        elif ledger.graph_budget_exhausted or not ledger.tool_calls_succeeded:
            reason = "retrieval_error"
        elif ledger.has_authoritative_unavailability:
            reason = "source_reports_unavailability"
        else:
            reason = "retrieval_exhausted"
        with trace.stage("unresolved_evidence", reason=reason, coverage_gaps=sorted(gaps),
                         corpus_wide_search=ledger.broad_search_done):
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
