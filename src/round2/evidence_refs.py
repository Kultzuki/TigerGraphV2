"""Evidence references, the question's time policy, and claim-level answer validation.

Every row the agent is shown gets a reference ("o3.2" = row 2 of observation 3, "o3.s" = the
code-computed summary of observation 3, "o3.c1" = linked claim 1). A submitted fact must name
the references that state it, or a computation over them that code can repeat. A time policy
(known_by / valid_at an instant) hides every row whose source documents were not yet published
(or not in force) at that instant, in new and earlier observations alike.
"""

from __future__ import annotations

import copy
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from .claim_resolution import cutoff
from .grounding import (
    binds_subject,
    check_name_grounding,
    check_numeric_grounding,
    check_token_grounding,
    number_tokens,
    split_sentences,
    states_number,
    subject_clauses,
)

DOC_LIST_KEYS = frozenset({"doc_ids", "supporting_doc_ids", "source_doc_ids"})
DOC_KEYS = frozenset({"doc_id"})
NESTED_ROW_LISTS = (("linked_claim_ledger", "c"),)
TOP_ROW_LISTS = (("indirect_film_mentions", "m"),)
COMPUTATION_OPS = ("count", "sum", "min", "max", "mean", "difference", "ratio")
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_REF = re.compile(r"^o\d+\.(?:\d+|s|[cmx]\d+)$")
_MENTION_REF = re.compile(r"^o\d+\.m\d+$")  # TOP_ROW_LISTS: passages that merely mention a title


def element_docs(value: Any, depth: int = 0) -> set[str]:
    """Every document id an observation element names (doc_id, doc_ids, references...)."""
    out: set[str] = set()
    if depth > 6:
        return out
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in DOC_KEYS and isinstance(item, str) and item:
                out.add(item)
            elif key in DOC_LIST_KEYS and isinstance(item, list):
                out.update(d for d in item if isinstance(d, str) and d)
            elif key == "references" and isinstance(item, list):
                out.update(r["doc_id"] for r in item if isinstance(r, Mapping) and isinstance(r.get("doc_id"), str))
            elif isinstance(item, (Mapping, list)):
                out |= element_docs(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            out |= element_docs(item, depth + 1)
    return out


# --------------------------------------------------------------------------------------------
# Time policy
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TimePolicy:
    mode: str
    at: str
    epoch: int

    @classmethod
    def parse(cls, mode: Any, at: Any) -> TimePolicy:
        if mode not in ("known_by", "valid_at"):
            raise ValueError("time policy mode must be known_by or valid_at.")
        if not isinstance(at, str) or not at.strip():
            raise ValueError("time policy needs `at`, an ISO 8601 timestamp with a UTC offset.")
        iso, epoch = cutoff(mode, at.strip())
        return cls(mode, str(iso), epoch)

    def describe(self) -> str:
        return f"{self.mode} {self.at}"


@dataclass
class DocClock:
    """Publication time and validity windows per source document, from the graph's claims."""

    published: dict[str, int] = field(default_factory=dict)
    validity: dict[str, set[tuple[int, int]]] = field(default_factory=lambda: defaultdict(set))

    def learn(self, doc: str, published: Any, valid_from: Any = -1, valid_until: Any = -1) -> None:
        try:
            pub = int(published)
        except (TypeError, ValueError):
            return
        if not doc or pub <= 0:
            return
        self.published[doc] = min(pub, self.published.get(doc, pub))
        try:
            self.validity[doc].add((int(valid_from), int(valid_until)))
        except (TypeError, ValueError):
            pass

    def learn_claims(self, rows: Iterable[Mapping[str, Any]]) -> None:
        for row in rows:
            doc = row.get("doc_id")
            if isinstance(doc, str):
                self.learn(doc, row.get("published_epoch"), row.get("valid_from_epoch", -1),
                           row.get("valid_until_epoch", -1))

    def visible(self, doc: str, policy: TimePolicy | None) -> bool:
        if policy is None:
            return True
        published = self.published.get(doc)
        if published is None:
            return True  # Reference articles carry no publication time and stay visible.
        if published <= policy.epoch:
            return True
        if policy.mode == "valid_at":
            return any(start >= 0 and start <= policy.epoch and (end < 0 or policy.epoch < end)
                       for start, end in self.validity.get(doc, ()))
        return False


def _strip_docs(element: Any, hidden: set[str]) -> None:
    if isinstance(element, dict):
        for key, item in element.items():
            if key in DOC_LIST_KEYS and isinstance(item, list):
                element[key] = [d for d in item if d not in hidden]
            elif isinstance(item, (dict, list)):
                _strip_docs(item, hidden)
    elif isinstance(element, list):
        for item in element:
            _strip_docs(item, hidden)


def _filter_list(items: list[Any], clock: DocClock, policy: TimePolicy, withheld: set[str]) -> list[Any]:
    kept = []
    for item in items:
        docs = element_docs(item)
        hidden = {d for d in docs if not clock.visible(d, policy)}
        if docs and hidden == docs:
            withheld |= hidden
            continue
        if hidden:
            withheld |= hidden
            _strip_docs(item, hidden)
        kept.append(item)
    return kept


def apply_policy(obs: dict[str, Any], clock: DocClock, policy: TimePolicy | None,
                 *, resolved_under: TimePolicy | None) -> tuple[dict[str, Any], list[str]]:
    """Return a copy of an observation with rows from hidden sources removed."""
    if policy is None:
        return obs, []
    out = copy.deepcopy(obs)
    withheld: set[str] = set()
    if isinstance(out.get("rows"), list):
        out["rows"] = _filter_list(out["rows"], clock, policy, withheld)
    for key, _ in TOP_ROW_LISTS:
        if isinstance(out.get(key), list):
            out[key] = _filter_list(out[key], clock, policy, withheld)
    summary = out.get("summary")
    stale = resolved_under != policy
    if isinstance(summary, dict):
        ledger = summary.get("linked_claim_ledger")
        if isinstance(ledger, dict):
            if isinstance(ledger.get("rows"), list):
                ledger["rows"] = _filter_list(ledger["rows"], clock, policy, withheld)
            inner = ledger.get("summary")
            if isinstance(inner, dict) and stale:
                for key in ("verdicts", "resolution_notes"):
                    inner.pop(key, None)
        if out.get("tool") == "get_claim_ledger" and stale:
            for key in ("verdicts", "resolution_notes"):
                summary.pop(key, None)
        for key, item in list(summary.items()):
            if isinstance(item, list) and item and all(isinstance(x, dict) for x in item):
                summary[key] = _filter_list(item, clock, policy, withheld)
    if stale and (out.get("tool") == "get_claim_ledger" or (isinstance(summary, dict) and "linked_claim_ledger" in summary)):
        out["policy_note"] = ("Verdicts resolved before the time policy were removed; call get_claim_ledger "
                              "again to resolve claims under it.")
    out["time_policy"] = {"mode": policy.mode, "at": policy.at, "withheld_docs": sorted(withheld)}
    return out, sorted(withheld)


# --------------------------------------------------------------------------------------------
# Evidence registry
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Evidence:
    ref: str
    text: str
    docs: frozenset[str]
    element: Any
    is_row: bool


def _is_summary(e: Evidence) -> bool:
    """A whole observation summary (oN.s), as opposed to one of its list entries (oN.xK)."""
    return not e.is_row and e.ref.endswith(".s")


def _is_list_entry(e: Evidence) -> bool:
    """One code-computed summary list entry (oN.xK): a repeat winner, a verdict, a linked event..."""
    return not e.is_row and not e.ref.endswith(".s")


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


_TOKEN = re.compile(r"\d{1,2}:\d{2}|\d+\.\d+|\d+|[^\W\d_][\w'’\-]*")
_GENERIC = frozenset("""
the and with from that this were was has have had for not but its his her their they them than then also into
over under after before between during about which who whom what when where while there these those other
men men's women women's mixed open event events olympic olympics summer winter games game nations nation noc
medal medals gold silver bronze team teams individual final finals round heat heats record records official
corpus article document source sources total count number year years edition editions won win winner winners
""".split())


def _distinctive(text: str) -> tuple[set[str], set[str]]:
    """(strong tokens, years) of a text: content words of 4+ letters, numbers, times, decimals."""
    strong: set[str] = set()
    years: set[str] = set()
    for raw in _TOKEN.findall(text):
        token = raw.casefold().replace("’", "'")
        if token.endswith("'s"):
            token = token[:-2]
        if token.isdigit():
            if len(token) == 4 and 1890 <= int(token) <= 2035:
                years.add(token)
            elif len(token) >= 2:
                strong.add(token.lstrip("0") or "0")
        elif ":" in token or "." in token:
            strong.add(token)
        elif len(token) >= 4 and token not in _GENERIC:
            strong.add(token)
    return strong, years


def _matches(wanted: tuple[set[str], set[str]], text: str) -> bool:
    strong, years = _distinctive(text)
    if wanted[0]:
        return bool(wanted[0] & strong) and (not wanted[1] or not years or bool(wanted[1] & years))
    return bool(wanted[1] & years)


def _doc_nodes(value: Any) -> Iterable[dict[str, Any]]:
    """Every dict inside a summary that names documents itself."""
    if isinstance(value, dict):
        if any(k in value for k in (*DOC_KEYS, *DOC_LIST_KEYS, "references")):
            yield value
        for key, item in value.items():
            if key != "coverage":
                yield from _doc_nodes(item)
    elif isinstance(value, list):
        for item in value:
            yield from _doc_nodes(item)


_MONTHS = {name: number for number, names in enumerate((
    ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",), ("june", "jun"),
    ("july", "jul"), ("august", "aug"), ("september", "sept", "sep"), ("october", "oct"), ("november", "nov"),
    ("december", "dec")), 1) for name in names}
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATE = re.compile(rf"(?<![\d.:])(\d{{1,2}})(?:\s*[–-]\s*(\d{{1,2}}))?\s+({_MONTH})\b"
                   rf"|\b({_MONTH})\.?\s+(\d{{1,2}})(?:\s*[–-]\s*(\d{{1,2}}))?(?![\d:])"
                   rf"|(?<!\d)(\d{{4}})-(\d{{2}})-(\d{{2}})(?!\d)", re.IGNORECASE)


def _dates(text: str) -> tuple[set[str], str]:
    """(month-day keys of the calendar dates a text states, the text with each date cut to its year).

    "24–26 July", "July 27" and "2028-07-27" state dates; their day numbers are not counts.
    """
    found: set[str] = set()

    def take(m: re.Match[str]) -> str:
        g = m.groups()
        month, days, year = (g[2], g[0:2], "") if g[2] else (g[3], g[4:6], "") if g[3] else (g[7], g[8:9], g[6])
        number = int(month) if month.isdigit() else _MONTHS[month.casefold()]
        if not 1 <= number <= 12 or any(d and not 1 <= int(d) <= 31 for d in days):
            return m.group(0)  # "42 may have started" is a count, not a date
        found.update(f"{number}-{int(d)}" for d in days if d)
        return f" {year} "

    return found, _DATE.sub(take, text)


def relevant_docs(value_text: str, found: Sequence[Evidence]) -> set[str]:
    """Documents of the supporting entries an established value actually draws on.

    A row or a cited list entry (oN.xK) counts when it shares a content word, number, time or
    decimal with the value (a year alone only when the value has nothing else). A whole summary
    (oN.s) holds many entries, so one of its entries counts only when it states one of the value's
    numbers, times or dates (a date as a date); for a value without any, when it shares at least as
    many content words as the item's best-matching row, and at least two (all, for a shorter value).
    If nothing matches, every supporting document counts.
    """
    wanted = _distinctive(value_text)
    dates, rest = _dates(value_text)
    numbers = {t for t in _distinctive(rest)[0] if t[0].isdigit()}
    words = {t for t in wanted[0] if not t[0].isdigit()}
    years = wanted[1]

    def text_of(element: Any) -> str:
        return " ".join(str(v) for v in _leaves(element))

    rows = [e for e in found if e.is_row]
    need = max([min(2, len(words)), *(len(words & _distinctive(text_of(e.element))[0]) for e in rows)])

    def summary_entry(text: str) -> bool:
        stated, stated_years = _distinctive(text)
        if years and stated_years and not years & stated_years:
            return False
        if numbers or dates:
            stated_dates, stated_rest = _dates(text)
            return bool(numbers & _distinctive(stated_rest)[0] or dates & stated_dates)
        if words:
            return len(words & stated) >= need
        return bool(years & stated_years)

    docs: set[str] = set()
    for e in rows:
        if _matches(wanted, text_of(e.element)):
            docs |= e.docs
    for e in found:
        if e.is_row:
            continue
        for node in _doc_nodes(e.element):
            text = text_of(node)
            if summary_entry(text) if _is_summary(e) else _matches(wanted, text):
                docs |= element_docs({k: v for k, v in node.items() if k in (*DOC_KEYS, *DOC_LIST_KEYS, "references")})
    return docs or {d for e in found for d in e.docs}


def _leaves(value: Any) -> Iterable[Any]:
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in {"ref", "doc_id", "doc_ids", "references", "passage_id", "id", "series_id"}:
                yield from _leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(item)
    elif value is not None:
        yield value


class EvidenceRegistry:
    """References for every row shown to the model in this question."""

    def __init__(self) -> None:
        self.count = 0
        self.items: dict[str, Evidence] = {}
        self.titles: dict[str, str] = {}  # doc_id -> title, from the observations shown

    def assign(self, obs: dict[str, Any]) -> int:
        """Number an observation and give each of its rows a stable reference (in place)."""
        self.count += 1
        n = self.count
        if isinstance(obs.get("rows"), list):
            obs["rows"] = [{"ref": f"o{n}.{i}", **row} if isinstance(row, dict) else row
                           for i, row in enumerate(obs["rows"], 1)]
        for key, letter in TOP_ROW_LISTS:
            if isinstance(obs.get(key), list):
                obs[key] = [{"ref": f"o{n}.{letter}{i}", **row} if isinstance(row, dict) else row
                            for i, row in enumerate(obs[key], 1)]
        summary = obs.get("summary")
        if isinstance(summary, dict):
            for key, letter in NESTED_ROW_LISTS:
                ledger = summary.get(key)
                if isinstance(ledger, dict) and isinstance(ledger.get("rows"), list):
                    ledger["rows"] = [{"ref": f"o{n}.{letter}{i}", **row} if isinstance(row, dict) else row
                                      for i, row in enumerate(ledger["rows"], 1)]
            # Code-computed list entries (repeat winners, counts, verdicts...) are citable one by one.
            counter = 0
            for container in (summary, *(v.get("summary") for k, v in summary.items()
                                          if k in dict(NESTED_ROW_LISTS) and isinstance(v, dict))):
                if not isinstance(container, dict):
                    continue
                for key, items in container.items():
                    if isinstance(items, list) and items and all(isinstance(x, dict) for x in items) and key != "rows":
                        numbered = []
                        for item in items:
                            counter += 1
                            numbered.append({"ref": f"o{n}.x{counter}", **item})
                        container[key] = numbered
        if any(k not in {"tool", "rows", "coverage", "mode"} for k in obs):
            obs["summary_ref"] = f"o{n}.s"
        return n

    def register(self, n: int, obs: dict[str, Any]) -> None:
        """(Re)register the rows of observation n that are currently shown."""
        prefix = f"o{n}."
        for ref in [r for r in self.items if r.startswith(prefix)]:
            del self.items[ref]
        for holder in (obs, *(r for r in obs.get("rows") or () if isinstance(r, dict))):
            doc, title = holder.get("doc_id"), holder.get("title")
            if isinstance(doc, str) and doc and isinstance(title, str) and title.strip():
                self.titles.setdefault(doc, title)

        def add(element: Any, is_row: bool) -> None:
            if isinstance(element, dict) and isinstance(element.get("ref"), str):
                self.items[element["ref"]] = Evidence(element["ref"], _dump(element), frozenset(element_docs(element)),
                                                      element, is_row)

        for row in obs.get("rows") or ():
            add(row, True)
        for key, _ in TOP_ROW_LISTS:
            for row in obs.get(key) or ():
                add(row, True)
        summary = obs.get("summary")
        if isinstance(summary, dict):
            for key, _ in NESTED_ROW_LISTS:
                ledger = summary.get(key)
                if isinstance(ledger, dict):
                    for row in ledger.get("rows") or ():
                        add(row, True)
            for container in (summary, *(v.get("summary") for k, v in summary.items()
                                          if k in dict(NESTED_ROW_LISTS) and isinstance(v, dict))):
                if isinstance(container, dict):
                    for key, items in container.items():
                        if key != "rows" and isinstance(items, list):
                            for item in items:
                                add(item, False)
        if isinstance(obs.get("summary_ref"), str):
            rest = {k: v for k, v in obs.items() if k != "rows"}
            # Coverage gaps name documents that failed to resolve; they are not support.
            cited = {k: v for k, v in rest.items() if k != "coverage"}
            self.items[obs["summary_ref"]] = Evidence(obs["summary_ref"], _dump(rest), frozenset(element_docs(cited)),
                                                      rest, False)

    def docs(self) -> set[str]:
        return {d for item in self.items.values() for d in item.docs}

    def refs_for_docs(self, docs: Iterable[str]) -> list[str]:
        wanted = set(docs)
        return sorted(r for r, item in self.items.items() if item.is_row and item.docs and item.docs <= wanted)


# --------------------------------------------------------------------------------------------
# Claim-level validation
# --------------------------------------------------------------------------------------------


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = _NUMBER.search(value.replace("\u2212", "-"))
        if match:
            try:
                return float(match.group(0).replace(",", ""))
            except ValueError:
                return None
    return None


def _field(element: Any, name: str) -> Any:
    if not isinstance(element, dict) or not name:
        return None
    if name in element:
        return element[name]
    if element.get("metric") == name and "value" in element:
        return element["value"]
    for nested in ("fields", "cells", "value"):
        inner = element.get(nested)
        if isinstance(inner, dict) and name in inner:
            return inner[name]
    if "." in name:
        head, _, tail = name.partition(".")
        return _field(element.get(head), tail)
    return None


def compute(op: str, values: Sequence[float], rows: int) -> float | None:
    if op == "count":
        return float(rows)
    if not values:
        return None
    if op == "sum":
        return float(sum(values))
    if op == "min":
        return float(min(values))
    if op == "max":
        return float(max(values))
    if op == "mean":
        return float(mean(values))
    if op in ("difference", "ratio") and len(values) == 2:
        a, b = values
        if op == "difference":
            return abs(a - b)
        return a / b if b else None
    return None


def number_matches(computed: float, text: str) -> bool:
    for token in _NUMBER.findall(text.replace("\u2212", "-")):
        raw = token.replace(",", "")
        try:
            shown = float(raw)
        except ValueError:
            continue
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tolerance = 0.5 * 10 ** -decimals + 1e-9
        if abs(shown - computed) <= tolerance or abs(abs(shown) - abs(computed)) <= tolerance:
            return True
        if "%" in text and abs(shown - computed * 100) <= tolerance:
            return True
    return False


def format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.6g}"


@dataclass
class ItemCheck:
    index: int
    item: dict[str, Any]
    ok: bool
    reasons: list[str]
    docs: set[str]
    sources: list[str]
    computed: str | None = None


def _run_computation(computation: dict[str, Any], found: Sequence[Evidence], sources: Sequence[str]) -> tuple[float | None, list[str]]:
    """Repeat the declared computation over the supporting rows; return (result, problems)."""
    op = str(computation.get("op") or "")
    if op not in COMPUTATION_OPS:
        return None, [f"computation op must be one of {', '.join(COMPUTATION_OPS)}"]
    rows = [e for e in found if e.is_row]
    problems: list[str] = []
    numbers: list[float] = []
    operands = computation.get("operands")
    if op == "count":
        # Rows and code-computed list entries (oN.xK) are countable units; a summary (oN.s) is not.
        units = {e.ref for e in found if e.is_row or _is_list_entry(e)}
        if not units:
            return None, ["count counts the cited rows (o2.3, o2.c1) or list entries (o2.x4), one ref per "
                          "counted unit; a summary ref (o2.s) is not countable"]
        return float(len(units)), []
    if isinstance(operands, list) and operands:
        for operand in operands:
            number = _as_number(operand)
            if number is None or check_numeric_grounding(str(operand), "", sources):
                problems.append(f"operand {operand!r} is not stated in the supporting rows")
            else:
                numbers.append(number)
    elif computation.get("field"):
        name = str(computation["field"])
        for e in rows:
            number = _as_number(_field(e.element, name))
            if number is None:
                problems.append(f"row {e.ref} has no numeric `{name}`")
            else:
                numbers.append(number)
    else:
        problems.append("computation needs `field` (a column of the supporting rows) or `operands`")
    if problems:
        return None, problems
    result = compute(op, numbers, len(rows))
    return result, ([] if result is not None else [f"code could not compute {op} from the supporting rows"])


_CLAIM_STATED = ("value_text", "topic_key", "population_scope", "published_at", "observed_at", "effective_from",
                 "effective_until")
_YEAR = re.compile(r"(?<!\d)(?:189\d|19\d\d|20[0-3]\d)(?!\d)")
# Computations whose result is a new number (not one of the rows' own values).
_NEW_NUMBER_OPS = frozenset({"count", "sum", "mean", "difference", "ratio"})


def _is_claim_row(e: Evidence) -> bool:
    return e.is_row and isinstance(e.element, dict) and "value_text" in e.element and "topic_key" in e.element


def _without_quotes(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_quotes(v) for k, v in value.items() if k != "exact_quote"}
    if isinstance(value, list):
        return [_without_quotes(v) for v in value]
    return value


def claim_value_problems(value_text: str, question: str, found: Sequence[Evidence],
                         computed: Sequence[str] = ()) -> list[str]:
    """A claim row supports the numbers of its own value_text, not another figure its quote mentions.

    For claim rows whose value_text has a number: a value that takes numbers only the quote states
    (not the claim's fields, other supports, years or the question) must also state the claim's
    own value; otherwise it reports a different figure from the same quote. Context numbers next
    to the claimed value ("42 shooters in the women's 10 m air pistol") stay allowed.
    """
    claims = [e for e in found if _is_claim_row(e) and _NUMBER.search(str(e.element.get("value_text") or ""))]
    if not claims:
        return []
    stated = [" ".join(str(e.element.get(k) or "") for k in _CLAIM_STATED) + " "
              + " ".join(_YEAR.findall(str(e.element.get("exact_quote") or ""))) for e in claims]
    claim_refs = {e.ref for e in claims}
    others = [e.text if e.is_row else _dump(_without_quotes(e.element)) for e in found if e.ref not in claim_refs]
    numbers = check_numeric_grounding(value_text, question, [*others, *stated, *computed], strict=True)
    if not numbers:
        return []
    if any(states_number(n, value_text) for e in claims for n in number_tokens(str(e.element.get("value_text")))
           if not _YEAR.fullmatch(n)):
        return []
    values = "; ".join(f"{e.ref} value_text {e.element.get('value_text')!r}" for e in claims)
    return [f"numbers {numbers} are not the value_text of the cited claim row(s) ({values}); a claim supports "
            "its value_text, not other figures its quote mentions"]


def _support_text(e: Evidence) -> str | None:
    """The source wording of a passage or claim row; None for structured rows and summaries."""
    if not e.is_row or not isinstance(e.element, dict):
        return None
    text = e.element.get("exact_quote") if _is_claim_row(e) else e.element.get("text")
    return text if isinstance(text, str) and text.strip() else None


def _cites_absence(e: Evidence) -> bool:
    """Whether an entry's own source text can state that something is absent or unconfirmed.

    Claim rows (an unavailable claim shows no value_text, only its quote) and passage rows can;
    structured listing rows, title-mention passages (oN.mK), summaries and list entries cannot.
    """
    if not e.is_row or not isinstance(e.element, dict) or _MENTION_REF.match(e.ref):
        return False
    claim = "topic_key" in e.element and ("exact_quote" in e.element or "value_text" in e.element)
    return claim or _support_text(e) is not None


# Code-resolved states and claim modalities that themselves say a value is unavailable or unconfirmed.
_ABSENCE_MARKS = frozenset({"unconfirmed_or_unavailable", "unavailable", "unconfirmed"})


def _absence_docs(e: Evidence) -> set[str]:
    """Documents an established=false item may cite through one support entry: claim and passage rows,
    and inside a summary only the nodes (resolved verdicts, claims) whose state says the value is
    unavailable or unconfirmed. Listings that show absence by omission cite nothing."""
    if _cites_absence(e):
        return set(e.docs)
    if e.is_row:
        return set()
    docs: set[str] = set()
    for node in _doc_nodes(e.element):
        marks = {str(node.get(k) or "").lower() for k in ("state", "disposition", "modality")}
        if marks & _ABSENCE_MARKS:
            docs |= element_docs({k: v for k, v in node.items() if k in (*DOC_KEYS, *DOC_LIST_KEYS, "references")})
    return docs


def subject_problems(value_text: str, question: str, found: Sequence[Evidence], registry: EvidenceRegistry,
                     computed: Sequence[str] = ()) -> list[str]:
    """Numbers a passage or claim quote states only about a different subject than the value names.

    For each number of the value that its supporting text states, some sentence or line of that
    text must state it together with the value's name for it. Enforced only when the text names
    that subject at all; numbers also stated by structured rows, summaries or code are exempt.
    """
    texts = [(e, t) for e in found if (t := _support_text(e))]
    if not texts:
        return []
    structured = [" ".join(str(v) for v in _leaves(e.element)) for e in found if _support_text(e) is None]
    structured.extend(computed)
    problems = []
    for number, spans in subject_clauses(value_text, question):
        if any(states_number(number, s) for s in structured):
            continue
        stating = [(e, t) for e, t in texts if states_number(number, t)]
        if not stating:
            continue
        verdicts = [binds_subject(number, spans, t, " ".join(registry.titles.get(d, "") for d in sorted(e.docs)))
                    for e, t in stating]
        if any(v is not False for v in verdicts):
            continue
        names = " / ".join(" ".join(span) for span in spans)
        problems.append(f"{[e.ref for e, _ in stating]} state {number} only in sentences about another subject, "
                        f"not about {names!r}; give the value the source states for that subject")
    return problems


def check_item(index: int, item: dict[str, Any], registry: EvidenceRegistry, question: str) -> ItemCheck:
    """Validate one requested item against the references it names.

    A value passes when its numbers, names and (for facts) proper words appear in the supporting
    entries, or when the numbers it does not state come from a computation code repeats over them.
    """
    support = [s.strip() for s in item.get("support") or () if isinstance(s, str) and s.strip()]
    reasons: list[str] = []
    found = [registry.items[s] for s in support if s in registry.items]
    missing = [s for s in support if s not in registry.items]
    if missing:
        reasons.append(f"support {missing} is not a reference shown in this question"
                       + ("" if all(_REF.match(s) for s in missing) else " (use refs such as o2.3 or o2.s)"))
    sources = [e.text for e in found]
    check = ItemCheck(index, item, False, reasons, {d for e in found for d in e.docs}, sources)
    if not item.get("established"):
        # An absence is cited only by the claim or passage rows whose text states it.
        check.docs = {d for e in found for d in _absence_docs(e)}
        check.ok = not missing
        return check
    value = item.get("value")
    value_text = value if isinstance(value, str) else _dump(value) if value is not None else ""
    if not value_text.strip():
        reasons.append("an established item needs its `value`")
    if not found:
        reasons.append("an established item needs `support` refs to the rows that state it")
    if found and value_text.strip():
        numbers = check_numeric_grounding(value_text, question, sources, strict=True)
        computation = item.get("computation")
        if numbers and isinstance(computation, dict) and computation.get("op"):
            result, problems = _run_computation(computation, found, sources)
            if problems:
                reasons.extend(problems)
            elif result is not None and not number_matches(result, value_text):
                reasons.append(f"{computation['op']} over the supporting rows is {format_number(result)}, "
                               "not what `value` states")
            elif result is not None:
                check.computed = format_number(result)
                numbers = check_numeric_grounding(value_text, question, [*sources, check.computed], strict=True)
                if numbers:
                    reasons.append(f"numbers {numbers} are neither in the supporting rows nor the computed result")
        elif numbers:
            reasons.append(f"numbers {numbers} are not in the supporting rows"
                           + ("" if item.get("computation") else " (add `computation` if code should derive them)"))
        names = check_name_grounding(value_text, question, sources)
        if names:
            reasons.append(f"names {names} are not in the supporting rows")
        if item.get("kind") == "fact":
            tokens = check_token_grounding(value_text, question, sources)
            if tokens:
                reasons.append(f"values {tokens} are not in the supporting rows (write them as the rows state them)")
        if not reasons:
            new_number = isinstance(computation, dict) and computation.get("op") in _NEW_NUMBER_OPS
            computed = [check.computed] if check.computed and new_number else []
            reasons.extend(claim_value_problems(value_text, question, found, computed))
            reasons.extend(subject_problems(value_text, question, found, registry, computed))
    check.ok = not reasons
    if check.ok and not check.computed:
        # Cite the entries the value draws on, not every row the model listed.
        check.docs = relevant_docs(value_text, found)
    return check


def answer_problems(answer: Any, question: str, checks: Sequence[ItemCheck]) -> list[str]:
    """Numbers and names in the answer that no validated item's support states."""
    sources = [s for c in checks if c.ok for s in c.sources]
    sources += [c.computed for c in checks if c.ok and c.computed]
    problems = []
    numbers = check_numeric_grounding(_unnumbered(answer), question, sources, strict=True)
    names = check_name_grounding(answer, question, sources)
    if numbers:
        problems.append(f"numbers {numbers}")
    if names:
        problems.append(f"names {names}")
    return problems


_LIST_MARKER = re.compile(r"^(\s*)\d+[.)]\s+", re.MULTILINE)


def _unnumbered(value: Any) -> Any:
    """The answer without numbered-list markers ("1. ", "2) "), which are not claims."""
    if isinstance(value, str):
        return _LIST_MARKER.sub(r"\1", value)
    if isinstance(value, list):
        return [_unnumbered(v) for v in value]
    if isinstance(value, dict):
        return {k: _unnumbered(v) for k, v in value.items()}
    return value


def compose_from_items(checks: Sequence[ItemCheck]) -> str:
    """A plain answer built only from the items that passed validation."""
    kept = [c for c in checks if c.ok and c.item.get("established") and c.item.get("kind") != "context"]
    dropped = [c for c in checks if c.item.get("kind") != "context" and not (c.ok and c.item.get("established"))]
    def show(value: Any) -> str:
        return value if isinstance(value, str) else _dump(value)

    lines = [f"- {c.item.get('item')}: {show(c.item.get('value'))}" for c in kept]
    if dropped:
        lines.append("Not established from the evidence: " + "; ".join(str(c.item.get("item")) for c in dropped) + ".")
    return "\n".join(lines) if lines else "The corpus does not establish what is asked."


# Explanations count steps and documents; small integers need no source.
EXPLANATION_SMALL_INT = 10


def filter_explanation(explanation: str, question: str, sources: Sequence[str]) -> tuple[str, list[str]]:
    """(explanation without the sentences whose numbers no visible evidence states, dropped sentences)."""
    kept: list[str] = []
    dropped: list[str] = []
    for sentence in split_sentences(explanation):
        numbers = [n for n in check_numeric_grounding(_unnumbered(sentence), question, sources, strict=True)
                   if not (n.isdigit() and int(n) <= EXPLANATION_SMALL_INT)]
        (dropped if numbers else kept).append(sentence)
    return (explanation if not dropped else " ".join(kept)), dropped


def explain_from_items(checks: Sequence[ItemCheck]) -> str:
    """A short explanation built from the validated items alone."""
    kept = [c for c in checks if c.ok and c.item.get("established") and c.item.get("kind") != "context"]
    if not kept:
        return "The retrieved evidence does not establish the requested items."
    parts = [f"{c.item.get('item')} from {', '.join(sorted(c.docs)) or 'the cited rows'}"
             + (f" ({c.item['computation'].get('op')} computed by code)" if c.computed else "") for c in kept]
    return "Validated against the retrieved evidence: " + "; ".join(parts) + "."
