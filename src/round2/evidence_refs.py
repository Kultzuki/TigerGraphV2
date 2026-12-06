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
    binds_record,
    binds_subject,
    check_name_grounding,
    check_numeric_grounding,
    check_token_grounding,
    CONNECTIVE_WORDS,
    REASONING_WORDS,
    check_word_grounding,
    contains_literal,
    content_words,
    number_tokens,
    split_sentences,
    states_number,
    subject_clauses,
)
from .values import DURATION_PART, DURATION_UNITS, clock_decimals, format_clock, leading_clock, stated_clocks, stated_durations

DOC_LIST_KEYS = frozenset({"doc_ids", "supporting_doc_ids", "source_doc_ids"})
DOC_KEYS = frozenset({"doc_id"})
NESTED_ROW_LISTS = (("linked_claim_ledger", "c"),)
TOP_ROW_LISTS = (("indirect_film_mentions", "m"),)
COMPUTATION_OPS = ("count", "sum", "min", "max", "mean", "difference", "ratio")
# An explanation (a verdict that relates rows) may use one unstated word per this many content words.
VERDICT_PARAPHRASE_SHARE = 4
# A rendered qualifier shorter than this many words is shown with its item label.
QUALIFIER_LABEL_WORDS = 4
# Content words from which a string value is an explanation (it relates rows) rather than a bare fact.
EXPLANATION_WORDS = 8
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_NUMBER_WORD = re.compile(r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
                          r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|once|twice)\b", re.IGNORECASE)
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


_FULL_DATE = re.compile(rf"(?<![\d.:])\d{{1,2}}\s+(?:{_MONTH})\.?,?\s+((?:19|20)\d\d)(?!\d)"
                        rf"|\b(?:{_MONTH})\.?\s+\d{{1,2}},?\s+((?:19|20)\d\d)(?!\d)"
                        rf"|(?<![\dA-Za-z])((?:19|20)\d\d)-[01]\d-[0-3]\d(?!\d)", re.IGNORECASE)


def stated_date_years(text: str) -> set[str]:
    """Years of the full calendar dates (day, month and year) an evidence text states."""
    return {next(g for g in m.groups() if g) for m in _FULL_DATE.finditer(text)}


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


# Fields that locate or identify a row rather than state a fact about it. Their digits (doc Q42, a
# passage offset 322, row_index 29, an epoch) must never ground a value.
_LOCATOR_KEYS = frozenset({"ref", "summary_ref", "id", "references", "row_index", "table_index", "passage_ids",
                           "query_vec", "invocation_id", "sha256", "checksum"})
_LOCATOR_SUFFIXES = ("_id", "_ids", "_offset", "_epoch", "_ref", "_refs", "_index")


def _is_locator(key: str) -> bool:
    return key in _LOCATOR_KEYS or key.endswith(_LOCATOR_SUFFIXES)


def source_text(value: Any, depth: int = 0) -> str:
    """The statement text of an observation element: field names and values, without locators."""
    if depth > 8:
        return ""
    if isinstance(value, dict):
        parts = []
        for key, item in value.items():
            if isinstance(key, str) and _is_locator(key):
                continue
            inner = source_text(item, depth + 1)
            parts.append(f"{str(key).replace('_', ' ')}: {inner}" if inner else "")
        return "; ".join(p for p in parts if p)
    if isinstance(value, list):
        return "; ".join(t for t in (source_text(v, depth + 1) for v in value) if t)
    return "" if value is None else str(value)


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
                self.items[element["ref"]] = Evidence(element["ref"], source_text(element),
                                                      frozenset(element_docs(element)), element, is_row)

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
            self.items[obs["summary_ref"]] = Evidence(obs["summary_ref"], source_text(rest),
                                                      frozenset(element_docs(cited)), rest, False)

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


# Ops whose result over clock operands is itself a time (a ratio of two times is a plain number).
_CLOCK_OPS = frozenset({"difference", "min", "max", "sum", "mean"})
# Unit words a computed time value may spell out ("11 minutes 15 seconds").
TIME_UNIT_WORDS = frozenset(DURATION_UNITS)


def _clock_stated(seconds: float, sources: Sequence[str]) -> bool:
    """Whether a source states the same clock value ("1:45:01" and "1:45:01.0" are one value)."""
    return any(abs(stated - seconds) <= 1e-6 for text in sources for stated, _ in stated_clocks(text))


def time_matches(seconds: float, text: str, stated: str = "") -> bool:
    """Whether a value states a computed time: as a clock ("11:15", "0:11:15"), with units
    ("11 minutes 15 seconds", "675 seconds"), or, for min/max, as the operand's own clock text.
    A clock or plain number is read to the precision it is written in."""
    if stated and contains_literal(text, stated):
        return True
    for value, token in stated_clocks(text):
        if abs(value - seconds) <= 0.5 * 10 ** -clock_decimals(token) + 1e-9:
            return True
    if any(abs(value - seconds) <= tolerance + 1e-9 for value, tolerance in stated_durations(text)):
        return True
    # A bare number of seconds ("22.55"), outside any clock token or spelled duration.
    rest = DURATION_PART.sub(" ", text)
    for _, token in stated_clocks(rest):
        rest = rest.replace(token, " ")
    return number_matches(seconds, rest)


def time_text(seconds: float, stated: str = "") -> str:
    """The forms a computed time takes, so the value's numbers ground against it: the operand's own
    clock text (min/max), the clock, the zero-hour clock, the seconds and the spelled units."""
    clock = format_clock(seconds)
    total = round(abs(seconds), 6)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    units = " ".join(p for p in (f"{int(hours)} h" if hours else "", f"{int(minutes)} min" if hours or minutes else "",
                                 f"{format_number(round(secs, 6))} s") if p)
    forms = [stated] if stated else []
    forms += [clock, *([f"0:{clock}"] if clock.count(":") == 1 else []), f"{format_number(total)} seconds", units]
    return "; ".join(dict.fromkeys(forms))


@dataclass
class _Computed:
    """A repeated computation: its number and, over clock values, the time it states."""

    value: float
    clock: bool = False
    stated: str = ""  # min/max over clock values: the clock text of the chosen operand

    def matches(self, text: str) -> bool:
        return time_matches(self.value, text, self.stated) if self.clock else number_matches(self.value, text)

    def shown(self) -> str:
        if not self.clock:
            return format_number(self.value)
        return self.stated or f"{format_clock(self.value)} ({format_number(self.value)} seconds)"

    def text(self) -> str:
        return time_text(self.value, self.stated) if self.clock else format_number(self.value)


@dataclass
class ItemCheck:
    index: int
    item: dict[str, Any]
    ok: bool
    reasons: list[str]
    docs: set[str]
    sources: list[str]
    computed: str | None = None
    # Texts of the support entries whose documents the item cites.
    cited: list[str] = field(default_factory=list)
    # Support entries whose typed state says the value is unavailable.
    unavailable: list[str] = field(default_factory=list)
    # Validated, established context items whose `qualifies` names this asked item, in order.
    qualifiers: list[ItemCheck] = field(default_factory=list)
    # A computation declared on a list or dict value, which code ignored (the item was checked as stated).
    computation_ignored: bool = False
    # Explanation words of a verdict its sources do not state, within VERDICT_PARAPHRASE_SHARE.
    paraphrased: list[str] = field(default_factory=list)


def _run_computation(computation: dict[str, Any], found: Sequence[Evidence],
                     sources: Sequence[str]) -> tuple[_Computed | None, list[str]]:
    """Repeat the declared computation over the supporting rows; return (result, problems).

    Operands and field values that state a clock value ("1:45:01", "1:39.47") count in seconds,
    and a difference, sum, mean, min or max over them is a time. Plain numbers count as before.
    """
    op = str(computation.get("op") or "")
    if op not in COMPUTATION_OPS:
        return None, [f"computation op must be one of {', '.join(COMPUTATION_OPS)}"]
    rows = [e for e in found if e.is_row]
    problems: list[str] = []
    numbers: list[float] = []
    clocks: list[tuple[float, str]] = []  # (seconds, clock text) of every clock operand
    operands = computation.get("operands")
    if op == "count":
        # Rows and code-computed list entries (oN.xK) are countable units; a summary (oN.s) is not.
        units = {e.ref for e in found if e.is_row or _is_list_entry(e)}
        if not units:
            return None, ["count counts the cited rows (o2.3, o2.c1) or list entries (o2.x4), one ref per "
                          "counted unit; a summary ref (o2.s) is not countable"]
        return _Computed(float(len(units))), []
    if isinstance(operands, list) and operands:
        for operand in operands:
            clock = leading_clock(operand) if op in _CLOCK_OPS else None
            if clock is not None:
                if _clock_stated(clock[0], sources) or not check_numeric_grounding(clock[1], "", sources, strict=True):
                    numbers.append(clock[0])
                    clocks.append(clock)
                else:
                    problems.append(f"operand {operand!r} is not stated in the supporting rows")
                continue
            number = _as_number(operand)
            if number is None or check_numeric_grounding(str(operand), "", sources, strict=True):
                problems.append(f"operand {operand!r} is not stated in the supporting rows")
            else:
                numbers.append(number)
    elif computation.get("field"):
        name = str(computation["field"])
        for e in rows:
            value = _field(e.element, name)
            clock = leading_clock(value) if op in _CLOCK_OPS else None
            if clock is not None:
                numbers.append(clock[0])
                clocks.append(clock)
                continue
            number = _as_number(value)
            if number is None:
                problems.append(f"row {e.ref} has no numeric `{name}`")
            else:
                numbers.append(number)
    else:
        problems.append("computation needs `field` (a column of the supporting rows) or `operands`")
    if problems:
        return None, problems
    result = compute(op, numbers, len(rows))
    if result is None:
        return None, [f"code could not compute {op} from the supporting rows"]
    if not clocks:
        return _Computed(result), []
    stated = next((text for seconds, text in clocks if seconds == result), "") if op in ("min", "max") else ""
    return _Computed(result, clock=True, stated=stated), []


def _edition_extremum(computation: dict[str, Any], found: Sequence[Evidence]) -> dict[str, Any] | None:
    op = computation.get("op")
    if op not in ("min", "max") or computation.get("return_field") != "year" or not found:
        return None
    records = []
    metrics, units = set(), set()
    for evidence in found:
        row = evidence.element
        if not evidence.is_row or not isinstance(row, dict) or type(row.get("year")) is not int:
            return None
        number = _as_number(_field(row, computation.get("field") or ""))
        if number is None or row.get("state", "reported") != "reported":
            return None
        records.append((row["year"], number))
        metrics.add(row.get("metric"))
        units.add(row.get("unit"))
    if len(metrics) > 1 or len(units) > 1:
        return None
    value = compute(op, [number for _, number in records], len(records))
    return {"years": sorted({year for year, number in records if number == value}), "value": value}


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
    others = [e.text if e.is_row else source_text(_without_quotes(e.element)) for e in found if e.ref not in claim_refs]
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


_UNAVAILABLE_STATES = frozenset({"unavailable", "absence_of_record", "unconfirmed_or_unavailable"})


def states_unavailable(e: Evidence) -> bool:
    """Whether a support entry is a claim or code verdict whose own type says the value is unavailable.

    Read from typed fields (modality, disposition, state), never from wording: such an entry can
    support an item that is not established, not an established value.
    """
    if not isinstance(e.element, dict):
        return False
    if _is_claim_row(e) or (e.is_row and "modality" in e.element):
        return bool({str(e.element.get(k) or "") for k in ("modality", "disposition")} & _UNAVAILABLE_STATES)
    if _is_list_entry(e):
        return str(e.element.get("state") or "") in _UNAVAILABLE_STATES
    return False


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
                     computed: Sequence[str] = (), label: str = "") -> list[str]:
    """Numbers a passage or claim quote states only about a different subject than the value names.

    For each number of the value that its supporting text states, some sentence or line of that
    text must state it together with the value's name for it. Enforced only when the text names
    that subject at all; numbers also stated by structured rows, summaries or code are exempt.
    """
    # Passage and claim rows bind numbers sentence by sentence; a structured row or code-computed
    # list entry is one record, so it binds its own numbers to the names it states.
    texts = [(e, t) for e in found if (t := _support_text(e))]
    texts += [(e, " ".join(str(v) for v in _leaves(e.element))) for e in found
              if _support_text(e) is None and (e.is_row or _is_list_entry(e))]
    if not texts:
        return []
    # Whole summaries and code results state their numbers about the observation's own scope.
    structured = [" ".join(str(v) for v in _leaves(e.element)) for e in found if _is_summary(e)]
    structured.extend(computed)
    problems = []
    for number, spans in subject_clauses(value_text, question, label):
        if any(states_number(number, s) for s in structured):
            continue
        stating = [(e, t) for e, t in texts if states_number(number, t)]
        if not stating:
            continue
        verdicts = [binds_subject(number, spans, t, " ".join(registry.titles.get(d, "") for d in sorted(e.docs)))
                    if _support_text(e) is not None else binds_record(spans, t)
                    for e, t in stating]
        # The subject's own cited record does not state the number, but another subject's does.
        own = [e for e, t in texts if _support_text(e) is None and binds_record(spans, t)]
        borrowed = own and not any(states_number(number, t) for e, t in texts if e in own)
        if any(v is not False for v in verdicts) and not borrowed:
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
    # A verdict may rest on an absence record ("no log entry exists"); only a fact value cannot.
    check.unavailable = [e.ref for e in found if states_unavailable(e)] if item.get("kind") == "fact" else []
    if check.unavailable:
        reasons.append(f"{check.unavailable} record this value as unavailable or unconfirmed; if it is the asked "
                       "result, submit it with established=false, otherwise remove those refs from support")
    value = item.get("value")
    computation = item.get("computation")
    edition_extremum = isinstance(computation, dict) and computation.get("return_field") is not None
    if edition_extremum:
        verified = _edition_extremum(computation, found)
        if verified is None:
            reasons.append("an edition extremum needs comparable dated rows, min or max, and return_field=year")
        else:
            value = verified
            check.item = {**item, "value": value}
            check.computed = _dump(value)
    value_text = value if isinstance(value, str) else _dump(value) if value is not None else ""
    if not value_text.strip():
        reasons.append("an established item needs its `value`")
    if not found:
        reasons.append("an established item needs `support` refs to the rows that state it")
    if found and value_text.strip():
        numbers = check_numeric_grounding(value_text, question, sources, strict=True)
        computation = None if edition_extremum else item.get("computation")
        timed = False  # the value is a time code computed over clock values
        if isinstance(computation, dict) and computation.get("op") and (
                isinstance(value, (list, dict))
                or not (_NUMBER.search(value_text) or _NUMBER_WORD.search(value_text))):
            # A computation derives one number; a list, a dict or a value without any number (a name
            # the computation picked) is checked against its support as stated.
            check.computation_ignored = True
            computation = None
        if isinstance(computation, dict) and computation.get("op"):
            result, problems = _run_computation(computation, found, sources)
            mismatch = result is not None and not result.matches(value_text)
            if not numbers and (problems or (mismatch and computation.get("op") in _NEW_NUMBER_OPS)):
                # Every number of the value is stated literally by its cited rows, so a computation
                # that cannot run, or a count/sum that recounts them differently, adds nothing and is
                # ignored. A min or max that picks another row still rejects: the value is not the
                # extreme the rows show.
                check.computation_ignored = True
                computation, problems, result = None, [], None
            if problems:
                if any(isinstance(o, str) and _REF.match(o.strip()) for o in computation.get("operands") or ()):
                    problems.append("operands are numbers copied from the rows, not refs; to compute over "
                                    "the cited rows give `field` (the column) instead of `operands`")
                reasons.extend(problems)
            elif result is not None and not result.matches(value_text):
                reasons.append(f"{computation['op']} over the supporting rows is {result.shown()}, "
                               "not what `value` states")
            elif result is not None:
                timed = result.clock
                check.computed = result.text()
                numbers = check_numeric_grounding(value_text, question, [*sources, check.computed], strict=True)
                if numbers:
                    reasons.append(f"numbers {numbers} are neither in the supporting rows nor the computed result")
        elif numbers:
            reasons.append(f"numbers {numbers} are not in the supporting rows"
                           + ("" if item.get("computation") or isinstance(value, (list, dict))
                              else " (add `computation` if code should derive them)"))
        names = check_name_grounding(value_text, "", sources)
        if names:
            reasons.append(f"names {names} are not in the supporting rows")
        if item.get("kind") == "fact":
            tokens = check_token_grounding(value_text, "", sources)
            if tokens:
                reasons.append(f"values {tokens} are not in the supporting rows (write them as the rows state them)")
        if item.get("kind") in ("fact", "verdict"):
            # Facts and affirmations must use the rows' words. A denial or an explanation may also use
            # the question's words and reasoning words: it relates the rows to what is asked.
            # An explanation relates rows to what is asked whether it is labelled verdict or fact: a
            # sentence-length string value is one (names, numbers and codes are still checked strictly).
            relating = ((item.get("kind") == "verdict" and not _affirms(value))
                        or (isinstance(value, str) and len(content_words(value)) >= EXPLANATION_WORDS))
            allowed = {*REASONING_WORDS, *content_words(question)} if relating else set()
            allowed |= CONNECTIVE_WORDS
            if timed:
                # A computed time may spell its units ("11 minutes 15 seconds").
                allowed |= TIME_UNIT_WORDS
            if any(
                isinstance(e.element, dict)
                and str(e.element.get("color") or "").casefold() in {"gold", "silver", "bronze"}
                for e in found
            ):
                # Structured award rows store the medal color under `color`, not the literal word `medal`.
                allowed |= {"medal", "medals"}
            words = check_word_grounding(value, sources, allowed)
            if words and relating and len(words) <= len(content_words(value)) // VERDICT_PARAPHRASE_SHARE:
                # An explanation whose numbers and names all ground may paraphrase a few words of its
                # sources; they are recorded, not argued over (a fact value gets no such allowance).
                check.paraphrased = words
                words = []
            if words:
                reasons.append(f"words {words} are not stated by the supporting rows (state only what they say)")
            elif item.get("kind") == "verdict" and not content_words(value) and _affirms(value):
                # A bare "yes"/"no" asserts its item: the rows must state that predicate themselves.
                words = check_word_grounding(item.get("item"), sources)
                if words:
                    reasons.append(f"the verdict asserts {words} from its item, which the supporting rows do not "
                                   "state; give the verdict in the rows' own words")
        reasons.extend(label_problems(item.get("item"), question, sources))
        if not reasons:
            new_number = isinstance(computation, dict) and computation.get("op") in _NEW_NUMBER_OPS
            computed = [check.computed] if check.computed and new_number else []
            reasons.extend(claim_value_problems(value_text, question, found, computed))
            label = item.get("item") if isinstance(item.get("item"), str) else ""
            if isinstance(value, str):
                # Sentence-level subject binding reads prose; a list or table value is checked entry by
                # entry against its rows above (its JSON text has no sentences to bind).
                reasons.extend(subject_problems(value_text, question, found, registry, computed, label))
    if not reasons and not check.computed:
        # Cite the entries the value draws on, not every row the model listed.
        check.docs = relevant_docs(value_text, found)
    if found and not check.docs and check.computed:
        # A value code computed over a summary that names no document: cite the rows of the same
        # observations the summary was computed from.
        prefixes = {e.ref.split(".", 1)[0] + "." for e in found}
        check.docs = {d for ref, e in registry.items.items() if e.is_row and ref.startswith(tuple(prefixes))
                      for d in e.docs}
    if found and not check.docs:
        reasons.append("an established fact needs a source document from the cited references")
    check.cited = _cited_sources(check, found)
    check.ok = not reasons
    return check


def _affirms(value: Any) -> bool:
    """Whether a bare verdict value affirms its item ("Yes", true). A denial need not restate the
    predicate it denies; an affirmation must find it in the rows."""
    if value is True:
        return True
    words = content_words(value) or [w for w in str(value).casefold().replace(".", " ").split() if w]
    return bool(words) and words[0] in {"yes", "true", "correct"}


def label_problems(label: Any, question: str, sources: Sequence[str]) -> list[str]:
    """Numbers in an item label that neither its rows nor the question state literally.

    The rendered answer prints each label beside its value, so a label may restate what is asked
    but may not introduce a figure of its own.
    """
    if not isinstance(label, str) or not label.strip():
        return []
    numbers = [n for n in check_numeric_grounding(label, "", sources, strict=True)
               if not contains_literal(question, n) and not (n.isdigit() and int(n) <= 10)]
    return [f"item label numbers {numbers} are neither in the supporting rows nor in the question"] if numbers else []


def trim_verdict(check: ItemCheck, registry: EvidenceRegistry, question: str, *,
                 min_share: float = 0.0) -> ItemCheck:
    """A verdict rejected only for wording, cut to its sentences the support states.

    A why/whether answer often has a supported core and one paraphrased clause; keeping the supported
    sentences preserves the reason instead of dropping the whole verdict. Before the final attempt
    (`min_share` > 0) the cut stands only when it keeps at least that share of the sentences."""
    value = check.item.get("value")
    if check.item.get("kind") != "verdict" or not isinstance(value, str) or not check.item.get("established"):
        return check
    sentences = split_sentences(value)
    if len(sentences) < 2:
        return check
    kept = [t for t in sentences if check_item(check.index, {**check.item, "value": t}, registry, question).ok]
    if not kept or len(kept) < min_share * len(sentences):
        return check
    trimmed = check_item(check.index, {**check.item, "value": " ".join(kept)}, registry, question)
    if trimmed.ok:
        trimmed.reasons = [f"kept {len(kept)} of {len(sentences)} sentences the support states"]
    return trimmed if trimmed.ok else check


def as_unestablished(check: ItemCheck, registry: EvidenceRegistry) -> ItemCheck:
    """An established item whose own support records the value as unavailable, kept as not established
    (cited only by those entries). Used on the final submission, where the model cannot fix it."""
    entries = [registry.items[r] for r in check.unavailable if r in registry.items]
    item = {**check.item, "established": False}
    docs = {d for e in entries for d in (_absence_docs(e) or e.docs)}
    return ItemCheck(check.index, item, True, [f"kept as not established: {check.unavailable} record it as "
                                                 "unavailable"], docs, [e.text for e in entries])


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


def _kept(checks: Sequence[ItemCheck]) -> list[ItemCheck]:
    return [c for c in checks if c.ok and c.item.get("established") and c.item.get("kind") != "context"]


def compose_from_items(checks: Sequence[ItemCheck]) -> Any:
    """The answer, rendered only from validated asked items.

    A single established item keeps its native value (a list stays a list). Several items render one
    line each, and every asked item that is not established says so, so a partial answer states what
    is missing beside what is known.
    """
    kept = _kept(checks)
    asked = [c for c in checks if c.item.get("kind") != "context"]
    native = _native_answer(checks)
    if native is not None:
        value = native.item["value"]
        if isinstance(value, (list, dict)) or not _qualifier_texts(native):
            # A list or table stays native; its qualifiers go into the explanation.
            return value
        return f"{_show(value)}{_qualified(native)}"

    lines = []
    for c in asked:
        if c in kept:
            lines.append(f"- {c.item.get('item')}: {_show(c.item.get('value'))}{_qualified(c)}")
        elif c.ok and not c.item.get("established") and c.docs:
            lines.append(f"- {c.item.get('item')}: not established (the cited sources show it is unavailable or "
                         f"unconfirmed){_qualified(c)}")
        else:
            lines.append(f"- {c.item.get('item')}: not established by the retrieved evidence")
    if not kept and len(asked) == 1:
        return ("The corpus does not establish what is asked: " + str(asked[0].item.get("item"))
                + _qualified(asked[0]) + ".")
    return "\n".join(lines) if lines else "The corpus does not establish what is asked."


def _show(value: Any) -> str:
    return value if isinstance(value, str) else _dump(value)


def _native_answer(checks: Sequence[ItemCheck]) -> ItemCheck | None:
    """The one established asked item whose value is the whole answer, if the answer is a single item."""
    kept = _kept(checks)
    asked = [c for c in checks if c.item.get("kind") != "context"]
    return kept[0] if len(kept) == 1 and len(asked) == 1 else None


def rendered_qualifiers(check: ItemCheck) -> list[ItemCheck]:
    """The validated, established context items rendered beside an asked item that passed validation."""
    if not check.ok:
        return []
    return [q for q in check.qualifiers if q.ok and q.item.get("established") and _show(q.item.get("value")).strip()]


def _qualifier_texts(check: ItemCheck) -> list[str]:
    """The value texts of an asked item's rendered qualifiers, in order."""
    texts = []
    for q in rendered_qualifiers(check):
        text = _show(q.item.get("value")).strip().rstrip(";").strip()
        if text.endswith(".") and len(text) > 1 and (text[-2].islower() or text[-2].isdigit()):
            text = text[:-1]  # a sentence's full stop, not an abbreviation's ("D.C.")
        label = q.item.get("item")
        if text and isinstance(label, str) and label.strip() and len(text.split()) < QUALIFIER_LABEL_WORDS:
            # A bare figure ("2", "9.789") beside another value is ambiguous; its label says what it is.
            text = f"{label.strip()}: {text}"
        if text:
            texts.append(text)
    return texts


def _qualified(check: ItemCheck) -> str:
    texts = _qualifier_texts(check)
    return f" ({'; '.join(texts)})" if texts else ""


def _cited_sources(check: ItemCheck, found: Sequence[Evidence]) -> list[str]:
    return [e.text for e in found if e.docs & check.docs]


def grounded_sentences(text: str, checks: Sequence[ItemCheck], question: str = "",
                       shown: Sequence[Evidence] = ()) -> tuple[list[str], list[str], set[str]]:
    """(sentences of `text` the evidence states, dropped sentences, documents the kept ones add).

    A sentence stays when every number, name, proper word and content word in it is stated by the
    cited entries of the validated asked items, or by another entry shown in this question (under
    the time policy). A figure or name only another entry states makes that entry's documents
    citations too, so the explanation asserts nothing its citations do not support.
    """
    kept_checks = _kept(checks)
    cited_docs = {d for c in kept_checks for d in c.docs}
    entries = sorted((e for e in shown if e.docs and not _is_summary(e)),
                     key=lambda e: (not (e.docs <= cited_docs), not e.is_row, e.ref))
    keep, drop, extra = [], [], set()
    for sentence in split_sentences(text):
        plain = _unnumbered(sentence)
        supported = False
        for entry in entries if kept_checks else ():
            # A numeric statement must bind its subject, attribute and unit within one source
            # sentence or structured record. Other rows cannot supply missing parts.
            units = split_sentences(_support_text(entry)) if _support_text(entry) else [entry.text]
            for unit in units:
                sources = [unit, *entry.docs]
                numeric = plain
                for doc in sorted(entry.docs, key=len, reverse=True):
                    numeric = numeric.replace(doc, " ")
                if (check_numeric_grounding(numeric, "", [unit], strict=True)
                        or check_name_grounding(plain, "", sources)
                        or check_token_grounding(plain, "", sources)
                        or check_word_grounding(plain, sources, REASONING_WORDS)
                        or any(binds_subject(n, names, unit) is False
                               for n, names in subject_clauses(plain, question))):
                    continue
                supported = True
                extra.update(entry.docs - cited_docs)
                break
            if supported:
                break
        (keep if supported else drop).append(sentence)
    return keep, drop, extra


def explain_from_items(checks: Sequence[ItemCheck], model_sentences: Sequence[str] = (), *,
                       policy: TimePolicy | None = None, withheld: Sequence[str] = ()) -> str:
    """A short account of how the answer was reached, consistent with the answer and its citations.

    The model's sentences that the evidence states come first (why sources differ, which record is
    authoritative); code then names the documents each asked item came from, what is missing, and
    the time policy that limited the sources.
    """
    kept = _kept(checks)
    asked = [c for c in checks if c.item.get("kind") != "context"]
    native = _native_answer(checks)
    parts = list(model_sentences)
    for c in asked:
        label = str(c.item.get("item"))
        if c in kept:
            how = (f"computed by code ({c.item['computation']['op']}) from" if c.computed else "stated by")
            parts.append(f"{label}: {how} {', '.join(sorted(c.docs))}.")
            # A native list or table answer cannot carry its qualifiers inline.
            if c is native and isinstance(c.item.get("value"), (list, dict)) and (texts := _qualifier_texts(c)):
                parts.append(f"{label}: {'; '.join(texts)}.")
        elif c.ok and not c.item.get("established"):
            parts.append(f"{label}: not established; " + (f"{', '.join(sorted(c.docs))} state(s) it is unavailable or "
                                                           "unconfirmed." if c.docs else "no retrieved source states it."))
        else:
            parts.append(f"{label}: not established; the cited rows did not support the submitted value.")
    if policy is not None:
        scope = "published by" if policy.mode == "known_by" else "in force at"
        parts.append(f"Only sources {scope} {policy.at} were used"
                     + (f"; {', '.join(sorted(withheld))} were withheld." if withheld else "."))
    return " ".join(parts) if parts else "The retrieved evidence does not establish the requested items."
