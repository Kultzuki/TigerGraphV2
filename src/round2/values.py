"""Parse typed infobox values while keeping unknowns and source wording distinct."""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from functools import lru_cache

from .corpus import Field

DASHES = str.maketrans({"–": "-", "—": "-", "−": "-", "’": "'", "‘": "'"})
UNKNOWN = {"", "-", "?", "unknown", "n/a", "not available", "not announced", "tbd"}
NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
TEAM_UNIT = r"team|pair|boat|duet|crew"
COUNT = re.compile(
    rf"({NUMBER})(?:\s+({TEAM_UNIT})s?)?(?:\s*\(({NUMBER})\s+({TEAM_UNIT})s?\)|\s*\(({TEAM_UNIT})s?\))?",
    re.IGNORECASE,
)


LATIN_FOLD = str.maketrans({"ø": "o", "ł": "l", "đ": "d", "æ": "ae", "œ": "oe"})


def normalized(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.casefold()).translate(LATIN_FOLD).translate(DASHES)
    return " ".join("".join(c for c in folded if not unicodedata.combining(c)).split())


def raw(field: Field | None) -> str:
    return field.value if field else ""


def summary_count(field: Field | None, unit: str) -> dict:
    value = normalized(raw(field))
    if value in UNKNOWN:
        return {"value": -1, "state": "missing", "unit": "", "secondary": -1, "secondary_unit": ""}
    match = COUNT.fullmatch(value)
    if not match:
        return {"value": -1, "state": "unparsed", "unit": "", "secondary": -1, "secondary_unit": ""}
    number, direct_unit, secondary, secondary_unit, parenthetic_unit = match.groups()
    return {
        "value": int(number.replace(",", "")), "state": "reported",
        "unit": direct_unit or parenthetic_unit or unit,
        "secondary": int(secondary.replace(",", "")) if secondary and secondary_unit else -1,
        "secondary_unit": secondary_unit or "",
    }


CURRENCIES = {
    "$": "", "US$": "USD", "USD$": "USD", "USD": "USD", "CA$": "CAD", "C$": "CAD", "CAD": "CAD",
    "AU$": "AUD", "A$": "AUD", "AUD": "AUD", "HK$": "HKD", "HKD": "HKD",
    "NZ$": "NZD", "NZD": "NZD", "NT$": "TWD", "TWD": "TWD", "S$": "SGD",
    "SGD": "SGD", "£": "GBP", "GBP": "GBP", "€": "EUR", "EUR": "EUR",
    "₹": "INR", "RS.": "", "RS": "", "INR": "INR",
    "CN¥": "CNY", "RMB": "CNY", "CNY": "CNY", "¥": "", "JPY": "JPY",
    "₩": "", "KRW": "KRW", "₽": "RUB", "RUB": "RUB", "SEK": "SEK",
    "NOK": "NOK", "DKK": "DKK", "CHF": "CHF", "PLN": "PLN", "MXN": "MXN",
    "BRL": "BRL", "FRF": "FRF", "DEM": "DEM", "DM": "DEM",
}
SCALES = {
    "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000,
    "lakh": 100_000, "lac": 100_000, "crore": 10_000_000, "milion": 1_000_000,
}
CURRENCY_PATTERN = "|".join(re.escape(key) for key in sorted(CURRENCIES, key=len, reverse=True))
SCALE_PATTERN = "|".join(SCALES)
AMOUNT = re.compile(
    rf"(?P<prefix>{CURRENCY_PATTERN})?\s*(?P<number>{NUMBER}(?:\.[0-9]+)?)"
    rf"(?:\s*(?P<scale>{SCALE_PATTERN})s?)?\s*(?P<suffix>{CURRENCY_PATTERN})?",
    re.IGNORECASE,
)
MONEY_RANGE = re.compile(r"\s*(?:[-‒–—−]|\bto\b)\s*", re.IGNORECASE)
QUALIFIER = re.compile(r"\s*(\([^()0-9]*\)|(?:domestic|worldwide|distributors?'? share))\s*$",
                       re.IGNORECASE)
APPROX_MONEY = re.compile(r"^(?:[~≈>]|(?:approx(?:imately)?|est(?:imated)?|about|over|circa)\.?(?![A-Za-z]))\s*", re.I)
MONEY_NOTE = re.compile(r"[A-Z][a-z]+(?:\s+[A-Za-z]+)+(?=\b)")


def money_parts(value: str):
    first = AMOUNT.match(value)
    if not first:
        return [], ""
    parts = [first]
    end = first.end()
    if separator := MONEY_RANGE.match(value, end):
        second = AMOUNT.match(value, separator.end())
        if not second:
            return [], ""
        parts.append(second)
        end = second.end()
    note = value[end:].strip()
    if not note:
        return parts, ""
    if QUALIFIER.fullmatch(note) or MONEY_NOTE.match(note):
        return parts, note
    # Keep the stated currency when another amount is explicitly parenthesized
    # as a conversion. An unmarked second amount could describe another total.
    conversion = re.fullmatch(r",?\s*\(\s*([^()]+)\s*\)", note)
    if conversion and (alternative := AMOUNT.fullmatch(conversion[1].strip())):
        primary_mark = parts[0]["prefix"] or parts[0]["suffix"]
        alternative_mark = alternative["prefix"] or alternative["suffix"]
        if primary_mark and alternative_mark and primary_mark.upper() != alternative_mark.upper():
            return parts, note
    return [], ""


def money_value(value: str) -> dict:
    result = {"state": "missing" if normalized(value) in UNKNOWN else "unparsed", "currency": "",
              "currency_mark": "", "currency_state": "missing", "amount_min": 0.0, "amount_max": 0.0,
              "amount_min_decimal": "", "amount_max_decimal": "", "qualifier": ""}
    if result["state"] == "missing":
        return result
    value = value.strip()
    notes = []
    if prefix := APPROX_MONEY.match(value):
        notes.append(prefix[0].strip())
        value = value[prefix.end():]
    parts, note = money_parts(value)
    if note:
        notes.append(note)
    result["qualifier"] = " ".join(notes)
    if not parts:
        return result
    marks = {part[key].upper() for part in parts for key in ("prefix", "suffix") if part[key]}
    codes = {CURRENCIES[mark] for mark in marks if CURRENCIES[mark]}
    if len(codes) > 1 or (codes and marks & {"$", "¥", "₩", "RS", "RS."}
                         and len({part["prefix"] or part["suffix"] for part in parts}) > 1):
        return result
    scale = next((part["scale"].casefold() for part in reversed(parts) if part["scale"]), "")
    amounts = [Decimal(part["number"].replace(",", "")) *
               SCALES.get(part["scale"].casefold() if part["scale"] else
                          scale if len(part["number"].split(".")[0].replace(",", "")) <= 3 else "", 1)
               for part in parts]
    if amounts != sorted(amounts):
        return result
    result.update(state="range" if len(parts) == 2 else "amount", currency=next(iter(codes), ""),
                  currency_mark=" / ".join(sorted(marks)),
                  currency_state="reported" if codes else ("ambiguous" if marks else "missing"),
                  amount_min=float(amounts[0]), amount_max=float(amounts[-1]),
                  amount_min_decimal=format(amounts[0], "f"), amount_max_decimal=format(amounts[-1], "f"))
    return result


def term_date(value: str) -> tuple[str, str]:
    value = value.strip()
    if normalized(value) in UNKNOWN:
        return "", "missing"
    if re.fullmatch(r"[0-9]{4}", value):
        return value, "year"
    for fmt in ("%Y-%m-%d", "%d %B %Y", "%B %d, %Y", "%d %b %Y", "%b %d, %Y",
                "%B %Y", "%b %Y"):
        try:
            day = datetime.strptime(value, fmt).date()
            return (day.isoformat()[:7], "month") if "%d" not in fmt else (day.isoformat(), "day")
        except ValueError:
            continue
    return "", "unparsed"


PARTICLES = {"al", "bin", "da", "de", "del", "della", "den", "der", "di", "dos", "du", "la",
             "le", "st.", "van", "von", "y"}
NAME_SEPARATOR = re.compile(r"\s*(?:,(?!\s*(?:Jr|Sr|II|III|IV)\b)|[;/&\n•]|\band\b)\s*", re.IGNORECASE)
NAME_TOKEN = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*\.?", re.UNICODE)
SUFFIX = re.compile(r",?\s+(?:Jr|Sr|II|III|IV)\.?$", re.I)
ROSTER_NOTE = re.compile(r"\s+\*+\s*indicates\s+(?:the\s+)?(?:athlete|swimmer|runner)s?\b", re.I)
OFFICE_QUALIFIER = re.compile(r"\s*\((acting|interim|designate)\)", re.I)


@dataclass(frozen=True)
class Name:
    value: str
    start: int
    end: int


@dataclass
class ParsedNames:
    names: list[Name]
    unresolved: list[Name]

    @property
    def state(self) -> str:
        if not self.names:
            return "unresolved"
        return "partial" if self.unresolved else "parsed"


def looks_like_name(value: str) -> bool:
    parts = SUFFIX.sub("", value).split()
    return (1 < len(parts) <= 8 and any(part[0].isupper() for part in parts)
            and all(NAME_TOKEN.fullmatch(part) and (part[0].isupper() or part.casefold() in PARTICLES
                                                    or re.fullmatch(r"(?:al|as|el)-[A-Z].+", part))
                    for part in parts))


def names_in_value(value: str, attested: Callable[[str], bool], *, group: bool = False,
                   multiple: bool = False, roster_size: int | None = None, office: bool = False) -> ParsedNames:
    """Use explicit separators or a uniquely attested split of flattened names."""
    if group and (note := ROSTER_NOTE.search(value)):
        value = value[:note.start()]
    # Mask annotations at their original offsets before finding name separators.
    source = value
    if office:
        value = re.sub(
            r"\s*\((?:as\s+[^()]+|acting|interim|designate|\d{4}[^()]*|[A-Z]{1,5}|"
            r"Republican|Democratic|Independent)\)|\s*,?\s+Other offices held\s*$",
            lambda m: " " * len(m[0]), value, flags=re.I,
        )
    cuts = [(0, len(value))]
    if group or multiple:
        separators = list(NAME_SEPARATOR.finditer(value))
        if office:
            separators += list(re.finditer(r"(?<=\))\s*(?=[A-Z])", source))
            separators.sort(key=lambda m: m.start())
        if not separators:
            glued = re.search(r"(?<=[a-z])and(?=\s+[A-Z])", value)
            if glued and all(attested(part.strip()) for part in (value[:glued.start()], value[glued.end():])):
                separators = [glued]
        cuts = list(zip([0, *(m.end() for m in separators)],
                        [*(m.start() for m in separators), len(value)]))

    def candidate(start: int, end: int) -> Name | None:
        fragment = value[start:end]
        if office and (annotation := OFFICE_QUALIFIER.search(fragment)):
            if not fragment[annotation.end():].strip():
                fragment = fragment[:annotation.start()]
        name = fragment.strip(" \t\r\n*†‡")
        if not name or not (looks_like_name(name) or attested(name)):
            return None
        offset = value.index(name, start, end)
        if source[offset:offset + len(name)] != name:
            return None
        return Name(name, offset, offset + len(name))

    def split(start: int, end: int) -> tuple[Name, ...]:
        # Flat lists can abut at a case change or be joined by a single space.
        # Require every inferred component to occur independently in the source.
        points = [start]
        points.extend(i for i in range(start + 1, end)
                      if value[i].isupper() and (value[i - 1].islower() or value[i - 1].isspace())
                      or value[i - 1] in "*†‡")
        points.append(end)

        @lru_cache(maxsize=None)
        def covers(i: int) -> tuple[tuple[Name, ...], ...]:
            if points[i] == end:
                return ((),)
            matches = []
            for j in range(i + 1, len(points)):
                if i == 0 and points[j] == end:
                    # A results table can repeat the same flattened value verbatim.
                    continue
                name = candidate(points[i], points[j])
                if name and looks_like_name(name.value) and attested(name.value):
                    matches.extend((name, *tail) for tail in covers(j))
                    if len(set(matches)) > 1:
                        break
            return tuple(set(matches))[:2]

        options = covers(0)
        return options[0] if len(options) == 1 and len(options[0]) > 1 else ()

    found, unresolved = [], []
    for start, end in cuts:
        name = candidate(start, end)
        if not value[start:end].strip():
            continue
        # Where the event fixes the crew size, unspaced case changes can identify all names
        # directly in the roster. Require exactly that many independently plausible components.
        if roster_size and len(cuts) == 1:
            boundaries = [i for i in range(start + 1, end) if value[i - 1].islower() and value[i].isupper()]
            parts = [candidate(a, b) for a, b in zip([start, *boundaries], [*boundaries, end])]
            if len(parts) == roster_size and all(p and looks_like_name(p.value) for p in parts):
                found.extend(parts)
                continue
        glued = any(a.islower() and b.isupper() for a, b in zip(value[start:end], value[start + 1:end]))
        # A mixed-case surname such as DeRoburt is valid. A repeated table cell
        # containing two joined full names cannot attest to one person's identity.
        attested_single = name and attested(name.value) and (not glued or len(name.value.split()) <= 2)
        if attested_single and (not group or len(cuts) > 1):
            found.append(name)
            continue
        partition = split(start, end) if group or multiple else ()
        if office and not partition and glued:
            boundaries = [m.start(1) for m in re.finditer(r"[a-z]([A-Z])", value[start:end])
                          if not value[start:start + m.start(1)].endswith(("Mc", "Mac", "De"))]
            if boundaries:
                points = [start, *(start + i for i in boundaries), end]
                names = [candidate(a, b) for a, b in zip(points, points[1:])]
                if all(n and looks_like_name(n.value) for n in names):
                    partition = tuple(names)
        if partition:
            found.extend(partition)
        elif name and office and looks_like_name(name.value) and not re.search(
                r"[a-z](?=[A-Z])", re.sub(r"\b(?:Mc|Mac|De)(?=[A-Z])", "", name.value)):
            found.append(name)
        elif name and (len(cuts) > 1 or (not group and not glued and
                                         (not multiple or len(name.value.split()) <= 4))):
            found.append(name)
        else:
            unresolved.append(Name(source[start:end], start, end))
    if not found and not unresolved:
        unresolved.append(Name(value, 0, len(value)))
    return ParsedNames(found, unresolved)
