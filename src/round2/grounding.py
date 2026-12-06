"""Zero-token numeric/name grounding checks and Unicode typography normalization."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from typing import Any

from .values import normalized

_TYPOGRAPHY_TRANS = str.maketrans({
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u00a0": " ",
    "\u202f": " ",
    "\u2009": " ",
    "\u200b": "",
})

_NUM_RE = re.compile(r"\d+(?:[.,:]\d+)*")
_NAME_WORD = r"(?:(?:St|Dr|Mr|Mrs|Ms|Jr|Sr)\.|(?:[A-ZÀ-ÞĀ-Ž]\.)+|[A-ZÀ-ÞĀ-Ž][\w'’\-]+|[A-ZÀ-ÞĀ-Ž])"
_NAME_SPAN_RE = re.compile(
    rf"\b{_NAME_WORD}(?:\s+(?:de |van |von |der |da |dos |del |la |le |al-|el-)?{_NAME_WORD})+"
)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CAMEL_BOUNDARY_RE = re.compile(r"([a-zà-öø-ÿ])([A-ZÀ-ÞĀ-Ž])")


def _with_camel_splits(text: str) -> str:
    """Append a CamelCase-split copy so concatenated infobox rosters (e.g. 'BrunetSylvie')
    still ground separate list entries ('Brunet', 'Sylvie') while keeping 'McWherter' intact."""
    split = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", text)
    return text if split == text else f"{text} {split}"

_LEADING_NON_ENTITY_WORDS = frozenset({
    "the", "no", "yes", "however", "according", "official", "provisional",
    "so", "thus", "therefore", "yet", "still",
    "summer", "winter", "olympic", "olympics", "games", "men's", "women's", "mixed",
    "gold", "silver", "bronze", "total", "note", "source", "records", "corpus",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "in", "on", "at", "by", "for", "from", "with", "as", "per", "after", "before",
    "during", "between", "both", "all", "only", "neither", "not", "although", "while",
    "because", "since", "under", "based", "certified", "signed", "final", "initial",
    "revised", "updated", "later", "earlier", "first", "second", "third",
    "individual", "team", "event", "events", "medal", "medals", "film", "films",
    "governor", "president", "senator", "minister", "director", "composer",
    "writer", "producer", "round", "heat", "heats", "semifinal", "semifinals",
    "quarterfinal", "table", "summary", "status", "answer", "result", "results",
})

_TRAILING_NON_ENTITY_WORDS = frozenset({
    "summer", "winter", "olympic", "olympics", "games",
})

_NOC_COUNTRY_ALIASES: dict[str, tuple[str, ...]] = {
    "AIN": ("Individual Neutral Athletes",),
    "BIH": ("Bosnia and Herzegovina",),
    "CIV": ("Ivory Coast",),
    "CRC": ("Costa Rica",),
    "CZE": ("Czech Republic",),
    "DOM": ("Dominican Republic",),
    "EOR": ("Refugee Olympic Team",),
    "EUN": ("Unified Team",),
    "FRG": ("West Germany",),
    "GBR": ("Great Britain", "United Kingdom"),
    "GDR": ("East Germany",),
    "HKG": ("Hong Kong",),
    "KOR": ("South Korea", "Republic of Korea"),
    "KSA": ("Saudi Arabia",),
    "MKD": ("North Macedonia",),
    "NZL": ("New Zealand",),
    "PNG": ("Papua New Guinea",),
    "PRK": ("North Korea",),
    "PUR": ("Puerto Rico",),
    "ROC": ("Russian Olympic Committee",),
    "RSA": ("South Africa",),
    "SMR": ("San Marino",),
    "SRI": ("Sri Lanka",),
    "TPE": ("Chinese Taipei",),
    "TTO": ("Trinidad and Tobago",),
    "UAE": ("United Arab Emirates",),
    "URS": ("Soviet Union",),
    "USA": ("United States", "United States of America"),
}

_NOC_CODE_RE = re.compile(r"\b[A-Z]{3}\b")
_LA28_RE = re.compile(r"\bLA\s*20?28\b|SYN-LA28-")


def normalize_typography(obj: Any) -> Any:
    """Recursively normalize Unicode hyphens, non-breaking spaces, and zero-width chars."""
    if isinstance(obj, str):
        return obj.translate(_TYPOGRAPHY_TRANS)
    if isinstance(obj, list):
        return [normalize_typography(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(normalize_typography(item) for item in obj)
    if isinstance(obj, dict):
        return {normalize_typography(k): normalize_typography(v) for k, v in obj.items()}
    return obj


def _iter_answer_strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_answer_strings(item)
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _iter_answer_strings(val)


def _iter_answer_numbers(obj: Any) -> Iterator[str]:
    if type(obj) is int:
        yield str(obj)
    elif type(obj) is float:
        yield repr(obj)
    elif isinstance(obj, str):
        for m in _NUM_RE.finditer(obj):
            yield from split_number_token(m.group(0))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_answer_numbers(item)
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _iter_answer_numbers(val)


def split_number_token(tok: str) -> list[str]:
    """"2000,2004,2008" (a list) -> three numbers; "1,500" / "12,000,000" (thousands) stay one."""
    if "," not in tok:
        return [tok]
    head, *groups = tok.split(",")
    if all(len(g.split(".")[0].split(":")[0]) == 3 for g in groups) and 1 <= len(head) <= 3:
        return [tok]
    return [part for part in (head, *groups) if part]


def _max_list_length(obj: Any) -> int:
    best = 0
    if isinstance(obj, list):
        best = len(obj)
        for item in obj:
            best = max(best, _max_list_length(item))
    elif isinstance(obj, tuple):
        for item in obj:
            best = max(best, _max_list_length(item))
    elif isinstance(obj, dict):
        for val in obj.values():
            best = max(best, _max_list_length(val))
    return best


_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)


def _max_bullet_count(obj: Any) -> int:
    """Largest number of bullet or numbered lines in any answer string (a count of listed items)."""
    return max((len(_BULLET_RE.findall(text)) for text in _iter_answer_strings(obj)), default=0)


def _add_raw_variants(tok: str, grounded_raw: set[str], grounded_floats: list[tuple[float, int]]) -> None:
    grounded_raw.add(tok)
    stripped = tok.replace(",", "")
    grounded_raw.add(stripped)
    grounded_raw.add(stripped.lstrip("0") or "0")

    if ":" in stripped:
        parts = stripped.split(":")
        norm_parts = []
        for idx, part in enumerate(parts):
            grounded_raw.add(part)
            grounded_raw.add(part.lstrip("0") or "0")
            if "." in part:
                sub = part.split(".", 1)[0]
                norm_parts.append((sub.lstrip("0") or "0") + "." + part.split(".", 1)[1])
                grounded_raw.add(sub)
                grounded_raw.add(part.split(".", 1)[1])
            else:
                norm_parts.append(part.lstrip("0") or "0")
            if idx == 0 and part.isdigit():
                hour = int(part)
                if 13 <= hour <= 23:
                    rest = ":".join(parts[1:])
                    grounded_raw.add(f"{hour - 12}:{rest}")
        grounded_raw.add(":".join(norm_parts))
        if len(parts) == 3 and parts[2] in {"00", "0"}:
            grounded_raw.add(f"{parts[0]}:{parts[1]}")
            grounded_raw.add(f"{norm_parts[0]}:{parts[1]}")
            if parts[0].isdigit():
                hour = int(parts[0])
                if 13 <= hour <= 23:
                    grounded_raw.add(f"{hour - 12}:{parts[1]}")
        return

    if "." in stripped:
        for part in stripped.split("."):
            grounded_raw.add(part)
            grounded_raw.add(part.lstrip("0") or "0")

    if stripped.count(".") <= 1:
        try:
            val = float(stripped)
        except ValueError:
            return
        dec = len(stripped.split(".")[1]) if "." in stripped else 0
        grounded_floats.append((val, dec))
        if val >= 10_000:
            for scale in (1_000, 1_000_000, 1_000_000_000):
                scaled = val / scale
                if scaled >= 0.01:
                    grounded_floats.append((scaled, max(dec, 2)))


def contains_literal(text: str, term: str) -> bool:
    """Match a supplied literal at word boundaries, without parsing the surrounding question."""
    if not term:
        return False
    start = text.find(term)
    while start >= 0:
        end = start + len(term)
        if (not start or not text[start - 1].isalnum()) and (end == len(text) or not text[end].isalnum()):
            return True
        start = text.find(term, start + 1)
    return False


def check_numeric_grounding(answer: Any, question: str, observations: Sequence[str], *, strict: bool = False) -> list[str]:
    """Return sorted numeric tokens in `answer` that are not grounded in `question` or `observations`.

    `strict` drops the allowance for small counts (0-5, or up to the answer's own list length):
    a requested value must be stated by its sources or computed by code.
    """
    grounded_raw: set[str] = set()
    grounded_floats: list[tuple[float, int]] = []
    source_text = "\n".join(observations)
    for m in _NUM_RE.finditer(source_text):
        _add_raw_variants(m.group(0), grounded_raw, grounded_floats)
        for part in split_number_token(m.group(0)):
            if part != m.group(0):
                _add_raw_variants(part, grounded_raw, grounded_floats)

    max_list_len = max(_max_list_length(answer), _max_bullet_count(answer))
    trivial_limit = -1 if strict else max(5, max_list_len)
    ungrounded: set[str] = set()

    for tok in _iter_answer_numbers(answer):
        if not strict and contains_literal(question, tok):
            continue
        stripped = tok.replace(",", "")
        no_zero = stripped.lstrip("0") or "0"
        variants = [tok, stripped, no_zero]
        if ":" in stripped:
            parts = stripped.split(":")
            norm_parts = [
                ((p.split(".", 1)[0].lstrip("0") or "0") + "." + p.split(".", 1)[1])
                if "." in p
                else (p.lstrip("0") or "0")
                for p in parts
            ]
            variants.append(":".join(norm_parts))
            # The same clock time written differently: "22:15:00" / "22:15" / "10:15" (p.m.).
            if len(parts) == 3 and parts[2] in {"00", "0"}:
                variants.extend((f"{parts[0]}:{parts[1]}", f"{norm_parts[0]}:{parts[1]}"))
            if len(parts) in {2, 3} and parts[0].isdigit() and 13 <= int(parts[0]) <= 23:
                variants.append(f"{int(parts[0]) - 12}:{parts[1]}")

        if any(v in grounded_raw for v in variants):
            continue
        if stripped.isdigit() and 0 <= int(stripped) <= trivial_limit:
            continue

        matched = False
        cand_num = stripped[:-2] if stripped.endswith(":1") and ":" not in stripped[:-2] else stripped
        if ":" not in cand_num and cand_num.count(".") <= 1:
            try:
                cand = float(cand_num)
            except ValueError:
                cand = None
            if cand is not None:
                if cand_num in grounded_raw or (cand_num.lstrip("0") or "0") in grounded_raw:
                    matched = True
                cand_dec = len(cand_num.split(".")[1]) if "." in cand_num else 0
                for gf, gf_dec in grounded_floats:
                    if matched:
                        break
                    if abs(cand - gf) <= 1e-9:
                        matched = True
                        break
                    if cand_dec >= 1 and gf_dec >= cand_dec and (abs(cand - gf) <= 0.015 or round(gf, cand_dec) == cand):
                        matched = True
                        break
                    if (
                        cand_dec == 0
                        and gf_dec >= 1
                        and not (1896 <= int(cand) <= 2035)
                        and round(gf) == cand
                        and abs(cand - gf) <= 0.5
                    ):
                        matched = True
                        break
        if not matched:
            ungrounded.add(tok)

    return sorted(ungrounded)


def check_name_grounding(answer: Any, question: str, observations: Sequence[str]) -> list[str]:
    """Return sorted multi-word proper names in `answer` not found in `question` or `observations`."""
    raw_source = " ".join(observations)
    extra_aliases: list[str] = []
    for code in set(_NOC_CODE_RE.findall(raw_source)):
        aliases = _NOC_COUNTRY_ALIASES.get(code)
        if aliases:
            extra_aliases.extend(aliases)
    if _LA28_RE.search(raw_source):
        extra_aliases.append("Los Angeles")

    haystack_norm = normalized(_with_camel_splits(raw_source) + (" " + " ".join(extra_aliases) if extra_aliases else ""))
    haystack_tokens = " " + " ".join(_WORD_RE.findall(haystack_norm)) + " "
    ungrounded: set[str] = set()

    for text in _iter_answer_strings(answer):
        for m in _NAME_SPAN_RE.finditer(text):
            words = m.group(0).split()
            while words and words[0].rstrip(",.:;").casefold() in _LEADING_NON_ENTITY_WORDS:
                words.pop(0)
            while words and words[-1].rstrip(",.:;").casefold() in _TRAILING_NON_ENTITY_WORDS:
                words.pop()
            if len(words) < 2:
                continue
            for span in _possessive_segments(words):
                if len(span.split()) < 2:
                    continue
                span_norm = normalized(span)
                if len(span_norm) < 5:
                    continue
                span_tokens = " " + " ".join(_WORD_RE.findall(span_norm)) + " "
                if (span_norm not in haystack_norm and span_tokens not in haystack_tokens
                        and not contains_literal(question.casefold(), span.casefold())):
                    ungrounded.add(span)

    return sorted(ungrounded)


_TOKEN_RE = re.compile(r"(?<![\w'’])(?:[A-ZÀ-ÞĀ-Ž][\w'’\-]*[\w]|[A-Z]{2,6})(?![\w'’])")
_PAIRED_CODE_RE = re.compile(r"\s*\(([A-Z]{2,4})\)")
_COMMON_CAPS = _LEADING_NON_ENTITY_WORDS | frozenset({
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "utc", "gmt", "pdt", "pst", "cet", "cest", "edt", "est", "bst", "jst", "a", "i", "am", "pm",
    "no", "yes", "none", "not", "and", "or", "of", "the", "it", "this", "that", "there", "they",
    "he", "she", "his", "her", "its", "is", "was", "were", "an", "to", "if", "when", "what", "which",
    "who", "why", "how", "unknown", "unconfirmed", "confirmed", "official", "officially", "usd", "us",
    "olympic", "olympics", "games", "summer", "winter", "mixed", "open", "team", "nations", "nation",
    "men", "women", "boys", "girls",
})


def check_token_grounding(answer: Any, question: str, observations: Sequence[str]) -> list[str]:
    """Single proper words and codes in a short fact value that the sources never state.

    A country name directly followed by a grounded code ("Japan (JPN)") is grounded by the code.
    """
    raw_source = " ".join(observations)
    aliases: list[str] = []
    for code in set(_NOC_CODE_RE.findall(raw_source)):
        aliases.extend(_NOC_COUNTRY_ALIASES.get(code, ()))
    tokens = set(_WORD_RE.findall(normalized(_with_camel_splits(raw_source) + " " + " ".join(aliases))))
    ungrounded: set[str] = set()
    for text in _iter_answer_strings(answer):
        for match in _TOKEN_RE.finditer(text):
            word = match.group(0)
            for suffix in _POSSESSIVE_SUFFIXES:
                if word.endswith(suffix) and len(word) > len(suffix):
                    word = word[: -len(suffix)]
                    break
            parts = _WORD_RE.findall(normalized(word))
            if not parts or all(p in _COMMON_CAPS or p.isdigit() for p in parts):
                continue
            if all(p in tokens for p in parts) or contains_literal(question.casefold(), word.casefold()):
                continue
            paired = _PAIRED_CODE_RE.match(text, match.end())
            if paired and normalized(paired.group(1)) in tokens:
                continue
            ungrounded.add(word)
    return sorted(ungrounded)


_POSSESSIVE_SUFFIXES = ("'s", "’s", "'", "’")


# --------------------------------------------------------------------------------------------
# Sentence splitting and subject binding (a number must be stated about the value's subject)
# --------------------------------------------------------------------------------------------

_SENTENCE_END_RE = re.compile(r"(?<=[.!?;…])\s+")
_ABBREVIATION_END_RE = re.compile(
    r"(?:^|[\s(])(?:[A-Z]|St|Dr|Mr|Mrs|Ms|Jr|Sr|Mt|Ft|No|Nos|vs|Inc|Ltd|Co|Corp|Bros|Gen|Gov|Sen|Rep|Lt|Col|"
    r"Capt|Sgt|Prof|Rev|Hon|Fr|approx|ca|c|p|pp|e\.g|i\.e)\.$"
)
_CLAUSE_SPLIT_RE = re.compile(r"\n+|[;,:!?|](?=\s|$)|\.(?=\s|$)|\s[–—-]\s|(?<=[}\]]),|,(?=\")")
_SPAN_CONNECTORS = frozenset({"de", "van", "von", "der", "da", "dos", "del", "la", "le", "of", "du", "di", "bin", "ibn"})


def split_sentences(text: str) -> list[str]:
    """Sentences and lines of a text (table rows are lines); abbreviations such as "St." do not end one."""
    out: list[str] = []
    for line in text.splitlines():
        merged: list[str] = []
        for part in _SENTENCE_END_RE.split(line):
            if merged and _ABBREVIATION_END_RE.search(merged[-1]):
                merged[-1] += " " + part
            else:
                merged.append(part)
        out.extend(s.strip() for s in merged if s.strip())
    return out


def number_tokens(value: Any) -> list[str]:
    """Numeric tokens of an answer value, in order, without duplicates."""
    return list(dict.fromkeys(_iter_answer_numbers(value)))


def _name_parts(word: str) -> list[str]:
    for suffix in _POSSESSIVE_SUFFIXES:
        if word.endswith(suffix) and len(word) > len(suffix):
            word = word[: -len(suffix)]
            break
    parts = _WORD_RE.findall(normalized(word))
    return [] if not parts or all(p in _COMMON_CAPS or p.isdigit() for p in parts) else parts


def _name_spans(text: str) -> list[list[str]]:
    """Runs of consecutive proper words ("Mira Vale", "United States") as normalized word parts."""
    spans: list[list[str]] = []
    last_end = -1
    for match in _TOKEN_RE.finditer(text):
        parts = _name_parts(match.group(0))
        if not parts:
            last_end = -1
            continue
        gap = text[last_end:match.start()].strip().casefold() if last_end >= 0 else None
        if spans and gap is not None and (gap == "" or gap in _SPAN_CONNECTORS):
            spans[-1].extend(parts)
        else:
            spans.append(list(parts))
        last_end = match.end()
    return spans


def capitalized_words(text: str) -> set[str]:
    """Normalized parts of every capitalized word or code a text states."""
    return {p for m in _TOKEN_RE.finditer(text) for p in _name_parts(m.group(0))}


# Coordinated clauses ("Mira ran 17 and Tala ran 29") state separate facts. Splitting at these words
# keeps each number with the subject of its own clause, in values and source sentences alike.
_COORDINATION_RE = re.compile(r"\s+(?:and|while|whereas|but|versus|vs\.?)\s+", re.IGNORECASE)


def _has_number(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def _segments(text: str) -> list[str]:
    """Clauses of a text. A coordination splits a clause only between two parts that each state a
    number ("Mira ran 17 and Tala ran 29"); coordinated subjects of one number stay together
    ("Kishane Thompson and Noah Lyles both recorded 9.79")."""
    out: list[str] = []
    for clause in _CLAUSE_SPLIT_RE.split(text):
        if not clause or not clause.strip():
            continue
        parts = [p for p in _COORDINATION_RE.split(clause) if p and p.strip()]
        merged: list[str] = []
        for part in parts:
            if merged and not (_has_number(merged[-1]) and _has_number(part)):
                merged[-1] = merged[-1] + " and " + part
            else:
                merged.append(part)
        out.extend(merged)
    return out


_OWN_SCOPE_CATEGORY_RE = re.compile(
    r"^\s*(?:men'?s|women'?s|mixed|boys'?|girls'?|open)\s+[a-z]",
    re.IGNORECASE,
)
_OWN_SCOPE_SUBJECT_RE = re.compile(
    r"^\s*(?:(?:and|but|while|whereas|plus|with|where|when|making|marking|leaving|meaning|so|as|interestingly)\s+)*"
    r"(?:"
    r"there\s+(?:was|were|are|is)\b"
    r"|(?:the|all|both|each|every|only|entire|whole|top|first|last|overall|total|combined|average|mean|median|most|fewest)\s+"
    r"(?:[\w'’\-]+\s+){0,3}"
    r"(?:final|finals|semi-?finals?|quarter-?finals?|heats?|rounds?|race|races|event|events|match|matches|"
    r"games?|editions?|tournaments?|competitions?|field|finalists?|qualifiers?|competitors?|athletes?|runners?|"
    r"swimmers?|men|women|nations?|countries|teams?|delegations?|medals?|golds?|silvers?|bronzes?|gap|gaps|"
    r"margin|margins|difference|spread|range|places?|positions?|records?|times?|scores?|marks?|entries|starters?|"
    r"participants?|films?|series|categor(?:y|ies)|class(?:es)?|divisions?)\b"
    r"|(?:places?|positions?|top)\s+\d+"
    r"|\d+\s+(?:men|women|finalists?|qualifiers?|competitors?|athletes?|runners?|nations?|countries|teams?|events?|medals?|golds?)\b"
    r")",
    re.IGNORECASE,
)


def _introduces_own_scope(clause: str) -> bool:
    """Whether a clause with no capitalized proper name introduces its own event, category,
    group, or aggregate subject (so it must not inherit a proper name from an earlier clause).

    Continuations describing the same subject ('ran 9.81 in the semi-final', 'taking 3rd place',
    'she also won 2 golds', '17 laps') return False and still inherit the prior subject.
    """
    return bool(_OWN_SCOPE_CATEGORY_RE.search(clause) or _OWN_SCOPE_SUBJECT_RE.search(clause))


def subject_clauses(value: str, question: str = "", fallback: str = "") -> list[tuple[str, list[list[str]]]]:
    """(number, name spans of its clause) for each number of `value`.

    Runs per sentence so a sentence with no proper name never inherits a person's name from a
    different sentence. Within a sentence, a clause that introduces its own event, category,
    group, or aggregate scope does not inherit a proper name from an earlier clause; a true
    continuation ('ran 9.81', 'taking 3rd place', '17 laps') inherits the nearest subject in the
    same sentence (or `fallback`). Numbers already stated in the question are skipped when the
    clause names no subject of its own.
    """
    default = _name_spans(fallback) if fallback else []
    out: list[tuple[str, list[list[str]]]] = []
    for sentence in split_sentences(value):
        # A full date or timestamp ("2028-06-15", "15 June 2028") is when something happened; its day and
        # month are not figures about a subject.
        raw_clauses = _segments(sentence)
        clauses = [(c, number_tokens(_FULL_DATE_RE.sub(" ", c)), _name_spans(c)) for c in raw_clauses]
        for i, (raw_clause, numbers, own_spans) in enumerate(clauses):
            spans = own_spans
            if not spans:
                if _introduces_own_scope(raw_clause):
                    continue
                before = [s for _, _, s in clauses[:i] if s]
                after = [s for _, _, s in clauses[i + 1:] if s]
                spans = before[-1] if before else (after[0] if after else default)
            for number in numbers:
                # A year the question names scopes the whole answer ("at the 2016 Games"); and any
                # number the question itself states (e.g. "100" in "100 metres") is not a new figure
                # about an inherited subject when this clause names no subject of its own.
                if _is_year(number) and contains_literal(question, number):
                    continue
                if not own_spans and contains_literal(question, number):
                    continue
                if spans:
                    out.append((number, spans))
    return out


_MONTH_NAMES = ("January|February|March|April|May|June|July|August|September|October|November|December|"
                "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec")
_FULL_DATE_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
    rf"|\b\d{{1,2}}(?:\s*[–-]\s*\d{{1,2}})?\s+(?:{_MONTH_NAMES})\.?,?\s+\d{{4}}\b"
    rf"|\b(?:{_MONTH_NAMES})\.?\s+\d{{1,2}}(?:\s*[–-]\s*\d{{1,2}})?,?\s+\d{{4}}\b", re.IGNORECASE)


def _is_year(number: str) -> bool:
    return len(number) == 4 and number.isdigit() and 1800 <= int(number) <= 2100


def binds_record(spans: Sequence[list[str]], text: str) -> bool | None:
    """Whether one structured record (a table or event row, a code list entry) names one of the
    subjects. A record states all its values about the subjects it names, so binding is per record:
    None when it names none of the subject words, False when it names other subjects only."""
    stated = capitalized_words(text)
    if not any(p in stated for span in spans for p in span):
        return None
    return any(_binds(span, stated) for span in spans)


def _binds(span: list[str], words: set[str]) -> bool:
    # A full name, or a multi-word name's last word ("Phelps" for "Michael Phelps").
    return set(span) <= words or (len(span) >= 2 and span[-1] in words)


def states_number(number: str, text: str) -> bool:
    return not check_numeric_grounding(number, "", [text], strict=True)


def binds_subject(number: str, spans: Sequence[list[str]], text: str, title: str = "") -> bool | None:
    """Whether some sentence or line of `text` states `number` together with one of the names.

    Only the name words the text itself states (capitalized) count. None when it states none of
    them: the text cannot tell which subject the number belongs to (a paraphrase, a pronoun).
    A document whose title names the subject binds every number in it.
    """
    stated = capitalized_words(text + "\n" + title)
    present = [[p for p in span if p in stated] for span in spans]
    present = [span for span in present if span]
    if not present:
        return None
    title_words = set(_WORD_RE.findall(normalized(title)))
    if any(_binds(span, title_words) for span in present):
        return True
    for sentence in split_sentences(text):
        if not states_number(number, sentence):
            continue
        segments = [(s, _name_spans(s)) for s in _segments(sentence)]
        for i, (segment, names) in enumerate(segments):
            if not states_number(number, segment):
                continue
            if not names:
                # "Mira Vale, who started late, ran 17 laps": the nearest named clause owns the number.
                before = [n for _, n in segments[:i] if n]
                after = [n for _, n in segments[i + 1:] if n]
                names = before[-1] if before else (after[0] if after else [])
            words = {p for name in names for p in name}
            if not names:
                words = set(_WORD_RE.findall(normalized(sentence)))
            if any(_binds(span, words) for span in present):
                return True
    return False


# Words that carry no claim of their own in a value: function words, reporting verbs and the
# evidence vocabulary a value uses to describe its sources.
_FUNCTION_WORDS = frozenset("""
the and with from that this were was has have had for not but its his her hers their they them than then
also into over under after before between during about which who whom whose what when where while there
these those other such some any each every both either neither none only just very more most less least
same into onto upon until since because therefore however although though thus hence yet still already
being been does did done doing would could should shall will must might may can cannot here than per via
whether nor own out off down near within without against among across along around beyond toward towards
yes no all one two three four five six seven eight nine ten eleven twelve twenty hundred first second third
fourth fifth sixth seventh eighth ninth tenth last later earlier twice once held took place placed finished
ranked
state states stated stating says said say report reports reported reporting record records recorded
list lists listed show shows showed shown give gives gave given name names named note notes noted
source sources document documents article articles evidence row rows corpus cited cite cites citing
according confirm confirms confirmed unconfirmed established establish establishes unknown unavailable
available missing absent value values entry entries result results answer answers item items
""".split())
_CONTENT_WORD_RE = re.compile(r"(?<![\w'’])[a-zà-ÿ][a-zà-ÿ'’\-]{3,}(?![\w'’])")


_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ness", "ies", "ied", "ed", "ly", "s")
# Spelled units and magnitudes and the abbreviations rows use for them.
_UNIT_FORMS = {
    "metre": ("m", "metre", "meter"), "meter": ("m", "metre", "meter"), "kilometre": ("km", "kilometre", "kilometer"),
    "kilometer": ("km", "kilometre", "kilometer"), "kilogram": ("kg", "kilogram"), "minute": ("min", "minute"),
    "second": ("s", "sec", "second"), "percent": ("%", "percent", "per cent"), "hour": ("h", "hr", "hour"),
    "millisecond": ("ms", "millisecond", "thousandth"),
}
_NEGATIONS = frozenset({"not", "no", "never", "without", "none", "nor"})
_MAGNITUDES = frozenset({"thousand", "million", "millions", "billion", "billions"})


def _stem(word: str) -> str:
    """A light, symmetric stem: one inflectional or derivational suffix and a final "e" removed, then
    the first five letters ("medals"/"medal", "scored"/"score", "approved"/"approval",
    "disqualified"/"disqualification")."""
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)] + ("y" if suffix in ("ies", "ied") else "")
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word[:5]


def _unit_grounded(word: str, source_words: set[str], source_text: str) -> bool:
    singular = word[:-1] if word.endswith("s") else word
    if singular in _UNIT_FORMS:
        return any(form in source_words for form in _UNIT_FORMS[singular]) or "%" in source_text and singular == "percent"
    # "$18 million" restates "$18,000,000": a magnitude word needs a large number in the rows.
    return word in _MAGNITUDES and any(len(t.replace(",", "")) >= 4 for t in _NUM_RE.findall(source_text))


def content_words(value: Any) -> list[str]:
    """Lowercase content words of a value (no function, reporting or evidence words)."""
    out: list[str] = []
    for text in _iter_answer_strings(value):
        for match in _CONTENT_WORD_RE.finditer(text):
            out.extend(p for p in _WORD_RE.findall(normalized(match.group(0)))
                       if len(p) >= 4 and p not in _FUNCTION_WORDS and not p.isdigit())
    return out


# Reasoning vocabulary a denial or an explanation uses to relate facts; it asserts no fact itself.
REASONING_WORDS = frozenset("""
prove proves proved proof exist exists existed occur occurs occurred happen happens happened mean means meant
imply implies implied indicate indicates indicated suggest suggests suggested remain remains remained differ
differs differed explain explains explained conclude concludes support supports supported contradict
contradicts agree agrees disagree disagrees because reason reasons whether therefore instead rather either
whereas whilst unlike likewise similarly meanwhile respectively namely despite thereby compared comparison
versus conflate conflates conflated conflating confuse confuses confused confusing mistake mistaken mistook
misread misreads misreading match matches matched matching count counts counted counting include includes
included including exclude excludes excluded excluding comprise comprises comprised combine combines combined
treat treats treated treating repeat repeats repeated repeating copy copies copied reflect reflects reflected
rely relies relied based cause causes caused result resulted resulting lead leads due owing account accounts
accounted refer refers referred describe describes described mention mentions mentioned
supersede supersedes superseded original originally earlier later previous previously outdated stale
issue issues issued send sends sent publish publishes published republish republished
""".split())

# Connectives and hedges any value may use: they relate or approximate stated facts and assert
# none themselves (the strict number check still binds every figure a hedge sits next to).
CONNECTIVE_WORDS = frozenset("""
whereas whilst respectively namely meanwhile likewise similarly roughly approximately nearly almost
overall altogether combined total totals including included comprising comprised
""".split())


def check_word_grounding(answer: Any, observations: Sequence[str], allowed: Any = ()) -> list[str]:
    """Lowercase content words of a value that no source states, compared by their first letters.

    Numbers, names and codes have their own checks. This one catches a number-free claim ("was
    disqualified") that the cited rows never make. Inflections share a prefix ("disqualified" /
    "disqualification"), so a value may restate a source in its own grammar but not add a predicate.
    """
    raw = " ".join(observations)
    source = normalized(_with_camel_splits(raw))
    words = set(_WORD_RE.findall(source)) | {normalized(w) for w in allowed}
    stems = {_stem(w) for w in words if len(w) >= 4}
    def negated(word: str) -> bool:
        # "unverified" restates "not verified": the prefix needs a negation in the rows.
        for prefix in ("un", "non"):
            rest = word[len(prefix):].lstrip("-")
            if word.startswith(prefix) and len(rest) >= 4 and (rest in words or _stem(rest) in stems):
                return bool(words & _NEGATIONS)
        return False

    return sorted({w for w in content_words(answer)
                   if w not in words and _stem(w) not in stems and not _unit_grounded(w, words, raw)
                   and not negated(w)})


def _possessive_segments(words: list[str]) -> list[str]:
    """Split a capitalized span at possessives: "NBC's Leigh Diffey" -> ["NBC", "Leigh Diffey"]."""
    segments: list[list[str]] = [[]]
    for word in words:
        bare = word.rstrip(",.:;")
        for suffix in _POSSESSIVE_SUFFIXES:
            if bare.endswith(suffix) and len(bare) > len(suffix):
                segments[-1].append(bare[: -len(suffix)])
                segments.append([])
                break
        else:
            segments[-1].append(word)
    return [" ".join(seg) for seg in segments if seg]
