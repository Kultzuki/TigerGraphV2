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
            yield m.group(0)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_answer_numbers(item)
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _iter_answer_numbers(val)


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


def check_numeric_grounding(answer: Any, question: str, observations: Sequence[str]) -> list[str]:
    """Return sorted numeric tokens in `answer` that are not grounded in `question` or `observations`."""
    grounded_raw: set[str] = set()
    grounded_floats: list[tuple[float, int]] = []
    source_text = question + "\n" + "\n".join(observations)
    for m in _NUM_RE.finditer(source_text):
        _add_raw_variants(m.group(0), grounded_raw, grounded_floats)

    max_list_len = max(_max_list_length(answer), _max_bullet_count(answer))
    trivial_limit = max(5, max_list_len)
    ungrounded: set[str] = set()

    for tok in _iter_answer_numbers(answer):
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
    raw_source = question + " " + " ".join(observations)
    extra_aliases: list[str] = []
    for code in set(_NOC_CODE_RE.findall(raw_source)):
        aliases = _NOC_COUNTRY_ALIASES.get(code)
        if aliases:
            extra_aliases.extend(aliases)
    if _LA28_RE.search(raw_source):
        extra_aliases.append("Los Angeles")

    haystack_norm = normalized(raw_source + (" " + " ".join(extra_aliases) if extra_aliases else ""))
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
                if span_norm not in haystack_norm and span_tokens not in haystack_tokens:
                    ungrounded.add(span)

    return sorted(ungrounded)


_POSSESSIVE_SUFFIXES = ("'s", "’s", "'", "’")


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
