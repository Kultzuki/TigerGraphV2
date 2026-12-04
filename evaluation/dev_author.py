"""Dev set v2 authoring pipeline: select bundles, author with Gemini, verify offline, finalize splits.

Evaluation only; runtime code never imports this module.

    .venv/bin/python evaluation/dev_author.py select   --seed 2028 --out outputs/dev_v2/bundles.jsonl
    .venv/bin/python evaluation/dev_author.py author   --bundles outputs/dev_v2/bundles.jsonl \
                                                        --out outputs/dev_v2/candidates.jsonl [--limit N] [--resume]
    .venv/bin/python evaluation/dev_author.py verify   --candidates outputs/dev_v2/candidates.jsonl \
                                                        --out outputs/dev_v2/verified.jsonl \
                                                        --report outputs/dev_v2/verify_report.md
    .venv/bin/python evaluation/dev_author.py finalize --verified outputs/dev_v2/verified.jsonl --seed 2028

Only `author` calls a model (Gemini through the judge settings). The author model sees bundle
documents and style briefs only, never benchmark question text. `questions_public.jsonl` is read
for two purposes: its gold_doc_ids are kept out of bundle primary documents, and `verify` rejects
candidates whose wording overlaps a public question. `questions_hidden.jsonl` is never opened.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import re
import sys
import threading
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from round2.corpus import parse_infoboxes  # noqa: E402
from round2.model import InvalidDecision, array, obj, text  # noqa: E402

CORPUS = ROOT / "hackathon-resources-round2" / "corpus.jsonl"
PUBLIC_QUESTIONS = ROOT / "hackathon-resources-round2" / "questions_public.jsonl"
DEV_V1 = ROOT / "tests" / "fixtures" / "dev_generalization.jsonl"
FIXTURES = ROOT / "tests" / "fixtures"
WORK = ROOT / "outputs" / "dev_v2"

SOURCE = "gemini-4-neon"
AUTHOR_EFFORT_ENV = "ROUND2_DEV_AUTHOR_REASONING_EFFORT"
AUTHOR_MAX_TOKENS = 6000
MAX_WORKERS = 4
BUNDLE_TOKEN_BUDGET = 12_000
BUNDLE_RATIO = 1.4
HOLDOUT_SIZE = 40
QUICK_SIZE = 40
MAX_QUOTE_CHARS = 300
MAX_QUESTION_CHARS = 400
SPAN_WORDS = 6
NEAR_DUPLICATE_JACCARD = 0.7
STATUSES = ("answered", "partial", "not_in_corpus")

# Needed NEW questions per style, in output order.
NEEDS: dict[str, int] = {
    "short_factual": 6,
    "complete_list": 6,
    "count_compare": 6,
    "trend_across_games": 4,
    "athlete_career": 6,
    "why_article_text": 6,
    "films": 4,
    "officeholders": 4,
    "partial": 4,
    "not_in_corpus_trap": 6,
    "indirect_evidence": 3,
    "la28_sources": 6,
    "revised_results": 4,
}
TRAP_KINDS = ("entity_fact_absent", "edition_absent", "plausible_absent_attribute")
# Styles whose documents are never trimmed: absence must hold for the whole document.
NO_TRIM_STYLES = {"partial", "not_in_corpus_trap", "indirect_evidence"}

EVENT_TITLE = re.compile(r"^(?P<sport>.+?) at the (?P<year>\d{4}) (?P<season>Summer|Winter) Olympics – (?P<event>.+)$")
SYNTHETIC_PREFIX = "SYN-LA28-"
SOURCE_RECORD_PREFIX = "SYN-LA28-S"
PERSON_TEMPLATES = ("person", "officeholder", "writer", "scientist")
FILM_ROLES = ("director", "producer", "writer", "screenplay", "starring", "music", "cinematography", "editing")
OFFICE_LINKS = re.compile(r"^(predecessor|successor|preceded|succeeded)\d*$")
NAME_SPLIT = re.compile(r"(?<=[a-z.)])(?=[A-Z])")
PERSON_NAME = re.compile(r"^[A-Z][\w.'-]+(?: [A-Z][\w.'-]+){1,3}$")
TEAM_WORDS = re.compile(r"\b(team|relay|doubles|pairs?|duet|fours?|eights?|quadruple|K-2|K-4|C-2|two-man|four-man|"
                        r"double sculls|coxless|coxed|synchronized|madison|tandem|group|trio|duo)\b", re.I)
CAUSAL = re.compile(r"\b(because|due to|as a result|owing to|in protest|boycott\w*|in response to|so that|"
                    r"which meant|led to|caused|forced to)\b", re.I)
# A medal result revised after the event (not, for example, a false start in a heat).
REVISION = re.compile(r"\b(?:stripped of|reallocat\w+[^.\n]{0,60}medal|medal[^.\n]{0,60}reallocat\w+|"
                      r"(?:was|were) upgraded to (?:the )?(?:gold|silver|bronze)|"
                      r"(?:disqualif\w+|annulled|revoked)[^.\n]{0,120}(?:doping|medal|positive|test)|"
                      r"(?:doping|tested positive|positive test|reanaly[sz]ed|retested)[^.\n]{0,120}"
                      r"(?:disqualif\w+|stripped|medal))", re.I)

# Summer and Winter Games that were held (for edition-absent traps).
SUMMER_YEARS = frozenset(y for y in range(1896, 2029, 4) if y not in (1916, 1940, 1944))
WINTER_YEARS = frozenset([*(y for y in range(1924, 1993, 4) if y not in (1940, 1944)), *range(1994, 2027, 4)])

# LA 2028 scenarios: synthetic event articles plus the synthetic source records about them, read from
# the corpus by hand (records have no machine-readable link to events). `kinds` are the scenario types.
LA28_SCENARIOS: tuple[dict, ...] = (
    {"name": "100m provisional scoreboard", "events": ["SYN-LA28-004"],
     "records": ["SYN-LA28-S011", "SYN-LA28-S016", "SYN-LA28-S031"],
     "kinds": ["provisional_vs_official", "stale_repetition", "as_of_instant"]},
    {"name": "sabre shared bronze and legacy feed", "events": ["SYN-LA28-040"],
     "records": ["SYN-LA28-S001", "SYN-LA28-S021", "SYN-LA28-S033"],
     "kinds": ["legacy_feed", "unverified_claim"]},
    {"name": "air rifle equipment query", "events": ["SYN-LA28-070"],
     "records": ["SYN-LA28-S023", "SYN-LA28-S022", "SYN-LA28-S012", "SYN-LA28-S009"],
     "kinds": ["superseded", "stale_repetition", "as_of_instant"]},
    {"name": "table tennis match time zones", "events": ["SYN-LA28-083"],
     "records": ["SYN-LA28-S026", "SYN-LA28-S015", "SYN-LA28-S013", "SYN-LA28-S002"],
     "kinds": ["time_zones", "unverified_claim"]},
    {"name": "omnium venue draft and final", "events": ["SYN-LA28-031"],
     "records": ["SYN-LA28-S037", "SYN-LA28-S030", "SYN-LA28-S005"],
     "kinds": ["superseded", "stale_repetition"]},
    {"name": "omnium nationality transfer", "events": ["SYN-LA28-031"],
     "records": ["SYN-LA28-S010", "SYN-LA28-S032", "SYN-LA28-S006"],
     "kinds": ["announced_future_change", "as_of_instant"]},
    {"name": "triathlon heat postponement", "events": ["SYN-LA28-093"],
     "records": ["SYN-LA28-S029", "SYN-LA28-S034", "SYN-LA28-S036", "SYN-LA28-S038"],
     "kinds": ["superseded", "stale_repetition", "announced_future_change"]},
    {"name": "10m air pistol registered vs started", "events": ["SYN-LA28-075"],
     "records": ["SYN-LA28-S039", "SYN-LA28-S004", "SYN-LA28-S024"],
     "kinds": ["registered_vs_started", "as_of_instant", "stale_repetition"]},
    {"name": "25m pistol badges vs starters", "events": ["SYN-LA28-077"],
     "records": ["SYN-LA28-S017", "SYN-LA28-S025", "SYN-LA28-S014"],
     "kinds": ["registered_vs_started", "unverified_claim"]},
    {"name": "10,000m missing split", "events": ["SYN-LA28-003"],
     "records": ["SYN-LA28-S008", "SYN-LA28-S018", "SYN-LA28-S019"],
     "kinds": ["provisional_vs_official", "unverified_claim"]},
    {"name": "archery equipment pause", "events": ["SYN-LA28-002"],
     "records": ["SYN-LA28-S003", "SYN-LA28-S027", "SYN-LA28-S028"],
     "kinds": ["unverified_claim"]},
    {"name": "archery Tursunov relation", "events": ["SYN-LA28-001", "SYN-LA28-002"],
     "records": ["SYN-LA28-S007", "SYN-LA28-S020", "SYN-LA28-S035"],
     "kinds": ["unverified_claim"]},
)

# ---------------------------------------------------------------------------------------------
# Instructions and briefs given to the author model.

AUTHOR_INSTRUCTIONS = """You write evaluation questions for a question-answering system over a document collection.
You receive a task brief and a few documents, each as {doc_id, title, text}. Write 1 or 2 questions.

Rules:
- Use only the supplied documents. Do not use outside knowledge for answers, even if you know more.
- Write each question the way a person would ask it in a live demo: natural, varied wording. Do not paste an
  article title; you may describe or paraphrase event names (for example "the two-man kayak sprint over
  1000 m" for "Men's K-2 1000 metres"). Keep the question specific enough to have one correct answer.
- Do not refer to documents, doc ids, articles or "the corpus" in a leading way. A user might sometimes say
  "According to the corpus ...", which is fine occasionally, but never mention doc ids or which document holds
  the answer.
- expected_facts: atomic, exact facts that a complete answer must contain (names, numbers, years, units),
  one fact per item. When the question asks for a list, the list must be complete: every item is a fact.
- evidence: for every fact, at least one quote copied character for character from the text of a supplied
  document (at most 300 characters, no ellipses, no edits). fact_index is the 0-based index of the fact in
  expected_facts. For not_in_corpus questions, give quotes showing what the documents do say nearby and use
  fact_index -1.
- gold_doc_ids: the supplied doc_ids needed to answer (for not_in_corpus: the documents a user would check).
- expected_status: "answered" when the documents fully answer the question; "partial" when one part is
  answered and another part is absent from the documents; "not_in_corpus" when the asked fact is absent.
- For not_in_corpus questions the answer must be genuinely absent from the supplied documents, and the
  question must not presuppose a false fact (ask about something plausible that the documents do not state).
- For partial questions exactly one part must be answerable from the documents and one part must be absent.
- note: one or two sentences for a human reviewer: what makes the question hard, and for not_in_corpus or
  partial questions, exactly what is absent.
"""

STYLE_BRIEFS: dict[str, str] = {
    "short_factual": "Write a short factual question with a single exact answer (a name, number, date, time or "
                     "place) stated in the document.",
    "complete_list": "Write a question whose answer is a complete list stated in the document (for example all "
                     "members of a medal-winning team, all medallists, all nations or all credited people in "
                     "one role). Every list item is one expected fact; leave nothing out.",
    "count_compare": "Write a question that counts or compares values across the documents (for example which "
                     "event had more competitors or nations, or the difference between two winning marks). "
                     "Include the compared values and the conclusion as facts.",
    "trend_across_games": "These documents are editions of one Olympic event across several Games. Write a "
                          "question about how a value changed across the editions (for example nations, "
                          "competitors or the winning mark per edition, with the highest and lowest). Include "
                          "the value for every edition supplied as facts.",
    "athlete_career": "The documents are Olympic events in which one athlete won medals (some may be team "
                      "medals shared with teammates). Write a question about that athlete's Olympic medals "
                      "across these Games: each event, year and medal colour. Make the scope explicit in the "
                      "question: either ask about individual events only, or explicitly include team events; "
                      "the facts must follow that scope.",
    "why_article_text": "Write a 'why' or 'how did it happen' question whose answer is a reason or cause stated "
                        "in the article prose (not just a table). Every stated reason is a separate fact.",
    "films": "Write a question about film credits or details. When two films are supplied, prefer a two-hop "
             "question that links them through a person credited on both (for example 'who composed the "
             "music for the other film directed by the director of X').",
    "officeholders": "Write a question about offices, terms, predecessors or successors. When two or more "
                     "officeholders are supplied, prefer a two-hop chain (for example 'who preceded the person "
                     "who preceded X as <office>').",
    "partial": "Write a question with two parts: one part is answered by the document and the other asks for "
               "something plausible that the document does not state. expected_status must be partial; the "
               "facts cover only the answered part, and the note says what is absent.",
    "indirect_evidence": "The first document is the obvious place to look, but write a question about its "
                         "subject whose answer is stated only in the second document, not in the first. "
                         "Quote the second document as evidence.",
    "la28_sources": "These are a fictional LA 2028 event article and several source records about it (official "
                    "and unofficial, with publication times). Write a question a user would ask about the event "
                    "whose correct answer depends on weighing the sources: provisional against official, a "
                    "superseded record, stale repetition by a later source, time zones, the instant a value "
                    "held ('as of'), registered against started entries, unverified claims, or an announced "
                    "future change. The facts must be the answer that the authoritative source supports; "
                    "if no source establishes the value, the status is not_in_corpus or partial.",
    "revised_results": "The article describes results revised after the competition (disqualification, stripped "
                       "or reallocated medals). Write a question about the revised outcome (for example who "
                       "holds the medal now, who lost it and why, or the final standings after the change).",
}

TRAP_BRIEFS: dict[str, str] = {
    "entity_fact_absent": "Write a not_in_corpus question about the main subject of the document that asks for a "
                          "plausible fact the document does not state. Do not presuppose anything false.",
    "edition_absent": "These documents are other editions of one Olympic event. The collection has no article "
                      "for the {season} {year} edition of this event. Write a not_in_corpus question that "
                      "asks about that {year} edition (for example its winner or number of nations), without "
                      "presupposing that it took place or what happened.",
    "plausible_absent_attribute": "Write a not_in_corpus question asking for an attribute a user could "
                                  "plausibly expect for this subject ({hint}) that the document does not "
                                  "contain. Do not presuppose a value.",
}


def author_schema() -> dict:
    evidence = obj(doc_id=text(), quote=text(), fact_index={"type": "integer"})
    question = obj(question=text(), expected_status=text(*STATUSES), expected_facts=array(text()),
                   gold_doc_ids=array(text()), evidence=array(evidence), note=text())
    return obj(questions=array(question))


# ---------------------------------------------------------------------------------------------
# Corpus.

@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str
    approx_tokens: int
    boxes: dict[str, dict[str, str]]  # template -> field name -> value (first box per template)
    body_start: int

    @property
    def synthetic(self) -> bool:
        return self.id.startswith(SYNTHETIC_PREFIX)

    @property
    def source_record(self) -> bool:
        return self.id.startswith(SOURCE_RECORD_PREFIX)

    def box(self, *templates: str) -> dict[str, str] | None:
        for template in templates:
            if template in self.boxes:
                return self.boxes[template]
        return None

    @property
    def body(self) -> str:
        return self.text[self.body_start:]

    @property
    def event(self) -> re.Match | None:
        return EVENT_TITLE.match(self.title) if self.box("olympic event") or self.synthetic else None


def load_corpus(path: Path = CORPUS) -> dict[str, Doc]:
    docs: dict[str, Doc] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            boxes, body_start = parse_infoboxes(row["doc_id"], row["text"])
            fields: dict[str, dict[str, str]] = {}
            for box in boxes:
                fields.setdefault(box.template, {f.name: f.value for f in box.fields})
            tokens = row.get("approx_tokens")
            docs[row["doc_id"]] = Doc(row["doc_id"], row["title"], row["text"],
                                      tokens if isinstance(tokens, int) and tokens > 0 else max(1, len(row["text"]) // 4),
                                      fields, body_start)
    return docs


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def gold_ids(rows: Iterable[dict]) -> set[str]:
    return {doc_id for row in rows for doc_id in row.get("gold_doc_ids") or []}


def split_names(value: str) -> list[str]:
    """Infobox list values are concatenated without separators ("Rudolf DombiRoland Kökény")."""
    names = []
    for piece in NAME_SPLIT.split(value):
        piece = re.sub(r"\s*\(.*?\)\s*", " ", piece).strip(" ,;")
        if PERSON_NAME.match(piece):
            names.append(piece)
    return names


def name_in(name: str, value: str) -> bool:
    """`name` occurs in a concatenated list value as a whole entry."""
    for match in re.finditer(re.escape(name), value):
        before = value[match.start() - 1] if match.start() else ""
        after = value[match.end()] if match.end() < len(value) else ""
        if (not before or not before.isalpha() or before.islower()) and (not after or not after.isalpha()
                                                                            or after.isupper()):
            return True
    return False


def name_in_prose(name: str, body: str) -> bool:
    return re.search(r"(?<![\w])" + re.escape(name) + r"(?![\w])", body) is not None


# ---------------------------------------------------------------------------------------------
# Document views (trimming).

def doc_view(doc: Doc, budget_tokens: int, keywords: re.Pattern | None = None) -> tuple[str, bool]:
    """Doc text within about `budget_tokens`: infobox and lead first, then lines matching `keywords`
    (with neighbours), then the following lines in order. Omitted stretches are marked "[…]"."""
    if doc.approx_tokens <= budget_tokens:
        return doc.text, False
    chars_per_token = len(doc.text) / doc.approx_tokens
    budget = int(budget_tokens * chars_per_token)
    lines = doc.text.split("\n")
    keep: set[int] = set()
    used = 0

    def add(index: int) -> bool:
        nonlocal used
        if index in keep or not 0 <= index < len(lines):
            return True
        cost = len(lines[index]) + 1
        if used + cost > budget:
            return False
        keep.add(index)
        used += cost
        return True

    # Infobox and lead: lines until the first section-like heading after some prose, capped at 45%.
    head_cap = int(budget * 0.45)
    prose_seen = False
    for index, line in enumerate(lines):
        is_heading = bool(line.strip()) and len(line) < 60 and not line.startswith(" ") and not line.endswith(".")
        if prose_seen and is_heading and not line.startswith("["):
            break
        if used + len(line) + 1 > head_cap:
            break
        add(index)
        if len(line) > 80:
            prose_seen = True
    if keywords is not None:
        for index, line in enumerate(lines):
            if keywords.search(line):
                for neighbour in (index - 1, index, index + 1):
                    add(neighbour)
    for index in range(len(lines)):
        if not add(index):
            break
    parts, previous = [], -1
    for index in sorted(keep):
        if previous >= 0 and index != previous + 1:
            parts.append("[…]")
        parts.append(lines[index])
        previous = index
    if previous < len(lines) - 1:
        parts.append("[…]")
    return "\n".join(parts), True


def view_tokens(doc: Doc, view: str) -> int:
    return math.ceil(doc.approx_tokens * len(view) / max(1, len(doc.text)))


# ---------------------------------------------------------------------------------------------
# Selection.

def pick_diverse(rng: random.Random, items: list[dict], n: int, keys: tuple[str, ...]) -> list[dict]:
    """Choose `n` items, spreading values of `keys` (sport, Games, decade ...) as evenly as possible."""
    pool = sorted(items, key=lambda item: item["id"])
    rng.shuffle(pool)
    chosen: list[dict] = []
    used: dict[str, Counter] = {key: Counter() for key in keys}
    taken: set[str] = set()
    while len(chosen) < n:
        best, best_score = None, None
        for item in pool:
            if item["id"] in taken:
                continue
            score = sum(used[key][item.get(key)] for key in keys)
            if best_score is None or score < best_score:
                best, best_score = item, score
                if score == 0:
                    break
        if best is None:
            break
        chosen.append(best)
        taken.add(best["id"])
        for key in keys:
            used[key][best.get(key)] += 1
    return chosen


def bundle_count(needed: int) -> int:
    return math.ceil(needed * BUNDLE_RATIO)


class Selector:
    def __init__(self, docs: dict[str, Doc], excluded: set[str], seed: int,
                 la28_scenarios: tuple[dict, ...] = LA28_SCENARIOS):
        self.docs = docs
        self.excluded = excluded
        self.seed = seed
        self.la28_scenarios = la28_scenarios
        self.used_primary: set[str] = set()
        self.used_any: set[str] = set()
        real = [d for d in docs.values() if not d.synthetic]
        self.events = [d for d in real if d.event]
        self.films = [d for d in real if d.box("film")]
        self.people = [d for d in real if d.box(*PERSON_TEMPLATES) and not d.box("film")]
        self.officeholders = [d for d in real if d.box("officeholder")]
        self.by_title = {d.title: d for d in real}
        self.series: dict[tuple[str, str, str], list[Doc]] = defaultdict(list)
        for d in self.events:
            m = d.event
            self.series[(m["sport"], m["season"], m["event"])].append(d)
        for docs_in_series in self.series.values():
            docs_in_series.sort(key=lambda d: int(d.event["year"]))

    # -- helpers ------------------------------------------------------------------------------
    def rng(self, style: str) -> random.Random:
        return random.Random(f"{self.seed}:{style}")

    def primary_ok(self, doc: Doc) -> bool:
        return doc.id not in self.excluded and doc.id not in self.used_primary

    def pool(self, docs: Iterable[Doc], allow_excluded_fallback: bool = True) -> list[Doc]:
        docs = list(docs)
        good = [d for d in docs if self.primary_ok(d)]
        if good or not allow_excluded_fallback:
            return good
        return [d for d in docs if d.id not in self.used_primary]

    @staticmethod
    def attrs(doc: Doc) -> dict:
        m = doc.event
        if m:
            year = int(m["year"])
            return {"id": doc.id, "sport": m["sport"], "games": f"{year} {m['season']}",
                    "decade": year // 10 * 10, "kind": "event"}
        film = doc.box("film")
        if film:
            year = re.search(r"\b(1[89]\d\d|20\d\d)\b", film.get("released", ""))
            return {"id": doc.id, "sport": "film", "games": "", "decade": int(year[1]) // 10 * 10 if year else 0,
                    "kind": "film"}
        return {"id": doc.id, "sport": "person", "games": "", "decade": 0, "kind": "person"}

    def make(self, style: str, docs: list[Doc], brief: str, *, trap_kind: str | None = None,
             meta: dict | None = None, keywords: re.Pattern | None = None, primary_counts: bool = True) -> dict:
        trim = style not in NO_TRIM_STYLES
        budget = BUNDLE_TOKEN_BUDGET // max(1, len(docs))
        documents, trimmed, tokens = [], [], 0
        for doc in docs:
            view, was_trimmed = doc_view(doc, budget, keywords) if trim else (doc.text, False)
            documents.append({"doc_id": doc.id, "title": doc.title, "text": view})
            tokens += view_tokens(doc, view)
            if was_trimmed:
                trimmed.append(doc.id)
        reused = sorted({d.id for d in docs if d.id in self.excluded or d.id in self.used_any})
        if primary_counts:
            self.used_primary.add(docs[0].id)
        self.used_any.update(d.id for d in docs)
        return {"bundle_id": "", "style": style, "doc_ids": [d.id for d in docs], "brief": brief,
                "trap_kind": trap_kind, "reused_doc_ids": reused, "trimmed_doc_ids": trimmed,
                "approx_tokens": tokens, "meta": meta or {}, "documents": documents}

    # -- styles -------------------------------------------------------------------------------
    def short_factual(self, n: int) -> list[dict]:
        rng = self.rng("short_factual")
        n_events = math.ceil(n * 2 / 3)
        events = [self.attrs(d) for d in self.pool(d for d in self.events if 250 <= d.approx_tokens <= 5000)]
        others = [self.attrs(d) for d in self.pool(d for d in self.films + self.people
                                                   if 250 <= d.approx_tokens <= 5000)]
        picks = pick_diverse(rng, events, n_events, ("sport", "decade")) + \
            pick_diverse(rng, others, n - n_events, ("kind", "decade"))
        return [self.make("short_factual", [self.docs[p["id"]]], STYLE_BRIEFS["short_factual"]) for p in picks]

    def complete_list(self, n: int) -> list[dict]:
        rng = self.rng("complete_list")
        n_events = math.ceil(n * 2 / 3)
        team = [self.attrs(d) for d in self.pool(d for d in self.events
                                                 if TEAM_WORDS.search(d.event["event"]) and d.approx_tokens <= 8000)]
        films = [self.attrs(d) for d in self.pool(d for d in self.films
                                                  if len(split_names(d.box("film").get("starring", ""))) >= 3)]
        picks = pick_diverse(rng, team, n_events, ("sport", "decade")) + \
            pick_diverse(rng, films, n - n_events, ("decade",))
        return [self.make("complete_list", [self.docs[p["id"]]], STYLE_BRIEFS["complete_list"]) for p in picks]

    def count_compare(self, n: int) -> list[dict]:
        rng = self.rng("count_compare")
        by_games_sport: dict[tuple, list[Doc]] = defaultdict(list)
        for d in self.events:
            m = d.event
            by_games_sport[(m["year"], m["season"], m["sport"])].append(d)
        pairs: list[dict] = []
        for key, group in sorted(by_games_sport.items()):
            group = sorted(group, key=lambda d: d.id)
            if len(group) >= 2:
                first = next((d for d in group if self.primary_ok(d)), None)
                if first:
                    second = next(d for d in group if d is not first)
                    pairs.append({**self.attrs(first), "mode": "same_games", "other": second.id})
        for key, group in sorted(self.series.items()):
            if len(group) >= 2:
                first = next((d for d in group if self.primary_ok(d)), None)
                if first:
                    other = group[-1] if group[-1] is not first else group[0]
                    pairs.append({**self.attrs(first), "mode": "same_event", "other": other.id,
                                  "id": first.id + "|series"})
        picks = pick_diverse(rng, pairs, n, ("mode", "sport", "decade"))
        bundles = []
        for p in picks:
            first = self.docs[p["id"].split("|")[0]]
            if not self.primary_ok(first):
                continue
            meta = {"mode": p["mode"]}
            bundles.append(self.make("count_compare", [first, self.docs[p["other"]]],
                                     STYLE_BRIEFS["count_compare"], meta=meta))
        return bundles

    def trend_across_games(self, n: int) -> list[dict]:
        rng = self.rng("trend_across_games")
        candidates = []
        for key, group in sorted(self.series.items()):
            if len(group) < 4 or any(d.id in self.excluded for d in group):
                continue
            candidates.append({**self.attrs(group[0]), "id": "|".join(key), "key": key})
        picks = pick_diverse(rng, candidates, n, ("sport", "games"))
        bundles = []
        for p in picks:
            group = self.series[p["key"]]
            if len(group) > 6:  # six editions spread evenly over the series
                step = (len(group) - 1) / 5
                group = [group[round(i * step)] for i in range(6)]
            sport, season, event = p["key"]
            bundles.append(self.make("trend_across_games", group, STYLE_BRIEFS["trend_across_games"],
                                     meta={"series": f"{sport} – {event} ({season})"}))
        return bundles

    def athlete_medals(self) -> dict[str, list[tuple[Doc, str, bool]]]:
        individual_names: set[str] = set()
        for d in self.events:
            if TEAM_WORDS.search(d.event["event"]):
                continue
            box = d.box("olympic event") or {}
            for color in ("gold", "silver", "bronze"):
                value = box.get(color, "")
                if PERSON_NAME.match(value):
                    individual_names.add(value)
        medals: dict[str, list[tuple[Doc, str, bool]]] = defaultdict(list)
        for d in self.events:
            box = d.box("olympic event") or {}
            for color in ("gold", "silver", "bronze"):
                value = box.get(color, "")
                if not value:
                    continue
                if value in individual_names:
                    medals[value].append((d, color, False))
                    continue
                for name in split_names(value):
                    if name in individual_names and name_in(name, value):
                        medals[name].append((d, color, True))
        return medals

    def athlete_career(self, n: int) -> list[dict]:
        rng = self.rng("athlete_career")
        candidates = []
        for name, wins in sorted(self.athlete_medals().items()):
            docs = sorted({d.id: d for d, _, _ in wins}.values(), key=lambda d: (int(d.event["year"]), d.id))
            if len(docs) < 2 or not self.primary_ok(docs[0]):
                continue
            team = any(is_team for _, _, is_team in wins)
            candidates.append({**self.attrs(docs[0]), "id": name, "team": team, "docs": [d.id for d in docs]})
        n_team = math.ceil(n / 2)
        picks = pick_diverse(rng, [c for c in candidates if c["team"]], n_team, ("sport", "decade"))
        picks += pick_diverse(rng, [c for c in candidates if not c["team"]], n - len(picks), ("sport", "decade"))
        bundles = []
        for p in picks:
            docs = [self.docs[i] for i in p["docs"][:6]]
            if not self.primary_ok(docs[0]):
                continue
            pattern = re.compile(re.escape(p["id"].split()[-1]))
            bundles.append(self.make("athlete_career", docs, STYLE_BRIEFS["athlete_career"] +
                                     f" The athlete is {p['id']}.", keywords=pattern,
                                     meta={"athlete": p["id"], "team_medal": p["team"]}))
        return bundles

    def why_article_text(self, n: int) -> list[dict]:
        rng = self.rng("why_article_text")
        candidates = [self.attrs(d) for d in self.pool(self.events + self.films)
                      if len(CAUSAL.findall(d.body)) >= 2]
        picks = pick_diverse(rng, candidates, n, ("kind", "sport", "decade"))
        return [self.make("why_article_text", [self.docs[p["id"]]], STYLE_BRIEFS["why_article_text"],
                          keywords=CAUSAL) for p in picks]

    def film_pairs(self) -> list[tuple[str, Doc, Doc]]:
        credits: dict[str, set[str]] = defaultdict(set)
        for d in self.films:
            box = d.box("film")
            for role in FILM_ROLES:
                for name in split_names(box.get(role, "")):
                    credits[name].add(d.id)
        pairs = []
        for name, ids in sorted(credits.items()):
            ids_sorted = sorted(ids)
            if len(ids_sorted) < 2:
                continue
            first, second = self.docs[ids_sorted[0]], self.docs[ids_sorted[1]]
            # The split can cut names such as "DiCaprio"; keep names stated whole in both articles.
            if name_in_prose(name, first.text) and name_in_prose(name, second.text):
                pairs.append((name, first, second))
        return pairs

    def films_style(self, n: int) -> list[dict]:
        rng = self.rng("films")
        n_pairs = math.ceil(n * 2 / 3)
        pairs = [{**self.attrs(a), "id": f"{name}|{a.id}|{b.id}", "person": name, "a": a.id, "b": b.id}
                 for name, a, b in self.film_pairs() if self.primary_ok(a) and a.id != b.id]
        bundles = []
        for p in pick_diverse(rng, pairs, n_pairs, ("decade", "person")):
            a = self.docs[p["a"]]
            if not self.primary_ok(a):
                continue
            bundles.append(self.make("films", [a, self.docs[p["b"]]], STYLE_BRIEFS["films"] +
                                     f" {p['person']} is credited on both films.",
                                     meta={"shared_person": p["person"]}))
        singles = [self.attrs(d) for d in self.pool(self.films)]
        for p in pick_diverse(rng, singles, n - len(bundles), ("decade",)):
            bundles.append(self.make("films", [self.docs[p["id"]]], STYLE_BRIEFS["films"]))
        return bundles

    def office_links(self, doc: Doc) -> list[Doc]:
        box = doc.box("officeholder") or {}
        linked = []
        for name, value in box.items():
            if OFFICE_LINKS.match(name):
                for candidate in [value.strip(), *split_names(value)]:
                    other = self.by_title.get(candidate)
                    if other and other.id != doc.id and other.box(*PERSON_TEMPLATES) and other not in linked:
                        linked.append(other)
        return linked

    def officeholders_style(self, n: int) -> list[dict]:
        rng = self.rng("officeholders")
        chains = []
        for d in sorted(self.officeholders, key=lambda d: d.id):
            if not self.primary_ok(d):
                continue
            for other in self.office_links(d):
                third = next((x for x in self.office_links(other) if x.id != d.id), None)
                chain = [d, other] + ([third] if third else [])
                office = (d.box("officeholder") or {}).get("office", "")
                chains.append({"id": "|".join(x.id for x in chain), "office": office, "chain": chain,
                               "length": len(chain)})
        n_chains = math.ceil(n * 2 / 3)
        picks = pick_diverse(rng, chains, n_chains, ("office", "length"))
        bundles = []
        for p in picks:
            chain = p["chain"]
            if not self.primary_ok(chain[0]):
                continue
            bundles.append(self.make("officeholders", chain, STYLE_BRIEFS["officeholders"],
                                     meta={"chain": [x.title for x in chain]}))
        singles = [{"id": d.id, "office": (d.box("officeholder") or {}).get("office", "")}
                   for d in self.pool(self.officeholders)]
        for p in pick_diverse(rng, singles, n - len(bundles), ("office",)):
            bundles.append(self.make("officeholders", [self.docs[p["id"]]], STYLE_BRIEFS["officeholders"]))
        return bundles

    def partial(self, n: int) -> list[dict]:
        rng = self.rng("partial")
        candidates = [self.attrs(d) for d in self.pool(self.events + self.films + self.people)
                      if 300 <= d.approx_tokens <= BUNDLE_TOKEN_BUDGET // 2]
        picks = pick_diverse(rng, candidates, n, ("kind", "sport", "decade"))
        return [self.make("partial", [self.docs[p["id"]]], STYLE_BRIEFS["partial"]) for p in picks]

    def edition_gaps(self) -> list[dict]:
        gaps = []
        titles = {d.title for d in self.docs.values()}
        for (sport, season, event), group in sorted(self.series.items()):
            years = [int(d.event["year"]) for d in group]
            held = SUMMER_YEARS if season == "Summer" else WINTER_YEARS
            for year in sorted(y for y in held if years[0] < y < years[-1] and y not in years):
                if f"{sport} at the {year} {season} Olympics – {event}" in titles:
                    continue
                before = max((d for d in group if int(d.event["year"]) < year), key=lambda d: int(d.event["year"]))
                after = min((d for d in group if int(d.event["year"]) > year), key=lambda d: int(d.event["year"]))
                gaps.append({**self.attrs(before), "id": f"{before.id}|{year}", "year": year, "season": season,
                             "series_sport": sport, "series_event": event, "docs": [before, after]})
        return gaps

    def not_in_corpus_trap(self, n: int) -> list[dict]:
        rng = self.rng("not_in_corpus_trap")
        counts = {kind: n // len(TRAP_KINDS) + (1 if i < n % len(TRAP_KINDS) else 0)
                  for i, kind in enumerate(TRAP_KINDS)}
        bundles = []
        small = lambda d: 250 <= d.approx_tokens <= BUNDLE_TOKEN_BUDGET // 2  # noqa: E731
        # Edition gaps are the scarcest kind, so they choose their primary documents first.
        gaps = [g for g in self.edition_gaps() if all(small(d) for d in g["docs"]) and self.primary_ok(g["docs"][0])]
        for p in pick_diverse(rng, gaps, counts["edition_absent"], ("sport", "decade")):
            if not self.primary_ok(p["docs"][0]):
                continue
            brief = TRAP_BRIEFS["edition_absent"].format(season=p["season"], year=p["year"])
            meta = {"series_sport": p["series_sport"], "series_event": p["series_event"], "season": p["season"],
                    "absent_year": p["year"]}
            bundles.append(self.make("not_in_corpus_trap", p["docs"], brief, trap_kind="edition_absent", meta=meta))
        entity = [self.attrs(d) for d in self.pool(self.people + self.films + self.events) if small(d)]
        for p in pick_diverse(rng, entity, counts["entity_fact_absent"], ("kind", "sport", "decade")):
            bundles.append(self.make("not_in_corpus_trap", [self.docs[p["id"]]],
                                     TRAP_BRIEFS["entity_fact_absent"], trap_kind="entity_fact_absent"))
        attribute = []
        for d in self.pool(self.films + self.events):
            if not small(d):
                continue
            box = d.box("film") or d.box("olympic event") or {}
            if d.box("film"):
                absent = [f for f in ("budget", "gross") if f not in box]
                hint = "for example its budget or box-office gross" if absent else ""
            else:
                absent = [f for f in ("venue", "win_value") if f not in box]
                hint = "for example the venue or the winning time or mark" if absent else ""
            if absent:
                attribute.append({**self.attrs(d), "absent": absent, "hint": hint})
        for p in pick_diverse(rng, attribute, counts["plausible_absent_attribute"], ("kind", "sport", "decade")):
            brief = TRAP_BRIEFS["plausible_absent_attribute"].format(hint=p["hint"])
            bundles.append(self.make("not_in_corpus_trap", [self.docs[p["id"]]], brief,
                                     trap_kind="plausible_absent_attribute",
                                     meta={"absent_infobox_fields": p["absent"]}))
        return bundles

    def indirect_evidence(self, n: int) -> list[dict]:
        rng = self.rng("indirect_evidence")
        subjects = [d for d in self.pool(self.people + self.films) if d.approx_tokens <= BUNDLE_TOKEN_BUDGET // 2]
        mentions: dict[str, list[Doc]] = defaultdict(list)
        pattern_cache = {d.id: re.compile(r"(?<!\w)" + re.escape(d.title) + r"(?!\w)") for d in subjects
                         if len(d.title.split()) >= 2}
        others = [d for d in self.docs.values() if not d.synthetic and d.approx_tokens <= BUNDLE_TOKEN_BUDGET // 2]
        for d in subjects:
            pattern = pattern_cache.get(d.id)
            if pattern is None:
                continue
            for other in others:
                if other.id != d.id and d.title in other.text and pattern.search(other.body):
                    mentions[d.id].append(other)
        candidates = []
        for subject_id, docs in sorted(mentions.items()):
            for other in sorted(docs, key=lambda d: d.id)[:3]:
                if self.docs[subject_id].approx_tokens + other.approx_tokens <= BUNDLE_TOKEN_BUDGET:
                    candidates.append({**self.attrs(self.docs[subject_id]), "id": f"{subject_id}|{other.id}",
                                       "subject": subject_id, "other": other.id,
                                       "other_kind": self.attrs(other)["kind"]})
        bundles = []
        for p in pick_diverse(rng, candidates, n, ("kind", "other_kind", "subject")):
            subject = self.docs[p["subject"]]
            if not self.primary_ok(subject):
                continue
            bundles.append(self.make("indirect_evidence", [subject, self.docs[p["other"]]],
                                     STYLE_BRIEFS["indirect_evidence"], meta={"subject": subject.title}))
        return bundles

    def la28_sources(self, n: int) -> list[dict]:
        # Every scenario gets a bundle when there are more scenarios than `n`: they are small (under 1k
        # tokens each) and each tests a different source-weighing rule.
        n = max(n, len(self.la28_scenarios))
        rng = self.rng("la28_sources")
        scenarios = [s for s in self.la28_scenarios if all(i in self.docs for i in s["events"] + s["records"])]
        order = sorted(scenarios, key=lambda s: s["name"])
        rng.shuffle(order)
        chosen: list[dict] = []
        covered: set[str] = set()
        # Greedy: first cover every scenario kind, then fill in shuffled order.
        while len(chosen) < n and len(chosen) < len(order):
            best = max((s for s in order if s not in chosen), key=lambda s: len(set(s["kinds"]) - covered))
            if not set(best["kinds"]) - covered:
                best = next(s for s in order if s not in chosen)
            chosen.append(best)
            covered.update(best["kinds"])
        bundles = []
        for scenario in chosen:
            docs = [self.docs[i] for i in scenario["events"] + scenario["records"]]
            bundles.append(self.make("la28_sources", docs, STYLE_BRIEFS["la28_sources"], primary_counts=False,
                                     meta={"scenario": scenario["name"], "kinds": scenario["kinds"]}))
        return bundles

    def revised_results(self, n: int) -> list[dict]:
        rng = self.rng("revised_results")
        candidates = [self.attrs(d) for d in self.pool(self.events) if REVISION.search(d.body)]
        picks = pick_diverse(rng, candidates, n, ("sport", "decade"))
        return [self.make("revised_results", [self.docs[p["id"]]], STYLE_BRIEFS["revised_results"],
                          keywords=REVISION) for p in picks]

    def select(self, needs: dict[str, int]) -> list[dict]:
        builders: dict[str, Callable[[int], list[dict]]] = {
            "short_factual": self.short_factual, "complete_list": self.complete_list,
            "count_compare": self.count_compare, "trend_across_games": self.trend_across_games,
            "athlete_career": self.athlete_career, "why_article_text": self.why_article_text,
            "films": self.films_style, "officeholders": self.officeholders_style, "partial": self.partial,
            "not_in_corpus_trap": self.not_in_corpus_trap, "indirect_evidence": self.indirect_evidence,
            "la28_sources": self.la28_sources, "revised_results": self.revised_results,
        }
        bundles = []
        for style, needed in needs.items():
            made = builders[style](bundle_count(needed)) if needed > 0 else []
            for index, bundle in enumerate(made, 1):
                bundle["bundle_id"] = f"{style}-{index:02d}"
            bundles.extend(made)
        return bundles


def select_bundles(docs: dict[str, Doc], excluded: set[str], seed: int,
                   needs: dict[str, int] | None = None, la28_scenarios: tuple[dict, ...] = LA28_SCENARIOS) -> list[dict]:
    return Selector(docs, excluded, seed, la28_scenarios).select(needs or NEEDS)


def instruction_tokens() -> int:
    return math.ceil((len(AUTHOR_INSTRUCTIONS) + len(json.dumps(author_schema()))) / 4)


def print_bundle_summary(bundles: list[dict], needs: dict[str, int]) -> None:
    overhead = instruction_tokens()
    print(f"{'style':<22}{'needed':>7}{'bundles':>8}{'doc tokens':>12}{'max':>7}")
    total = 0
    for style, needed in needs.items():
        rows = [b for b in bundles if b["style"] == style]
        tokens = sum(b["approx_tokens"] for b in rows)
        total += tokens
        print(f"{style:<22}{needed:>7}{len(rows):>8}{tokens:>12}{max((b['approx_tokens'] for b in rows), default=0):>7}")
    input_tokens = total + overhead * len(bundles)
    print(f"total: {len(bundles)} bundles, about {total} document tokens; with instructions and schema "
          f"(about {overhead} per call) about {input_tokens} input tokens for one author pass.")


# ---------------------------------------------------------------------------------------------
# Author.

def author_messages(bundle: dict) -> tuple[str, dict]:
    """Instructions and data for one bundle. Only bundle documents and the brief are sent."""
    data = {"style": bundle["style"], "task": bundle["brief"],
            "documents": [{"doc_id": d["doc_id"], "title": d["title"], "text": d["text"]}
                          for d in bundle["documents"]]}
    return AUTHOR_INSTRUCTIONS, data


def check_authored(value: dict) -> dict:
    questions = value.get("questions")
    if not isinstance(questions, list) or not 1 <= len(questions) <= 2:
        raise InvalidDecision("Return 1 or 2 questions.")
    if any(not q["question"].strip() for q in questions):
        raise InvalidDecision("Every question must be nonempty.")
    return value


def author_bundle(client, bundle: dict) -> list[dict]:
    instructions, data = author_messages(bundle)
    value = client.ask("submit_questions", instructions, data, author_schema(), check_authored,
                       max_tokens=AUTHOR_MAX_TOKENS)
    rows = []
    for index, q in enumerate(value["questions"]):
        rows.append({"bundle_id": bundle["bundle_id"], "style": bundle["style"], "trap_kind": bundle.get("trap_kind"),
                     "candidate_index": index, "bundle_doc_ids": bundle["doc_ids"],
                     "bundle_meta": bundle.get("meta") or {}, **q})
    return rows


def author_settings():
    from evaluation.judge_settings import EFFORTS, _env, judge_model_settings
    effort = (_env().get(AUTHOR_EFFORT_ENV) or "medium").strip().lower()
    if effort not in EFFORTS:
        raise SystemExit(f"{AUTHOR_EFFORT_ENV} must be one of: {', '.join(EFFORTS)}.")
    return dataclasses.replace(judge_model_settings(), reasoning_effort=effort)


def run_author(bundles: list[dict], out: Path, client, *, limit: int | None = None, resume: bool = False,
               workers: int = MAX_WORKERS, usage_path: Path | None = None, failures_path: Path | None = None) -> dict:
    from evaluation.judge_settings import estimate_cost
    done = {row["bundle_id"] for row in read_jsonl(out)} if resume else set()
    if not resume and out.exists():
        out.unlink()
    todo = [b for b in bundles if b["bundle_id"] not in done]
    if limit is not None:
        todo = todo[:limit]
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    failures: list[dict] = []
    written = 0

    def work(bundle: dict) -> list[dict]:
        return author_bundle(client, bundle)

    with ThreadPoolExecutor(max_workers=max(1, min(MAX_WORKERS, workers))) as pool:
        futures = {pool.submit(work, b): b for b in todo}
        for future in as_completed(futures):
            bundle = futures[future]
            try:
                rows = future.result()
            except Exception as exc:  # logged and skipped, never fatal
                failure = {"bundle_id": bundle["bundle_id"], "error": f"{type(exc).__name__}: {exc}"}
                failures.append(failure)
                print(f"author failed for {bundle['bundle_id']}: {failure['error']}", file=sys.stderr)
                continue
            with lock, out.open("a", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += len(rows)
            print(f"{bundle['bundle_id']}: {len(rows)} candidate(s)")
    usage = dict(getattr(client, "usage", {}) or {})
    model = getattr(client, "model_name", "")
    summary = {"model": model, "reasoning_effort": getattr(getattr(client, "settings", None), "reasoning_effort", None),
               "bundles_attempted": len(todo), "bundles_failed": len(failures), "candidates_written": written,
               "usage": usage, "estimated_cost_usd": None}
    cost = estimate_cost(model, usage)
    summary["estimated_cost_usd"] = None if cost is None else round(cost, 4)
    if usage_path is not None:
        previous = json.loads(usage_path.read_text(encoding="utf-8")) if resume and usage_path.is_file() else {}
        runs = [*previous.get("runs", []), summary]
        totals = {key: sum((r.get("usage") or {}).get(key, 0) for r in runs)
                  for key in ("calls", "prompt_tokens", "completion_tokens", "cached_tokens")}
        total_cost = estimate_cost(model, totals)
        usage_path.parent.mkdir(parents=True, exist_ok=True)
        usage_path.write_text(json.dumps({"model": model, "totals": totals,
                                          "estimated_cost_usd": None if total_cost is None else round(total_cost, 4),
                                          "runs": runs}, indent=2) + "\n", encoding="utf-8")
    if failures_path is not None and failures:
        with failures_path.open("a", encoding="utf-8") as handle:
            for failure in failures:
                handle.write(json.dumps(failure, ensure_ascii=False) + "\n")
    return summary


# ---------------------------------------------------------------------------------------------
# Verify.

TYPOGRAPHY = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'", "`": "'", "\u00b4": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u2033": '"', "\u00ab": '"', "\u00bb": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-",
    "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u2007": " ",
})


def normalize_text(value: str) -> str:
    """Casefold and fold whitespace, quotes and dashes, so quotes can be matched against doc text."""
    value = unicodedata.normalize("NFKC", value).translate(TYPOGRAPHY)
    value = re.sub(r"\s*-\s*", "-", value)  # "1–2" and "1 – 2" match
    return " ".join(value.casefold().split())


def quote_in_text(quote: str, doc_text: str) -> bool:
    needle = normalize_text(quote)
    return bool(needle) and needle in normalize_text(doc_text)


def words(value: str) -> list[str]:
    return value.casefold().split()


def plain_words(value: str) -> list[str]:
    return re.findall(r"\w+", normalize_text(value))


def spans(tokens: list[str], size: int = SPAN_WORDS) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}


class OverlapIndex:
    """Exact and shared 6-word-span checks against reference questions (public and existing dev)."""

    def __init__(self, questions: Iterable[str]):
        self.exact: set[str] = set()
        self.spans: set[tuple[str, ...]] = set()
        for question in questions:
            self.exact.add(" ".join(words(question)))
            self.exact.add(" ".join(plain_words(question)))
            self.spans |= spans(words(question)) | spans(plain_words(question))

    def reasons(self, question: str) -> list[str]:
        if " ".join(words(question)) in self.exact or " ".join(plain_words(question)) in self.exact:
            return ["overlap_exact"]
        if (spans(words(question)) | spans(plain_words(question))) & self.spans:
            return ["overlap_span"]
        return []


def jaccard(a: str, b: str) -> float:
    left, right = set(plain_words(a)), set(plain_words(b))
    return len(left & right) / len(left | right) if left | right else 1.0


DOC_ID_MENTION = re.compile(r"\b(SYN-LA28-\w+|Q\d{3,})\b|\bdoc(?:ument)?[ _]ids?\b", re.I)


def check_candidate(row: dict, docs: dict[str, Doc], overlap: OverlapIndex) -> list[str]:
    reasons: list[str] = []
    question = row.get("question") if isinstance(row.get("question"), str) else ""
    status = row.get("expected_status")
    facts = row.get("expected_facts") if isinstance(row.get("expected_facts"), list) else []
    evidence = row.get("evidence") if isinstance(row.get("evidence"), list) else []
    gold = row.get("gold_doc_ids") if isinstance(row.get("gold_doc_ids"), list) else []
    bundle_docs = set(row.get("bundle_doc_ids") or [])
    style = row.get("style")
    if not question.strip():
        reasons.append("empty_question")
    if len(question) > MAX_QUESTION_CHARS:
        reasons.append("question_too_long")
    if DOC_ID_MENTION.search(question):
        reasons.append("mentions_doc_id")
    if status not in STATUSES:
        reasons.append("bad_status")
    if style == "not_in_corpus_trap" and status != "not_in_corpus":
        reasons.append("status_mismatch")
    if style == "partial" and status != "partial":
        reasons.append("status_mismatch")
    if status in ("answered", "partial") and not facts:
        reasons.append("no_facts")
    if any(not isinstance(f, str) or not f.strip() for f in facts):
        reasons.append("empty_fact")
    if any(d not in docs for d in gold):
        reasons.append("unknown_gold_doc")
    if any(d not in bundle_docs for d in gold):
        reasons.append("gold_not_in_bundle")
    if status != "not_in_corpus" and not gold:
        reasons.append("no_gold_docs")
    verified: dict[int, set[str]] = defaultdict(set)
    for item in evidence:
        doc_id, quote, index = item.get("doc_id"), item.get("quote") or "", item.get("fact_index")
        if doc_id not in docs:
            reasons.append("unknown_evidence_doc")
            continue
        if doc_id not in bundle_docs:
            reasons.append("evidence_not_in_bundle")
        if len(quote) > MAX_QUOTE_CHARS:
            reasons.append("quote_too_long")
        if type(index) is not int or not (index == -1 or 0 <= index < len(facts)):
            reasons.append("bad_fact_index")
            continue
        if not quote_in_text(quote, docs[doc_id].text):
            reasons.append("quote_not_found")
            continue
        verified[index].add(doc_id)
    if status != "not_in_corpus":
        if any(not verified.get(index) for index in range(len(facts))):
            reasons.append("fact_without_quote")
    elif not evidence:
        reasons.append("no_evidence")
    if style == "indirect_evidence" and status != "not_in_corpus" and bundle_docs:
        primary = (row.get("bundle_doc_ids") or [None])[0]
        if any(verified.get(i) == {primary} for i in range(len(facts))):
            reasons.append("evidence_only_in_primary")
    if row.get("trap_kind") == "edition_absent":
        reasons.extend(edition_reasons(question, row.get("bundle_meta") or {}, docs))
    reasons.extend(overlap.reasons(question))
    return sorted(set(reasons), key=reasons.index)


def edition_reasons(question: str, meta: dict, docs: dict[str, Doc]) -> list[str]:
    """Edition-absent traps: no corpus doc may exist for the series and the edition the question asks."""
    sport, event, season = meta.get("series_sport"), meta.get("series_event"), meta.get("season")
    if not (sport and event and season):
        return ["edition_meta_missing"]
    years = {int(y) for y in re.findall(r"\b(1[89]\d\d|20\d\d)\b", question)}
    if not years:
        return ["edition_year_missing"]
    titles = {normalize_text(d.title) for d in docs.values()}
    # The question may mention neighbouring editions; at least one asked year must have no article.
    absent = [y for y in years if normalize_text(f"{sport} at the {y} {season} Olympics – {event}") not in titles]
    return [] if absent else ["edition_present"]


def verify_candidates(candidates: list[dict], docs: dict[str, Doc], reference_questions: Iterable[str]) -> list[dict]:
    overlap = OverlapIndex(reference_questions)
    kept: list[str] = []
    out = []
    for row in candidates:
        reasons = check_candidate(row, docs, overlap)
        question = row.get("question") or ""
        if not reasons:
            if any(jaccard(question, other) >= NEAR_DUPLICATE_JACCARD for other in kept):
                reasons = ["near_duplicate"]
            else:
                kept.append(question)
        out.append({**row, "verify_status": "rejected" if reasons else "ok", "reasons": reasons})
    return out


def verify_report(rows: list[dict], docs: dict[str, Doc]) -> str:
    lines = ["# Dev v2 candidate verification", ""]
    styles = list(NEEDS) + sorted({r.get("style") for r in rows} - set(NEEDS) - {None})
    lines += ["| style | candidates | ok | rejected | needed |", "|---|---:|---:|---:|---:|"]
    for style in styles:
        group = [r for r in rows if r.get("style") == style]
        ok = sum(r["verify_status"] == "ok" for r in group)
        lines.append(f"| {style} | {len(group)} | {ok} | {len(group) - ok} | {NEEDS.get(style, '')} |")
    total_ok = sum(r["verify_status"] == "ok" for r in rows)
    lines.append(f"| **total** | {len(rows)} | {total_ok} | {len(rows) - total_ok} | {sum(NEEDS.values())} |")
    reasons = Counter(reason for r in rows for reason in r["reasons"])
    lines += ["", "## Rejection reasons", "", "| reason | count |", "|---|---:|"]
    lines += [f"| {reason} | {count} |" for reason, count in reasons.most_common()] or ["| none | 0 |"]
    lines += ["", "## Rejected", ""]
    for r in rows:
        if r["verify_status"] == "rejected":
            lines.append(f"- `{r.get('bundle_id')}#{r.get('candidate_index')}` {', '.join(r['reasons'])}: "
                         f"{(r.get('question') or '').strip()}")
    lines += ["", "## Accepted candidates", ""]
    for style in styles:
        group = [r for r in rows if r.get("style") == style and r["verify_status"] == "ok"]
        if not group:
            continue
        lines += [f"### {style}", ""]
        for r in group:
            kind = f" ({r['trap_kind']})" if r.get("trap_kind") else ""
            lines.append(f"**`{r['bundle_id']}#{r['candidate_index']}`**{kind} — {r['expected_status']}")
            lines.append("")
            lines.append(f"Q: {r['question'].strip()}")
            lines.append("")
            for index, fact in enumerate(r.get("expected_facts") or []):
                lines.append(f"{index}. {fact}")
            if r.get("note"):
                lines += ["", f"Note: {r['note']}"]
            lines.append("")
            for item in r.get("evidence") or []:
                title = docs[item["doc_id"]].title if item["doc_id"] in docs else item["doc_id"]
                quote = " ".join(item["quote"].split())
                lines.append(f"> [{item['fact_index']}] *{title}* (`{item['doc_id']}`): \"{quote}\"")
                lines.append(">")
            if lines[-1] == ">":
                lines.pop()
            lines += ["", "---", ""]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# Finalize.

def allocate(counts: dict[str, int], total: int, minimum: int) -> dict[str, int]:
    """Stratified allocation: at least `minimum` per stratum where possible, the rest proportional
    (largest remainder; ties broken by the order of `counts`)."""
    available = sum(counts.values())
    total = min(total, available)
    if not available:
        return {key: 0 for key in counts}
    base = {key: min(minimum, n) for key, n in counts.items()}
    if sum(base.values()) > total:  # not enough room for the minimum everywhere: largest strata first
        base = {key: 0 for key in counts}
        for key in sorted(counts, key=lambda k: (-counts[k], list(counts).index(k))):
            if sum(base.values()) < total and counts[key]:
                base[key] = 1
        return base
    ideal = {key: total * n / available for key, n in counts.items()}
    alloc = {key: max(base[key], min(counts[key], math.floor(ideal[key]))) for key in counts}
    order = list(counts)
    while sum(alloc.values()) < total:
        key = max((k for k in order if alloc[k] < counts[k]), key=lambda k: (ideal[k] - alloc[k], -order.index(k)))
        alloc[key] += 1
    while sum(alloc.values()) > total:
        key = max((k for k in order if alloc[k] > base[k]), key=lambda k: (alloc[k] - ideal[k], order.index(k)))
        alloc[key] -= 1
    return alloc


def parse_needs(value: str | None) -> dict[str, int]:
    needs = dict(NEEDS)
    if not value:
        return needs
    if value.strip().isdigit():
        return {style: int(value) for style in needs}
    for part in value.split(","):
        style, _, count = part.partition("=")
        style = style.strip()
        if style not in needs or not count.strip().isdigit():
            raise SystemExit(f"--needs: expected style=N with a known style, got {part!r}")
        needs[style] = int(count)
    return needs


def choose_per_style(ok_rows: list[dict], needs: dict[str, int], seed: int) -> dict[str, list[dict]]:
    """Deterministic choice: bundles in seeded order, one question per bundle first, then second ones."""
    chosen: dict[str, list[dict]] = {}
    for style, needed in needs.items():
        rows = sorted((r for r in ok_rows if r.get("style") == style),
                      key=lambda r: (r["bundle_id"], r.get("candidate_index", 0)))
        bundles = sorted({r["bundle_id"] for r in rows})
        random.Random(f"{seed}:choose:{style}").shuffle(bundles)
        rank = {b: i for i, b in enumerate(bundles)}
        by_round: dict[str, int] = Counter()
        ordered = []
        for r in sorted(rows, key=lambda r: (r.get("candidate_index", 0), rank[r["bundle_id"]])):
            ordered.append((by_round[r["bundle_id"]], rank[r["bundle_id"]], r))
            by_round[r["bundle_id"]] += 1
        ordered.sort(key=lambda t: (t[0], t[1]))
        chosen[style] = [r for _, _, r in ordered[:needed]]
    return chosen


FINAL_KEYS = ("qid", "category", "question", "expected_status", "expected_facts", "gold_doc_ids", "evidence",
              "note", "source", "bundle_id", "split")


def finalize(verified: list[dict], existing: list[dict], needs: dict[str, int], seed: int,
             out_dir: Path, holdout_size: int = HOLDOUT_SIZE, quick_size: int = QUICK_SIZE) -> dict:
    ok_rows = [r for r in verified if r.get("verify_status") == "ok"]
    chosen = choose_per_style(ok_rows, needs, seed)
    new_rows: list[dict] = []
    for style in needs:
        for r in chosen[style]:
            new_rows.append({"qid": f"dev2-{len(new_rows) + 1:03d}", "category": style,
                             "question": r["question"].strip(), "expected_status": r["expected_status"],
                             "expected_facts": r["expected_facts"], "gold_doc_ids": r["gold_doc_ids"],
                             "evidence": [{"doc_id": e["doc_id"], "quote": e["quote"], "fact_index": e["fact_index"]}
                                          for e in r["evidence"]],
                             "note": r.get("note") or "", "source": SOURCE, "bundle_id": r["bundle_id"],
                             "split": "tune"})
    counts = {style: len(chosen[style]) for style in needs}
    holdout_alloc = allocate(counts, holdout_size, 2)
    for style in needs:
        rows = [r for r in new_rows if r["category"] == style]
        picks = sorted(rows, key=lambda r: r["qid"])
        random.Random(f"{seed}:holdout:{style}").shuffle(picks)
        for r in picks[:holdout_alloc[style]]:
            r["split"] = "holdout"
    old_rows = [{**row, "split": "tune", "source": "v3-dev"} for row in existing]
    new_rows = [{key: r[key] for key in FINAL_KEYS} for r in new_rows]
    all_rows = old_rows + new_rows
    tune = [r for r in all_rows if r["split"] == "tune"]
    holdout = [r for r in all_rows if r["split"] == "holdout"]
    categories = list(dict.fromkeys(r["category"] for r in tune))
    warnings = []
    size = quick_size
    if len(categories) > quick_size:
        size = len(categories)
        warnings.append(f"tune has {len(categories)} categories; dev_v2_quick has {size} questions so that "
                        f"every category is covered.")
    quick_alloc = allocate({c: sum(r["category"] == c for r in tune) for c in categories}, size, 1)
    quick_ids: set[str] = set()
    for category in categories:
        rows = sorted((r for r in tune if r["category"] == category), key=lambda r: r["qid"])
        random.Random(f"{seed}:quick:{category}").shuffle(rows)
        quick_ids.update(r["qid"] for r in rows[:quick_alloc[category]])
    quick = [r for r in tune if r["qid"] in quick_ids]
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {"dev_v2.jsonl": all_rows, "dev_v2_tune.jsonl": tune, "dev_v2_holdout.jsonl": holdout,
             "dev_v2_quick.jsonl": quick}
    for name, rows in files.items():
        write_jsonl(out_dir / name, rows)
    shortages = {style: needs[style] - counts[style] for style in needs if counts[style] < needs[style]}
    return {"per_style": {style: {"new": counts[style], "holdout": holdout_alloc[style],
                                  "tune": counts[style] - holdout_alloc[style]} for style in needs},
            "splits": {"all": len(all_rows), "tune": len(tune), "holdout": len(holdout), "quick": len(quick),
                       "new": len(new_rows), "existing": len(old_rows)},
            "shortages": shortages, "warnings": warnings}


# ---------------------------------------------------------------------------------------------
# CLI.

def excluded_primaries() -> set[str]:
    return gold_ids(read_jsonl(PUBLIC_QUESTIONS)) | gold_ids(read_jsonl(DEV_V1))


def reference_questions() -> list[str]:
    return [r["question"] for r in read_jsonl(PUBLIC_QUESTIONS) + read_jsonl(DEV_V1)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("select")
    p.add_argument("--seed", type=int, default=2028)
    p.add_argument("--out", type=Path, default=WORK / "bundles.jsonl")
    p.add_argument("--corpus", type=Path, default=CORPUS)
    p = sub.add_parser("author")
    p.add_argument("--bundles", type=Path, default=WORK / "bundles.jsonl")
    p.add_argument("--out", type=Path, default=WORK / "candidates.jsonl")
    p.add_argument("--limit", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--workers", type=int, default=MAX_WORKERS)
    p = sub.add_parser("verify")
    p.add_argument("--candidates", type=Path, default=WORK / "candidates.jsonl")
    p.add_argument("--out", type=Path, default=WORK / "verified.jsonl")
    p.add_argument("--report", type=Path, default=WORK / "verify_report.md")
    p.add_argument("--corpus", type=Path, default=CORPUS)
    p = sub.add_parser("finalize")
    p.add_argument("--verified", type=Path, default=WORK / "verified.jsonl")
    p.add_argument("--needs", help="N for every style, or style=N,... overrides (default: the plan's counts)")
    p.add_argument("--seed", type=int, default=2028)
    p.add_argument("--out-dir", type=Path, default=FIXTURES)
    args = parser.parse_args(argv)

    if args.command == "select":
        bundles = select_bundles(load_corpus(args.corpus), excluded_primaries(), args.seed)
        write_jsonl(args.out, bundles)
        print_bundle_summary(bundles, NEEDS)
        print(f"wrote {args.out}")
    elif args.command == "author":
        from round2.model import BuildModelClient
        bundles = read_jsonl(args.bundles)
        client = BuildModelClient(author_settings())
        summary = run_author(bundles, args.out, client, limit=args.limit, resume=args.resume, workers=args.workers,
                             usage_path=args.out.parent / "author_usage.json",
                             failures_path=args.out.parent / "author_failures.jsonl")
        print(json.dumps(summary, indent=2))
    elif args.command == "verify":
        docs = load_corpus(args.corpus)
        rows = verify_candidates(read_jsonl(args.candidates), docs, reference_questions())
        write_jsonl(args.out, rows)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(verify_report(rows, docs), encoding="utf-8")
        print(f"{sum(r['verify_status'] == 'ok' for r in rows)} ok of {len(rows)}; report {args.report}")
    elif args.command == "finalize":
        result = finalize(read_jsonl(args.verified), read_jsonl(DEV_V1), parse_needs(args.needs), args.seed,
                          args.out_dir)
        print(f"{'style':<22}{'new':>5}{'holdout':>9}{'tune':>6}")
        for style, c in result["per_style"].items():
            print(f"{style:<22}{c['new']:>5}{c['holdout']:>9}{c['tune']:>6}")
        print("splits: " + ", ".join(f"{k} {v}" for k, v in result["splits"].items()))
        for style, missing in result["shortages"].items():
            print(f"shortage: {style} needs {missing} more ok candidate(s)", file=sys.stderr)
        for warning in result["warnings"]:
            print(f"warning: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
