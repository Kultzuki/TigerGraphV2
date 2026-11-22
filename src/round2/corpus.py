"""Read corpus JSONL and retain the source offsets in its decoded text."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

BOX = re.compile(r"\[infobox ([^\]\r\n]+)\][ \t]*", re.IGNORECASE)
FIELD = re.compile(r"  ([^:\r\n]+):[ \t]?(.*)")
PARAGRAPH = re.compile(r"\r?\n[ \t]*\r?\n")
PASSAGE_LENGTH = 2000


def stable_id(*parts: str | int) -> str:
    data = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()[:32]


@dataclass(frozen=True)
class Passage:
    id: str
    start: int
    end: int
    section: str
    text: str


@dataclass(frozen=True)
class Field:
    id: str
    name: str
    value: str
    start: int
    end: int

    @property
    def key(self) -> str:
        return self.name.strip().casefold()


@dataclass(frozen=True)
class Infobox:
    template: str
    start: int
    fields: tuple[Field, ...]

    def get(self, *keys: str) -> Field | None:
        for key in keys:
            for field in self.fields:
                if field.key == key:
                    return field
        return None


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    url: str
    qid: str
    page_id: str
    synthetic: bool
    boxes: tuple[Infobox, ...]
    body_start: int

    def box(self, *templates: str) -> Infobox | None:
        return next((box for box in self.boxes if box.template in templates), None)

    def passages(self) -> tuple[Passage, ...]:
        breaks = [box.start for box in self.boxes] + [self.body_start]
        spans = [(a, b, "infobox") for a, b in zip(breaks, breaks[1:]) if b > a]
        start = self.body_start
        for paragraph in (*PARAGRAPH.finditer(self.text, pos=start), None):
            end = paragraph.end() if paragraph else len(self.text)
            while end - start > PASSAGE_LENGTH:
                limit = start + PASSAGE_LENGTH
                space = self.text.rfind(" ", start + PASSAGE_LENGTH // 2, limit)
                cut = space + 1 if space >= 0 else limit
                spans.append((start, cut, "body"))
                start = cut
            if end > start:
                spans.append((start, end, "body"))
            start = end
        packed: list[tuple[int, int, str]] = []
        for start, end, section in spans:
            if (section == "body" and packed and packed[-1][2] == "body"
                    and end - packed[-1][0] <= PASSAGE_LENGTH):
                packed[-1] = (packed[-1][0], end, section)
            else:
                packed.append((start, end, section))
        return tuple(Passage(stable_id(self.id, a, b), a, b, section, self.text[a:b])
                     for a, b, section in packed)


def parse_infoboxes(doc_id: str, text: str) -> tuple[tuple[Infobox, ...], int]:
    boxes = []
    start = 0
    lines = iter(text.splitlines(keepends=True))
    line = next(lines, "")
    while header := BOX.fullmatch(line.rstrip("\r\n")):
        box_start = start
        start += len(line)
        fields = []
        line = next(lines, "")
        while match := FIELD.fullmatch(line.rstrip("\r\n")):
            value_start, value_end = (start + offset for offset in match.span(2))
            fields.append(Field(stable_id(doc_id, value_start, value_end), match[1], match[2],
                                value_start, value_end))
            start += len(line)
            line = next(lines, "")
        boxes.append(Infobox(header[1].strip().casefold(), box_start, tuple(fields)))
    return tuple(boxes), start


def read_corpus(path: Path) -> tuple[list[Document], str]:
    checksum = hashlib.sha256()
    documents = []
    seen: set[str] = set()
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            checksum.update(line)
            try:
                row = json.loads(line)
            except (UnicodeError, json.JSONDecodeError):
                raise ValueError(f"{path}: invalid UTF-8 JSON on line {line_number}.") from None
            if (not isinstance(row, dict)
                    or not all(isinstance(row.get(key), str) and row[key].strip()
                               for key in ("doc_id", "title", "text"))):
                raise ValueError(f"{path}: line {line_number} needs nonempty doc_id, title and text.")
            doc_id, title, text = (row[key] for key in ("doc_id", "title", "text"))
            if doc_id in seen:
                raise ValueError(f"{path}: duplicate doc_id {doc_id!r} on line {line_number}.")
            seen.add(doc_id)
            boxes, body_start = parse_infoboxes(doc_id, text)
            documents.append(Document(doc_id, title, text, row.get("url") or "",
                                      row.get("wikidata_qid") or "", str(row.get("wikipedia_pageid") or ""),
                                      row.get("synthetic") is True, boxes, body_start))
    if not documents:
        raise ValueError(f"{path}: the corpus is empty.")
    return documents, checksum.hexdigest()


class Coverage:
    def __init__(self):
        self.counts: Counter = Counter()
        self.examples: dict[str, list[str]] = {}

    def note(self, category: str, doc: Document, detail: str = "") -> None:
        key = f"{category}/{detail}" if detail else category
        self.counts[key] += 1
        examples = self.examples.setdefault(key, [])
        if len(examples) < 5 and doc.id not in examples:
            examples.append(doc.id)

    def report(self) -> dict:
        return {key: {"occurrences": count, "examples": self.examples[key]}
                for key, count in sorted(self.counts.items())}
