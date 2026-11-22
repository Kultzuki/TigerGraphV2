"""Typed passage discovery, graph readback, and bitemporal claim tools."""

import json
from collections import defaultdict
from pathlib import Path

from pyTigerGraph import TigerGraphConnection

from .claim_build import CLAIM_QUERY, RELATIONS, claim_params
from .claim_resolution import cutoff, resolve_history
from .corpus import stable_id
from .graph import GraphError, installed_result
from .passages import INDEX_PATH, MAX_CANDIDATES, PASSAGES_QUERY, search_index
from .tool_results import DEFAULT_PAGE_SIZE, Coverage, Gap, ToolResult, pages, row_references, vertices
from .tools import _event_rows
from .trace import TraceRecorder
from .values import normalized

SUBJECTS = {"event": "Event", "person": "Person", "document": "Document"}
LINK_NAMES = {name: relation for relation, name in RELATIONS.items()}
CLAIM_EVENTS_QUERY = "round2_claim_events"


def _build(payload: dict) -> dict:
    markers = vertices(payload, "builds")
    if len(markers) != 1 or markers[0]["id"] != "corpus" or markers[0].get("verified") is not True:
        raise GraphError("No verified evidence build was found on this graph. Run ./build.sh with the corpus.")
    return markers[0]


def _passages(payload: dict, key: str) -> dict[str, dict]:
    result = {}
    for row in vertices(payload, key):
        id, doc_id, start, end, text = (row.get(key) for key in ("id", "doc_id", "start_offset", "end_offset", "text"))
        if (id in result or not isinstance(doc_id, str) or not isinstance(text, str)
                or type(start) is not int or type(end) is not int or not 0 <= start < end
                or end - start != len(text) or id != stable_id(doc_id, start, end)):
            raise GraphError("TigerGraph returned an invalid original passage span.")
        result[id] = row
    return result


def _claims(payload: dict) -> list[dict]:
    passages = _passages(payload, "passages")
    links = defaultdict(list)
    rows = vertices(payload, "rows")
    ids = {row["id"] for row in rows}
    if not isinstance(payload.get("links"), list):
        raise GraphError("TigerGraph returned invalid claim lineage.")
    for link in payload["links"]:
        if (not isinstance(link, dict) or link.get("claim_id") not in ids
                or link.get("relation") not in LINK_NAMES
                or not all(isinstance(link.get(key), str) for key in ("related_id", "related_doc_id"))):
            raise GraphError("TigerGraph returned invalid claim lineage.")
        links[link["claim_id"]].append({"relation": LINK_NAMES[link["relation"]],
                                        "related_id": link["related_id"], "doc_id": link["related_doc_id"]})
    for row in rows:
        id = row.pop("id")
        quote = row.pop("evidence_text")
        start, end = row.pop("start_offset"), row.pop("end_offset")
        passage = passages.get(row["passage_id"])
        if (not passage or passage["doc_id"] != row["doc_id"] or type(start) is not int or type(end) is not int
                or not passage["start_offset"] <= start < end <= passage["end_offset"]
                or passage["text"][start - passage["start_offset"]:end - passage["start_offset"]] != quote):
            raise GraphError(f"Claim {id} does not match its original passage.")
        try:
            value = json.loads(row.pop("value_json"))
        except (ValueError, TypeError):
            raise GraphError(f"Claim {id} has an invalid value encoding.") from None
        row.update({"claim_id": id, "value": value, "source_passage": passage["text"],
                    "source_start": passage["start_offset"],
                    "references": [{"doc_id": row["doc_id"], "passage_id": row["passage_id"],
                                    "start_offset": start, "end_offset": end, "text": quote}],
                    "links": sorted(links[id], key=lambda link: (link["relation"], link["doc_id"], link["related_id"]))})
    return rows


class EvidenceTools:
    def __init__(self, conn: TigerGraphConnection, trace: TraceRecorder, index_path: Path = INDEX_PATH):
        self.conn = conn
        self.trace = trace
        self.index_path = index_path
        self.index_checksum = None

    def verify_index(self) -> None:
        payload = installed_result(self.conn, self.trace, "round2_build_status", {})
        marker = _build({"builds": payload["rows"]})
        if self.index_checksum is not None and marker["corpus_sha256"] != self.index_checksum:
            raise GraphError("The passage index and TigerGraph were built from different corpora.")

    def _fetch(self, passage_ids: list[str], checksum: str | None = None) -> list[dict]:
        payload = installed_result(self.conn, self.trace, PASSAGES_QUERY, {"passage_ids": [(id,) for id in passage_ids]})
        marker = _build(payload)
        if checksum is not None and marker.get("corpus_sha256") != checksum:
            raise GraphError("The passage index and TigerGraph were built from different corpora.")
        originals = _passages(payload, "rows")
        docs = {row["id"]: row for row in vertices(payload, "documents")}
        if originals.keys() != set(passage_ids):
            raise GraphError("TigerGraph did not return every requested passage ID.")
        rows = []
        for id in passage_ids:
            passage = originals[id]
            doc = docs.get(passage["doc_id"])
            if not doc or not isinstance(doc.get("title"), str):
                raise GraphError(f"TigerGraph did not return the source document for passage {id}.")
            ref = {"passage_id": id, **{key: passage[key] for key in ("doc_id", "start_offset", "end_offset", "text")}}
            rows.append({"title": doc["title"], "document_kind": doc["kind"], "section": passage["section"],
                         **ref, "references": [ref]})
        return rows

    def search_passages(self, terms: str, *, doc_ids: tuple[str, ...] = (), match: str = "all",
                        limit: int = 12, rank: str = "bm25", document_kind: str = "") -> ToolResult:
        with self.trace.stage("search_passage_index"):
            checksum, candidates, matched = search_index(self.index_path, terms, doc_ids=doc_ids, match=match,
                                                         limit=limit, rank=rank, document_kind=document_kind)
        self.index_checksum = checksum
        rows = self._fetch([candidate.passage_id for candidate in candidates], checksum) if candidates else []
        if any(row["doc_id"] != candidate.doc_id for row, candidate in zip(rows, candidates, strict=True)):
            raise GraphError("The passage index and graph disagree about passage ownership.")
        if document_kind and any(row["document_kind"] != document_kind for row in rows):
            raise GraphError("The passage index and graph disagree about the type of a source document.")
        scope = {"terms": terms, "doc_ids": list(doc_ids), "match": match, "limit": limit, "rank": rank}
        if document_kind:
            scope["document_kind"] = document_kind
        return ToolResult(rows, Coverage(scope, "passage", matched, len(rows), len(rows),
                                         "Title and body text matched in SQLite FTS5. Original passages read from TigerGraph.",
                                         truncated=matched > len(rows)))

    def document_passages(self, doc_id: str) -> ToolResult:
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("Supply a document ID.")
        payload = installed_result(self.conn, self.trace, "round2_document_passages", {"source_doc": (doc_id,)})
        docs = vertices(payload, "documents")
        rows = []
        end = 0
        for id, p in sorted(_passages(payload, "rows").items(), key=lambda item: item[1]["start_offset"]):
            if len(docs) != 1 or docs[0]["id"] != doc_id or p["doc_id"] != doc_id or p["start_offset"] != end:
                raise GraphError("Invalid document passage sequence.")
            end = p["end_offset"]
            ref = {"passage_id": id, **{k: p[k] for k in ("doc_id", "start_offset", "end_offset", "text")}}
            rows.append({**ref, "document_kind": docs[0]["kind"], "title": docs[0]["title"],
                         "section": p["section"], "references": [ref]})
        if docs and end != docs[0]["character_count"]:
            raise GraphError("Incomplete document passages.")
        return ToolResult(rows, Coverage({"doc_id": doc_id}, "passage", len(rows), len(rows), len(rows),
                                         "All original passages in source order."))

    def passages_by_id(self, passage_ids: list[str]) -> ToolResult:
        if (not isinstance(passage_ids, list) or not 1 <= len(passage_ids) <= MAX_CANDIDATES
                or any(not isinstance(id, str) or not id.strip() for id in passage_ids)):
            raise ValueError(f"Provide a list of 1 to {MAX_CANDIDATES} passage IDs.")
        ids = list(dict.fromkeys(passage_ids))
        rows = self._fetch(ids)
        return ToolResult(rows, Coverage({"passage_ids": ids}, "passage", len(ids), len(rows), len(rows),
                                         "Original passages read from TigerGraph by stable ID."))

    def claim_events(self, doc_ids: list[str]) -> ToolResult:
        if (not isinstance(doc_ids, list) or not 1 <= len(doc_ids) <= MAX_CANDIDATES
                or any(not isinstance(id, str) or not id.strip() for id in doc_ids)):
            raise ValueError(f"Provide a list of 1 to {MAX_CANDIDATES} source document IDs.")
        ids = list(dict.fromkeys(doc_ids))
        payload = installed_result(self.conn, self.trace, CLAIM_EVENTS_QUERY, {"source_docs": [(id,) for id in ids]})
        rows = sorted(_event_rows(payload), key=lambda row: (row["year"], row["sport"], row["id"]))
        people = sorted(vertices(payload, "people"), key=lambda p: (p["name"], p["id"]))
        people_by_claim = defaultdict(set)
        for link in payload["person_links"]:
            people_by_claim[link["claim_id"]].add(link["subject_id"])
        people_by_event = defaultdict(set)
        sources_by_event = defaultdict(set)
        for link in payload["event_links"]:
            people_by_event[link["subject_id"]].update(people_by_claim[link["claim_id"]])
            sources_by_event[link["subject_id"]].add(link["doc_id"])
        for row in rows:
            row["person_ids"] = sorted(people_by_event[row["id"]])
            row["source_doc_ids"] = [id for id in ids if id in sources_by_event[row["id"]]]
        return ToolResult(rows, Coverage({"doc_ids": ids}, "event", len(rows), len(rows), len(rows),
                                         "Events linked in TigerGraph to claims from these sources."), {"people": people})

    def claim_history(self, subject_type: str, subject_id: str, *, predicate: str = "", qualifier: str | None = None,
                      known_by: str | None = None, page_size: int = DEFAULT_PAGE_SIZE, related_subjects: tuple = ()) -> ToolResult:
        if (not isinstance(subject_type, str) or subject_type.casefold() not in SUBJECTS
                or not isinstance(subject_id, str) or not subject_id.strip()):
            raise ValueError("Supply a subject_id and a subject_type of event, person, or document.")
        if not isinstance(predicate, str) or (qualifier is not None and not isinstance(qualifier, str)):
            raise ValueError("Claim predicate and qualifier must be text.")
        subject = SUBJECTS[subject_type.casefold()]
        predicate = normalized(predicate)
        qualifier = normalized(qualifier) if qualifier is not None else None
        at, when = cutoff("known_by", known_by) if known_by is not None else (None, -1)
        scope = {"subject_type": subject, "subject_id": subject_id, "predicate": predicate, "qualifier": qualifier,
                 "known_by": at}
        anchors = {(subject_id, subject)}
        for id, kind in related_subjects:
            if not isinstance(id, str) or not id or kind not in ("Event", "Person"):
                raise ValueError("Invalid related claim subject.")
            anchors.add((id, kind))
        if related_subjects:
            scope["related_subjects"] = sorted(anchors)
        params = claim_params(sorted(anchors), predicate, qualifier, when)
        if subject == "Event" and related_subjects:
            params["event_context"] = subject_id
        rows = []
        marker = None
        for payload in pages(self.conn, self.trace, CLAIM_QUERY, params, page_size=page_size):
            build = _build(payload)
            if marker is not None and marker != build:
                raise GraphError("The evidence build changed while reading claim history.")
            marker = build
            rows.extend(_claims(payload))
        return ToolResult(rows, Coverage(scope, "claim", len(rows), len(rows), len(rows),
                                         "All matching source claims in the installed TigerGraph history query."))

    def resolve_claim(self, subject_type: str, subject_id: str, predicate: str, *, qualifier: str = "",
                      mode: str = "current", at: str | None = None, page_size: int = DEFAULT_PAGE_SIZE, related_subjects: tuple = ()) -> ToolResult:
        if (not isinstance(subject_type, str) or subject_type.casefold() not in {"event", "person"}
                or not isinstance(predicate, str) or not predicate.strip() or not isinstance(qualifier, str)):
            raise ValueError("Resolve one event or person predicate with its qualifier.")
        timestamp, when = cutoff(mode, at)
        history = self.claim_history(subject_type, subject_id, predicate=predicate, qualifier=qualifier,
                                     known_by=timestamp if mode == "known_by" else None, page_size=page_size,
                                     related_subjects=related_subjects)
        with self.trace.stage("resolve_source_authority"):
            rows, resolution = resolve_history(history.rows, mode, when)
            scope = {**history.coverage.scope, "mode": mode, "at": timestamp}
            gaps = ()
            if resolution["state"] == "unresolved":
                limits = set(resolution["evidence_claim_ids"])
                references = row_references(row for row in rows if not limits or row["claim_id"] in limits)
                gaps = (Gap(subject_id, predicate, resolution["reason"], references),)
            coverage = Coverage(scope, "claim", history.coverage.matched, len(rows), len(rows),
                                "Source authority and applicability evaluated for the requested predicate and time.", gaps)
        return ToolResult(rows, coverage, {"resolution": resolution})
