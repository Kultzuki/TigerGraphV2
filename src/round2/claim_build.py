"""Cache and validate source-record extraction before publishing the graph layer."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import claim_extraction, source_records
from .corpus import Document, stable_id
from .dataset import Dataset
from .graph import GraphError
from .source_records import STATUSES, ExtractedClaim, LinkHint, Moment, SourceRecord, SubjectCatalog
from .tool_results import pages, vertices
from .values import normalized

CLAIM_QUERY = "round2_claim_history"
EVIDENCE_BUILD = "Round2EvidenceBuild"
EXTRACTION_SCHEMA = 1
RELATIONS = {"based_on": "EvidenceClaimBasedOn", "supersedes": "EvidenceClaimSupersedes"}


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def model_settings() -> dict:
    return {"model": "la28-source-grammar", "method": "deterministic", "revision": 1,
            "implementation_sha256": hashlib.sha256(Path(claim_extraction.__file__).read_bytes()
                                                     + Path(source_records.__file__).read_bytes()).hexdigest()}


def decode_claim(row: dict) -> ExtractedClaim:
    return ExtractedClaim(**{**row, "subjects": tuple(tuple(subject) for subject in row["subjects"]),
                             "links": tuple(LinkHint(**link) for link in row["links"]),
                             **{key: Moment(**row[key]) if row[key] is not None else None
                                for key in ("observed", "effective", "expires")}})


def validate_claims(record: SourceRecord, claims: list[ExtractedClaim], corpus: Dataset) -> dict[str, str]:
    passages = record.doc.passages()
    if not claims:
        raise ValueError(f"{record.doc.id}: source record yielded no claims.")
    claim_passages = {}
    for claim in claims:
        if (type(claim.start) is not int or type(claim.end) is not int
                or not record.body_start <= claim.start < claim.end <= len(record.doc.text)
                or record.doc.text[claim.start:claim.end] != claim.evidence):
            raise ValueError(f"{record.doc.id}: claim {claim.predicate} has an invalid evidence span.")
        # Non-medalists can be explicitly named in a verified result or provisional report.
        for kind, event_id in claim.subjects:
            if kind != "Event" or event_id not in corpus.vertices["Event"]:
                continue
            series_id = corpus.vertices["Event"][event_id]["series_id"]
            sport = corpus.vertices["EventSeries"][series_id]["sport"]
            for name in claim_extraction.named_claim_athletes(claim):
                key = normalized(name)
                person = stable_id("athlete", f"{sport}:True", key)
                if ("Person", person) in claim.subjects and person not in corpus.vertices["Person"]:
                    corpus.vertex("Person", person, name=name, name_key=key, kind="athlete")
        if not claim.subjects or any(kind not in {"Event", "Person"} or id not in corpus.vertices[kind]
                                     for kind, id in claim.subjects):
            raise ValueError(f"{record.doc.id}: claim {claim.predicate} has an invalid subject.")
        if (not claim.predicate or not isinstance(claim.qualifier, str) or claim.status not in STATUSES
                or (claim.value is None) != (claim.status == "unavailable")
                or any(hint.relation not in RELATIONS for hint in claim.links)
                or any(type(m.epoch) is not int or m.epoch <= 0 or not isinstance(m.iso, str)
                       for m in (claim.observed, claim.effective, claim.expires) if m is not None)
                or (claim.effective and claim.expires and claim.effective.epoch >= claim.expires.epoch)):
            raise ValueError(f"{record.doc.id}: claim {claim.predicate} has invalid claim metadata.")
        passage = next((p for p in passages if p.start <= claim.start < claim.end <= p.end), None)
        if passage is None:
            raise ValueError(f"{record.doc.id}: claim {claim.predicate} crosses passage boundaries.")
        id = stable_id("claim", record.doc.id, claim.predicate, claim.qualifier, claim.start, claim.end,
                       canonical(claim.value), claim.effective.iso if claim.effective else "",
                       claim.expires.iso if claim.expires else "")
        if id in claim_passages:
            raise ValueError(f"{record.doc.id}: duplicate extraction for {claim.predicate}.")
        claim_passages[id] = passage.id
    return claim_passages


def extract_cached(record: SourceRecord, catalog: SubjectCatalog, corpus: Dataset, directory: Path,
                   context: dict) -> tuple[list[ExtractedClaim], dict[str, str], bool]:
    source = record.doc
    key = digest({"source_sha256": digest((source.id, source.title, source.text)), **context})
    path = directory / f"{key}.json"
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached["key"] == key:
            claims = [decode_claim(row) for row in cached["claims"]]
            return claims, validate_claims(record, claims, corpus), True
    except (ValueError, KeyError, TypeError, FileNotFoundError):
        pass
    claims = claim_extraction.extract(record, catalog)
    passages = validate_claims(record, claims, corpus)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(canonical({"key": key, "claims": [asdict(claim) for claim in claims]}) + "\n")
    temporary.replace(path)
    return claims, passages, False


def build_claim_layer(documents: list[Document], corpus: Dataset, cache: Path,
                      graph_schema_sha256: str) -> tuple[Dataset, dict]:
    catalog = SubjectCatalog(documents)
    context = {"schema": EXTRACTION_SCHEMA, "graph_schema_sha256": graph_schema_sha256,
               "model_settings": model_settings(),
               "entity_catalog_sha256": digest([asdict(event) for event in sorted(catalog.events, key=lambda e: e.doc_id)])}
    layer = Dataset()
    cache.mkdir(parents=True, exist_ok=True)
    records = sorted((doc for doc in documents if corpus.vertices["Document"][doc.id]["kind"] == "source_record"),
                     key=lambda doc: doc.id)
    audit = {**context, "source_records": len(records), "cache_hits": 0, "cache_misses": 0, "sources": {}}
    edges_by_claim = {}
    by_scope = defaultdict(list)
    for document in records:
        record = SourceRecord(document)
        claims, passages, hit = extract_cached(record, catalog, corpus, cache, context)
        audit["cache_hits" if hit else "cache_misses"] += 1
        audit["sources"][document.id] = {"source": record.source_name, "source_type": record.source_type,
                                         "published_at": record.published.iso, "claims": []}
        for claim, (id, passage) in zip(claims, passages.items(), strict=True):
            start = claim.effective or claim.observed
            layer.vertex("EvidenceClaim", id, doc_id=document.id, passage_id=passage,
                         predicate_key=claim.predicate, qualifier=claim.qualifier, value_json=canonical(claim.value),
                         source_name=record.source_name, source_type=record.source_type, claim_status=claim.status,
                         published_at=record.published.iso, published_epoch=record.published.epoch,
                         observed_at=claim.observed.iso if claim.observed else "",
                         effective_from=claim.effective.iso if claim.effective else "",
                         effective_until=claim.expires.iso if claim.expires else "",
                         valid_from_epoch=start.epoch if start else -1,
                         valid_until_epoch=claim.expires.epoch if claim.expires else -1,
                         start_offset=claim.start, end_offset=claim.end, evidence_text=claim.evidence)
            layer.edge("DocumentHasEvidenceClaim", document.id, id)
            layer.edge("EvidenceClaimInPassage", id, passage)
            for kind, subject in claim.subjects:
                layer.edge(f"{kind}HasEvidenceClaim", subject, id)
                by_scope[kind, subject, record.source_type, claim.predicate, claim.qualifier].append(id)
            edges_by_claim[id] = claim.subjects, claim.links
            audit["sources"][document.id]["claims"].append({"claim_id": id, "subjects": claim.subjects,
                                                           **layer.vertices["EvidenceClaim"][id]})

    extracted = layer.vertices.get("EvidenceClaim", {})
    unmatched = []
    for id, (subjects, hints) in edges_by_claim.items():
        events = {subject for kind, subject in subjects if kind == "Event"}
        for hint in hints:
            targets = {other for kind, subject in subjects
                       for other in by_scope[kind, subject, hint.source_type, hint.predicate, hint.qualifier]
                       if extracted[other]["published_epoch"] < extracted[id]["published_epoch"]}
            if events:
                targets = {other for other in targets
                           if any(kind == "Event" and subject in events for kind, subject in edges_by_claim[other][0])
                           or not any(kind == "Event" for kind, _ in edges_by_claim[other][0])}
            if not targets:
                unmatched.append({"claim_id": id, "doc_id": extracted[id]["doc_id"], **asdict(hint)})
            for other in sorted(targets):
                layer.edge(RELATIONS[hint.relation], id, other)
    audit.update({"claims": len(extracted), "predicate_counts": dict(Counter(c["predicate_key"] for c in extracted.values())),
                  "edge_counts": {key: len(edges) for key, edges in layer.edges.items()},
                  "unmatched_lineage": unmatched, "dataset_sha256": layer.fingerprint()})
    return layer, audit


def claim_params(subjects: list[tuple[str, str]], predicate: str = "", qualifier: str | None = None,
                 known_cutoff: int = -1) -> dict:
    return {"subjects": subjects, "predicate_key": predicate, "qualifier_key": qualifier or "",
            "filter_qualifier": qualifier is not None, "known_cutoff": known_cutoff}


def verify_claim_readback(conn, trace, graph: Dataset) -> int:
    expected = graph.vertices.get("EvidenceClaim", {})
    documents = sorted({row["doc_id"] for row in expected.values()})
    seen: set[str] = set()
    for start in range(0, len(documents), 32):
        subjects = [(id, "Document") for id in documents[start:start + 32]]
        for payload in pages(conn, trace, CLAIM_QUERY, claim_params(subjects), page_size=128):
            sources = {row.pop("id"): row for row in vertices(payload, "passages")}
            for row in vertices(payload, "rows"):
                id = row.pop("id")
                if row != expected.get(id) or id in seen:
                    raise GraphError(f"Live claim attributes differ from the extracted claim {id}.")
                passage = sources.get(row["passage_id"])
                if passage != graph.vertices["Passage"][row["passage_id"]]:
                    raise GraphError(f"Live evidence passage differs from the corpus for claim {id}.")
                seen.add(id)
    if seen != expected.keys():
        raise GraphError("Live claim readback did not cover the extracted claims.")
    return len(seen)
