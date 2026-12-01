"""Cache, validate, link, and verify the Graphiti-style bi-temporal claim layer."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .claim_extractor import (
    LLMClaimExtractor,
    decode_extracted_claim,
    locate_exact_quote,
    validate_and_normalize_extraction,
)
from .claim_linker import LLMClaimLinker, build_claim_clusters
from .corpus import Document, stable_id
from .dataset import Dataset
from .graph import GraphError, installed_result
from .model import BuildModelClient, ModelSettings
from .source_records import (
    RELATION_EDGES,
    EntityCatalog,
    SourceRecord,
    parse_source_record,
)
from .tool_results import vertices

CLAIM_LEDGER_QUERY = "tg_claim_ledger"
EVIDENCE_BUILD = "Round2EvidenceBuild"
EXTRACTION_SCHEMA = 2


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def extract_document_cached(
    record: SourceRecord,
    extractor: Any,
    cache_dir: Path,
    graph_schema_sha256: str,
) -> tuple[dict[str, Any], bool]:
    """Extract atomic claims for one SourceRecord with atomic disk caching."""
    key = extractor.cache_key(record, graph_schema_sha256)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.json"
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("key") == key and isinstance(cached.get("extraction"), dict):
            ext = cached["extraction"]
            passages = record.doc.passages()
            if ext.get("source_class") and isinstance(ext.get("claims"), list) and ext["claims"]:
                for item in ext["claims"]:
                    start, end, quote, pid = locate_exact_quote(record, item["exact_quote"], passages)
                    if (start, end, quote, pid) != (item["start"], item["end"], item["exact_quote"], item["passage_id"]):
                        raise ValueError("Cached span mismatch")
                return ext, True
    except (ValueError, KeyError, TypeError, FileNotFoundError):
        pass

    extraction = extractor.extract(record)
    validated = validate_and_normalize_extraction(record, extraction)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache_dir, suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(canonical({"key": key, "doc_id": record.doc.id, "extraction": validated}) + "\n")
    tmp.replace(path)
    return validated, False


def build_claim_layer(
    documents: list[Document],
    corpus: Dataset,
    cache: Path,
    graph_schema_sha256: str,
    *,
    extractor: Any = None,
    linker: Any = None,
    max_workers: int = 4,
) -> tuple[Dataset, dict[str, Any]]:
    """Extract, span-verify, entity-link, and cross-claim-link all source_record documents."""
    if extractor is None or linker is None:
        client = BuildModelClient(ModelSettings.load())
        if extractor is None:
            extractor = LLMClaimExtractor(client)
        if linker is None:
            linker = LLMClaimLinker(client)

    catalog = EntityCatalog(corpus)
    records = [
        parse_source_record(doc)
        for doc in sorted(documents, key=lambda d: d.id)
        if corpus.vertices["Document"][doc.id]["kind"] == "source_record"
    ]

    extract_cache = cache / "extract"
    link_cache = cache / "links"
    extract_cache.mkdir(parents=True, exist_ok=True)
    link_cache.mkdir(parents=True, exist_ok=True)

    extracted_by_doc: dict[str, tuple[SourceRecord, dict[str, Any], bool]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            record.doc.id: pool.submit(extract_document_cached, record, extractor, extract_cache, graph_schema_sha256)
            for record in records
        }
        for record in records:
            payload, hit = futures[record.doc.id].result()
            extracted_by_doc[record.doc.id] = (record, payload, hit)

    layer = Dataset()
    subjects_by_claim: dict[str, tuple[tuple[str, str], ...]] = {}
    audit_sources: dict[str, Any] = {}
    cache_hits = cache_misses = 0

    for record in records:
        _, payload, hit = extracted_by_doc[record.doc.id]
        if hit:
            cache_hits += 1
        else:
            cache_misses += 1

        source_class = payload["source_class"]
        domain = payload.get("document_domain", "")
        doc_claims_audit: list[dict[str, Any]] = []

        for item in payload["claims"]:
            decoded = decode_extracted_claim(item)
            subjects = catalog.link_claim(record, domain, decoded, corpus)
            start_moment = decoded.effective or decoded.observed
            claim_id = stable_id(
                "claim",
                record.doc.id,
                decoded.topic_key,
                decoded.population_scope,
                decoded.start,
                decoded.end,
                decoded.value_text,
                decoded.effective.iso if decoded.effective else "",
                decoded.expires.iso if decoded.expires else "",
            )
            if claim_id in layer.vertices.get("EvidenceClaim", {}):
                continue

            attrs = {
                "doc_id": record.doc.id,
                "passage_id": item["passage_id"],
                "topic_key": decoded.topic_key,
                "claim_summary": decoded.claim_summary,
                "population_scope": decoded.population_scope,
                "value_text": decoded.value_text,
                "entity_names_json": canonical([asdict(m) for m in decoded.entity_mentions]),
                "source_name": record.source_name,
                "source_class": source_class,
                "modality": decoded.modality,
                "published_at": record.published.iso,
                "published_epoch": record.published.epoch,
                "observed_at": decoded.observed.iso if decoded.observed else "",
                "effective_from": decoded.effective.iso if decoded.effective else "",
                "effective_until": decoded.expires.iso if decoded.expires else "",
                "valid_from_epoch": start_moment.epoch if start_moment else -1,
                "valid_until_epoch": decoded.expires.epoch if decoded.expires else -1,
                "start_offset": decoded.start,
                "end_offset": decoded.end,
                "exact_quote": decoded.exact_quote,
            }
            layer.vertex("EvidenceClaim", claim_id, **attrs)
            layer.edge("DocumentHasEvidenceClaim", record.doc.id, claim_id)
            layer.edge("EvidenceClaimInPassage", claim_id, item["passage_id"])
            for kind, sid in subjects:
                layer.edge(f"{kind}HasEvidenceClaim", sid, claim_id)
            subjects_by_claim[claim_id] = subjects
            doc_claims_audit.append({"claim_id": claim_id, "subjects": list(subjects), **attrs})

        audit_sources[record.doc.id] = {
            "source_name": record.source_name,
            "source_class": source_class,
            "document_domain": domain,
            "published_at": record.published.iso,
            "claims": doc_claims_audit,
        }

    doc_titles = {record.doc.id: record.doc.title for record in records}
    claims_with_ids = {
        cid: {"id": cid, "doc_title": doc_titles.get(attrs["doc_id"], ""), **attrs}
        for cid, attrs in layer.vertices.get("EvidenceClaim", {}).items()
    }
    clusters = build_claim_clusters(claims_with_ids, subjects_by_claim)
    linked_edges, rejected_links, link_hits, link_misses = linker.link_all(
        clusters, claims_with_ids, link_cache, max_workers=max_workers
    )
    for edge in linked_edges:
        edge_type = RELATION_EDGES[edge["relation"]]
        layer.edge(edge_type, edge["source_id"], edge["target_id"])

    extracted_vertices = layer.vertices.get("EvidenceClaim", {})
    audit = {
        "schema": EXTRACTION_SCHEMA,
        "graph_schema_sha256": graph_schema_sha256,
        "extractor": extractor.model_info(),
        "linker": linker.model_info(),
        "source_records": len(records),
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "claims": len(extracted_vertices),
        "link_clusters": len(clusters),
        "link_cache_hits": link_hits,
        "link_cache_misses": link_misses,
        "source_class_counts": dict(Counter(c["source_class"] for c in extracted_vertices.values())),
        "modality_counts": dict(Counter(c["modality"] for c in extracted_vertices.values())),
        "edge_counts": {k: len(v) for k, v in sorted(layer.edges.items())},
        "rejected_links": rejected_links,
        "links": linked_edges,
        "sources": audit_sources,
        "dataset_sha256": layer.fingerprint(),
    }
    return layer, audit


def ledger_params(
    seeds: list[tuple[str, str]],
    *,
    topic_filter: str = "",
    known_cutoff: int = -1,
    expand_cluster: bool = True,
) -> dict[str, Any]:
    return {
        "seeds": seeds,
        "topic_filter": topic_filter,
        "known_cutoff": known_cutoff,
        "expand_cluster": expand_cluster,
    }


def verify_claim_readback(conn, trace, graph: Dataset) -> int:
    """Read back every EvidenceClaim from TigerGraph and verify 100% exact attribute & span match."""
    expected = graph.vertices.get("EvidenceClaim", {})
    documents = sorted({row["doc_id"] for row in expected.values()})
    seen: set[str] = set()
    for start in range(0, len(documents), 32):
        seeds = [(doc_id, "Document") for doc_id in documents[start : start + 32]]
        params = ledger_params(seeds, expand_cluster=False)
        payload = installed_result(conn, trace, CLAIM_LEDGER_QUERY, params)
        passages = {row.pop("id"): row for row in vertices(payload, "passages")}
        for row in vertices(payload, "rows"):
            cid = row.pop("id")
            if row != expected.get(cid) or cid in seen:
                raise GraphError(f"Live claim attributes differ from the extracted claim {cid}.")
            passage = passages.get(row["passage_id"])
            if passage != graph.vertices["Passage"][row["passage_id"]]:
                raise GraphError(f"Live evidence passage differs from the corpus for claim {cid}.")
            rel_start = row["start_offset"] - passage["start_offset"]
            rel_end = row["end_offset"] - passage["start_offset"]
            if passage["text"][rel_start:rel_end] != row["exact_quote"]:
                raise GraphError(f"Live exact_quote span mismatch for claim {cid}.")
            seen.add(cid)
    if seen != expected.keys():
        raise GraphError("Live claim readback did not cover all extracted claims.")
    return len(seen)
