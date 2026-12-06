"""Typed passage discovery, HippoRAG 2 PPR, Table Inspector, and Graphiti claim ledger tools."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from pyTigerGraph import TigerGraphConnection

from .claim_build import CLAIM_LEDGER_QUERY, ledger_params
from .claim_resolution import build_resolution_notes, cutoff, resolve_ledger
from .config import LocalModelSettings
from .corpus import stable_id
from .graph import GraphError, installed_result
from .hipporag_build import EVENT_SERIES_SEARCH_QUERY, HIPPO_PPR_QUERY, contextualized_passage_text
from .local_models import get_embedder, get_reranker
from .passages import INDEX_PATH, MAX_CANDIDATES, PASSAGES_QUERY, TERM, VALID_DOCUMENT_KINDS, search_index
from .source_records import EDGE_TO_RELATION
from .tables import inspect_tables_from_passages
from .tool_results import Coverage, ToolResult, vertices
from .tools import _event_rows
from .trace import TraceRecorder
from .values import normalized

CLAIM_EVENTS_QUERY = "round2_claim_events"
FILM_CREDITS_BATCH_QUERY = "round2_film_credits_batch"
_QUERY_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "between", "both", "by", "did", "do",
    "does", "each", "for", "from", "had", "has", "have", "he", "her", "his", "how", "in",
    "into", "is", "it", "its", "many", "more", "most", "much", "no", "not", "of", "on", "or",
    "same", "she", "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "to", "was", "were", "what", "when", "where", "which", "who", "whom", "why",
    "with", "would", "according", "corpus", "give", "list", "name",
})


def _hippo_build(payload: dict, expected_corpus_sha: str | None = None) -> dict:
    markers = vertices(payload, "hippo_builds")
    if len(markers) != 1 or markers[0]["id"] != "corpus" or markers[0].get("verified") is not True:
        raise GraphError("No verified HippoRAG build was found on this graph. Run ./build.sh with the corpus.")
    if expected_corpus_sha is not None and markers[0].get("corpus_sha256") != expected_corpus_sha:
        raise GraphError("The corpus build and HippoRAG build markers on TigerGraph do not match.")
    return markers[0]


def _lexical_query_terms(query: str) -> str:
    tokens = [tok for tok in TERM.findall(normalized(query)) if len(tok) >= 2 and tok not in _QUERY_STOPWORDS]
    deduped = list(dict.fromkeys(tokens))[:24]
    return " ".join(deduped)


def _build(payload: dict) -> dict:
    markers = vertices(payload, "builds")
    if len(markers) != 1 or markers[0]["id"] != "corpus" or markers[0].get("verified") is not True:
        raise GraphError("No verified evidence build was found on this graph. Run ./build.sh with the corpus.")
    return markers[0]


def _passages(payload: dict, key: str) -> dict[str, dict]:
    result = {}
    for row in vertices(payload, key):
        id, doc_id, start, end, text = (row.get(k) for k in ("id", "doc_id", "start_offset", "end_offset", "text"))
        if (id in result or not isinstance(doc_id, str) or not isinstance(text, str)
                or type(start) is not int or type(end) is not int or not 0 <= start < end
                or end - start != len(text) or id != stable_id(doc_id, start, end)):
            raise GraphError("TigerGraph returned an invalid original passage span.")
        result[id] = row
    return result


def _ledger_claims(payload: dict) -> list[dict]:
    passages = _passages(payload, "passages")
    rows = vertices(payload, "rows")
    ids = {row["id"] for row in rows}
    if not isinstance(payload.get("links"), list):
        raise GraphError("TigerGraph returned invalid claim lineage.")

    links = defaultdict(list)
    for link in payload["links"]:
        if (not isinstance(link, dict) or link.get("claim_id") not in ids
                or link.get("relation") not in EDGE_TO_RELATION
                or not all(isinstance(link.get(key), str) for key in ("related_id", "related_doc_id"))):
            raise GraphError("TigerGraph returned invalid claim lineage.")
        links[link["claim_id"]].append({
            "relation": EDGE_TO_RELATION[link["relation"]],
            "related_id": link["related_id"],
            "doc_id": link["related_doc_id"],
        })

    events_by_claim = defaultdict(set)
    for link in payload.get("event_links") or ():
        if isinstance(link, dict) and link.get("claim_id") in ids and isinstance(link.get("subject_id"), str):
            events_by_claim[link["claim_id"]].add(link["subject_id"])

    people_by_claim = defaultdict(set)
    for link in payload.get("person_links") or ():
        if isinstance(link, dict) and link.get("claim_id") in ids and isinstance(link.get("subject_id"), str):
            people_by_claim[link["claim_id"]].add(link["subject_id"])

    for row in rows:
        cid = row.pop("id")
        quote = row.pop("exact_quote")
        start, end = row.pop("start_offset"), row.pop("end_offset")
        passage = passages.get(row["passage_id"])
        if (not passage or passage["doc_id"] != row["doc_id"] or type(start) is not int or type(end) is not int
                or not passage["start_offset"] <= start < end <= passage["end_offset"]
                or passage["text"][start - passage["start_offset"]:end - passage["start_offset"]] != quote):
            raise GraphError(f"Claim {cid} does not match its original passage.")
        try:
            entities = json.loads(row.pop("entity_names_json", "[]"))
        except (ValueError, TypeError):
            raise GraphError(f"Claim {cid} has invalid entity_names_json encoding.") from None
        row.update({
            "claim_id": cid,
            "exact_quote": quote,
            "entities": entities,
            "source_passage": passage["text"],
            "source_start": passage["start_offset"],
            "event_ids": sorted(events_by_claim[cid]),
            "person_ids": sorted(people_by_claim[cid]),
            "references": [{
                "doc_id": row["doc_id"],
                "passage_id": row["passage_id"],
                "start_offset": start,
                "end_offset": end,
                "text": quote,
            }],
            "links": sorted(links[cid], key=lambda item: (item["relation"], item["doc_id"], item["related_id"])),
        })
    return rows


class EvidenceTools:
    def __init__(
        self,
        conn: TigerGraphConnection,
        trace: TraceRecorder,
        index_path: Path = INDEX_PATH,
        *,
        embedder: Any = None,
        reranker: Any = None,
        local_cfg: LocalModelSettings | None = None,
    ):
        self.conn = conn
        self.trace = trace
        self.index_path = index_path
        self.index_checksum = None
        self._embedder = embedder
        self._reranker = reranker
        self.local_cfg = local_cfg
        # (mode, at) of the question's time policy; linked claim ledgers resolve under it.
        self.time_policy: tuple[str, str] | None = None
        self.lexical_first: bool = False

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            self._embedder = get_embedder(self.local_cfg)
        return self._embedder

    def _get_reranker(self) -> Any:
        if self._reranker is None:
            self._reranker = get_reranker(self.local_cfg)
        return self._reranker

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
        payload = installed_result(self.conn, self.trace, "round2_document_passages", {"source_doc": (doc_id,)},
                                   missing_vertex_param="source_doc")
        if payload.get("missing_vertex_parameter"):
            raise ValueError(f"Document {doc_id} is absent from the loaded graph. Use a document ID from retrieval.")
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

    def get_claim_ledger(
        self,
        *,
        event_ids: tuple[str, ...] | list[str] = (),
        person_ids: tuple[str, ...] | list[str] = (),
        doc_ids: tuple[str, ...] | list[str] = (),
        topic: str = "",
        mode: str = "current",
        at: str | None = None,
        expand_cluster: bool = True,
    ) -> ToolResult:
        """Retrieve and bi-temporally resolve the full Graphiti claim dossier for any event, person, or document."""
        seeds: list[tuple[str, str]] = []
        for kind, raw_ids in (("Event", event_ids), ("Person", person_ids), ("Document", doc_ids)):
            for sid in raw_ids or ():
                if isinstance(sid, str) and sid.strip():
                    seeds.append((sid.strip(), kind))
        if not seeds:
            raise ValueError("Supply at least one event_id, person_id, or doc_id.")

        timestamp, when = cutoff(mode, at)
        topic_filter = topic.strip().lower() if isinstance(topic, str) else ""
        params = ledger_params(
            sorted(set(seeds)),
            topic_filter=topic_filter,
            known_cutoff=when if mode == "known_by" else -1,
            expand_cluster=bool(expand_cluster),
        )
        payload = installed_result(self.conn, self.trace, CLAIM_LEDGER_QUERY, params)
        _build(payload)
        claims = _ledger_claims(payload)
        topic_fallback = False
        if topic_filter and not claims:
            # `topic` must equal an extracted topic_key exactly; a free-text topic matches nothing.
            # Return the seeds' whole dossier instead of an empty ledger that costs another turn.
            params = {**params, "topic_filter": ""}
            payload = installed_result(self.conn, self.trace, CLAIM_LEDGER_QUERY, params)
            _build(payload)
            claims = _ledger_claims(payload)
            topic_fallback = bool(claims)
        events = sorted(_event_rows({"rows": payload.get("events", []), "series": payload.get("series", []),
                                     "records": payload.get("event_records", [])}),
                        key=lambda r: (r["year"], r["sport"], r["id"]))
        people = sorted(vertices(payload, "people"), key=lambda p: (p["name"], p["id"]))
        docs = sorted(vertices(payload, "documents"), key=lambda d: d["id"])

        with self.trace.stage("resolve_claim_ledger"):
            annotated, verdicts = resolve_ledger(claims, mode=mode, at=timestamp)
            resolution_notes = build_resolution_notes(annotated, verdicts, mode=mode, at=timestamp)

        excluded_by_cutoff: set[str] = set()
        if mode == "known_by":
            visible_claim_docs = {c["doc_id"] for c in annotated if c.get("doc_id")}
            raw_claim_docs = {c["doc_id"] for c in claims if c.get("doc_id")}
            excluded_by_cutoff = raw_claim_docs - visible_claim_docs
        elif mode == "valid_at":
            by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for c in annotated:
                if c.get("doc_id"):
                    by_doc[c["doc_id"]].append(c)
            for doc_id, doc_claims in by_doc.items():
                if all(
                    c.get("disposition") in {"outside_valid_time", "valid_time_unknown"}
                    and int(c.get("published_epoch", 0)) > when
                    for c in doc_claims
                ):
                    excluded_by_cutoff.add(doc_id)
        if excluded_by_cutoff:
            docs = [d for d in docs if d.get("id") not in excluded_by_cutoff]

        scope = {
            "event_ids": sorted({s for s, k in seeds if k == "Event"}),
            "person_ids": sorted({s for s, k in seeds if k == "Person"}),
            "doc_ids": sorted({s for s, k in seeds if k == "Document"}),
            "topic": topic_filter,
            "mode": mode,
            "at": timestamp,
            "expand_cluster": bool(expand_cluster),
        }
        coverage = Coverage(
            scope,
            "claim",
            len(annotated),
            len(annotated),
            len(annotated),
            "Full bi-temporal Graphiti claim dossier resolved via universal epistemic rules.",
        )
        summary: dict[str, Any] = {
            "resolution_notes": resolution_notes,
            "verdicts": verdicts,
            "events": events,
            "people": people,
            "documents": docs,
            "mode": mode,
            "at": timestamp,
        }
        if excluded_by_cutoff:
            summary["excluded_by_cutoff_doc_ids"] = sorted(excluded_by_cutoff)
        if topic_fallback:
            summary["topic_note"] = (
                f"topic '{topic_filter}' matched no claim topic_key; showing every claim for these seeds."
            )
        return ToolResult(annotated, coverage, summary)

    def hipporag_search(
        self,
        query: str,
        *,
        doc_ids: tuple[str, ...] | list[str] = (),
        document_kind: str = "",
        limit: int = 8,
        vec_top_k: int = 20,
        lex_top_k: int = 12,
        num_iters: int = 4,
        damping: float = 0.85,
        rerank: bool = True,
        enrich: bool = True,
        lexical_first: bool = False,
    ) -> ToolResult:
        """Hybrid TigerGraph HNSW vector + lexical-seeded PPR + cross-encoder reranking.

        With enrich=False the linked film credits and claim events/ledger are not fetched."""
        if not isinstance(query, str) or not query.strip() or len(query) > 1024:
            raise ValueError("HippoRAG search requires a nonempty query string of at most 1024 characters.")
        if type(limit) is not int or not 1 <= limit <= 32:
            raise ValueError("HippoRAG limit must be an integer between 1 and 32.")
        if type(vec_top_k) is not int or not 1 <= vec_top_k <= 64:
            raise ValueError("HippoRAG vec_top_k must be an integer between 1 and 64.")
        if type(lex_top_k) is not int or not 0 <= lex_top_k <= 32:
            raise ValueError("HippoRAG lex_top_k must be an integer between 0 and 32.")
        if type(num_iters) is not int or not 0 <= num_iters <= 10:
            raise ValueError("HippoRAG num_iters must be an integer between 0 and 10.")
        if not isinstance(damping, (int, float)) or not 0.0 < float(damping) < 1.0:
            raise ValueError("HippoRAG damping must be strictly between 0 and 1.")
        if document_kind not in VALID_DOCUMENT_KINDS:
            raise ValueError("Unsupported document_kind filter for HippoRAG search.")
        scoped_docs = tuple(dict.fromkeys(d.strip() for d in doc_ids if isinstance(d, str) and d.strip()))
        if len(scoped_docs) > MAX_CANDIDATES:
            raise ValueError(f"HippoRAG doc_ids accepts at most {MAX_CANDIDATES} document IDs.")

        lex_seed_ids: list[str] = []
        lex_all_count = 0
        lex_terms = _lexical_query_terms(query)
        if lex_top_k > 0 and lex_terms and self.index_path.is_file():
            with self.trace.stage("hipporag_lexical_seeds", terms=lex_terms):
                checksum, cands_all, _ = search_index(
                    self.index_path, lex_terms, doc_ids=scoped_docs, match="all",
                    limit=lex_top_k, rank="diverse", document_kind=document_kind,
                )
                self.index_checksum = checksum
                lex_seed_ids = [c.passage_id for c in cands_all]
                lex_all_count = len(lex_seed_ids)
                if len(lex_seed_ids) < max(1, lex_top_k // 2) and " " in lex_terms:
                    _, cands_any, _ = search_index(
                        self.index_path, lex_terms, doc_ids=scoped_docs, match="any",
                        limit=lex_top_k, rank="diverse", document_kind=document_kind,
                    )
                    for cand in cands_any:
                        if cand.passage_id not in lex_seed_ids:
                            lex_seed_ids.append(cand.passage_id)
                            if len(lex_seed_ids) >= lex_top_k:
                                break

        # Graph-scoped or lexical-first shortcut: when scope is explicitly narrowed by doc_ids and
        # lexical hits exist, or when lexical_first=True finds strong exact-match hits (2+ all-term
        # passages) with no conflicting source_record cluster, fetch original passages from TigerGraph
        # without calling the local embedder or cross-encoder reranker. Escalates to hybrid when
        # source_records are present on an unscoped query, or on weak/empty matches and follow-ups.
        use_lex_first = bool(lexical_first or self.lexical_first)
        if lex_seed_ids and ((scoped_docs and lex_all_count >= 1) or (use_lex_first and lex_all_count >= 2)):
            chosen_ids = lex_seed_ids[:limit]
            rows = self._fetch(chosen_ids, self.index_checksum)
            has_unscoped_records = (not scoped_docs) and any(
                r.get("document_kind") == "source_record" for r in rows
            )
            if not has_unscoped_records:
                for idx, row in enumerate(rows):
                    row["retrieval_sources"] = ["lexical"]
                    row["scores"] = {"ppr": 0.0, "vec_sim": 0.0, "rrf": round(1.0 / (60 + idx + 1), 6)}
                scope = {
                    "query": query,
                    "doc_ids": list(scoped_docs),
                    "document_kind": document_kind,
                    "limit": limit,
                    "lexical_first": True,
                    "rerank": False,
                }
                coverage = Coverage(
                    scope, "passage", len(lex_seed_ids), len(chosen_ids), len(rows),
                    "Graph-scoped / lexical-first SQLite FTS5 match; original passages read from TigerGraph.",
                    truncated=len(lex_seed_ids) > len(rows),
                )
                summary: dict[str, Any] = {
                    "bridge_entities": [],
                    "vector_seeds": 0,
                    "lexical_seeds": len(lex_seed_ids),
                    "ppr_candidates": len(rows),
                    "lexical_first_hit": True,
                }
                max_calls = self.trace.max_graph_calls if self.trace.max_graph_calls is not None else 40
                if enrich and rows and self.trace.graph_calls < max_calls - 2:
                    self._enrich_search_summary(rows, summary, max_calls=max_calls)
                with self.trace.stage("lexical_first_hit", hits=len(rows), scoped=bool(scoped_docs),
                                      lex_all=lex_all_count):
                    pass
                return ToolResult(rows, coverage, summary)

        with self.trace.stage("embed_query"):
            query_vec = [round(float(x), 6) for x in self._get_embedder().embed_queries([query])[0]]

        vec_sha = hashlib.sha256(json.dumps(query_vec).encode()).hexdigest()[:16]
        result_limit = min(64, max(24, limit * 2))
        tg_params = {
            "query_vec": query_vec,
            "lexical_seed_ids": lex_seed_ids,
            "scope_doc_ids": list(scoped_docs),
            "document_kind": document_kind,
            "vec_top_k": vec_top_k,
            "result_limit": result_limit,
            "num_iters": num_iters,
            "damping": float(damping),
            "vec_weight": 0.65,
            "lex_weight": 0.35,
            "max_entity_degree": 300,
            "min_mass": 0.0001,
        }
        logged_params = {**tg_params, "query_vec": {"dim": len(query_vec), "sha256": vec_sha}}
        payload = installed_result(self.conn, self.trace, HIPPO_PPR_QUERY, tg_params, logged_params=logged_params)

        marker = _build(payload)
        _hippo_build(payload, marker.get("corpus_sha256"))
        if self.index_checksum is not None and marker.get("corpus_sha256") != self.index_checksum:
            raise GraphError("The passage index and TigerGraph were built from different corpora.")

        raw_scores: dict[str, dict[str, Any]] = {}
        for row in payload.get("rows", []):
            attrs = row.get("attributes", {}) if isinstance(row, dict) else {}
            vid = row.get("v_id") if isinstance(row, dict) else None
            if isinstance(vid, str):
                raw_scores[vid] = {
                    "ppr": float(attrs.get("@ppr", 0.0)),
                    "vec_sim": float(attrs.get("@vec_sim", 0.0)),
                    "seed": float(attrs.get("@seed", 0.0)),
                    "is_lex_seed": bool(attrs.get("@is_lex_seed", False)),
                }

        originals = _passages(payload, "rows")
        docs = {row["id"]: row for row in vertices(payload, "documents")}
        lex_rank_map = {pid: idx + 1 for idx, pid in enumerate(lex_seed_ids)}
        vec_sorted = sorted(
            (pid for pid, sc in raw_scores.items() if sc["vec_sim"] > 0.0),
            key=lambda pid: (-raw_scores[pid]["vec_sim"], pid),
        )
        vec_rank_map = {pid: idx + 1 for idx, pid in enumerate(vec_sorted)}
        ppr_sorted = sorted(
            raw_scores,
            key=lambda pid: (-raw_scores[pid]["ppr"], -raw_scores[pid]["vec_sim"], pid),
        )
        ppr_rank_map = {pid: idx + 1 for idx, pid in enumerate(ppr_sorted)}

        candidates: list[dict[str, Any]] = []
        for pid in ppr_sorted:
            passage = originals[pid]
            doc = docs.get(passage["doc_id"])
            if not doc or not isinstance(doc.get("title"), str):
                raise GraphError(f"TigerGraph did not return the source document for passage {pid}.")
            sc = raw_scores[pid]
            rrf = 0.0
            sources: list[str] = []
            if pid in ppr_rank_map:
                rrf += 1.0 / (60 + ppr_rank_map[pid])
            if pid in vec_rank_map:
                rrf += 1.0 / (60 + vec_rank_map[pid])
                sources.append("vector")
            if pid in lex_rank_map:
                rrf += 1.0 / (60 + lex_rank_map[pid])
                sources.append("lexical")
            if pid not in vec_rank_map and pid not in lex_rank_map and sc["ppr"] > 0.0:
                sources.append("ppr_bridge")
            elif sc["ppr"] > 0.0:
                sources.append("ppr")

            ref = {
                "passage_id": pid,
                "doc_id": passage["doc_id"],
                "start_offset": passage["start_offset"],
                "end_offset": passage["end_offset"],
                "text": passage["text"],
            }
            candidates.append({
                "title": doc["title"],
                "document_kind": doc["kind"],
                "section": passage["section"],
                **ref,
                "retrieval_sources": sources,
                "scores": {
                    "ppr": round(sc["ppr"], 6),
                    "vec_sim": round(sc["vec_sim"], 6),
                    "rrf": round(rrf, 6),
                },
                "references": [ref],
            })

        candidates.sort(
            key=lambda row: (-row["scores"]["rrf"], -row["scores"]["ppr"], -row["scores"]["vec_sim"], row["passage_id"])
        )
        pool_size = min(len(candidates), max(8, limit + 2), max(12, limit))
        pool = candidates[:pool_size]
        should_rerank = (
            bool(rerank)
            and len(pool) > 1
            and not (len(scoped_docs) == 1 and len(pool) <= limit)
        )
        rerank_skipped_confident = False
        if (
            should_rerank
            and len(lex_seed_ids) > 0
            and len(vec_rank_map) > 0
            and len(pool) > limit
            and not any(row.get("document_kind") == "source_record" for row in pool[:limit])
        ):
            top0 = pool[0]
            top0_src = set(top0.get("retrieval_sources") or ())
            both_lex_vec = sum(
                1 for row in pool[: min(4, len(pool))]
                if "lexical" in row.get("retrieval_sources", ()) and "vector" in row.get("retrieval_sources", ())
            )
            cutoff_rrf = pool[limit]["scores"]["rrf"]
            if (
                {"lexical", "vector", "ppr"} <= top0_src
                and top0["scores"]["vec_sim"] >= 0.68
                and both_lex_vec >= min(3, limit)
                and cutoff_rrf > 0.0
                and top0["scores"]["rrf"] >= 1.35 * cutoff_rrf
            ):
                should_rerank = False
                rerank_skipped_confident = True
                with self.trace.stage(
                    "rerank_skipped",
                    reason="confident_consensus",
                    pool_size=len(pool),
                    top_vec_sim=top0["scores"]["vec_sim"],
                ):
                    pass

        if should_rerank:
            reranker = self._get_reranker()
            rerank_texts = [
                contextualized_passage_text(row["title"], row["section"], row["text"])
                for row in pool
            ]
            with self.trace.stage("rerank_passages", pool_size=len(pool)):
                rerank_scores = reranker.score(query, rerank_texts)
            for row, r_score in zip(pool, rerank_scores, strict=True):
                row["scores"]["rerank"] = round(float(r_score), 6)
            pool.sort(key=lambda row: (-row["scores"]["rerank"], -row["scores"]["rrf"], row["passage_id"]))

        selected = pool[:limit]
        bridge_entities = sorted(
            payload.get("bridge_entities", []),
            key=lambda item: (-float(item.get("score", 0.0)), item.get("entity_type", ""), item.get("label", "")),
        )
        scope = {
            "query": query,
            "doc_ids": list(scoped_docs),
            "document_kind": document_kind,
            "limit": limit,
            "vec_top_k": vec_top_k,
            "lex_top_k": lex_top_k,
            "num_iters": num_iters,
            "damping": float(damping),
            "rerank": bool(rerank),
        }
        coverage = Coverage(
            scope,
            "passage",
            len(candidates),
            len(pool),
            len(selected),
            "TigerGraph HNSW vector + lexical-seeded HippoRAG 2 PPR, fused with RRF and cross-encoder reranked.",
            truncated=len(candidates) > len(selected),
        )
        summary = {
            "bridge_entities": bridge_entities,
            "vector_seeds": len(vec_rank_map),
            "lexical_seeds": len(lex_seed_ids),
            "ppr_candidates": len(candidates),
        }
        if rerank_skipped_confident:
            summary["rerank_skipped_confident"] = True
        if (
            should_rerank
            and selected
            and len(lex_seed_ids) == 0
            and all(row["scores"].get("rerank", 0.0) < 0.05 for row in selected)
        ):
            summary["low_confidence_hits"] = True

        max_calls = self.trace.max_graph_calls if self.trace.max_graph_calls is not None else 40
        if enrich and selected and self.trace.graph_calls < max_calls - 2:
            self._enrich_search_summary(selected, summary, max_calls=max_calls)

        return ToolResult(selected, coverage, summary)

    def _enrich_search_summary(self, selected: list[dict[str, Any]], summary: dict[str, Any], *, max_calls: int) -> None:
        # Only enrich from relevant hits so low-scoring tail noise never triggers spurious graph calls.
        top_rrf = max((float((r.get("scores") or {}).get("rrf") or 0.0) for r in selected), default=0.0)

        def _is_relevant_hit(idx: int, row: dict[str, Any]) -> bool:
            scores = row.get("scores") or {}
            if "rerank" in scores:
                return float(scores["rerank"]) >= 0.05
            if idx < 4:
                return True
            return top_rrf > 0.0 and float(scores.get("rrf") or 0.0) >= 0.75 * top_rrf

        relevant = [row for idx, row in enumerate(selected) if _is_relevant_hit(idx, row)]
        src_doc_ids = list(
            dict.fromkeys(
                row["doc_id"]
                for row in relevant
                if row.get("document_kind") == "source_record" and isinstance(row.get("doc_id"), str)
            )
        )[:8]
        infobox_film_docs = {
            row["doc_id"]
            for row in selected
            if row.get("document_kind") == "film"
            and (row.get("section") or "").strip().casefold() == "infobox"
        }
        film_doc_ids = list(
            dict.fromkeys(
                row["doc_id"]
                for row in relevant
                if row.get("document_kind") == "film"
                and (row.get("section") or "").strip().casefold() != "infobox"
                and row.get("doc_id") not in infobox_film_docs
                and isinstance(row.get("doc_id"), str)
            )
        )[:4]
        if film_doc_ids and self.trace.graph_calls < max_calls - 2:
            doc_titles = {row["doc_id"]: row.get("title", "") for row in selected}
            linked_films = self._enrich_film_credits(
                film_doc_ids,
                doc_titles,
                max_calls=max_calls,
            )
            if linked_films:
                summary["linked_film_credits"] = linked_films

        if src_doc_ids and self.trace.graph_calls < max_calls - 2:
            ce_res = self.claim_events(src_doc_ids)
            linked_events = [
                {
                    "event_id": r["id"],
                    "label": r["records"][0].get("source_label", "") if r.get("records") else "",
                    "year": r["year"],
                    "sport": r["sport"],
                    "person_ids": r.get("person_ids", []),
                    "source_doc_ids": r.get("source_doc_ids", []),
                    "doc_ids": sorted({rec["doc_id"] for rec in r.get("records", ()) if rec.get("doc_id")}),
                }
                for r in ce_res.rows
            ]
            if linked_events:
                summary["linked_claim_events"] = linked_events
                if 1 <= len(linked_events) <= 2 and self.trace.graph_calls < max_calls - 2:
                    policy_mode, policy_at = self.time_policy or ("current", None)
                    ledger_res = self.get_claim_ledger(
                        event_ids=[ev["event_id"] for ev in linked_events],
                        mode=policy_mode,
                        at=policy_at,
                    )
                    summary["linked_claim_ledger"] = {
                        "rows": ledger_res.rows,
                        "summary": ledger_res.summary,
                    }

    def search_event_series(
        self,
        query: str,
        *,
        sport: str = "",
        season: str = "",
        gender: str = "",
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Semantic HNSW lookup over EventSeries.emb for paraphrased Olympic event names."""
        if not isinstance(query, str) or not query.strip():
            return []
        with self.trace.stage("embed_query"):
            query_vec = [round(float(x), 6) for x in self._get_embedder().embed_queries([query.strip()])[0]]
        vec_sha = hashlib.sha256(json.dumps(query_vec).encode()).hexdigest()[:16]
        tg_params = {
            "query_vec": query_vec,
            "sport": sport.strip().lower() if isinstance(sport, str) else "",
            "season": season.strip().lower() if isinstance(season, str) else "",
            "gender": gender.strip().lower() if isinstance(gender, str) else "",
            "top_k": max(1, min(int(top_k), 10)),
        }
        logged_params = {**tg_params, "query_vec": {"dim": len(query_vec), "sha256": vec_sha}}
        payload = installed_result(
            self.conn, self.trace, EVENT_SERIES_SEARCH_QUERY, tg_params, logged_params=logged_params,
        )
        out: list[dict[str, Any]] = []
        for row in payload.get("rows") or ():
            if not isinstance(row, dict):
                continue
            vid = row.get("v_id")
            attrs = row.get("attributes") if isinstance(row.get("attributes"), dict) else {}
            if not isinstance(vid, str) or not vid:
                continue
            out.append({
                "series_id": vid,
                "sport": attrs.get("sport", ""),
                "gender": attrs.get("gender", ""),
                "event_name": attrs.get("event_name", ""),
                "season": attrs.get("season", ""),
                "sim": round(float(attrs.get("@sim", 0.0)), 4),
            })
        return out

    def _enrich_film_credits(
        self,
        film_doc_ids: list[str],
        doc_titles: dict[str, str],
        *,
        max_calls: int,
    ) -> list[dict[str, Any]]:
        """Fetch 1-hop Film credits for non-infobox film hits in one batched TigerGraph RPC."""
        ordered_ids = list(dict.fromkeys(film_doc_ids))
        if not ordered_ids or self.trace.graph_calls >= max_calls - 2:
            return []

        payload = installed_result(
            self.conn,
            self.trace,
            FILM_CREDITS_BATCH_QUERY,
            {"film_ids": ordered_ids},
        )
        films_by_id: dict[str, dict[str, Any]] = {}
        for film in vertices(payload, "rows"):
            key = film.get("doc_id") or film.get("id")
            if isinstance(key, str) and key:
                films_by_id[key] = film

        people_by_credit = {
            row["credit_id"]: row.get("person_name")
            for row in (payload.get("people") or ())
            if isinstance(row, dict) and row.get("credit_id")
        }
        credits_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for credit in vertices(payload, "credits"):
            cdoc = credit.get("doc_id")
            if isinstance(cdoc, str) and cdoc:
                credits_by_doc[cdoc].append(credit)

        enriched: list[dict[str, Any]] = []
        for doc_id in ordered_ids:
            film = films_by_id.get(doc_id)
            if not film:
                continue
            credits_by_role: dict[str, list[str]] = defaultdict(list)
            raw_credits = sorted(
                credits_by_doc.get(doc_id, ()),
                key=lambda row: (row.get("role", ""), row.get("start_offset", 0), row.get("id", "")),
            )
            for credit in raw_credits:
                if credit.get("state") != "reported":
                    continue
                role = credit.get("role")
                name = credit.get("name") or people_by_credit.get(credit.get("id"))
                if role and name and name not in credits_by_role[role]:
                    credits_by_role[role].append(name)
            enriched.append({
                "doc_id": film.get("doc_id") or doc_id,
                "title": film.get("name") or doc_titles.get(doc_id, ""),
                "credits_by_role": dict(sorted(credits_by_role.items())),
                "release_raw": film.get("release_raw", ""),
            })
        return enriched

    def inspect_tables(
        self,
        doc_id: str,
        *,
        table_indices: tuple[int, ...] | list[int] = (),
        contains: str = "",
        exclude_contains: str = "",
        column_filters: dict[str, str] | None = None,
        numeric_column: str = "",
        deduplicate_by: str = "",
        mode: str = "auto",
        limit: int = 100,
        offset: int = 0,
    ) -> ToolResult:
        """Retrieve a document's TigerGraph passages and inspect/filter/aggregate its tables."""
        doc = self.document_passages(doc_id)
        if not doc.rows:
            return ToolResult(
                [],
                Coverage(
                    {"doc_id": doc_id, "mode": mode},
                    "table",
                    0,
                    0,
                    0,
                    "Document was not found or has no passages in TigerGraph.",
                ),
                {"doc_id": doc_id, "total_tables": 0},
            )
        with self.trace.stage("inspect_tables", doc_id=doc_id, mode=mode):
            return inspect_tables_from_passages(
                doc_id,
                doc.rows[0]["title"],
                doc.rows,
                table_indices=table_indices,
                contains=contains,
                exclude_contains=exclude_contains,
                column_filters=column_filters,
                numeric_column=numeric_column,
                deduplicate_by=deduplicate_by,
                mode=mode,
                limit=limit,
                offset=offset,
            )
