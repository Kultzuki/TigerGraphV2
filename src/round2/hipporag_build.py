"""Build-time entity-mention linking and contextualized passage embeddings for HippoRAG 2."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from typing import Any

import ahocorasick
import numpy as np
from pyTigerGraph import TigerGraphConnection
from requests.exceptions import ConnectionError, HTTPError, Timeout

from .config import ROOT, LocalModelSettings
from .dataset import Dataset
from .graph import GraphError, installed_result
from .local_models import LocalEmbedder, get_embedder
from .tool_results import vertices
from .trace import TraceRecorder
from .values import LATIN_FOLD

HIPPO_BUILD = "Round2HippoBuild"
HIPPO_PPR_QUERY = "tg_hipporag_ppr"
EVENT_SERIES_SEARCH_QUERY = "tg_event_series_search"
EMBED_CACHE_DIR = ROOT / "outputs/passage-embeddings-v3"
MENTION_EDGES = (
    "PassageMentionsPerson",
    "PassageMentionsFilm",
    "PassageMentionsOffice",
    "PassageMentionsEvent",
)
MAX_VECTOR_PAYLOAD = 600_000

_WORD_CHAR = re.compile(r"\w", re.UNICODE)
_CAP_BEFORE = re.compile(r"(?:^|[\s(])[A-Z][a-z]+\s+$")
_CAP_AFTER = re.compile(r"^\s+[A-Z][a-z]+")


def contextualized_passage_text(title: str, section: str, text: str) -> str:
    """Format passage with document title and section for embedding and reranking."""
    return f"{title} [{section}]\n{text}"


def _fold_with_map(text: str) -> tuple[str, list[int]]:
    """Lowercase and strip diacritics while preserving a char-level index map back to `text`."""
    if text.isascii():
        return text.lower(), list(range(len(text)))
    folded_chars: list[str] = []
    idx_map: list[int] = []
    for idx, ch in enumerate(text):
        mapped = LATIN_FOLD.get(ch)
        if mapped is not None:
            for out_ch in mapped:
                folded_chars.append(out_ch)
                idx_map.append(idx)
            continue
        decomposed = unicodedata.normalize("NFKD", ch.casefold())
        for out_ch in decomposed:
            if unicodedata.combining(out_ch):
                continue
            folded_chars.append(out_ch)
            idx_map.append(idx)
    return "".join(folded_chars), idx_map


def _fold_key(text: str) -> str:
    folded, _ = _fold_with_map(text)
    return folded


def _is_word_boundary(text: str, start: int, end: int) -> bool:
    if start > 0 and _WORD_CHAR.match(text[start - 1]):
        return False
    if end < len(text) and _WORD_CHAR.match(text[end]):
        return False
    return True


def build_mention_layer(
    corpus: Dataset,
    claims: Dataset | None = None,
) -> tuple[Dataset, dict[str, Any]]:
    """Build undirected PassageMentions* edges via Aho-Corasick + structural graph links."""
    layer = Dataset()
    passages = corpus.vertices.get("Passage", {})
    documents = corpus.vertices.get("Document", {})

    # 1. Build Aho-Corasick automaton over Person, Film, and Office entities.
    surfaces: dict[str, list[tuple[str, str, str, int]]] = defaultdict(list)

    for pid, attrs in sorted(corpus.vertices.get("Person", {}).items()):
        name = attrs["name"].strip()
        words = name.split()
        if len(words) == 1:
            if attrs.get("kind") != "biography" or len(name) < 4:
                continue
        elif len(name) < 5:
            continue
        surfaces[_fold_key(name)].append(("Person", pid, name, len(words)))

    for fid, attrs in sorted(corpus.vertices.get("Film", {}).items()):
        name = attrs["name"].strip()
        words = name.split()
        if len(words) < 2 or len(name) < 4:
            continue
        surfaces[_fold_key(name)].append(("Film", fid, name, len(words)))

    for oid, attrs in sorted(corpus.vertices.get("Office", {}).items()):
        name = attrs["name"].strip()
        if len(name) < 5:
            continue
        surfaces[_fold_key(name)].append(("Office", oid, name, len(name.split())))

    text_edges: Counter[str] = Counter()
    structural_edges: Counter[str] = Counter()
    entity_degree: Counter[tuple[str, str, str]] = Counter()

    entity_labels: dict[tuple[str, str], str] = {}
    for etype in ("Person", "Film", "Office"):
        for eid, attrs in corpus.vertices.get(etype, {}).items():
            entity_labels[(etype, eid)] = attrs.get("name", eid)
    for eid, attrs in corpus.vertices.get("Event", {}).items():
        entity_labels[("Event", eid)] = f"{attrs.get('games_id', '')}:{attrs.get('series_id', eid)}"

    def add_mention(etype: str, pid: str, eid: str, *, source: str) -> None:
        edge_name = f"PassageMentions{etype}"
        pair = (pid, eid)
        if pair not in layer.edges[edge_name]:
            layer.edge(edge_name, pid, eid)
            entity_degree[(etype, eid, entity_labels.get((etype, eid), eid))] += 1
            if source == "text":
                text_edges[edge_name] += 1
            else:
                structural_edges[edge_name] += 1

    if surfaces:
        automaton = ahocorasick.Automaton()
        for key, targets in surfaces.items():
            automaton.add_word(key, (key, targets))
        automaton.make_automaton()

        for pid, pattrs in sorted(passages.items()):
            raw = pattrs["text"]
            folded, idx_map = _fold_with_map(raw)
            if not folded:
                continue
            raw_hits: list[tuple[int, int, list[tuple[str, str]]]] = []
            for end_idx, (key, targets) in automaton.iter(folded):
                start_idx = end_idx - len(key) + 1
                end_pos = end_idx + 1
                if not _is_word_boundary(folded, start_idx, end_pos):
                    continue
                orig_start = idx_map[start_idx]
                orig_end = idx_map[end_pos - 1] + 1
                matched_raw = raw[orig_start:orig_end]
                valid: list[tuple[str, str]] = []
                for etype, eid, orig, nwords in targets:
                    if etype == "Film":
                        if matched_raw != orig:
                            continue
                    elif etype == "Person":
                        if nwords == 1:
                            if matched_raw != orig:
                                continue
                            if (
                                _CAP_BEFORE.search(raw[max(0, orig_start - 25) : orig_start])
                                or _CAP_AFTER.match(raw[orig_end : orig_end + 25])
                            ):
                                continue
                        elif matched_raw and matched_raw[0].islower():
                            continue
                    valid.append((etype, eid))
                if valid:
                    raw_hits.append((orig_start, orig_end, valid))

            raw_hits.sort(key=lambda hit: (hit[0], -(hit[1] - hit[0])))
            kept: list[tuple[int, int, list[tuple[str, str]]]] = []
            for s, e, valid in raw_hits:
                if any(ks <= s and e <= ke and (ks, ke) != (s, e) for ks, ke, _ in kept):
                    continue
                kept.append((s, e, valid))
            for _, _, valid in kept:
                for etype, eid in valid:
                    add_mention(etype, pid, eid, source="text")

    # 2. Structural mentions already grounded by the corpus graph.
    passages_by_doc: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for pid, pattrs in passages.items():
        passages_by_doc[pattrs["doc_id"]].append((pattrs["start_offset"], pid))
    for pids in passages_by_doc.values():
        pids.sort()

    passage_by_field: dict[str, str] = {}
    for pid, fid in corpus.edges.get("PassageHasField", ()):
        passage_by_field[fid] = pid

    person_by_recipient = {rid: person_id for rid, person_id in corpus.edges.get("RecipientIsPerson", ())}
    for rid, pid in corpus.edges.get("RecipientInPassage", ()):
        if person_id := person_by_recipient.get(rid):
            add_mention("Person", pid, person_id, source="structural")

    credit_fields: dict[str, list[str]] = defaultdict(list)
    for cid, fid in corpus.edges.get("CreditUsesField", ()):
        credit_fields[cid].append(fid)
    for cid, person_id in corpus.edges.get("CreditIsPerson", ()):
        for fid in credit_fields.get(cid, ()):
            if pid := passage_by_field.get(fid):
                add_mention("Person", pid, person_id, source="structural")

    for doc_id, person_id in corpus.edges.get("DocumentHasPerson", ()):
        doc_passages = passages_by_doc.get(doc_id, [])
        for _, pid in doc_passages[:2]:
            add_mention("Person", pid, person_id, source="structural")
        person_name = corpus.vertices.get("Person", {}).get(person_id, {}).get("name", "")
        parts = person_name.split()
        if len(parts) >= 2 and len(parts[-1]) >= 4:
            surname_pat = re.compile(r"(?<!\w)" + re.escape(parts[-1]) + r"(?!\w)")
            for _, pid in doc_passages:
                if surname_pat.search(passages[pid]["text"]):
                    add_mention("Person", pid, person_id, source="structural")

    for doc_id, film_id in corpus.edges.get("DocumentHasFilm", ()):
        for _, pid in passages_by_doc.get(doc_id, [])[:2]:
            add_mention("Film", pid, film_id, source="structural")

    term_fields: dict[str, list[str]] = defaultdict(list)
    for tid, fid in corpus.edges.get("TermUsesField", ()):
        term_fields[tid].append(fid)
    for oid, tid in corpus.edges.get("OfficeHasTerm", ()):
        for fid in term_fields.get(tid, ()):
            if pid := passage_by_field.get(fid):
                add_mention("Office", pid, oid, source="structural")

    records_by_doc = {doc_id: rec_id for doc_id, rec_id in corpus.edges.get("DocumentHasRecord", ())}
    events_by_record = {rec_id: event_id for event_id, rec_id in corpus.edges.get("EventHasRecord", ())}
    for doc_id, rec_id in records_by_doc.items():
        if event_id := events_by_record.get(rec_id):
            for _, pid in passages_by_doc.get(doc_id, ()):
                add_mention("Event", pid, event_id, source="structural")

    # 3. Structural mentions from the Phase 1 EvidenceClaim layer.
    if claims is not None:
        passage_by_claim = {cid: pid for cid, pid in claims.edges.get("EvidenceClaimInPassage", ())}
        for person_id, cid in claims.edges.get("PersonHasEvidenceClaim", ()):
            if pid := passage_by_claim.get(cid):
                add_mention("Person", pid, person_id, source="structural")
        for event_id, cid in claims.edges.get("EventHasEvidenceClaim", ()):
            if pid := passage_by_claim.get(cid):
                add_mention("Event", pid, event_id, source="structural")

    edge_counts = {edge: len(layer.edges.get(edge, ())) for edge in MENTION_EDGES}
    audit = {
        "passages": len(passages),
        "documents": len(documents),
        "edge_counts": edge_counts,
        "total_edges": sum(edge_counts.values()),
        "text_edges": dict(sorted(text_edges.items())),
        "structural_edges": dict(sorted(structural_edges.items())),
        "top_entities": [
            {"type": etype, "id": eid, "label": label, "degree": deg}
            for (etype, eid, label), deg in entity_degree.most_common(20)
        ],
        "dataset_sha256": layer.fingerprint(),
    }
    return layer, audit


def build_passage_embeddings(
    corpus: Dataset,
    cache_dir: Path,
    local_cfg: LocalModelSettings,
    *,
    embedder: LocalEmbedder | None = None,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Compute or load cached float32 contextualized passage embeddings."""
    passages = corpus.vertices.get("Passage", {})
    documents = corpus.vertices.get("Document", {})
    ordered_ids = sorted(passages)
    texts = [
        contextualized_passage_text(
            documents[passages[pid]["doc_id"]]["title"],
            passages[pid]["section"],
            passages[pid]["text"],
        )
        for pid in ordered_ids
    ]

    digest = hashlib.sha256()
    digest.update(json.dumps([local_cfg.embed_model, local_cfg.embed_dim], ensure_ascii=False).encode() + b"\n")
    for pid, text in zip(ordered_ids, texts, strict=True):
        digest.update(json.dumps([pid, text], ensure_ascii=False).encode() + b"\n")
    cache_key = digest.hexdigest()

    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / f"{cache_key}.json"
    npz_path = cache_dir / f"{cache_key}.npz"

    if meta_path.is_file() and npz_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("cache_key") == cache_key
                and meta.get("embed_model") == local_cfg.embed_model
                and meta.get("embed_dim") == local_cfg.embed_dim
                and meta.get("passage_ids") == ordered_ids
            ):
                with np.load(npz_path) as data:
                    arr = data["vectors"]
                if arr.shape == (len(ordered_ids), local_cfg.embed_dim) and np.isfinite(arr).all():
                    vectors = {pid: row.tolist() for pid, row in zip(ordered_ids, arr, strict=True)}
                    return vectors, {
                        "cache_hit": True,
                        "cache_key": cache_key,
                        "embed_model": local_cfg.embed_model,
                        "embed_dim": local_cfg.embed_dim,
                        "passages": len(ordered_ids),
                    }
        except (ValueError, KeyError, OSError):
            pass

    active_embedder = embedder or get_embedder(local_cfg)

    def _progress(done: int, total: int) -> None:
        if total >= 1000:
            print(f"Embedded {done:,}/{total:,} passages ({local_cfg.embed_model}).", file=sys.stderr, flush=True)

    raw_vectors = active_embedder.embed_passages(texts, batch_size=32, sort_by_length=True, progress_cb=_progress)
    arr = np.asarray(raw_vectors, dtype=np.float32)
    if arr.shape != (len(ordered_ids), local_cfg.embed_dim) or not np.isfinite(arr).all():
        raise ValueError("Computed passage embeddings failed shape or finiteness check.")

    with NamedTemporaryFile(dir=cache_dir, suffix=".npz.tmp", delete=False) as tmp_npz:
        tmp_npz_path = Path(tmp_npz.name)
        np.savez(tmp_npz, vectors=arr)
    tmp_npz_path.replace(npz_path)

    manifest = {
        "cache_key": cache_key,
        "embed_model": local_cfg.embed_model,
        "embed_dim": local_cfg.embed_dim,
        "passage_ids": ordered_ids,
    }
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache_dir, suffix=".json.tmp", delete=False) as tmp_meta:
        tmp_meta_path = Path(tmp_meta.name)
        tmp_meta.write(json.dumps(manifest, ensure_ascii=False) + "\n")
    tmp_meta_path.replace(meta_path)

    vectors = {pid: row.tolist() for pid, row in zip(ordered_ids, arr, strict=True)}
    return vectors, {
        "cache_hit": False,
        "cache_key": cache_key,
        "embed_model": local_cfg.embed_model,
        "embed_dim": local_cfg.embed_dim,
        "passages": len(ordered_ids),
        "device": active_embedder.device,
    }


def _upsert_batch(conn: TigerGraphConnection, payload: dict, expected: int) -> None:
    for attempt in range(5):
        try:
            response = conn.upsertData(payload, atomic=True, ackAll=True, vertexMustExist=True)
            break
        except (ConnectionError, Timeout, HTTPError) as exc:
            if (
                isinstance(exc, HTTPError)
                and exc.response is not None
                and exc.response.status_code not in {429, 502, 503, 504}
            ) or attempt == 4:
                raise
            sleep(min(30, 2 ** (attempt + 1)))
    if response.get("accepted_vertices") != expected:
        raise GraphError(f"TigerGraph did not acknowledge all {expected} Passage vector updates.")


def upload_passage_embeddings(
    conn: TigerGraphConnection,
    embeddings: dict[str, list[float]],
    *,
    attr: str = "emb",
    dim: int = 512,
    wait_timeout_s: int = 180,
) -> dict[str, Any]:
    """Batch-upsert Passage vector attributes and wait for HNSW index readiness."""
    batch: dict[str, dict[str, Any]] = {}
    size = count = uploaded = 0
    for pid, vec in sorted(embeddings.items()):
        if len(vec) != dim or not all(math.isfinite(x) for x in vec):
            raise ValueError(f"Passage {pid} has invalid embedding vector.")
        rounded = [round(float(x), 6) for x in vec]
        entry = {attr: {"value": rounded}}
        row_size = len(json.dumps({pid: entry})) + 12
        if count and size + row_size > MAX_VECTOR_PAYLOAD:
            _upsert_batch(conn, {"vertices": {"Passage": batch}}, count)
            uploaded += count
            batch = {}
            size = count = 0
        batch[pid] = entry
        size += row_size
        count += 1
    if count:
        _upsert_batch(conn, {"vertices": {"Passage": batch}}, count)
        uploaded += count

    deadline = monotonic() + wait_timeout_s
    ready = False
    while monotonic() < deadline:
        if conn.getVectorStatus("Passage", attr):
            ready = True
            break
        sleep(1.0)
    if not ready:
        raise GraphError(f"TigerGraph Passage.{attr} HNSW index did not become ready within {wait_timeout_s}s.")

    index_status = conn.getVectorIndexStatus(conn.graphname, "Passage", attr)
    if isinstance(index_status, dict) and index_status.get("NeedRebuildServers"):
        raise GraphError(f"TigerGraph Passage.{attr} vector index still needs rebuild: {index_status}")
    return {"uploaded": uploaded, "vector_ready": True, "index_status": index_status}


def verify_hipporag_readback(
    conn: TigerGraphConnection,
    trace: TraceRecorder,
    graph: Dataset,
    embeddings: dict[str, list[float]],
) -> dict[str, Any]:
    """Run a live tg_hipporag_ppr smoke check and verify exact Passage span + HippoBuild marker."""
    passages = graph.vertices.get("Passage", {})
    if not passages:
        raise GraphError("Cannot verify HippoRAG readback on an empty Passage set.")

    mentioned_pids = {
        src
        for edge_name in MENTION_EDGES
        for src, _ in graph.edges.get(edge_name, ())
    }
    target_pid = next((pid for pid in sorted(passages) if pid in mentioned_pids), sorted(passages)[0])
    query_vec = [round(float(x), 6) for x in embeddings[target_pid]]
    vec_sha = hashlib.sha256(json.dumps(query_vec).encode()).hexdigest()[:16]
    params = {
        "query_vec": query_vec,
        "lexical_seed_ids": [],
        "scope_doc_ids": [],
        "document_kind": "",
        "vec_top_k": 5,
        "result_limit": 10,
        "num_iters": 2,
        "damping": 0.85,
        "vec_weight": 0.65,
        "lex_weight": 0.35,
        "max_entity_degree": 300,
        "min_mass": 0.0001,
    }
    logged_params = {**params, "query_vec": {"dim": len(query_vec), "sha256": vec_sha}}
    payload = installed_result(conn, trace, HIPPO_PPR_QUERY, params, logged_params=logged_params)

    hippo_markers = vertices(payload, "hippo_builds")
    if len(hippo_markers) != 1 or hippo_markers[0]["id"] != "corpus":
        raise GraphError("Live tg_hipporag_ppr did not return Round2HippoBuild marker.")

    by_id = {row["v_id"]: row for row in payload.get("rows", []) if isinstance(row, dict) and "v_id" in row}
    if target_pid not in by_id:
        raise GraphError(f"Live tg_hipporag_ppr vectorSearch did not return target passage {target_pid}.")
    target_attrs = by_id[target_pid].get("attributes", {})
    vec_sim = float(target_attrs.get("@vec_sim", 0.0))
    if vec_sim <= 0.95:
        raise GraphError(f"Expected self-similarity > 0.95 for {target_pid}, got {vec_sim}.")

    for row in vertices(payload, "rows"):
        rid = row.pop("id")
        if row != passages.get(rid):
            raise GraphError(f"Live tg_hipporag_ppr passage attributes differ from corpus for {rid}.")

    return {
        "checked_passage_id": target_pid,
        "self_vec_sim": round(vec_sim, 6),
        "returned_rows": len(by_id),
        "bridge_entities": len(payload.get("bridge_entities", [])),
    }


def event_series_text(series_attrs: dict[str, Any], sample_labels: list[str] | tuple[str, ...] = ()) -> str:
    """Format an EventSeries vertex + sample source labels for semantic HNSW embedding."""
    parts = [
        str(series_attrs.get("season") or ""),
        "Olympics",
        str(series_attrs.get("sport") or ""),
        str(series_attrs.get("discipline") or ""),
        str(series_attrs.get("gender") or ""),
        str(series_attrs.get("event_format") or ""),
        str(series_attrs.get("event_class") or ""),
        str(series_attrs.get("event_name") or ""),
    ]
    base = " ".join(p.strip() for p in parts if p and p.strip())
    labels = sorted({lbl.strip() for lbl in sample_labels if isinstance(lbl, str) and lbl.strip()})[:4]
    return f"{base} ({'; '.join(labels)})" if labels else base


def build_event_series_embeddings(
    corpus: Dataset,
    cache_dir: Path,
    local_cfg: LocalModelSettings,
    *,
    embedder: LocalEmbedder | None = None,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Compute or load cached float32 embeddings for all EventSeries vertices."""
    series_map = corpus.vertices.get("EventSeries", {})
    if not series_map:
        return {}, {"cache_hit": True, "series": 0, "embed_model": local_cfg.embed_model, "embed_dim": local_cfg.embed_dim}

    event_to_series = {ev_id: s_id for s_id, ev_id in corpus.edges.get("SeriesHasEvent", ())}
    labels_by_series: dict[str, set[str]] = defaultdict(set)
    for rec in corpus.vertices.get("EventRecord", {}).values():
        ev_id = rec.get("event_id")
        lbl = rec.get("source_label")
        if ev_id in event_to_series and isinstance(lbl, str) and lbl.strip():
            labels_by_series[event_to_series[ev_id]].add(lbl.strip())

    ordered_ids = sorted(series_map)
    texts = [event_series_text(series_map[sid], sorted(labels_by_series.get(sid, ()))) for sid in ordered_ids]

    digest = hashlib.sha256()
    digest.update(json.dumps(["event_series", local_cfg.embed_model, local_cfg.embed_dim], ensure_ascii=False).encode() + b"\n")
    for sid, text in zip(ordered_ids, texts, strict=True):
        digest.update(json.dumps([sid, text], ensure_ascii=False).encode() + b"\n")
    cache_key = digest.hexdigest()

    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / f"event_series_{cache_key}.json"
    npz_path = cache_dir / f"event_series_{cache_key}.npz"

    if meta_path.is_file() and npz_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("cache_key") == cache_key
                and meta.get("embed_model") == local_cfg.embed_model
                and meta.get("embed_dim") == local_cfg.embed_dim
                and meta.get("series_ids") == ordered_ids
            ):
                with np.load(npz_path) as data:
                    arr = data["vectors"]
                if arr.shape == (len(ordered_ids), local_cfg.embed_dim) and np.isfinite(arr).all():
                    vectors = {sid: row.tolist() for sid, row in zip(ordered_ids, arr, strict=True)}
                    return vectors, {
                        "cache_hit": True,
                        "cache_key": cache_key,
                        "embed_model": local_cfg.embed_model,
                        "embed_dim": local_cfg.embed_dim,
                        "series": len(ordered_ids),
                    }
        except (ValueError, KeyError, OSError):
            pass

    active_embedder = embedder or get_embedder(local_cfg)
    raw_vectors = active_embedder.embed_passages(texts, batch_size=32, sort_by_length=True)
    arr = np.asarray(raw_vectors, dtype=np.float32)
    if arr.shape != (len(ordered_ids), local_cfg.embed_dim) or not np.isfinite(arr).all():
        raise ValueError("Computed EventSeries embeddings failed shape or finiteness check.")

    with NamedTemporaryFile(dir=cache_dir, suffix=".npz.tmp", delete=False) as tmp_npz:
        tmp_npz_path = Path(tmp_npz.name)
        np.savez(tmp_npz, vectors=arr)
    tmp_npz_path.replace(npz_path)

    manifest = {
        "cache_key": cache_key,
        "embed_model": local_cfg.embed_model,
        "embed_dim": local_cfg.embed_dim,
        "series_ids": ordered_ids,
    }
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache_dir, suffix=".json.tmp", delete=False) as tmp_meta:
        tmp_meta_path = Path(tmp_meta.name)
        tmp_meta.write(json.dumps(manifest, ensure_ascii=False) + "\n")
    tmp_meta_path.replace(meta_path)

    vectors = {sid: row.tolist() for sid, row in zip(ordered_ids, arr, strict=True)}
    return vectors, {
        "cache_hit": False,
        "cache_key": cache_key,
        "embed_model": local_cfg.embed_model,
        "embed_dim": local_cfg.embed_dim,
        "series": len(ordered_ids),
        "device": active_embedder.device,
    }


def upload_event_series_embeddings(
    conn: TigerGraphConnection,
    embeddings: dict[str, list[float]],
    *,
    attr: str = "emb",
    dim: int = 512,
    wait_timeout_s: int = 120,
) -> dict[str, Any]:
    """Batch-upsert EventSeries vector attributes and wait for HNSW index readiness."""
    if not embeddings:
        return {"uploaded": 0, "vector_ready": True}
    batch: dict[str, dict[str, Any]] = {}
    size = count = uploaded = 0
    for sid, vec in sorted(embeddings.items()):
        if len(vec) != dim or not all(math.isfinite(x) for x in vec):
            raise ValueError(f"EventSeries {sid} has invalid embedding vector.")
        rounded = [round(float(x), 6) for x in vec]
        entry = {attr: {"value": rounded}}
        row_size = len(json.dumps({sid: entry})) + 12
        if count and size + row_size > MAX_VECTOR_PAYLOAD:
            _upsert_batch(conn, {"vertices": {"EventSeries": batch}}, count)
            uploaded += count
            batch = {}
            size = count = 0
        batch[sid] = entry
        size += row_size
        count += 1
    if count:
        _upsert_batch(conn, {"vertices": {"EventSeries": batch}}, count)
        uploaded += count

    deadline = monotonic() + wait_timeout_s
    ready = False
    while monotonic() < deadline:
        if conn.getVectorStatus("EventSeries", attr):
            ready = True
            break
        sleep(1.0)
    if not ready:
        raise GraphError(f"TigerGraph EventSeries.{attr} HNSW index did not become ready within {wait_timeout_s}s.")
    return {"uploaded": uploaded, "vector_ready": True}
