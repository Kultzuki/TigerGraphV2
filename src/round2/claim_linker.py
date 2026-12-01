"""Cached, domain-agnostic cross-claim Graphiti linker with deterministic sanity guards."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .claim_resolution import source_tier
from .model import BuildModelClient
from .source_records import CLAIM_RELATIONS
from .values import normalized

LINK_SCHEMA_VERSION = 1

LINK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source_ref": {"type": "string"},
                    "relation": {"type": "string", "enum": list(CLAIM_RELATIONS)},
                    "target_ref": {"type": "string"},
                    "rationale": {"type": "string"},
                },
                "required": ["source_ref", "relation", "target_ref", "rationale"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["edges"],
    "additionalProperties": False,
}

LINK_SYSTEM_PROMPT = """You are a domain-agnostic epistemic graph linker.
Given a cluster of extracted claims from multiple source documents about shared entities/events (each labeled `C1`, `C2`, ...), emit ONLY cross-document directed edges (`source_ref`, `relation`, `target_ref`, `rationale`) that are clearly supported by the claims' content, provenance, and timestamps.

Relation semantics (direction is `source_ref -> target_ref`):
1. `supersedes`: `source` is a later or higher/equal-authority official decision, assignment, or binding bulletin that replaces or overrides `target` (such as an earlier draft, provisional display, open review/query, or earlier schedule).
2. `repeats`: `source` is a secondary/informal/automated report, blog, newsletter, ticketing email, or aggregator that recycles or echoes an earlier `target` (such as a provisional display, draft, open query, old schedule, or legacy feed) — EVEN IF `source` was published AFTER a superseding official ruling.
3. `contradicts`: `source` and `target` make incompatible assertions about the SAME underlying topic AND the SAME population/scope. Do NOT emit `contradicts` when two claims measure different populations (e.g. registered entries vs actual starters, or scanned badges vs starters) or express the same instant in different timezones.
4. `corroborates`: `source` and `target` are independent sources confirming the same underlying fact (including the same instant expressed in different timezones).
5. `clarifies`: `source` is an official audit, governing rule, format limitation note, or distinct-population measurement that explains a discrepancy, feed truncation, non-retroactive rule, or unconfirmed report in `target`.

Rules:
- Never link a claim to itself or to another claim from the same `doc_id`.
- Never emit `contradicts` or `corroborates` between claims about two different events/competitions unless they address a shared cross-event fact (such as a transfer, eligibility rule, or personal relationship).
- Always emit `repeats` when a later secondary, informal, or automated claim restates the value of or cites an earlier draft, provisional display, open query, or superseded schedule.
- Only use valid refs present in the input (`C1`, `C2`, ...).
- Omit speculative or weak edges."""


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


LINK_PROMPT_SHA256 = hashlib.sha256((LINK_SYSTEM_PROMPT + _canonical(LINK_SCHEMA)).encode()).hexdigest()


def build_claim_clusters(
    claims_by_id: dict[str, dict[str, Any]],
    subjects_by_claim: dict[str, tuple[tuple[str, str], ...]],
) -> list[tuple[str, list[str]]]:
    """Group claims into deterministic per-anchor clusters spanning >=2 documents."""
    by_anchor: dict[str, list[str]] = defaultdict(list)
    by_person: dict[str, list[str]] = defaultdict(list)
    unlinked_ids: list[str] = []

    for cid, claim in sorted(claims_by_id.items()):
        subjects = subjects_by_claim.get(cid, ())
        if subjects:
            for kind, sid in subjects:
                if kind == "Event":
                    by_anchor[f"Event:{sid}"].append(cid)
                elif kind == "Person":
                    by_person[sid].append(cid)
        else:
            unlinked_ids.append(cid)

    # Only include a Person cluster when claims are event-agnostic/cross-event or share <=1 event.
    # Avoid merging disjoint single-event claims from unrelated competitions for the same athlete.
    for pid, pcids in sorted(by_person.items()):
        event_sets = [
            {sid for kind, sid in subjects_by_claim.get(cid, ()) if kind == "Event"}
            for cid in pcids
        ]
        all_events = {eid for es in event_sets for eid in es}
        has_cross_or_agnostic = any(len(es) != 1 for es in event_sets)
        if has_cross_or_agnostic or len(all_events) <= 1:
            by_anchor[f"Person:{pid}"] = pcids

    # For completely out-of-graph claims, cluster by shared normalized entity mentions (>=4 chars)
    if unlinked_ids:
        ent_to_claims: dict[str, set[str]] = defaultdict(set)
        for cid in unlinked_ids:
            try:
                entities = json.loads(claims_by_id[cid].get("entity_names_json", "[]"))
            except ValueError:
                entities = []
            for ent in entities:
                if ent.get("kind") in {"person", "event", "organization", "location"}:
                    key = normalized(ent.get("name", ""))
                    if len(key) >= 4:
                        ent_to_claims[key].add(cid)
        # Connected components over unlinked claims (including multi-char entity substring containment)
        ent_keys = sorted(ent_to_claims)
        for i, k1 in enumerate(ent_keys):
            if len(k1) >= 6:
                for k2 in ent_keys[i + 1 :]:
                    if k1 in k2 or k2 in k1:
                        merged = ent_to_claims[k1] | ent_to_claims[k2]
                        ent_to_claims[k1] = merged
                        ent_to_claims[k2] = merged
        adj: dict[str, set[str]] = defaultdict(set)
        for group in ent_to_claims.values():
            if len(group) >= 2:
                sorted_g = sorted(group)
                for a in sorted_g:
                    adj[a].update(sorted_g)
        visited: set[str] = set()
        for cid in sorted(unlinked_ids):
            if cid in visited or cid not in adj:
                continue
            comp: list[str] = []
            stack = [cid]
            visited.add(cid)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in sorted(adj[cur]):
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            if len({claims_by_id[c]["doc_id"] for c in comp}) >= 2:
                by_anchor[f"Unlinked:{sorted(comp)[0]}"] = sorted(comp)

    seen_sets: set[tuple[str, ...]] = set()
    clusters: list[tuple[str, list[str]]] = []
    for anchor in sorted(by_anchor):
        cids = tuple(sorted(set(by_anchor[anchor])))
        if len({claims_by_id[c]["doc_id"] for c in cids}) < 2:
            continue
        if cids in seen_sets:
            continue
        seen_sets.add(cids)
        clusters.append((anchor, list(cids)))
    return clusters


def validate_links(
    ref_map: dict[str, dict[str, Any]],
    raw_edges: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Enforce deterministic cross-document, temporal, and tier invariants on proposed edges."""
    accepted: list[dict[str, str]] = []
    rejected: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    for edge in raw_edges:
        sref = str(edge.get("source_ref", "")).strip()
        tref = str(edge.get("target_ref", "")).strip()
        rel = str(edge.get("relation", "")).strip()
        if sref not in ref_map or tref not in ref_map or sref == tref or rel not in CLAIM_RELATIONS:
            rejected.append({**edge, "reject_reason": "invalid_ref_or_relation"})
            continue

        src = ref_map[sref]
        dst = ref_map[tref]
        if src["doc_id"] == dst["doc_id"]:
            rejected.append({**edge, "reject_reason": "same_document"})
            continue

        if rel == "supersedes":
            time_ok = (
                src["published_epoch"] >= dst["published_epoch"]
                or (src["valid_from_epoch"] > dst["valid_from_epoch"] >= 0)
            )
            src_tier = source_tier(src)
            dst_tier = source_tier(dst)
            if not time_ok or src_tier < dst_tier or src_tier < 2:
                rejected.append({**edge, "reject_reason": "invalid_supersedes_tier_or_time"})
                continue

        if rel == "repeats":
            if src["published_epoch"] < dst["published_epoch"]:
                rejected.append({**edge, "reject_reason": "backwards_repeats_timestamp"})
                continue

        key = (rel, src["id"], dst["id"])
        if key in seen:
            continue
        seen.add(key)
        accepted.append(
            {
                "relation": rel,
                "source_id": src["id"],
                "target_id": dst["id"],
                "source_doc_id": src["doc_id"],
                "target_doc_id": dst["doc_id"],
                "rationale": str(edge.get("rationale", "")).strip(),
            }
        )
    return accepted, rejected


class LLMClaimLinker:
    """Cached per-cluster LLM linker backed by BuildModelClient."""

    def __init__(self, client: BuildModelClient) -> None:
        self.client = client

    def model_info(self) -> dict[str, Any]:
        return {
            "model": self.client.model_name,
            "prompt_sha256": LINK_PROMPT_SHA256,
            "schema_version": LINK_SCHEMA_VERSION,
        }

    def _cluster_payload(
        self,
        cluster_claims: list[dict[str, Any]],
    ) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        ordered = sorted(cluster_claims, key=lambda c: (c["published_epoch"], c["doc_id"], c["id"]))
        ref_map: dict[str, dict[str, Any]] = {}
        items: list[dict[str, Any]] = []
        for idx, claim in enumerate(ordered, 1):
            ref = f"C{idx}"
            ref_map[ref] = claim
            items.append(
                {
                    "ref": ref,
                    "doc_id": claim["doc_id"],
                    "doc_title": claim.get("doc_title", ""),
                    "source_name": claim["source_name"],
                    "source_class": claim["source_class"],
                    "modality": claim["modality"],
                    "published_at": claim["published_at"],
                    "observed_at": claim["observed_at"],
                    "effective_from": claim["effective_from"],
                    "effective_until": claim["effective_until"],
                    "topic_key": claim["topic_key"],
                    "population_scope": claim["population_scope"],
                    "value_text": claim["value_text"],
                    "claim_summary": claim["claim_summary"],
                    "exact_quote": claim["exact_quote"],
                }
            )
        return ref_map, items

    def link_cluster_cached(
        self,
        anchor: str,
        cluster_claims: list[dict[str, Any]],
        cache_dir: Path,
    ) -> tuple[list[dict[str, str]], list[dict[str, Any]], bool]:
        ref_map, items = self._cluster_payload(cluster_claims)
        key_payload = {
            "schema_version": LINK_SCHEMA_VERSION,
            "model": self.client.model_name,
            "prompt_sha256": LINK_PROMPT_SHA256,
            "items": items,
        }
        key = hashlib.sha256(_canonical(key_payload).encode()).hexdigest()
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f"link-{key}.json"

        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("key") == key and isinstance(cached.get("edges"), list):
                accepted, rejected = validate_links(ref_map, cached["edges"])
                return accepted, rejected, True
        except (ValueError, KeyError, TypeError, FileNotFoundError):
            pass

        result = self.client.ask(
            "link_epistemic_claims",
            LINK_SYSTEM_PROMPT,
            {"anchor": anchor, "claims": items},
            LINK_SCHEMA,
        )
        raw_edges = result.get("edges", [])
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache_dir, suffix=".tmp", delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(_canonical({"key": key, "anchor": anchor, "edges": raw_edges}) + "\n")
        tmp.replace(path)
        accepted, rejected = validate_links(ref_map, raw_edges)
        return accepted, rejected, False

    def link_all(
        self,
        clusters: list[tuple[str, list[str]]],
        claims_by_id: dict[str, dict[str, Any]],
        cache_dir: Path,
        *,
        max_workers: int = 4,
    ) -> tuple[list[dict[str, str]], list[dict[str, Any]], int, int]:
        if not clusters:
            return [], [], 0, 0

        def run_one(item: tuple[str, list[str]]) -> tuple[list[dict[str, str]], list[dict[str, Any]], bool]:
            anchor, cids = item
            return self.link_cluster_cached(anchor, [claims_by_id[c] for c in cids], cache_dir)

        all_edges: list[dict[str, str]] = []
        all_rejected: list[dict[str, Any]] = []
        hits = misses = 0
        seen: set[tuple[str, str, str]] = set()

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for accepted, rejected, hit in pool.map(run_one, clusters):
                if hit:
                    hits += 1
                else:
                    misses += 1
                all_rejected.extend(rejected)
                for edge in accepted:
                    ekey = (edge["relation"], edge["source_id"], edge["target_id"])
                    if ekey not in seen:
                        seen.add(ekey)
                        all_edges.append(edge)

        all_edges.sort(key=lambda e: (e["relation"], e["source_id"], e["target_id"]))
        return all_edges, all_rejected, hits, misses
