"""Universal 5-rule bi-temporal epistemic claim resolver (zero per-predicate authority tables)."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from .values import normalized

SOURCE_CLASS_TIERS: dict[str, int] = {
    "official_decision": 5,
    "official_record": 4,
    "official_schedule": 3,
    "provisional_display": 2,
    "official_draft": 2,
    "legacy_or_partial_feed": 2,
    "secondary_media": 1,
    "informal_or_witness": 0,
    "model_or_speculation": 0,
}

NON_ESTABLISHING_MODALITIES = frozenset({"estimated", "speculative", "incomplete"})
PRELIMINARY_MODALITIES = frozenset({"draft", "provisional"})
PRELIMINARY_SOURCE_CLASSES = frozenset({"official_draft", "provisional_display"})
STALE_TARGET_MODALITIES = frozenset({"draft", "provisional", "incomplete"})
STALE_TARGET_SOURCE_CLASSES = frozenset({"official_draft", "provisional_display", "legacy_or_partial_feed"})
UNAVAILABLE_MODALITIES = frozenset({"unavailable", "absence_of_record"})
SECONDS_PER_DAY = 86_400


def source_tier(row: dict[str, Any]) -> int:
    """Rule 1: Universal source-class prior modulated by claim modality."""
    modality = row.get("modality", "")
    if modality in NON_ESTABLISHING_MODALITIES:
        return 0
    cls = row.get("source_class", "")
    tier = SOURCE_CLASS_TIERS.get(cls, 0)
    if cls == "official_decision" and modality not in {"certified", "binding", *UNAVAILABLE_MODALITIES}:
        return 4
    return tier


def cutoff(mode: str, at: str | None) -> tuple[str | None, int]:
    """Validate bi-temporal mode and convert an explicit ISO-8601 cutoff to UTC epoch."""
    if mode == "current" and at is None:
        return None, -1
    if mode not in ("known_by", "valid_at") or not isinstance(at, str):
        raise ValueError("Use current without a timestamp, or known_by or valid_at with an ISO 8601 timestamp.")
    try:
        parsed = datetime.fromisoformat(at)
        if parsed.utcoffset() is None:
            raise ValueError
        utc = parsed.astimezone(UTC)
        if utc.timestamp() < 0:
            raise ValueError
    except (ValueError, OverflowError):
        raise ValueError("Use a cutoff at or after the Unix epoch with an explicit timezone offset.") from None
    return utc.isoformat(), int(utc.timestamp())


def temporal_applicability(row: dict[str, Any], mode: str, when: int) -> str:
    """Rule 2: Evaluate valid-time window [valid_from_epoch, valid_until_epoch)."""
    start = row.get("valid_from_epoch", -1)
    end = row.get("valid_until_epoch", -1)
    if mode == "current":
        return "outside_valid_time" if end >= 0 else "eligible"
    if (end >= 0 and when >= end) or (start >= 0 and when < start):
        return "outside_valid_time"
    if mode == "valid_at":
        if start < 0 and end < 0:
            return "valid_time_unknown"
        observed_at = row.get("observed_at", "")
        effective_from = row.get("effective_from", "")
        published_epoch = row.get("published_epoch", 0)
        if len(observed_at) == 10 and not effective_from and when < min(start + SECONDS_PER_DAY, published_epoch):
            return "valid_time_unknown"
    return "eligible"


def _resolve_group(group_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Rule 5: Resolve a single (topic_key, population_scope) group after global Rules 1–4."""
    topic_key = group_rows[0].get("topic_key", "")
    population_scope = group_rows[0].get("population_scope", "")
    active = [r for r in group_rows if r["disposition"] == "eligible" and r["tier"] > 0]

    if not active:
        has_non_est = any(r["disposition"] == "eligible" and r["tier"] == 0 for r in group_rows)
        for r in group_rows:
            if r["disposition"] == "eligible":
                r["disposition"] = "non_establishing"
        return {
            "topic_key": topic_key,
            "population_scope": population_scope,
            "state": "no_authoritative_evidence" if has_non_est else "no_applicable_claims",
            "value_text": None,
            "highest_tier": 0,
            "supporting_claim_ids": [],
            "supporting_doc_ids": [],
        }

    highest = max(r["tier"] for r in active)
    strongest = [r for r in active if r["tier"] == highest]
    unavailable = [r for r in strongest if r.get("modality") in UNAVAILABLE_MODALITIES]
    concrete = [r for r in strongest if r.get("modality") not in UNAVAILABLE_MODALITIES and str(r.get("value_text", "")).strip()]

    for r in group_rows:
        if r["disposition"] == "eligible" and r["tier"] == 0:
            r["disposition"] = "non_establishing"
        elif r["disposition"] == "eligible" and r["tier"] < highest:
            r["disposition"] = "lower_tier"

    if unavailable and not concrete:
        for r in unavailable:
            r["disposition"] = "unconfirmed_or_unavailable"
        for r in strongest:
            if r["disposition"] == "eligible":
                r["disposition"] = "unconfirmed_or_unavailable"
        return {
            "topic_key": topic_key,
            "population_scope": population_scope,
            "state": "unconfirmed_or_unavailable",
            "value_text": None,
            "highest_tier": highest,
            "supporting_claim_ids": sorted(r["claim_id"] for r in strongest),
            "supporting_doc_ids": sorted({r["doc_id"] for r in strongest}),
        }

    distinct_values: dict[str, str] = {}
    for r in concrete:
        val = str(r.get("value_text", "")).strip()
        distinct_values.setdefault(normalized(val), val)

    distinct_docs = {r["doc_id"] for r in concrete}
    if len(distinct_values) == 1 or len(distinct_docs) == 1:
        chosen_val = "; ".join(distinct_values.values())
        all_prelim = all(
            r.get("modality") in PRELIMINARY_MODALITIES or r.get("source_class") in PRELIMINARY_SOURCE_CLASSES
            for r in concrete
        )
        if all_prelim:
            state, disp = "provisional", "provisional"
        elif highest == 1:
            state, disp = "reported_only", "reported_only"
        else:
            state, disp = "resolved", "authoritative"
        for r in strongest:
            r["disposition"] = disp if r in concrete else "lower_tier"
        return {
            "topic_key": topic_key,
            "population_scope": population_scope,
            "state": state,
            "value_text": chosen_val,
            "highest_tier": highest,
            "supporting_claim_ids": sorted(r["claim_id"] for r in concrete),
            "supporting_doc_ids": sorted(distinct_docs),
        }

    for r in strongest:
        r["disposition"] = "conflicting"
    return {
        "topic_key": topic_key,
        "population_scope": population_scope,
        "state": "conflicting",
        "value_text": None,
        "highest_tier": highest,
        "supporting_claim_ids": sorted(r["claim_id"] for r in strongest),
        "supporting_doc_ids": sorted({r["doc_id"] for r in strongest}),
    }


def resolve_ledger(
    rows: list[dict[str, Any]],
    mode: str = "current",
    at: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply the 5 universal bi-temporal epistemic rules across an entire claim dossier."""
    _, when = cutoff(mode, at)
    filtered = [
        {
            **row,
            "tier": source_tier(row),
            "disposition": temporal_applicability(row, mode, when),
        }
        for row in rows
        if mode != "known_by" or row["published_epoch"] <= when
    ]
    visible_ids = {r["claim_id"] for r in filtered}
    for row in filtered:
        row["links"] = [link for link in row.get("links", ()) if link["related_id"] in visible_ids]

    eligible = {r["claim_id"]: r for r in filtered if r["disposition"] == "eligible"}

    # Rule 3: Global supersession across eligible claims
    superseded_ids: set[str] = set()
    for row in eligible.values():
        if row["tier"] <= 0:
            continue
        for link in row["links"]:
            if link["relation"] == "supersedes" and link["related_id"] in eligible:
                target = eligible[link["related_id"]]
                if row["tier"] >= target["tier"]:
                    superseded_ids.add(target["claim_id"])
    for cid in superseded_ids:
        eligible[cid]["disposition"] = "superseded"

    # Rule 4: Global stale repetition across eligible claims (regardless of publication date)
    for row in eligible.values():
        if row["claim_id"] in superseded_ids:
            continue
        if row["tier"] > 2 and row.get("source_class") not in {"secondary_media", "informal_or_witness", "model_or_speculation"}:
            continue
        for link in row["links"]:
            if link["relation"] == "repeats" and link["related_id"] in eligible:
                target = eligible[link["related_id"]]
                if (
                    target["claim_id"] in superseded_ids
                    or target.get("modality") in STALE_TARGET_MODALITIES
                    or target.get("source_class") in STALE_TARGET_SOURCE_CLASSES
                ):
                    row["disposition"] = "stale_repetition"
                    break

    # Rule 5: Group by (topic_key, normalized(population_scope)) and resolve each group
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in filtered:
        key = (row.get("topic_key", ""), normalized(row.get("population_scope", "")))
        grouped[key].append(row)

    verdicts = [_resolve_group(grouped[key]) for key in sorted(grouped)]
    return filtered, verdicts
