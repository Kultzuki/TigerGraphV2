"""Universal 5-rule bi-temporal epistemic claim resolver (zero per-predicate authority tables)."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime, timedelta
import re
from typing import Any

from .source_records import parse_timestamp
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
    # Publication time and effective time differ: a notice already published at `when` that takes
    # effect later is a known announcement, not a fact in force (known_by only shows published rows).
    if start > when and (mode == "known_by" or 0 < row.get("published_epoch", 0) <= when):
        return "announced_future"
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


def _scalar_number(value: str) -> float | None:
    """The number stated by a scalar numeric value ("28", "1,204 entries", "9.58 s"), else None."""
    val = value.strip()
    if not val or _ISO_CLOCK_RE.match(val) or not _NUMERIC_VALUE_RE.fullmatch(val):
        return None
    lead = _LEADING_NUMBER_RE.match(val)
    return float(lead.group(0).replace(",", "")) if lead else None


def _event_ids(row: dict[str, Any]) -> list[str]:
    return sorted({e for e in row.get("event_ids") or () if isinstance(e, str) and e})


def _split_by_event(bucket: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split one (topic_key, population_scope) bucket into groups about the same linked event.

    Claims whose event links overlap belong to one group. A claim with no event link joins the bucket's
    only event group, or, when there are several, the one event group its claim links (supersedes,
    repeats, ...) point to or come from. Otherwise it cannot be attributed to one event and the
    unattributed claims resolve as a separate group. Bucket order is preserved within each group.
    """
    parent: dict[str, str] = {}

    def find(e: str) -> str:
        while parent[e] != e:
            parent[e] = parent[parent[e]]
            e = parent[e]
        return e

    for row in bucket:
        ids = _event_ids(row)
        for e in ids:
            parent.setdefault(e, e)
        for e in ids[1:]:
            parent[find(e)] = find(ids[0])

    if len({find(e) for e in parent}) <= 1:
        return [bucket]

    group_of = {row["claim_id"]: find(ids[0]) for row in bucket if (ids := _event_ids(row))}
    related: dict[str, set[str]] = defaultdict(set)
    for row in bucket:
        for link in row.get("links") or ():
            related[row["claim_id"]].add(link.get("related_id"))
            related[link.get("related_id")].add(row["claim_id"])

    members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unattributed: list[dict[str, Any]] = []
    for row in bucket:
        root = group_of.get(row["claim_id"])
        if root is None:
            linked_roots = {group_of[c] for c in related[row["claim_id"]] if c in group_of}
            root = linked_roots.pop() if len(linked_roots) == 1 else None
        (members[root] if root is not None else unattributed).append(row)
    groups = sorted(members.values(), key=lambda g: sorted({e for r in g for e in _event_ids(r)}))
    return [*groups, unattributed] if unattributed else groups


def _resolve_group(group_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Rule 5: Resolve a single (topic_key, population_scope, linked event) group after global Rules 1–4."""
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
    # One record may list several co-existing values (tied medalists, several names), but two different
    # numbers for one scalar topic/scope/event contradict each other even inside a single record.
    numbers = {_scalar_number(val) for val in distinct_values.values()}
    scalar_contradiction = len(numbers) > 1 and None not in numbers
    if len(distinct_values) == 1 or (len(distinct_docs) == 1 and not scalar_contradiction):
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

    # Rule 5: Group by (topic_key, normalized(population_scope), linked event) and resolve each group
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in filtered:
        key = (row.get("topic_key", ""), normalized(row.get("population_scope", "")))
        grouped[key].append(row)

    verdicts = []
    for key in sorted(grouped):
        groups = _split_by_event(grouped[key])
        for group in groups:
            active = [r for r in group if r["disposition"] != "announced_future"]
            resolved = [_resolve_group(active)] if active else []
            future: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for row in group:
                if row["disposition"] == "announced_future":
                    future[row["valid_from_epoch"]].append(row)
            for start, scheduled in sorted(future.items()):
                # Resolve only already-published notices at their effective instant. Their authority
                # and any revisions apply to that schedule, without replacing the current fact.
                effective = datetime.fromtimestamp(start, UTC).isoformat()
                _, schedules = resolve_ledger(scheduled, "valid_at", effective)
                resolved.extend({**v, "state": "announced_future", "scheduled_state": v["state"],
                                 "effective_from": effective} for v in schedules)
            for verdict in resolved:
                if any(_event_ids(r) for r in group):
                    verdict["event_ids"] = sorted({e for r in group for e in _event_ids(r)})
                verdicts.append(verdict)
    return filtered, verdicts


_INAPPLICABLE_DISPOSITIONS = frozenset({"outside_valid_time", "valid_time_unknown", "announced_future"})
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d\d-\d\d$")
_ISO_CLOCK_RE = re.compile(r"^(?:\d{4}-\d\d-\d\d(?:[ T]\d\d:\d\d|\b)|\d{1,2}:\d\d(?::\d\d)?(?:\.\d+)?$)")
_NUMERIC_VALUE_RE = re.compile(
    r"^[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*%|\s+\([^)]+\)|\s+[A-Za-z][A-Za-z -]{0,24})?$"
)
_LEADING_NUMBER_RE = re.compile(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?")
_COUNT_TOPIC_WORDS = frozenset({
    "athlete", "athletes", "badge", "badges", "competitor", "competitors",
    "count", "counts", "entries", "entry", "medal", "medals", "nation", "nations",
    "nonstarter", "nonstarters", "number", "participant", "participants",
    "size", "slot", "slots", "starter", "starters", "team", "teams", "total",
    "withdrawal", "withdrawals",
})
_MONTHS: dict[str, int] = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6,
    "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_TZ_PART = r"(?:(?:[A-Za-z]{2,5}\s*)?\((?:UTC|GMT)[+\-\u2212\u2013]\d\d:\d\d\)|[+\-\u2212\u2013]\d\d:\d\d|[Zz](?!\w)|[A-Za-z]{2,5}(?!\w))"
_EMBEDDED_ISO_TS_RE = re.compile(
    rf"\d{{4}}-\d\d-\d\d[ T]\d\d:\d\d(?::\d\d)?(?:\s*{_TZ_PART})"
)
_PROSE_DMY_TS_RE = re.compile(
    rf"\b(\d{{1,2}})\s+({_MONTH_ALT})\s+(\d{{4}})(?:,\s*|\s+(?:at\s+)?)(\d{{1,2}}:\d\d(?::\d\d)?)\s*({_TZ_PART})",
    re.IGNORECASE,
)
_PROSE_MDY_TS_RE = re.compile(
    rf"\b({_MONTH_ALT})\s+(\d{{1,2}}),?\s+(\d{{4}})(?:,\s*|\s+(?:at\s+)?)(\d{{1,2}}:\d\d(?::\d\d)?)\s*({_TZ_PART})",
    re.IGNORECASE,
)
_PROSE_TIME_DMY_TS_RE = re.compile(
    rf"\b(\d{{1,2}}:\d\d(?::\d\d)?)\s*({_TZ_PART})(?:,\s*|\s+on\s+)(\d{{1,2}})\s+({_MONTH_ALT})\s+(\d{{4}})\b",
    re.IGNORECASE,
)
_SPACE_BEFORE_OFFSET_RE = re.compile(r"\s+([+\-\u2212\u2013]\d\d:\d\d|[Zz])$")


def _try_parse_instant(raw_display: str, parse_candidate: str) -> tuple[str, str, int, tuple[int, int, int]] | None:
    candidate = _SPACE_BEFORE_OFFSET_RE.sub(r"\1", parse_candidate.strip())
    try:
        moment, tz = parse_timestamp(candidate)
    except ValueError:
        return None
    utc_dt = datetime.fromisoformat(moment.iso).astimezone(UTC)
    local_dt = utc_dt.astimezone(tz)
    offset_seconds = int((tz.utcoffset(None) or timedelta(0)).total_seconds())
    return (
        raw_display.strip(),
        utc_dt.strftime("%Y-%m-%dT%H:%MZ"),
        offset_seconds,
        (local_dt.hour, local_dt.minute, local_dt.second),
    )


def _pad_hms(hms: str) -> str:
    parts = hms.split(":")
    return ":".join([f"{int(parts[0]):02d}", *parts[1:]])


def _extract_timestamps(text: str) -> list[tuple[str, str, int, tuple[int, int, int]]]:
    cleaned = text.strip()
    if not cleaned or _DATE_ONLY_RE.fullmatch(cleaned):
        return []
    direct = _try_parse_instant(cleaned, cleaned)
    if direct is not None:
        return [direct]

    found: list[tuple[int, tuple[str, str, int, tuple[int, int, int]]]] = []
    seen_spans: list[tuple[int, int]] = []

    def _record(start: int, end: int, raw: str, candidate: str) -> None:
        if any(not (end <= s or start >= e) for s, e in seen_spans):
            return
        parsed = _try_parse_instant(raw, candidate)
        if parsed is not None:
            seen_spans.append((start, end))
            found.append((start, parsed))

    for m in _EMBEDDED_ISO_TS_RE.finditer(cleaned):
        _record(m.start(), m.end(), m.group(0), m.group(0))

    for m in _PROSE_DMY_TS_RE.finditer(cleaned):
        day, month_name, year, hms, tz_part = m.groups()
        month = _MONTHS[month_name.casefold()]
        cand = f"{year}-{month:02d}-{int(day):02d} {_pad_hms(hms)} {tz_part.strip()}"
        _record(m.start(), m.end(), m.group(0), cand)

    for m in _PROSE_MDY_TS_RE.finditer(cleaned):
        month_name, day, year, hms, tz_part = m.groups()
        month = _MONTHS[month_name.casefold()]
        cand = f"{year}-{month:02d}-{int(day):02d} {_pad_hms(hms)} {tz_part.strip()}"
        _record(m.start(), m.end(), m.group(0), cand)

    for m in _PROSE_TIME_DMY_TS_RE.finditer(cleaned):
        hms, tz_part, day, month_name, year = m.groups()
        month = _MONTHS[month_name.casefold()]
        cand = f"{year}-{month:02d}-{int(day):02d} {_pad_hms(hms)} {tz_part.strip()}"
        _record(m.start(), m.end(), m.group(0), cand)

    found.sort(key=lambda item: item[0])
    return [item[1] for item in found]


def _pub_label(row: dict[str, Any]) -> str:
    pub_at = str(row.get("published_at") or "").strip()
    if pub_at:
        return pub_at
    pub_epoch = row.get("published_epoch")
    if isinstance(pub_epoch, int) and pub_epoch >= 0:
        return f"epoch {pub_epoch}"
    return "unknown"


def _is_numeric_or_count_claim(row: dict[str, Any]) -> bool:
    val = str(row.get("value_text") or "").strip()
    if not val or _ISO_CLOCK_RE.match(val):
        return False
    if _NUMERIC_VALUE_RE.fullmatch(val):
        return True
    topic_tokens = set(re.split(r"[^a-z0-9]+", str(row.get("topic_key") or "").casefold()))
    return bool(topic_tokens & _COUNT_TOPIC_WORDS) and any(ch.isdigit() for ch in val)


def build_resolution_notes(
    annotated_claims: list[dict[str, Any]],
    verdicts: list[dict[str, Any]],
    *,
    mode: str = "current",
    at: str | None = None,
) -> list[str]:
    """Compute deterministic epistemic, timezone, lineage, scope, and absence notes from visible claims."""
    del mode, at
    if not annotated_claims:
        return []

    notes: list[str] = []
    applicable = [c for c in annotated_claims if c.get("disposition") not in _INAPPLICABLE_DISPOSITIONS]
    by_claim_id = {c["claim_id"]: c for c in annotated_claims if c.get("claim_id")}

    # 1. Authority Order across visible applicable documents
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in applicable:
        doc_id = str(row.get("doc_id") or "").strip()
        if doc_id:
            by_doc[doc_id].append(row)
    if by_doc:
        ranked_docs: list[tuple[int, int, str, str]] = []
        for doc_id, doc_claims in by_doc.items():
            best = max(doc_claims, key=lambda c: (int(c.get("tier", 0)), str(c.get("source_class") or "")))
            max_tier = int(best.get("tier", 0))
            source_class = str(best.get("source_class") or "unknown")
            min_pub = min(int(c.get("published_epoch", 0)) for c in doc_claims)
            ranked_docs.append((-max_tier, min_pub, doc_id, source_class))
        ranked_docs.sort()
        chain = " > ".join(
            f"{doc_id} ({source_class}, tier {-neg_tier})"
            for neg_tier, _, doc_id, source_class in ranked_docs
        )
        notes.append(f"Authority order: {chain}")

    # 2. Cross-Timezone Same-UTC-Instant Equivalence
    utc_instants: dict[str, dict[str, tuple[str, int]]] = defaultdict(dict)
    for row in applicable:
        doc_id = str(row.get("doc_id") or "").strip()
        if not doc_id:
            continue
        for field_name in ("value_text", "exact_quote", "effective_from", "effective_until", "observed_at", "published_at"):
            val = row.get(field_name)
            if not isinstance(val, str) or not val.strip():
                continue
            for raw_ts, utc_key, offset_sec, local_hms in _extract_timestamps(val):
                if local_hms == (0, 0, 0) and (
                    field_name in {"published_at", "observed_at", "effective_from", "effective_until"}
                    or utc_key.endswith("T00:00Z")
                ):
                    continue
                utc_instants[utc_key].setdefault(doc_id, (raw_ts, offset_sec))

    for utc_key in sorted(utc_instants):
        doc_entries = utc_instants[utc_key]
        if len(doc_entries) < 2 or len({offset for _, offset in doc_entries.values()}) < 2:
            continue
        parts = [f"{doc_id} ({raw_ts})" for doc_id, (raw_ts, _) in sorted(doc_entries.items())]
        joined = f"{parts[0]} and {parts[1]}" if len(parts) == 2 else f"{', '.join(parts[:-1])}, and {parts[-1]}"
        notes.append(
            f"Same UTC instant {utc_key} stated by {joined} — these describe the exact same moment, not a delay or discrepancy."
        )

    # 3. Supersession & Stale Repetition Lineage
    supersessions: dict[tuple[str, str, str], tuple[int, str, int, str]] = {}
    stale_reps: dict[tuple[str, str], tuple[str, str]] = {}
    for src in applicable:
        src_doc = str(src.get("doc_id") or "").strip()
        if not src_doc:
            continue
        for link in src.get("links", ()):
            rel = link.get("relation")
            tgt = by_claim_id.get(link.get("related_id", ""))
            if tgt is None:
                continue
            tgt_doc = str(tgt.get("doc_id") or "").strip()
            if not tgt_doc:
                continue
            if rel == "supersedes" and int(src.get("tier", 0)) >= int(tgt.get("tier", 0)) and tgt.get("disposition") == "superseded":
                topic = str(tgt.get("topic_key") or src.get("topic_key") or "unknown")
                supersessions.setdefault(
                    (src_doc, tgt_doc, topic),
                    (int(src.get("tier", 0)), _pub_label(src), int(tgt.get("tier", 0)), _pub_label(tgt)),
                )
            elif rel == "repeats" and src.get("disposition") == "stale_repetition":
                stale_reps.setdefault((src_doc, tgt_doc), (_pub_label(src), _pub_label(tgt)))

    for (src_doc, tgt_doc, topic), (t1, p1, t2, p2) in sorted(supersessions.items()):
        notes.append(
            f"Supersession: {src_doc} (tier {t1}, published {p1}) supersedes {tgt_doc} (tier {t2}, published {p2}) on '{topic}'."
        )
    for (src_doc, tgt_doc), (p1, p2) in sorted(stale_reps.items()):
        notes.append(
            f"Stale repetition: {src_doc} (published {p1}) repeats provisional/superseded data from {tgt_doc} (published {p2}); publication recency does not confer authority."
        )

    # 4. Population Scope Separation across numeric/count claims
    scopes: dict[str, str] = {}
    for row in applicable:
        scope = str(row.get("population_scope") or "").strip()
        if scope and _is_numeric_or_count_claim(row):
            scopes.setdefault(normalized(scope), scope)
    if len(scopes) >= 2:
        scope_list = ", ".join(sorted(scopes.values(), key=str.casefold))
        notes.append(
            f"Distinct population scopes present: {scope_list} — report each figure strictly under its own scope and never conflate them."
        )

    # 5. Unavailability / Absence Warnings
    unavail_docs: dict[str, set[str]] = defaultdict(set)
    for verdict in verdicts:
        if verdict.get("state") not in {"unconfirmed_or_unavailable", "no_authoritative_evidence"}:
            continue
        topic = str(verdict.get("topic_key") or "").strip()
        if not topic:
            continue
        docs = {str(d).strip() for d in (verdict.get("supporting_doc_ids") or ()) if str(d).strip()}
        if not docs:
            v_scope = normalized(str(verdict.get("population_scope") or ""))
            for row in applicable:
                if (
                    str(row.get("topic_key") or "").strip() == topic
                    and normalized(str(row.get("population_scope") or "")) == v_scope
                    and row.get("disposition") in {"non_establishing", "unconfirmed_or_unavailable"}
                ):
                    doc_id = str(row.get("doc_id") or "").strip()
                    if doc_id:
                        docs.add(doc_id)
        unavail_docs[topic].update(docs)

    for topic in sorted(unavail_docs):
        doc_list = ", ".join(sorted(unavail_docs[topic]))
        notes.append(
            f"Unconfirmed/unavailable for '{topic}' (docs: [{doc_list}]): absence of an official log entry does not prove non-occurrence, and informal/non-establishing accounts do not constitute confirmation."
        )

    # 6. Announced changes not yet in force (publication time precedes effective time)
    for verdict in verdicts:
        if verdict.get("state") != "announced_future":
            continue
        docs = ", ".join(verdict.get("supporting_doc_ids") or ()) or "no document"
        notes.append(
            f"Announced, not yet in force: '{verdict.get('topic_key')}' = {verdict.get('value_text')!r} takes effect "
            f"{verdict.get('effective_from')} ({docs}); until then the verdict in force for this topic still applies."
        )

    return notes
