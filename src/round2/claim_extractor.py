"""Cached, span-verified, domain-agnostic Graphiti-style epistemic claim extractor."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .corpus import Passage
from .model import BuildModelClient, InvalidDecision
from .source_records import (
    CLAIM_RELATIONS,
    ENTITY_KINDS,
    MODALITIES,
    MODALITY_SET,
    SOURCE_CLASSES,
    SOURCE_CLASS_SET,
    EntityMention,
    ExtractedClaim,
    Moment,
    SourceRecord,
    parse_optional_moment,
)

EXTRACTION_SCHEMA_VERSION = 1

EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "source_class": {"type": "string", "enum": list(SOURCE_CLASSES)},
        "document_domain": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic_key": {"type": "string"},
                    "claim_summary": {"type": "string"},
                    "population_scope": {"type": "string"},
                    "value_text": {"type": "string"},
                    "entities": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "kind": {"type": "string", "enum": sorted(ENTITY_KINDS)},
                            },
                            "required": ["name", "kind"],
                            "additionalProperties": False,
                        },
                    },
                    "modality": {"type": "string", "enum": list(MODALITIES)},
                    "observed_at": {"type": ["string", "null"]},
                    "effective_from": {"type": ["string", "null"]},
                    "effective_until": {"type": ["string", "null"]},
                    "references_earlier_source": {"type": "string"},
                    "relation_to_prior": {"type": "string", "enum": ["", *CLAIM_RELATIONS]},
                    "exact_quote": {"type": "string"},
                },
                "required": [
                    "topic_key",
                    "claim_summary",
                    "population_scope",
                    "value_text",
                    "entities",
                    "modality",
                    "observed_at",
                    "effective_from",
                    "effective_until",
                    "references_earlier_source",
                    "relation_to_prior",
                    "exact_quote",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": ["source_class", "document_domain", "claims"],
    "additionalProperties": False,
}

EXTRACTION_SYSTEM_PROMPT = """You are a precise, domain-agnostic epistemic information extractor for a bi-temporal knowledge graph.
Given a single source document with its publisher (`source_name`), publication timestamp (`published_at` and local offset), title, and body text, classify the source's universal epistemic tier and extract EVERY distinct atomic claim in the body.

1. Classify `source_class` into ONE universal tier based strictly on the document's stated publisher, provenance, and framing:
- `official_decision`: Signed, certified, binding, or final rulings, jury/inspector decisions, official venue assignments, federation transfer notices, or binding safety/operational bulletins.
- `official_record`: Official registries, entry certificates, registration extracts, signed logs, certified timing exports, gate/access logs, official operations audits, or official organization/delegation media desks speaking for their own official records/policies.
- `official_schedule`: Published official schedules or session timetables.
- `official_draft`: Explicitly preliminary/draft allocations, open queries/reviews, or unfinalized official notices.
- `provisional_display`: Live/provisional scoreboards or temporary display captures explicitly marked provisional.
- `legacy_or_partial_feed`: Automated data feeds or exports that explicitly state a legacy format or schema truncation limit (e.g., carrying only one item per category or fixture).
- `secondary_media`: Newsletters, bulletins, news roundups, third-party aggregators, blogs, tourism sites, or automated ticketing emails summarizing or repeating other sources.
- `informal_or_witness`: Fan posts, spectator blogs/voice notes, or volunteer notebooks.
- `model_or_speculation`: Analytical projections, statistical models, or explicit speculation/guesses.

2. Set `document_domain` to a concise 1–3 word lowercase domain/discipline label (e.g. "archery", "table tennis", "civil engineering", "public transit").

3. Extract atomic `claims` covering EVERY substantive assertion, rule, absence, or limitation explicitly stated in the body (do NOT invent unstated limitations or emit trivial meta-claims that merely repeat the document title/event label):
- `topic_key`: short generic snake_case topic (e.g. `venue`, `scheduled_start`, `previous_scheduled_start`, `actual_start`, `finishing_place`, `medalists`, `participant_count`, `entry_count`, `badge_count`, `split_time`, `finish_time`, `start_eligibility`, `sporting_nationality`, `prior_results_recredited`, `family_relationship`, `pause_exists`, `pause_duration_minutes`, `feed_limitation`, `maintenance_closure`, etc.).
- `population_scope`: explicitly distinguish different populations, slots, or contexts when applicable (e.g., `"registered_entries"`, `"actual_starters"`, `"scanned_competitor_badges"`, `"scanned_total_badges"`, `"reserve_slots"`, `"9000m_split"`, `"prior_results"`, `"1st_place"`, `"2nd_place"`, `"3rd_place"`, `"gold"`, `"silver"`, `"bronze"`, or `""` when general). Never conflate registered entries with actual starters or badge scans.
- `value_text`: concise normalized value (or `""` if `modality` is `unavailable` or `absence_of_record`). For timestamps/clocks in the text, preserve or normalize to UTC ISO-8601 when exact date+time+zone are given. When listing ranked/podium slots, put the named entity (not just a bare rank number) in `value_text` and the rank/slot in `population_scope`.
- `entities`: list `{name, kind}` for people, events/competitions, organizations, or locations referenced by this claim. Keep full names as written when present.
- `modality`: choose accurately:
  - `certified` / `binding`: explicitly certified, final, signed, or binding — including certified/recorded factual zeros or negatives (e.g. "no penalties were imposed", "no withdrawals" -> `modality="certified"` or `"recorded"`, `value_text="none"` or `"0"`).
  - `recorded`: logged/registered/exported factual data or official audit observation.
  - `reported`: secondary/witness/informal assertion.
  - `provisional` / `draft`: explicitly provisional, under review, or draft.
  - `estimated`: projected, modeled, or approximate ("approx.", "about", "projected").
  - `speculative`: explicit guess or unverified hypothesis.
  - `incomplete`: explicitly truncated or partial format (e.g. legacy feed carrying only one item per category).
  - `unavailable`: genuine epistemic unavailability or withheld data ("no data", "could not be recovered", "could neither confirm nor rule out", "not recorded", "no names published", "does not comment") -> set `value_text=""`.
  - `absence_of_record`: explicit statement that an official log/registry contains no entry -> set `value_text=""`.
- Temporal fields (`observed_at`, `effective_from`, `effective_until`):
  - Use `null` only if not stated or implied by a decision's publication.
  - Always populate `observed_at` when an observation/event date or clock time is stated (use `YYYY-MM-DD` for date-only observations, or full ISO-8601 with explicit offset e.g. `2028-07-23T21:07:00-07:00` when a clock time is stated).
  - Always populate `effective_from` when a ruling, assignment, schedule, draft, or transfer states an effective date/time OR takes effect upon publication (a signed decision, binding bulletin, final assignment, or official schedule without a separate future effective date has `effective_from` equal to its `published_at` or stated effective timestamp).
  - When a binding notice moves/replaces a value ("moved from X to Y"), do NOT emit both X and Y with open-ended validity under the same `(topic_key, population_scope)`: emit the replaced value under `previous_<topic>` (e.g. `previous_scheduled_start`) or bound its `effective_until`.
  - For dated state transitions (e.g. "transfer from A to B effective 2029-02-01"), emit TWO atomic claims: prior state `A` with `effective_until: "2029-02-01T00:00:00+01:00"` (using the document's timezone if none specified) and new state `B` with `effective_from: "2029-02-01T00:00:00+01:00"`.
  - Include explicit governing rules (e.g., whether prior results remain credited to a prior federation, or that a legacy feed drops extra entries) as separate atomic claims.
- `references_earlier_source` & `relation_to_prior`: if the claim explicitly references an earlier notice, draft, schedule, scoreboard, or feed, name it briefly and set `relation_to_prior` (`supersedes`, `repeats`, `contradicts`, `corroborates`, `clarifies`), otherwise `""`.
- `exact_quote`: a verbatim substring copied character-for-character from the document body (must lie within a single paragraph, never across blank-line paragraph breaks)."""


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


PROMPT_SHA256 = hashlib.sha256((EXTRACTION_SYSTEM_PROMPT + _canonical(EXTRACTION_SCHEMA)).encode()).hexdigest()


def _normalize_topic(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    return cleaned or "general_claim"


def locate_exact_quote(
    record: SourceRecord,
    raw_quote: str,
    passages: tuple[Passage, ...],
) -> tuple[int, int, str, str]:
    """Verify raw_quote is an exact substring of record.body inside a single passage."""
    quote = raw_quote.strip()
    if not quote:
        raise InvalidDecision("Every claim requires a non-empty exact_quote from the document body.")

    rel_start = record.body.find(quote)
    actual_quote = quote
    if rel_start < 0:
        # Attempt strict unique whitespace/apostrophe-tolerant match to recover verbatim text.
        tokens = [re.escape(tok).replace("'", "['’]").replace("’", "['’]") for tok in quote.split()]
        if not tokens:
            raise InvalidDecision("exact_quote cannot be empty.")
        pattern = r"\s+".join(tokens)
        matches = list(re.finditer(pattern, record.body))
        if len(matches) != 1:
            raise InvalidDecision(f"exact_quote was not found verbatim in document body: {quote[:80]!r}")
        rel_start = matches[0].start()
        actual_quote = record.body[rel_start : matches[0].end()]

    start = record.body_start + rel_start
    end = start + len(actual_quote)
    if not (record.body_start <= start < end <= len(record.doc.text) and record.doc.text[start:end] == actual_quote):
        raise InvalidDecision(f"exact_quote offset verification failed for {record.doc.id}.")

    passage = next((p for p in passages if p.start <= start < end <= p.end), None)
    if passage is None:
        raise InvalidDecision("exact_quote crosses passage boundaries; quote a single-paragraph span.")
    return start, end, actual_quote, passage.id


def validate_and_normalize_extraction(
    record: SourceRecord,
    raw_payload: dict[str, Any],
) -> dict[str, Any]:
    """Validate LLM extraction output deterministically against spans, passages, and temporal rules."""
    source_class = raw_payload.get("source_class", "")
    if source_class not in SOURCE_CLASS_SET:
        raise InvalidDecision(f"Invalid source_class: {source_class!r}")

    claims_raw = raw_payload.get("claims")
    if not isinstance(claims_raw, list) or not claims_raw:
        raise InvalidDecision("Extraction must return at least one atomic claim.")

    passages = record.doc.passages()
    normalized_claims: list[dict[str, Any]] = []
    for idx, item in enumerate(claims_raw, 1):
        modality = item.get("modality", "")
        if modality not in MODALITY_SET:
            raise InvalidDecision(f"Claim #{idx} has invalid modality {modality!r}.")
        relation_to_prior = item.get("relation_to_prior", "")
        if relation_to_prior not in ("", *CLAIM_RELATIONS):
            raise InvalidDecision(f"Claim #{idx} has invalid relation_to_prior {relation_to_prior!r}.")

        start, end, actual_quote, passage_id = locate_exact_quote(record, item.get("exact_quote", ""), passages)

        try:
            def _resolve_moment(raw_key: str, norm_key: str) -> Moment | None:
                if raw_key in item:
                    return parse_optional_moment(item.get(raw_key), record.tz)
                norm_val = item.get(norm_key)
                if isinstance(norm_val, dict) and isinstance(norm_val.get("iso"), str) and type(norm_val.get("epoch")) is int:
                    return Moment(norm_val["iso"], norm_val["epoch"])
                return None

            observed = _resolve_moment("observed_at", "observed")
            effective = _resolve_moment("effective_from", "effective")
            expires = _resolve_moment("effective_until", "expires")
        except ValueError as exc:
            raise InvalidDecision(f"Claim #{idx} has invalid temporal field: {exc}") from None

        if effective and expires and effective.epoch >= expires.epoch:
            raise InvalidDecision(f"Claim #{idx} has effective_from >= effective_until.")

        entities: list[dict[str, str]] = []
        for ent in item.get("entities") or []:
            name = str(ent.get("name", "")).strip()
            kind = str(ent.get("kind", "other")).strip().lower()
            if name and kind in ENTITY_KINDS:
                entities.append({"name": name, "kind": kind})

        value_text = "" if modality in {"unavailable", "absence_of_record"} else str(item.get("value_text", "")).strip()
        normalized_claims.append(
            {
                "topic_key": _normalize_topic(str(item.get("topic_key", ""))),
                "claim_summary": str(item.get("claim_summary", "")).strip() or actual_quote,
                "population_scope": str(item.get("population_scope", "")).strip(),
                "value_text": value_text,
                "entities": entities,
                "modality": modality,
                "observed": {"iso": observed.iso, "epoch": observed.epoch} if observed else None,
                "effective": {"iso": effective.iso, "epoch": effective.epoch} if effective else None,
                "expires": {"iso": expires.iso, "epoch": expires.epoch} if expires else None,
                "references_earlier_source": str(item.get("references_earlier_source", "")).strip(),
                "relation_to_prior": relation_to_prior,
                "start": start,
                "end": end,
                "exact_quote": actual_quote,
                "passage_id": passage_id,
            }
        )

    return {
        "source_class": source_class,
        "document_domain": str(raw_payload.get("document_domain", "")).strip().lower(),
        "claims": normalized_claims,
    }


def decode_extracted_claim(row: dict[str, Any], subjects: tuple[tuple[str, str], ...] = ()) -> ExtractedClaim:
    """Reconstruct an ExtractedClaim dataclass from cached JSON dict."""
    return ExtractedClaim(
        topic_key=row["topic_key"],
        claim_summary=row["claim_summary"],
        population_scope=row["population_scope"],
        value_text=row["value_text"],
        entity_mentions=tuple(EntityMention(name=e["name"], kind=e["kind"]) for e in row["entities"]),
        subjects=subjects,
        modality=row["modality"],
        start=row["start"],
        end=row["end"],
        exact_quote=row["exact_quote"],
        observed=Moment(**row["observed"]) if row.get("observed") else None,
        effective=Moment(**row["effective"]) if row.get("effective") else None,
        expires=Moment(**row["expires"]) if row.get("expires") else None,
        references_earlier_source=row.get("references_earlier_source", ""),
        relation_to_prior=row.get("relation_to_prior", ""),
    )


class LLMClaimExtractor:
    """Domain-agnostic LLM claim extractor backed by BuildModelClient."""

    def __init__(self, client: BuildModelClient) -> None:
        self.client = client

    def model_info(self) -> dict[str, Any]:
        return {
            "model": self.client.model_name,
            "prompt_sha256": PROMPT_SHA256,
            "schema_version": EXTRACTION_SCHEMA_VERSION,
        }

    def cache_key(self, record: SourceRecord, graph_schema_sha256: str) -> str:
        payload = {
            "schema_version": EXTRACTION_SCHEMA_VERSION,
            "graph_schema_sha256": graph_schema_sha256,
            "prompt_sha256": PROMPT_SHA256,
            "model": self.client.model_name,
            "doc_sha256": hashlib.sha256(
                _canonical((record.doc.id, record.doc.title, record.doc.text)).encode()
            ).hexdigest(),
        }
        return hashlib.sha256(_canonical(payload).encode()).hexdigest()

    def extract(self, record: SourceRecord) -> dict[str, Any]:
        request_data = {
            "doc_id": record.doc.id,
            "title": record.doc.title,
            "source_name": record.source_name,
            "published_at": record.published.iso,
            "published_local_offset": str(record.tz),
            "body": record.body,
        }
        return self.client.ask(
            "extract_epistemic_claims",
            EXTRACTION_SYSTEM_PROMPT,
            request_data,
            EXTRACTION_SCHEMA,
            check=lambda raw: validate_and_normalize_extraction(record, raw),
        )
