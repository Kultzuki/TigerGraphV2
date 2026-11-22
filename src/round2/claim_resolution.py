"""Apply evidence time and predicate-specific authority to one requested fact."""

from datetime import UTC, datetime

from .claim_build import canonical

# Authority belongs to a predicate and a source's remit. A source absent from a
# predicate's table is still part of its history and cannot establish its value.
AUTHORITY = {
    "actual_start": {"clock_log": 100, "race_log": 100},
    "athlete_registration_id": {"registration": 100},
    "badge_count": {"access_log": 100},
    "competitor_badge_count": {"access_log": 100},
    "distinct_athletes": {"delegation": 100},
    "entry_count": {"registration": 100, "shooting_jury": 90},
    "entry_noc": {"entry_certificate": 100, "registration": 100},
    "equipment_penalty": {"inspection_decision": 100, "shooting_jury": 100},
    "family_relationship": {"registration": 100, "delegation": 100},
    "finalists_started_legally": {"shooting_jury": 100},
    "finish_time": {"timing_jury": 100, "timing_export": 90},
    "finishing_place": {"photo_finish_jury": 100, "scoreboard": 40},
    "log_stoppage_entry": {"operations_audit": 100},
    "medal_feed_limit_per_color": {"legacy_feed": 100},
    "medalists": {"photo_finish_jury": 100, "medal_register": 100, "shooting_jury": 100,
                  "race_log": 100, "timing_export": 90, "scoreboard": 40},
    "nonstarter_count": {"shooting_jury": 100},
    "official_badge_count": {"access_log": 100},
    "pause_duration_minutes": {"operations_audit": 100},
    "pause_exists": {"operations_audit": 100},
    "previous_scheduled_start": {"binding_bulletin": 100},
    "prior_results_recredited": {"transfer_notice": 100},
    "profile_nationality": {"profile_blog": 0},
    "reserve_entry_ids": {"registration": 100},
    "reserve_names": {"registration": 100},
    "reschedule_reason": {"binding_bulletin": 100},
    "result_credit_basis": {"entry_certificate": 100},
    "scheduled_start": {"binding_bulletin": 100, "official_schedule": 80, "media_schedule": 60},
    "seal_registry_match": {"inspection_query": 100},
    "seal_valid": {"inspection_decision": 100},
    "split_time": {"timing_jury": 100, "timing_export": 90},
    "sporting_nationality": {"transfer_notice": 100},
    "start_eligibility": {"inspection_decision": 100, "inspection_query": 40},
    "starter_count": {"shooting_jury": 100},
    "starter_noc_count": {"shooting_jury": 100},
    "venue": {"binding_bulletin": 100, "venue_assignment": 100, "official_schedule": 80,
              "draft_allocation": 30},
    "withdrawal_count": {"race_log": 100},
}
NON_ESTABLISHING = {"estimated", "speculative", "incomplete"}
PRELIMINARY = {"draft", "provisional"}
SECONDS_PER_DAY = 86_400


def cutoff(mode: str, at: str | None) -> tuple[str | None, int]:
    if mode == "current" and at is None:
        return None, -1
    if mode not in ("known_by", "valid_at") or not isinstance(at, str):
        raise ValueError("Use current without a timestamp, or known_by or valid_at with an ISO 8601 timestamp.")
    try:
        time = datetime.fromisoformat(at)
        if time.utcoffset() is None:
            raise ValueError
        utc = time.astimezone(UTC)
        if utc.timestamp() < 0:
            raise ValueError
    except (ValueError, OverflowError):
        raise ValueError("Use a cutoff at or after the Unix epoch with an explicit timezone offset.") from None
    return utc.isoformat(), int(utc.timestamp())


def _applicable(row: dict, mode: str, when: int) -> str:
    start, end = row["valid_from_epoch"], row["valid_until_epoch"]
    if mode == "current":
        return "outside_valid_time" if end >= 0 else "eligible"
    if (end >= 0 and when >= end) or (start >= 0 and when < start):
        return "outside_valid_time"
    if mode == "valid_at":
        if start < 0 and end < 0:
            return "valid_time_unknown"
        if (len(row.get("observed_at", "")) == 10 and not row.get("effective_from")
                and when < min(start + SECONDS_PER_DAY, row["published_epoch"])):
            return "valid_time_unknown"
    return "eligible"


def _authority(row: dict) -> int:
    if row["claim_status"] in NON_ESTABLISHING:
        return 0
    return AUTHORITY.get(row["predicate_key"], {}).get(row["source_type"], 0)


def _agrees_with(reported: object, official: object) -> bool:
    """A report naming the same athlete can omit details supplied by the jury."""
    if isinstance(reported, dict) and isinstance(official, dict):
        return bool(reported) and all(k in official and _agrees_with(v, official[k])
                                      for k, v in reported.items())
    if isinstance(reported, list) and isinstance(official, list):
        return len(reported) == len(official) and all(_agrees_with(a, b) for a, b in zip(reported, official))
    return type(reported) is type(official) and reported == official


def resolve_history(history: list[dict], mode: str, when: int) -> tuple[list[dict], dict]:
    # The installed query also enforces the known-by cutoff, including lineage.
    rows = [{**row, "authority": _authority(row), "disposition": _applicable(row, mode, when)}
            for row in history if mode != "known_by" or row["published_epoch"] <= when]
    eligible = {row["claim_id"]: row for row in rows if row["disposition"] == "eligible"}
    ranked = [row for row in eligible.values() if row["authority"] > 0]
    superseded = {link["related_id"] for row in ranked for link in row["links"]
                  if link["relation"] == "supersedes" and link["related_id"] in eligible
                  and row["authority"] >= eligible[link["related_id"]]["authority"]}
    ranked = [row for row in ranked if row["claim_id"] not in superseded]
    highest = max((row["authority"] for row in ranked), default=0)
    strongest = [row for row in ranked if row["authority"] == highest]
    values = {canonical(row["value"]): row["value"] for row in strongest}
    value = next(iter(values.values())) if len(values) == 1 else None
    state = "unresolved"
    if value is not None:
        state = "provisional" if all(row["claim_status"] in PRELIMINARY for row in strongest) else "resolved"
        reason = "best_supported_value"
    elif len(values) > 1:
        reason = "conflicting_authority"
    elif strongest:
        reason = "value_unavailable"
    elif not eligible:
        reason = "no_applicable_claims" if rows else "no_claims"
    else:
        reason = "no_authoritative_evidence"

    strongest_ids = {row["claim_id"] for row in strongest}
    replaced_values = {canonical(row["value"]) for id, row in eligible.items() if id in superseded}
    selected_at = max((row["valid_from_epoch"] for row in strongest), default=-1)
    selected_publication = max((row["published_epoch"] for row in strongest), default=-1)
    for id, row in eligible.items():
        if id in superseded:
            row["disposition"] = "superseded"
        elif id in strongest_ids:
            row["disposition"] = "support" if value is not None else "limiting_evidence"
        elif (value is not None and not _agrees_with(row["value"], value)
              and row["published_epoch"] > selected_publication
              and (canonical(row["value"]) in replaced_values
                   or 0 <= row["valid_from_epoch"] < selected_at
                   or any(link["related_id"] in superseded for link in row["links"]))):
            row["disposition"] = "stale"
        else:
            row["disposition"] = "lower_authority" if row["authority"] else "context_only"
    return rows, {"state": state, "reason": reason, "value": value,
                  "evidence_claim_ids": sorted(strongest_ids)}
