"""Typed tools over the installed Round 2 corpus queries."""

import re
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from typing import Literal

from pyTigerGraph import TigerGraphConnection

from .dataset import FILM_ROLES
from .events import event_words
from .graph import GraphError, installed_result
from .tool_results import (DEFAULT_PAGE_SIZE, Coverage, Gap, ToolResult, extrema, field_references,
                           gap_order, pages, row_references, rows_by, source_references, vertices)
from .trace import TraceRecorder
from .values import OFFICE_QUALIFIER, UNKNOWN, mark_measure, normalized

EVENTS = "round2_events"
MEDALS = "round2_medal_results"
ATHLETES = "round2_athlete_results"
FILMS = "round2_film_relationships"
OFFICES = "round2_office_succession"
CATALOG = "round2_catalog"
QUERY_NAMES = (EVENTS, MEDALS, ATHLETES, FILMS, OFFICES)

COLORS = ("gold", "silver", "bronze")
METRIC_FIELDS = {"competitors": ("competitors",), "nations": ("nations",), "teams": ("teams", "num_teams")}
# The winning mark (time, distance, score) of each edition, from the event record's infobox win_value.
MARK_METRIC = "winning_mark"
MARK_FIELD = "win_value"
TREND_METRICS = (*METRIC_FIELDS, MARK_METRIC)
SPORT_ALIASES = {
    "short track speed skating": ("short-track speed skating", ""),
    "long track speed skating": ("speed skating", ""),
    "cross country skiing": ("cross-country skiing", ""),
    "track and field": ("athletics", ""),
    "artistic gymnastics": ("gymnastics", "artistic"),
    "track cycling": ("cycling", "track"),
    "road cycling": ("cycling", "road"),
}
METRIC_ALIASES = {"athletes": "competitors", "athlete": "competitors", "participants": "competitors",
                  "competitor": "competitors", "countries": "nations", "nocs": "nations",
                  "country": "nations", "nation": "nations", "noc": "nations", "team": "teams"}
EVENT_GROUPS = ("year", "season", "sport", "discipline", "gender", "event_format", "event_class", "series_id")
GENDER_WORDS = {"men's": "men", "men": "men", "women's": "women", "women": "women", "mixed": "mixed"}
GENDER_PREFIX = re.compile(r"(men's|women's|men|women|mixed)\s+")

# Graph calls kept in reserve when bounding a large full scan, so other work in the same question
# still has budget left after a wide enumeration.
GRAPH_SCAN_MARGIN = 2

EVENT_BASIS = "Distinct graph events and their event articles in the selected scope."
MEDAL_BASIS = "Distinct podium awards and source-specific claims parsed from the selected event articles."
ATHLETE_BASIS = "Documented medal recipients linked to parsed podium claims in the selected event scope."
FILM_BASIS = "Parsed film infoboxes and their credited people."
OFFICE_BASIS = "Parsed officeholder terms and their explicit predecessor and successor fields."


def clean_text(value: str, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string.")
    return value.strip()


@dataclass(frozen=True)
class EventScope:
    year: int | None = None
    year_from: int | None = None
    year_to: int | None = None
    season: str = ""
    sport: str = ""
    discipline: str = ""
    gender: str = ""
    event_format: str = ""
    event_class: str = ""
    event_name: str = ""
    series_id: str = ""
    event_id: str = ""
    source_doc_id: str = ""
    synthetic: bool | None = None

    years: tuple[int, ...] = ()
    relative_edition: str = ""

    def params(self) -> dict:
        params = asdict(self)
        for key in ("season", "sport", "discipline", "gender", "event_format", "event_class", "event_name",
                    "series_id", "event_id", "source_doc_id"):
            params[key] = clean_text(params[key], key)
        for key in ("sport", "discipline", "gender", "event_format"):
            params[key] = normalized(params[key])
        alias = SPORT_ALIASES.get(params["sport"].replace("-", " "))
        if alias:
            params["sport"], discipline = alias
            params["discipline"] = params["discipline"] or discipline
        discipline_alias = SPORT_ALIASES.get(params["discipline"].replace("-", " "))
        if discipline_alias:
            sport, discipline = discipline_alias
            if discipline and params["sport"] in ("", sport):
                params["sport"], params["discipline"] = sport, discipline
        years = params["years"]
        if not isinstance(years, (list, tuple)) or any(type(y) is not int or not 1 <= y <= 9999 for y in years):
            raise ValueError("years must be a list of edition years.")
        if years and any(params[k] is not None for k in ("year", "year_from", "year_to")):
            raise ValueError("Use years alone for an explicit set of editions.")
        params["years"] = sorted(set(years))
        if params["relative_edition"] not in ("", "next", "previous") or (
                params["relative_edition"] and (params["year"] is None or not params["season"])):
            raise ValueError("A relative edition needs a reference year, season, and next or previous.")
        for key in ("event_class", "event_name"):
            params[key] = event_words(params[key])
        # Stored event names never carry the gender ("80 kg", gender "men"). Fold a gender
        # prefix in the model's event_name into `gender`, so "men's 80 kg" and gender=men +
        # "80 kg" send the same query instead of missing and falling back to series search.
        prefix = GENDER_PREFIX.match(params["event_name"])
        if prefix and params["event_name"][prefix.end():].strip():
            folded = GENDER_WORDS[prefix.group(1)]
            if params["gender"] in ("", folded):
                params["gender"] = folded
                params["event_name"] = params["event_name"][prefix.end():].strip()
        params["season"] = params["season"].title()
        if params["season"] not in ("", "Summer", "Winter"):
            raise ValueError("season must be Summer or Winter.")
        for key in ("year", "year_from", "year_to"):
            year = params[key]
            if year is not None and (type(year) is not int or not 1 <= year <= 9999):
                raise ValueError(f"{key} must be an integer from 1 to 9999.")
        year = params.pop("year")
        lower, upper = params["year_from"], params["year_to"]
        if year is not None and (lower is not None or upper is not None):
            raise ValueError("Use year or year_from and year_to.")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("year_from must be no later than year_to.")
        params["year_from"], params["year_to"] = year or lower or 0, year or upper or 0
        synthetic = params.pop("synthetic")
        if synthetic is not None and type(synthetic) is not bool:
            raise ValueError("synthetic must be true or false.")
        params["synthetic_scope"] = -1 if synthetic is None else int(synthetic)
        return params


@dataclass(frozen=True)
class PersonSelector:
    name: str = ""
    person_id: str = ""

    def params(self) -> tuple[str, str]:
        person_id = clean_text(self.person_id, "person_id")
        key = normalized(clean_text(self.name, "name"))
        if not (person_id or key):
            raise ValueError("Supply a person name or a person ID.")
        return person_id, key


@dataclass(frozen=True)
class CorpusCatalog:
    summer_years: tuple[int, ...] = ()
    winter_years: tuple[int, ...] = ()
    sports: tuple[str, ...] = ()
    disciplines: tuple[str, ...] = ()
    # (doc_id, published_epoch, valid_from_epoch, valid_until_epoch) for every sourced claim.
    claim_times: tuple[tuple[str, int, int, int], ...] = ()
    # (series_id, season, sport, discipline, gender, event_name, event_format) from EventSeries vertices.
    event_series: tuple[tuple[str, str, str, str, str, str, str], ...] = ()
    # (event_id, series_id, year, season, sport, discipline, gender, event_name, doc_ids) for claim-bearing events.
    claim_events: tuple[tuple[str, str, int, str, str, str, str, str, tuple[str, ...]], ...] = ()
    # Valid extracted EvidenceClaim topic_key values in the loaded graph.
    claim_topics: tuple[str, ...] = ()

    def prompt_block(self) -> str:
        summer = ", ".join(str(y) for y in self.summer_years) or "none"
        winter = ", ".join(str(y) for y in self.winter_years) or "none"
        sports = ", ".join(self.sports) or "none"
        return (
            "\nLoaded Olympic Corpus Catalog:\n"
            f"- Summer editions: {summer}\n"
            f"- Winter editions: {winter}\n"
            f"- Sports: {sports}\n"
            "Never retry structured searches for Games editions absent from this catalog."
        )


def load_corpus_catalog(conn: TigerGraphConnection) -> CorpusCatalog:
    """Fetch loaded Games editions and sport names once at startup (outside per-question traces)."""
    result = conn.runInstalledQuery(CATALOG, params={}, timeout=30_000)
    if not isinstance(result, list) or len(result) != 1 or not isinstance(result[0], dict):
        raise GraphError(f"{CATALOG} returned an unexpected rows envelope.")
    payload = result[0]
    if not isinstance(payload.get("rows"), list):
        raise GraphError(f"{CATALOG} must return a list of records under 'rows'.")
    summer_years: set[int] = set()
    winter_years: set[int] = set()
    for row in vertices(payload, "rows"):
        year = row.get("year")
        season = str(row.get("season") or "").strip().title()
        if type(year) is int:
            if season == "Summer":
                summer_years.add(year)
            elif season == "Winter":
                winter_years.add(year)
    sports = tuple(sorted({s.strip() for s in (payload.get("sports") or ()) if isinstance(s, str) and s.strip()}))
    disciplines = tuple(
        sorted({d.strip() for d in (payload.get("disciplines") or ()) if isinstance(d, str) and d.strip()})
    )
    claim_times: list[tuple[str, int, int, int]] = []
    if isinstance(payload.get("claim_times"), list):
        for row in vertices(payload, "claim_times"):
            try:
                claim_times.append((str(row["doc_id"]), int(row["published_epoch"]),
                                    int(row.get("valid_from_epoch", -1)), int(row.get("valid_until_epoch", -1))))
            except (KeyError, TypeError, ValueError):
                continue
    event_series: list[tuple[str, str, str, str, str, str, str]] = []
    get_vertices = getattr(conn, "getVertices", None)
    if callable(get_vertices):
        try:
            raw_series = get_vertices("EventSeries")
        except Exception:
            raw_series = ()
        if isinstance(raw_series, list):
            for item in raw_series:
                if not isinstance(item, dict):
                    continue
                attrs = item.get("attributes")
                if not isinstance(attrs, dict):
                    continue
                sid = str(item.get("v_id") or attrs.get("id") or "").strip()
                if not sid:
                    continue
                event_series.append((
                    sid,
                    str(attrs.get("season") or "").strip().title(),
                    normalized(str(attrs.get("sport") or "").strip()),
                    normalized(str(attrs.get("discipline") or "").strip()),
                    normalized(str(attrs.get("gender") or "").strip()),
                    event_words(str(attrs.get("event_name") or "").strip()),
                    normalized(str(attrs.get("event_format") or "").strip()),
                ))
    claim_events: list[tuple[str, str, int, str, str, str, str, str, tuple[str, ...]]] = []
    claim_topics: set[str] = set()
    claim_doc_ids = sorted({doc_id for doc_id, _, _, _ in claim_times if doc_id})
    if claim_doc_ids:
        try:
            ce_res = conn.runInstalledQuery(
                "round2_claim_events",
                params={"source_docs": [(d,) for d in claim_doc_ids]},
                timeout=30_000,
            )
        except Exception:
            ce_res = None
        if isinstance(ce_res, list) and len(ce_res) == 1 and isinstance(ce_res[0], dict):
            ce_payload = ce_res[0]
            ce_series = {row["id"]: row for row in vertices(ce_payload, "series")}
            ce_recs = rows_by(vertices(ce_payload, "records"), "event_id")
            for ev_row in vertices(ce_payload, "rows"):
                eid = str(ev_row.get("id") or "").strip()
                sid = str(ev_row.get("series_id") or "").strip()
                gid = str(ev_row.get("games_id") or "").strip()
                if not eid or not sid or "-" not in gid or sid not in ce_series:
                    continue
                yr_str, seas_str = gid.split("-", 1)
                if not yr_str.isdigit():
                    continue
                s_row = ce_series[sid]
                doc_tuple = tuple(sorted({
                    str(r.get("doc_id") or "").strip()
                    for r in ce_recs.get(eid, ())
                    if str(r.get("doc_id") or "").strip()
                }))
                claim_events.append((
                    eid,
                    sid,
                    int(yr_str),
                    seas_str.strip().title(),
                    normalized(str(s_row.get("sport") or "").strip()),
                    normalized(str(s_row.get("discipline") or "").strip()),
                    normalized(str(s_row.get("gender") or "").strip()),
                    event_words(str(s_row.get("event_name") or "").strip()),
                    doc_tuple,
                ))
    if callable(get_vertices):
        try:
            raw_claims = get_vertices("EvidenceClaim")
        except Exception:
            raw_claims = ()
        if isinstance(raw_claims, list):
            for item in raw_claims:
                if not isinstance(item, dict):
                    continue
                attrs = item.get("attributes")
                if isinstance(attrs, dict):
                    tk = str(attrs.get("topic_key") or "").strip().lower()
                    if tk:
                        claim_topics.add(tk)
    return CorpusCatalog(
        summer_years=tuple(sorted(summer_years)),
        winter_years=tuple(sorted(winter_years)),
        sports=sports,
        disciplines=disciplines,
        claim_times=tuple(sorted(set(claim_times))),
        event_series=tuple(sorted(set(event_series))),
        claim_events=tuple(sorted(set(claim_events))),
        claim_topics=tuple(sorted(claim_topics)),
    )


def _event_rows(payload: dict, key: str = "rows") -> list[dict]:
    series = {row["id"]: row for row in vertices(payload, "series")}
    by_event = rows_by(vertices(payload, "records"), "event_id")
    by_doc = rows_by(vertices(payload, "fields"), "doc_id") if "fields" in payload else {}
    rows = []
    for event in vertices(payload, key):
        year, season = event["games_id"].split("-", 1)
        records = sorted(by_event.get(event["id"], ()), key=lambda row: row["doc_id"])
        if not records or event["series_id"] not in series:
            raise GraphError(f"Event {event['id']} is missing its record or series.")
        for record in records:
            for metric in METRIC_FIELDS:
                if record[f"{metric}_state"] != "reported":
                    record[metric] = None
            if record["competitors_secondary"] == -1:
                record["competitors_secondary"] = None
            record["references"] = source_references([
                {"doc_id": record["doc_id"]}, *field_references(by_doc.get(record["doc_id"], ())),
            ])
        identity = {k: v for k, v in series[event["series_id"]].items() if k not in ("id", "season")}
        rows.append({**event, **identity, "year": int(year), "season": season.title(), "records": records,
                     "references": source_references({"doc_id": record["doc_id"]} for record in records)})
    return rows


def _event_claims_clear(events: list[dict]) -> bool:
    # An older installed query may omit the claim count. Only a reported zero clears the gate.
    return all(event.get("claim_count") == 0 for event in events)


def _measure(event: dict, metric: str, unit: str) -> tuple[dict, Gap | None]:
    observations, values = [], set()
    for record in event["records"]:
        refs = [ref for ref in record["references"] if ref.get("field_key") in METRIC_FIELDS[metric]]
        if metric in {"nations", "competitors"} and record.get("participation_passage"):
            refs.append({"doc_id": record["doc_id"], "passage_id": record["participation_passage"],
                         "start_offset": record["participation_start"], "end_offset": record["participation_end"],
                         "text": record["participation_text"]})
        if metric == "competitors" and record.get("unit_passage"):
            refs.append({"doc_id": record["doc_id"], "passage_id": record["unit_passage"],
                         "start_offset": record["unit_start"], "end_offset": record["unit_end"],
                         "text": record["unit_text"]})
        state, value = record[f"{metric}_state"], record[metric]
        reported_unit = "nation" if metric == "nations" else record[f"{metric}_unit"]
        if state == "reported" and reported_unit == "unknown":
            state = "unknown_unit"
        elif state == "reported":
            if unit and unit != reported_unit:
                if metric == "competitors" and record["competitors_secondary_unit"] == unit:
                    value, reported_unit = record["competitors_secondary"], unit
                else:
                    state, value = "unit_not_reported", None
            if state == "reported":
                values.add((value, reported_unit))
        observations.append({"value": value, "unit": reported_unit, "state": state,
                             "references": refs or [{"doc_id": record["doc_id"]}]})
    if len(values) == 1:
        value, reported_unit = next(iter(values))
        state = "reported"
        refs = row_references(obs for obs in observations if obs["state"] == state)
    else:
        value, reported_unit = None, unit
        state = "conflicting_values" if values else next(
            (reason for reason in ("unparsed", "unknown_unit", "unit_not_reported")
             if any(o["state"] == reason for o in observations)),
            "missing",
        )
        refs = row_references(observations)
    row = {k: event[k] for k in ("id", "series_id", "year", "season", "sport", "event_name", "gender")}
    row["event_label"] = event["records"][0]["source_label"]
    row.update(metric=metric, value=value, unit=reported_unit, state=state, observations=observations, references=refs)
    return row, None if state == "reported" else Gap(event["id"], metric, state, refs)


def _measure_mark(event: dict, unit: str) -> tuple[dict, Gap | None]:
    """The winning mark (infobox win_value) of one event, as the source writes it, with its number
    (clock values in seconds) under `measure`. A missing or unparseable mark is a gap."""
    observations, values = [], {}
    for record in event["records"]:
        refs = [ref for ref in record["references"] if ref.get("field_key") == MARK_FIELD]
        stated = str(record.get("winning_value") or "").strip()
        parsed = mark_measure(stated)
        state = "missing" if normalized(stated) in UNKNOWN else "unparsed" if parsed is None else "reported"
        measure, reported_unit = parsed if parsed else (None, "")
        if state == "reported" and unit and unit != reported_unit:
            state, measure = "unit_not_reported", None
        if state == "reported":
            values.setdefault((measure, reported_unit), stated)
        observations.append({"value": stated or None, "unit": reported_unit, "state": state,
                             "references": refs or [{"doc_id": record["doc_id"]}]})
    if len(values) == 1:
        (measure, reported_unit), value = next(iter(values.items()))
        state = "reported"
        refs = row_references(obs for obs in observations if obs["state"] == state)
    else:
        measure, value, reported_unit = None, None, unit
        state = "conflicting_values" if values else next(
            (reason for reason in ("unparsed", "unit_not_reported") if any(o["state"] == reason for o in observations)),
            "missing",
        )
        refs = row_references(observations)
    row = {k: event[k] for k in ("id", "series_id", "year", "season", "sport", "event_name", "gender")}
    row["event_label"] = event["records"][0]["source_label"]
    row.update(metric=MARK_METRIC, value=value, measure=measure, unit=reported_unit, state=state,
               observations=observations, references=refs)
    return row, None if state == "reported" else Gap(event["id"], MARK_METRIC, state, refs)


def _metric(metric: str) -> str:
    metric = normalized(clean_text(metric, "metric"))
    return METRIC_ALIASES.get(metric, metric)


def _measure_any(event: dict, metric: str, unit: str) -> tuple[dict, Gap | None]:
    return _measure_mark(event, unit) if metric == MARK_METRIC else _measure(event, metric, unit)


def _bounds(rows: list[dict], metric: str, *, established: bool) -> dict:
    """Extrema of measured rows, all ties kept. Winning marks compare by number (clock values in
    seconds) and report the mark as the source writes it."""
    if metric != MARK_METRIC:
        return extrema(rows, key="id", value="value", established=established)
    bounds = extrema(rows, key="id", value="measure", established=established)
    by_id = {row["id"]: row for row in rows}
    for endpoint in ("minimum", "maximum"):
        if bounds[endpoint]:
            bounds[endpoint]["value"] = by_id[bounds[endpoint]["items"][0]]["value"]
    return bounds


def _event_key(row: dict) -> tuple:
    return row["year"], row["season"], row["sport"], row["event_name"], row["gender"], row["id"]


def _color(value: str) -> str:
    value = normalized(clean_text(value, "color"))
    if value and value not in COLORS:
        raise ValueError("color must be gold, silver, or bronze.")
    return value


def _role(value: str, parameter: str = "role") -> str:
    value = normalized(clean_text(value, parameter))
    if value and value not in FILM_ROLES:
        raise ValueError(f"Unknown film credit role: {value}.")
    return value


def _recipient(row: dict) -> dict:
    ref = {key: row[key] for key in ("doc_id", "passage_id", "start_offset", "end_offset")}
    return {**row, "references": [{**ref, "text": row["name"]}]}


def _podium_page(payload: dict, events: list[dict], color: str, *,
                 include_recipients: bool = False) -> tuple[list[dict], list[Gap], list[dict]]:
    event_by_doc = {r["doc_id"]: e["id"] for e in events for r in e["records"]}
    by_event = {e["id"]: e for e in events}
    fields = rows_by(payload["claim_fields"], "claim_id")
    recipients = rows_by((_recipient(r) for r in payload["recipients"]), "claim_id")
    claims = vertices(payload, "claims")
    claims_by_slot = defaultdict(list)
    colors_by_event = defaultdict(set)
    gaps, vacancies, conflicted = [], [], set()
    for claim in claims:
        if (claim["state"] == "reported") != bool(claim["award_id"]):
            raise GraphError(f"Medal claim {claim['id']} has an inconsistent award link.")
        event_id = event_by_doc[claim["doc_id"]]
        claim["references"] = field_references(fields.get(claim["id"], ())) or [{"doc_id": claim["doc_id"]}]
        claim["recipients"] = sorted(recipients.get(claim["id"], ()),
                                     key=lambda r: (r["start_offset"], r["person_id"]))
        if include_recipients and claim["state"] == "reported" and claim["roster_state"] != "parsed":
            gaps.append(Gap(claim["id"], "recipients", claim["roster_state"] + "_roster", claim["references"]))
        claims_by_slot[event_id, claim["color"], claim["slot"]].append(claim)
        colors_by_event[event_id].add(claim["color"])
    for event_id, event in by_event.items():
        for medal in (color,) if color else COLORS:
            if medal not in colors_by_event[event_id]:
                gaps.append(Gap(event_id, medal, "missing_medal", event["references"]))
    for (event_id, medal, slot), reports in sorted(claims_by_slot.items()):
        awards = {claim["award_id"] for claim in reports if claim["award_id"]}
        states = {claim["state"] for claim in reports}
        refs = row_references(reports)
        if len(awards) > 1 or (awards and "vacant" in states):
            conflicted.update(awards)
            gaps.append(Gap(event_id, medal, "conflicting_medal_slot", refs))
        if states - {"reported", "vacant"}:
            gaps.append(Gap(event_id, medal, "unresolved_medal_slot", refs))
        if states == {"vacant"}:
            vacancies.append({"event_id": event_id, "color": medal, "slot": slot, "references": refs})
    claims_by_award = rows_by(claims, "award_id")
    rows = []
    for award in vertices(payload, "rows"):
        reports = sorted(claims_by_award.get(award["id"], ()),
                         key=lambda r: (r["doc_id"], r["slot"], r["id"]))
        if not reports:
            raise GraphError(f"Medal award {award['id']} is missing its claims.")
        refs = row_references(reports)
        nocs = {claim["noc_code"] for claim in reports if claim["noc_code"]}
        if len(nocs) != 1:
            gaps.append(Gap(award["id"], "noc", "conflicting_noc" if nocs else "missing_noc", refs))
        event = by_event[award["event_id"]]
        rows.append({**award, **{key: event[key] for key in (
                         "year", "season", "sport", "event_name", "gender", "series_id", "event_format")},
                     "event_label": event["records"][0]["source_label"],
                     "noc_code": next(iter(nocs)) if len(nocs) == 1 else None,
                     "state": "conflicting" if award["id"] in conflicted else "reported",
                     "claims": reports, "references": refs})
    return rows, gaps, vacancies


def _credits(payload: dict, credit_key: str, people_key: str, fields: dict) -> list[dict]:
    people = {row["credit_id"]: row for row in payload[people_key]}
    rows = []
    for credit in vertices(payload, credit_key):
        person = people.get(credit["id"])
        refs = field_references(fields.get(credit["id"], ()))
        if person:
            refs = source_references([*refs, {k: credit[k] for k in ("doc_id", "start_offset", "end_offset")}
                                      | {"text": credit["name"]}])
        rows.append({**credit, "person_id": person["person_id"] if person else None,
                     "person_name": person["person_name"] if person else None,
                     "references": refs or [{"doc_id": credit["doc_id"]}]})
    return sorted(rows, key=lambda row: (row["doc_id"], row["role"], row["start_offset"], row["id"]))


def _shared_credits(credits: list[dict], anchors: dict) -> list[dict]:
    return [
        {"person_id": credit["person_id"], "person_name": credit["person_name"],
         "anchor_film_id": anchor["doc_id"], "anchor_role": anchor["role"], "related_role": credit["role"],
         "anchor_credit_id": anchor["id"], "related_credit_id": credit["id"],
         "references": row_references([anchor, credit])}
        for credit in credits for anchor in anchors.get(credit["person_id"], ())
    ]


class StructuredTools:
    def __init__(self, conn: TigerGraphConnection, trace: TraceRecorder):
        self.conn = conn
        self.trace = trace

    def events(self, scope: EventScope, *, page_size: int = DEFAULT_PAGE_SIZE,
               offset: int | None = None) -> ToolResult:
        """Look up or enumerate distinct events. Supplying an offset returns one page."""
        # A full enumeration uses larger pages for big scans and is bounded to the remaining graph
        # budget, so a wide count or listing marks coverage truncated instead of aborting mid-scan.
        # Filtered scopes stay well under the threshold and keep identical rows and page requests.
        max_pages = None
        if offset is None and self.trace.max_graph_calls is not None:
            max_pages = max(1, self.trace.max_graph_calls - self.trace.graph_calls - GRAPH_SCAN_MARGIN)
        rows = []
        params = scope.params()
        for payload in pages(self.conn, self.trace, EVENTS, params, page_size=page_size,
                             offset=offset, adaptive=offset is None, max_pages=max_pages,
                             stop_at_budget=offset is None):
            rows.extend(_event_rows(payload))
        scanned = len(rows)
        matched = payload["matched"]
        if matched == 0 and offset is None and params["sport"] and (
            self.trace.max_graph_calls is None or self.trace.graph_calls < self.trace.max_graph_calls
        ):
            duplicate_filters = {key: "" for key in ("discipline", "event_class")
                                 if normalized(params[key]) == params["sport"]}
            if duplicate_filters:
                with self.trace.stage("retry_redundant_sport_scope", dropped=sorted(duplicate_filters)):
                    pass
                return self.events(replace(scope, **duplicate_filters), page_size=page_size)
        missing = (sorted(set(scope.years) - {r["year"] for r in rows}) if scanned == matched else [])
        gaps = tuple(Gap(str(year), "year", "missing_edition") for year in missing)
        end = (offset or 0) + scanned
        return ToolResult(rows, Coverage(asdict(scope), "event", matched, scanned, scanned, EVENT_BASIS, gaps,
                                         truncated=scanned < matched, next_offset=end if end < matched else None),
                          {"event_claims_clear": _event_claims_clear(rows)})

    def event_counts(self, scope: EventScope, *,
                     by: Literal["year", "season", "sport", "discipline", "gender", "event_format",
                                 "event_class", "series_id"] = "year",
                     page_size: int = DEFAULT_PAGE_SIZE) -> ToolResult:
        if by not in EVENT_GROUPS:
            raise ValueError(f"Unknown event grouping: {by}.")
        events = self.events(scope, page_size=page_size)
        rows = [{"group": group, "count": len(members), "event_ids": [row["id"] for row in members],
                 "references": row_references(members)}
                for group, members in sorted(rows_by(events.rows, by).items())]
        coverage = replace(events.coverage, scope={**events.coverage.scope, "group_by": by}, returned=len(rows))
        return ToolResult(rows, coverage, {**events.summary,
                                          "extrema": extrema(rows, key="group", value="count",
                                                             established=not events.coverage.truncated)})

    def series_trend(self, scope: EventScope, *, metric: Literal["competitors", "nations", "teams", "winning_mark"],
                     unit: str = "", page_size: int = DEFAULT_PAGE_SIZE) -> ToolResult:
        """Read source-specific series observations and compare like units across editions."""
        metric = _metric(metric)
        if metric not in TREND_METRICS:
            raise ValueError("metric must be competitors, nations, teams, or winning_mark.")
        if not (scope.series_id or scope.event_name):
            raise ValueError("Specify a series ID or an event name for a series trend.")
        unit = normalized(clean_text(unit, "unit"))
        events = self.events(scope, page_size=page_size)
        rows, gaps, summaries = [], list(events.coverage.gaps), []
        for event in events.rows:
            row, gap = _measure_any(event, metric, unit)
            rows.append(row)
            if gap:
                gaps.append(gap)
        for series_id, members in sorted(rows_by(rows, "series_id").items()):
            groups = rows_by((row for row in members if row["state"] == "reported"), "unit")
            if len(groups) > 1:
                gaps.append(Gap(series_id, metric, "mixed_units", row_references(members)))
            established = (len(groups) == 1 and not events.coverage.gaps and not events.coverage.truncated
                           and all(row["state"] == "reported" for row in members))
            summaries.append({"series_id": series_id, "extrema_by_unit": {
                key: _bounds(group, metric, established=established)
                for key, group in sorted(groups.items())
            }})
        coverage = replace(events.coverage, scope={**events.coverage.scope, "metric": metric, "unit": unit},
                           gaps=gap_order(gaps))
        return ToolResult(rows, coverage, {**events.summary, "series": summaries})

    def event_extrema(self, scope: EventScope, *, metric: Literal["competitors", "nations", "teams", "winning_mark"],
                      unit: str = "", page_size: int = DEFAULT_PAGE_SIZE) -> ToolResult:
        metric = _metric(metric)
        if metric not in TREND_METRICS or not (scope.sport or scope.discipline or scope.event_name):
            raise ValueError("Specify a metric and the sport, discipline or event to compare.")
        events = self.events(scope, page_size=page_size)
        rows, gaps = [], list(events.coverage.gaps)
        for event in events.rows:
            row, gap = _measure_any(event, metric, unit)
            rows.append(row)
            if gap:
                gaps.append(gap)
        measured = [r for r in rows if r["state"] == "reported"]
        comparable = len({r["unit"] for r in measured}) == 1
        if measured and not comparable:
            gaps.append(Gap("events", metric, "mixed_units", row_references(measured)))
        coverage = replace(events.coverage, scope={**events.coverage.scope, "metric": metric, "unit": unit},
                           gaps=gap_order(gaps))
        # Events whose infobox does not report a nation count are not part of the compared population:
        # the bound is established over the reporting events, labeled "reported rows only" in the
        # observation, and the fast path still declines it (coverage has gaps). A truncated scan or any
        # other gap (unparsed, conflicting, mixed units) establishes nothing.
        reported_only = metric == "nations" and all(g.reason == "missing" for g in gaps)
        bounds = _bounds(measured, metric,
                         established=comparable and (not gaps or reported_only) and not events.coverage.truncated)
        return ToolResult(rows, coverage, {**events.summary, "extrema": bounds, "reported": len(measured),
                                          "omitted": len(rows) - len(measured)})

    def _medals(self, scope: EventScope, color: str, page_size: int,
                *, include_recipients: bool) -> tuple[ToolResult, dict[str, set[str]]]:
        rows, gaps, vacancies = [], [], []
        by_noc = defaultdict(set)
        years_seen = set()
        claim_event = None
        event_claims_clear = True
        for payload in pages(self.conn, self.trace, EVENTS, scope.params(), page_size=page_size):
            events = _event_rows(payload)
            event_claims_clear = event_claims_clear and _event_claims_clear(events)
            years_seen.update(e["year"] for e in events)
            if not events:
                continue
            if include_recipients and payload["matched"] == 1 and events[0].get("claim_count"):
                claim_event = events[0]
            medal_payload = installed_result(self.conn, self.trace, MEDALS, {
                "event_ids": [event["id"] for event in events], "color": color,
                "include_recipients": include_recipients,
            })
            if medal_payload.get("matched_events") != len(events):
                raise GraphError("The medal event scope changed during traversal.")
            page_rows, page_gaps, page_vacancies = _podium_page(
                medal_payload, events, color, include_recipients=include_recipients)
            rows.extend(page_rows)
            gaps.extend(page_gaps)
            vacancies.extend(page_vacancies)
            for noc_code, award_ids in medal_payload["by_noc"].items():
                by_noc[noc_code].update(award_ids)
        rows.sort(key=lambda row: (row["year"], row["season"], row["sport"], row["event_name"],
                                   row["gender"], row["event_id"], COLORS.index(row["color"]), row["id"]))
        gaps.extend(Gap(str(y), "year", "missing_edition") for y in sorted(set(scope.years) - years_seen))
        vacancies.sort(key=lambda row: (row["event_id"], COLORS.index(row["color"]), row["slot"]))
        coverage = Coverage({**asdict(scope), "color": color}, "event", payload["matched"],
                            payload["matched"], len(rows), MEDAL_BASIS, gap_order(gaps))
        return ToolResult(rows, coverage, {"vacancies": vacancies, "event_claims_clear": event_claims_clear,
                                           **({"claim_event": claim_event} if claim_event else {})}), by_noc

    def medal_results(self, scope: EventScope, *, color: Literal["", "gold", "silver", "bronze"] = "",
                      page_size: int = DEFAULT_PAGE_SIZE) -> ToolResult:
        return self._medals(scope, _color(color), page_size, include_recipients=True)[0]

    def medal_counts(self, scope: EventScope, *, color: Literal["", "gold", "silver", "bronze"] = "",
                     page_size: int = DEFAULT_PAGE_SIZE) -> ToolResult:
        """Count distinct graph awards by NOC across every page and retain all ties."""
        medals, by_noc = self._medals(scope, _color(color), page_size, include_recipients=False)
        counted = {row["id"]: row for row in medals.rows if row["noc_code"] and row["state"] == "reported"}
        if any(award_id not in by_noc.get(row["noc_code"], ()) for award_id, row in counted.items()):
            raise GraphError("A medal claim has no corresponding NOC link.")
        rows = []
        for noc, ids in by_noc.items():
            awards = sorted(id for id in ids if id in counted and counted[id]["noc_code"] == noc)
            if awards:
                refs = row_references(claim for id in awards for claim in counted[id]["claims"]
                                      if claim["noc_code"] == noc)
                rows.append({"noc_code": noc, "count": len(awards), "award_ids": awards, "references": refs})
        rows.sort(key=lambda row: (-row["count"], row["noc_code"]))
        coverage = replace(medals.coverage, scope={**medals.coverage.scope, "group_by": "noc"},
                           returned=len(rows))
        return ToolResult(rows, coverage, {**medals.summary, "awards_counted": len(counted),
                                           "extrema": extrema(rows, key="noc_code", value="count",
                                                              established=not coverage.gaps)})

    def athlete_results(self, person: PersonSelector, scope: EventScope = EventScope(), *,
                        page_size: int = DEFAULT_PAGE_SIZE) -> ToolResult:
        """Traverse documented recipients and retain their own evidence spans."""
        person_id, name_key = person.params()
        params = {**scope.params(), "person_id": person_id, "name_key": name_key}
        rows, gaps = [], {}
        matched_events = None
        event_claims_clear = True
        for payload in pages(self.conn, self.trace, ATHLETES, params, page_size=page_size):
            checked = payload["matched_events"]
            if matched_events is not None and checked != matched_events:
                raise GraphError("The athlete event scope changed between pages.")
            matched_events = checked
            page_events = _event_rows(payload, "events")
            event_claims_clear = event_claims_clear and _event_claims_clear(page_events)
            events = {row["id"]: row for row in page_events}
            by_award = rows_by((_recipient(r) for r in payload["appearances"]), "award_id")
            for award in vertices(payload, "rows"):
                event = events[award["event_id"]]
                recipients = sorted(by_award.get(award["id"], ()),
                                    key=lambda row: (row["person_id"], row["doc_id"], row["start_offset"]))
                if not recipients:
                    raise GraphError(f"Athlete award {award['id']} is missing its linked recipients.")
                rows.append({**award, **{k: event[k] for k in (
                                 "year", "season", "sport", "event_name", "gender", "event_format", "series_id")},
                             "event_label": event["records"][0]["source_label"],
                             "recipients": recipients, "references": row_references(recipients)})
            for gap in payload["gaps"]:
                key = (gap["event_id"], gap["field"], gap["reason"], gap["doc_id"])
                gaps[key] = Gap(*key[:3], [{"doc_id": gap["doc_id"]}])
        rows.sort(key=_event_key)
        candidates = sorted(vertices(payload, "candidates"), key=lambda row: row["id"])
        by_person = defaultdict(list)
        for row in rows:
            for id in sorted({r["person_id"] for r in row["recipients"]}):
                by_person[id].append(row)
        if len(by_person) > 1:
            gaps[("person",)] = Gap(person_id or name_key, "person", "ambiguous_person", row_references(rows))
        coverage = Coverage({**asdict(scope), **asdict(person)}, "medal_award",
                            payload["matched"], len(rows), len(rows), ATHLETE_BASIS, gap_order(gaps.values()))
        people = [{"id": candidate["id"], "name": candidate["name"],
                   "counts": {color: sum(row["color"] == color for row in by_person[candidate["id"]])
                              for color in COLORS},
                   "references": row_references(r for row in by_person[candidate["id"]] for r in row["recipients"]
                                                if r["person_id"] == candidate["id"])}
                  for candidate in candidates if candidate["id"] in by_person]
        return ToolResult(rows, coverage, {"matched_events": matched_events, "people": people,
                                          "event_claims_clear": event_claims_clear,
                                          "candidate_count": len(candidates)})

    def films(self, *, film_id: str = "", title: str = "", person: PersonSelector | None = None,
              role: str = "", page_size: int = DEFAULT_PAGE_SIZE) -> ToolResult:
        return self._films(film_id, title, person, "", role, page_size, related=False)

    def related_films(self, *, film_id: str = "", title: str = "", anchor_role: str = "",
                      role: str = "", page_size: int = DEFAULT_PAGE_SIZE) -> ToolResult:
        """Follow an anchor film's credit to a person and back through other film credits."""
        return self._films(film_id, title, None, anchor_role, role, page_size, related=True)

    def _films(self, film_id: str, title: str, person: PersonSelector | None, anchor_role: str,
               role: str, page_size: int, *, related: bool) -> ToolResult:
        film_id, title = clean_text(film_id, "film_id"), clean_text(title, "title")
        if not (film_id or title or person):
            raise ValueError("Supply a film ID, film title, or credited person.")
        person_id, name_key = person.params() if person else ("", "")
        role, anchor_role = _role(role), _role(anchor_role, "anchor_role")
        params = {"film_id": film_id, "film_title": title, "person_id": person_id, "name_key": name_key,
                  "role": role, "anchor_role": anchor_role, "related": related}
        rows, gaps = [], []
        for payload in pages(self.conn, self.trace, FILMS, params, page_size=page_size):
            fields = rows_by(payload["fields"], "owner_id")
            anchors = sorted(vertices(payload, "anchors"), key=lambda row: row["id"])
            anchor_credits = _credits(payload, "anchor_credits", "anchor_people", fields)
            seed_people = rows_by((row for row in anchor_credits if row["person_id"]), "person_id")
            credits = rows_by(_credits(payload, "credits", "people", fields), "doc_id")
            money = rows_by(vertices(payload, "money"), "doc_id")
            for film in vertices(payload, "rows"):
                film_credits = credits.get(film["id"], [])
                if related or person:
                    film_credits = [credit for credit in film_credits if credit["person_id"]]
                    if not film_credits:
                        raise GraphError(f"Film {film['id']} is missing its matching credits.")
                elif role and not film_credits:
                    gaps.append(Gap(film["id"], role, "missing_credit", [{"doc_id": film["doc_id"]}]))
                for credit in film_credits:
                    if credit["state"] != "reported":
                        gaps.append(Gap(film["id"], credit["role"], "unresolved_credit", credit["references"]))
                film_money = sorted(money.get(film["id"], ()), key=lambda row: row["metric"])
                for measure in film_money:
                    measure["references"] = field_references(fields.get(measure["id"], ())) or [
                        {"doc_id": film["doc_id"]},
                    ]
                    if measure["state"] in {"missing", "unparsed"}:
                        measure["amount_min"] = measure["amount_max"] = None
                refs = source_references([{"doc_id": film["doc_id"]}, *field_references(fields.get(film["id"], ())),
                                          *row_references(film_credits), *row_references(film_money)])
                shared = _shared_credits(film_credits, seed_people) if related else []
                if film["runtime_state"] != "reported":
                    film["runtime"] = None
                rows.append({**film, "credits": film_credits, "money": film_money, "shared_credits": shared,
                             "references": source_references([*refs, *row_references(shared)])})
            if related and payload["rows"] and not anchor_credits:
                raise GraphError("The related film results are missing their anchor credit evidence.")
            if anchors or not related:
                for credit in vertices(payload, "unresolved"):
                    refs = field_references(fields.get(credit["id"], ()))
                    gaps.append(Gap(credit["doc_id"], credit["role"], "unresolved_credit",
                                    refs or [{"doc_id": credit["doc_id"]}]))
        for credit in anchor_credits:
            if credit["state"] != "reported":
                gaps.append(Gap(credit["doc_id"], credit["role"], "unresolved_anchor_credit", credit["references"]))
        credited_anchors = {credit["doc_id"] for credit in anchor_credits}
        for anchor in anchors:
            if anchor["doc_id"] not in credited_anchors:
                gaps.append(Gap(anchor["id"], anchor_role or "credits", "missing_credit",
                                [{"doc_id": anchor["doc_id"]}]))
        film_matches = anchors if related else rows
        if (film_id or title) and len(film_matches) > 1:
            gaps.append(Gap(film_id or title, "film", "ambiguous_anchor",
                            [{"doc_id": film["doc_id"]} for film in film_matches]))
        coverage = Coverage(params, "film", payload["matched"], len(rows), len(rows), FILM_BASIS, gap_order(gaps))
        return ToolResult(rows, coverage, {"anchor_credits": anchor_credits} if related else {})

    def office_succession(self, *, holder: PersonSelector | None = None, office: str = "",
                          office_id: str = "", hops: int = 1, year: int | None = None,
                          page_size: int = DEFAULT_PAGE_SIZE) -> ToolResult:
        holder_id, holder_key = holder.params() if holder else ("", "")
        office_id = clean_text(office_id, "office_id")
        office_key = normalized(clean_text(office, "office"))
        if type(hops) is not int or not 1 <= hops <= 2:
            raise ValueError("hops must be 1 or 2.")
        if year is not None and (type(year) is not int or not 1700 <= year <= 2100):
            raise ValueError("year must be an integer between 1700 and 2100.")
        if not (holder or office_id or office_key):
            raise ValueError("Supply an officeholder or office.")
        params: dict = {"holder_id": holder_id, "holder_key": holder_key, "office_id": office_id,
                        "office_key": office_key, "hops": hops}
        if year is not None:
            params["year_start"] = f"{year:04d}-01-01"
            params["year_end"] = f"{year:04d}-12-31"
        rows, gaps = [], []
        for payload in pages(self.conn, self.trace, OFFICES, params, page_size=page_size):
            fields = rows_by(payload["fields"], "owner_id")
            people = rows_by(payload["people"], "term_id")
            for term in vertices(payload, "rows"):
                row, missing = _office_term(term, fields.get(term["id"], []), people.get(term["id"], []))
                rows.append(row)
                gaps.extend(missing)
        if holder and office_key and not office_id and not rows:
            broader = self.office_succession(holder=holder, hops=hops, year=year, page_size=page_size)
            def tokens(label):
                return set(re.findall(r"\w+", normalized(label))) - {"the", "of", "for", "republic"}
            wanted = tokens(office_key)
            hop1_matches = [
                r for r in broader.rows
                if r.get("hop", 1) == 1 and wanted and wanted <= tokens(r["office_name"])
            ]
            matched_office_ids = {r["office_id"] for r in hop1_matches}
            if len(matched_office_ids) == 1:
                rows = [r for r in broader.rows if r["office_id"] in matched_office_ids]
                ids = {r["id"] for r in rows}
                gaps.extend(g for g in broader.coverage.gaps if g.item_id in ids)
        if year is not None:
            for row in rows:
                if not row.get("start_date"):
                    gaps.append(Gap(row["id"], "term_dates", "missing_term_dates", row["references"]))
        hop1_rows = [row for row in rows if row.get("hop", 1) == 1]
        if holder and len({row["holder"]["id"] for row in hop1_rows}) > 1:
            gaps.append(Gap(holder_id or holder_key, "holder", "ambiguous_person", row_references(hop1_rows)))
        scope = {**params, **({"year": year} if year is not None else {})}
        coverage = Coverage(scope, "office_term", len(rows), len(rows), len(rows), OFFICE_BASIS,
                            gap_order(gaps))
        return ToolResult(rows, coverage)


def _office_term(term: dict, fields: list[dict], people: list[dict]) -> tuple[dict, list[Gap]]:
    term.setdefault("hop", 1)
    holder = [p for p in people if p["relation"] == "holder"]
    if len(holder) != 1:
        raise GraphError(f"Office term {term['id']} must have one linked officeholder.")
    term["holder"] = {key: holder[0][key] for key in ("id", "name")}
    refs = field_references(fields) or [{"doc_id": term["doc_id"]}]
    suffix = str(term["slot"]) if term["slot"] else ""
    gaps = []
    for relation, alias in (("predecessor", "preceded"), ("successor", "succeeded")):
        evidence = field_references(fields, relation + suffix, alias + suffix)
        links = []
        for person in sorted(people, key=lambda p: (p["name"], p["id"])):
            if person["relation"] != relation:
                continue
            qualifier = None
            for ref in evidence:
                match = re.search(r"(?<!\w)" + re.escape(person["name"]) + r"(?!\w)", ref["text"], re.I)
                if match and (annotation := OFFICE_QUALIFIER.match(ref["text"], match.end())):
                    qualifier = annotation[1].casefold()
                    break
            links.append({"id": person["id"], "name": person["name"], "qualifier": qualifier,
                          "references": evidence or [{"doc_id": term["doc_id"]}]})
        term[f"{relation}s"] = links
        if term.get(f"{relation}_state") == "partial":
            gaps.append(Gap(term["id"], relation, "partially_parsed_people", evidence))
        elif not links and term.get(f"{relation}_state") != "no_named_holder":
            reason = "unresolved_person" if term[f"{relation}_raw"] else "missing"
            gaps.append(Gap(term["id"], relation, reason, evidence or [{"doc_id": term["doc_id"]}]))
    for end in ("start", "end"):
        if not term[f"{end}_date"]:
            term[f"{end}_date"] = None
            evidence = field_references(fields, f"term_{end}" + suffix)
            gaps.append(Gap(term["id"], f"{end}_date", term[f"{end}_precision"],
                            evidence or [{"doc_id": term["doc_id"]}]))
    if not term["office_id"]:
        gaps.append(Gap(term["id"], "office", "missing", refs))
    return {**term, "references": refs}, gaps
