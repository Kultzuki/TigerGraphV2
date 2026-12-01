"""Generic provenance header parsing, universal epistemic types, and corpus entity linking."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta, timezone
from typing import TYPE_CHECKING

from .corpus import Document, stable_id
from .events import event_words
from .values import looks_like_name, normalized

if TYPE_CHECKING:
    from .dataset import Dataset

SOURCE_CLASSES = (
    "official_decision",
    "official_record",
    "official_schedule",
    "official_draft",
    "provisional_display",
    "legacy_or_partial_feed",
    "secondary_media",
    "informal_or_witness",
    "model_or_speculation",
)
SOURCE_CLASS_SET = frozenset(SOURCE_CLASSES)

MODALITIES = (
    "certified",
    "binding",
    "recorded",
    "reported",
    "provisional",
    "draft",
    "estimated",
    "speculative",
    "incomplete",
    "unavailable",
    "absence_of_record",
)
MODALITY_SET = frozenset(MODALITIES)

CLAIM_RELATIONS = (
    "supersedes",
    "repeats",
    "contradicts",
    "corroborates",
    "clarifies",
)
RELATION_EDGES = {
    "supersedes": "ClaimSupersedes",
    "repeats": "ClaimRepeats",
    "contradicts": "ClaimContradicts",
    "corroborates": "ClaimCorroborates",
    "clarifies": "ClaimClarifies",
}
EDGE_TO_RELATION = {edge: rel for rel, edge in RELATION_EDGES.items()}

ENTITY_KINDS = frozenset({"person", "event", "organization", "location", "other"})

STANDARD_ZONES: dict[str, timezone] = {
    "UTC": UTC,
    "GMT": UTC,
    "Z": UTC,
    "PDT": timezone(timedelta(hours=-7)),
    "PST": timezone(timedelta(hours=-8)),
    "EDT": timezone(timedelta(hours=-4)),
    "EST": timezone(timedelta(hours=-5)),
    "CDT": timezone(timedelta(hours=-5)),
    "CST": timezone(timedelta(hours=-6)),
    "MDT": timezone(timedelta(hours=-6)),
    "MST": timezone(timedelta(hours=-7)),
    "CET": timezone(timedelta(hours=1)),
    "CEST": timezone(timedelta(hours=2)),
    "BST": timezone(timedelta(hours=1)),
    "IST": timezone(timedelta(hours=5, minutes=30)),
    "JST": timezone(timedelta(hours=9)),
    "KST": timezone(timedelta(hours=9)),
    "AEST": timezone(timedelta(hours=10)),
    "AEDT": timezone(timedelta(hours=11)),
    "NZST": timezone(timedelta(hours=12)),
    "NZDT": timezone(timedelta(hours=13)),
}

_PAREN_TZ_RE = re.compile(
    r"^(\d{4}-\d\d-\d\d)[ T](\d\d:\d\d(?::\d\d)?)\s*(?:([A-Za-z]{1,5})\s*)?\((?:UTC|GMT)([+-]\d\d:\d\d)\)$"
)
_ABBR_TZ_RE = re.compile(
    r"^(\d{4}-\d\d-\d\d)[ T](\d\d:\d\d(?::\d\d)?)\s+([A-Za-z]{1,5})$"
)
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d\d-\d\d$")
_YEAR_RE = re.compile(r"\b(1[89]\d\d|20[0-3]\d)\b")
_LEADING_GENITIVE_RE = re.compile(r"^(?:men's|women's|mixed)\s+", re.IGNORECASE)


def _normalize_dashes(text: str) -> str:
    return text.replace("\u2212", "-").replace("\u2013", "-").strip()


def _parse_offset(offset_str: str) -> timezone:
    sign = 1 if offset_str[0] == "+" else -1
    hours, minutes = (int(part) for part in offset_str[1:].split(":"))
    if hours > 23 or minutes > 59:
        raise ValueError(f"Invalid timezone offset: {offset_str!r}")
    return timezone(timedelta(hours=sign * hours, minutes=sign * minutes))


@dataclass(frozen=True)
class Moment:
    iso: str
    epoch: int

    @classmethod
    def instant(cls, dt: datetime) -> "Moment":
        utc_dt = dt.astimezone(UTC)
        return cls(utc_dt.isoformat(), int(utc_dt.timestamp()))

    @classmethod
    def day(cls, day: date, zone: timezone) -> "Moment":
        return cls(day.isoformat(), int(datetime.combine(day, time(), zone).timestamp()))


def parse_timestamp(raw_ts: str) -> tuple[Moment, timezone]:
    """Parse an explicit timestamp with arbitrary UTC±HH:MM offset, ISO-8601, or standard zone."""
    text = _normalize_dashes(raw_ts)
    if not text:
        raise ValueError("Empty timestamp.")

    if match := _PAREN_TZ_RE.fullmatch(text):
        date_part, time_part, abbr, offset_str = match.groups()
        tz = _parse_offset(offset_str)
        if abbr:
            known = STANDARD_ZONES.get(abbr.upper())
            if known is not None and known.utcoffset(None) != tz.utcoffset(None):
                raise ValueError(f"Inconsistent timezone abbreviation {abbr!r} for {offset_str}.")
        dt = datetime.fromisoformat(f"{date_part}T{time_part}").replace(tzinfo=tz)
        return Moment.instant(dt), tz

    if match := _ABBR_TZ_RE.fullmatch(text):
        date_part, time_part, abbr = match.groups()
        tz = STANDARD_ZONES.get(abbr.upper())
        if tz is None:
            raise ValueError(f"Unknown timezone abbreviation {abbr!r} without explicit UTC offset.")
        dt = datetime.fromisoformat(f"{date_part}T{time_part}").replace(tzinfo=tz)
        return Moment.instant(dt), tz

    try:
        iso_candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        dt = datetime.fromisoformat(iso_candidate)
    except ValueError as exc:
        raise ValueError(f"Unparseable timestamp: {raw_ts!r}") from exc

    if dt.tzinfo is None:
        raise ValueError(f"Timestamp requires an explicit timezone offset: {raw_ts!r}")
    tz = timezone(dt.utcoffset() or timedelta(0))
    return Moment.instant(dt), tz


def parse_optional_moment(raw_value: str | None, default_tz: timezone) -> Moment | None:
    """Parse an optional date or datetime string; attaches default_tz only to naive timestamps."""
    if raw_value is None:
        return None
    text = _normalize_dashes(raw_value)
    if not text:
        return None
    if _DATE_ONLY_RE.fullmatch(text):
        return Moment.day(date.fromisoformat(text), default_tz)
    try:
        moment, _ = parse_timestamp(text)
        return moment
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"Unparseable optional temporal value: {raw_value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=default_tz)
    return Moment.instant(dt)


@dataclass(frozen=True)
class EntityMention:
    name: str
    kind: str = "other"


@dataclass(frozen=True)
class SourceRecord:
    doc: Document
    source_name: str
    published: Moment
    tz: timezone
    body_start: int
    body: str


@dataclass(frozen=True)
class ExtractedClaim:
    topic_key: str
    claim_summary: str
    population_scope: str
    value_text: str
    entity_mentions: tuple[EntityMention, ...]
    subjects: tuple[tuple[str, str], ...]
    modality: str
    start: int
    end: int
    exact_quote: str
    observed: Moment | None = None
    effective: Moment | None = None
    expires: Moment | None = None
    references_earlier_source: str = ""
    relation_to_prior: str = ""


@dataclass(frozen=True)
class ExtractedDocument:
    doc_id: str
    source_name: str
    source_class: str
    document_domain: str
    published: Moment
    claims: tuple[ExtractedClaim, ...]


def parse_source_header(text: str) -> tuple[str, Moment, timezone, int] | None:
    """Detect a leading Source:/Published: provenance header in any document."""
    lines = text.splitlines(keepends=True)
    idx = 0
    # Skip leading blank lines or bracketed editorial/synthetic notice lines.
    while idx < len(lines):
        stripped = lines[idx].strip()
        if not stripped or (stripped.startswith("[") and stripped.endswith("]")):
            idx += 1
            continue
        break

    source_name: str | None = None
    published_raw: str | None = None
    header_end = 0
    seen_fields = 0
    offset = sum(len(line) for line in lines[:idx])

    while idx < len(lines) and seen_fields < 2:
        line = lines[idx]
        stripped = line.strip()
        if stripped.startswith("Source:") and source_name is None:
            source_name = stripped.removeprefix("Source:").strip()
            seen_fields += 1
            offset += len(line)
            header_end = offset
            idx += 1
            continue
        if stripped.startswith("Published:") and published_raw is None:
            published_raw = stripped.removeprefix("Published:").strip()
            seen_fields += 1
            offset += len(line)
            header_end = offset
            idx += 1
            continue
        break

    if not source_name or not published_raw:
        return None

    while idx < len(lines) and not lines[idx].strip():
        header_end += len(lines[idx])
        idx += 1

    published, tz = parse_timestamp(published_raw)
    return source_name, published, tz, header_end


def has_source_header(text: str) -> bool:
    """Return True if the document contains a valid leading Source:/Published: header."""
    try:
        return parse_source_header(text) is not None
    except ValueError:
        return False


def parse_source_record(doc: Document) -> SourceRecord:
    """Parse a Document with a provenance header into a SourceRecord."""
    parsed = parse_source_header(doc.text)
    if parsed is None:
        raise ValueError(f"{doc.id}: missing Source:/Published: provenance header.")
    source_name, published, tz, body_start = parsed
    return SourceRecord(
        doc=doc,
        source_name=source_name,
        published=published,
        tz=tz,
        body_start=body_start,
        body=doc.text[body_start:],
    )


def mentions(text: str, phrase: str) -> bool:
    """Check whether normalized/lowercased phrase appears at word boundaries in text."""
    return bool(phrase and re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text))


@dataclass(frozen=True)
class IndexedEvent:
    event_id: str
    year: int
    season: str
    synthetic: bool
    sport: str
    discipline: str
    gender: str
    event_format: str
    event_name: str
    aliases: tuple[str, ...]
    venue: str
    date_raw: str
    podium_people: tuple[str, ...]
    podium_nocs: tuple[str, ...]


@dataclass
class IndexedPerson:
    person_id: str
    name: str
    name_key: str
    kind: str
    event_ids: set[str] = field(default_factory=set)
    sports: set[str] = field(default_factory=set)
    nocs: set[str] = field(default_factory=set)


class EntityCatalog:
    """Generic corpus-wide index over TigerGraph Event and Person vertices."""

    def __init__(self, corpus: Dataset) -> None:
        self.corpus = corpus
        self.events: list[IndexedEvent] = []
        self.events_by_id: dict[str, IndexedEvent] = {}
        self.games_years: set[int] = {
            int(g["year"]) for g in corpus.vertices.get("GamesEdition", {}).values() if "year" in g
        }
        self.people_by_id: dict[str, IndexedPerson] = {}
        self.people_by_name_key: dict[str, list[str]] = defaultdict(list)
        self.people_by_surname: dict[str, list[str]] = defaultdict(list)

        self._build_index(corpus)

    def _build_index(self, corpus: Dataset) -> None:
        editions = corpus.vertices.get("GamesEdition", {})
        series_map = corpus.vertices.get("EventSeries", {})

        records_by_event: dict[str, list[dict]] = defaultdict(list)
        for rec in corpus.vertices.get("EventRecord", {}).values():
            records_by_event[rec["event_id"]].append(rec)

        awards_by_event: dict[str, list[str]] = defaultdict(list)
        for eid, aid in corpus.edges.get("EventHasAward", ()):
            awards_by_event[eid].append(aid)

        claims_by_award: dict[str, list[str]] = defaultdict(list)
        for aid, cid in corpus.edges.get("AwardHasClaim", ()):
            claims_by_award[aid].append(cid)

        recipients_by_claim: dict[str, list[str]] = defaultdict(list)
        for cid, rid in corpus.edges.get("ClaimHasRecipient", ()):
            recipients_by_claim[cid].append(rid)

        nocs_by_claim: dict[str, list[str]] = defaultdict(list)
        for cid, noc in corpus.edges.get("ClaimHasNOC", ()):
            nocs_by_claim[cid].append(noc)

        person_by_recipient: dict[str, str] = {}
        for rid, pid in corpus.edges.get("RecipientIsPerson", ()):
            person_by_recipient[rid] = pid

        for pid, pdata in corpus.vertices.get("Person", {}).items():
            self._register_person(pid, pdata["name"], pdata["name_key"], pdata.get("kind", "named"))

        for eid, ev in sorted(corpus.vertices.get("Event", {}).items()):
            edition = editions.get(ev["games_id"], {})
            series = series_map.get(ev["series_id"], {})
            year = int(edition.get("year", 0))
            season = str(edition.get("season", ""))
            sport = str(series.get("sport", ""))
            discipline = str(series.get("discipline", ""))
            gender = str(series.get("gender", ""))
            event_format = str(series.get("event_format", ""))
            event_name = str(series.get("event_name", ""))

            aliases: set[str] = set()
            venues: list[str] = []
            dates: list[str] = []
            for rec in records_by_event.get(eid, []):
                for field_name in ("source_label", "infobox_label"):
                    val = event_words(rec.get(field_name, ""))
                    if val:
                        aliases.add(val)
                if rec.get("venue"):
                    venues.append(event_words(rec["venue"]))
                if rec.get("date_raw"):
                    dates.append(rec["date_raw"])

            if event_name:
                aliases.add(event_words(event_name))
                if gender:
                    aliases.add(event_words(f"{gender} {event_name}"))
                if sport:
                    aliases.add(event_words(f"{sport} {event_name}"))
            aliases.difference_update({"", "men's", "women's", "mixed"})

            podium_pids: list[str] = []
            podium_nocs: set[str] = set()
            for aid in awards_by_event.get(eid, []):
                for cid in claims_by_award.get(aid, []):
                    for noc in nocs_by_claim.get(cid, []):
                        podium_nocs.add(noc)
                    for rid in recipients_by_claim.get(cid, []):
                        pid = person_by_recipient.get(rid)
                        if pid and pid in self.people_by_id:
                            podium_pids.append(pid)
                            person = self.people_by_id[pid]
                            person.event_ids.add(eid)
                            if sport:
                                person.sports.add(sport)
                            person.nocs.update(nocs_by_claim.get(cid, []))

            indexed = IndexedEvent(
                event_id=eid,
                year=year,
                season=season,
                synthetic=bool(ev.get("synthetic", False)),
                sport=sport,
                discipline=discipline,
                gender=gender,
                event_format=event_format,
                event_name=event_name,
                aliases=tuple(sorted(aliases)),
                venue=venues[0] if venues else "",
                date_raw=dates[0] if dates else "",
                podium_people=tuple(dict.fromkeys(podium_pids)),
                podium_nocs=tuple(sorted(podium_nocs)),
            )
            self.events.append(indexed)
            self.events_by_id[eid] = indexed

    def _register_person(self, pid: str, name: str, name_key: str, kind: str) -> IndexedPerson:
        if pid in self.people_by_id:
            return self.people_by_id[pid]
        person = IndexedPerson(person_id=pid, name=name, name_key=name_key, kind=kind)
        self.people_by_id[pid] = person
        if pid not in self.people_by_name_key[name_key]:
            self.people_by_name_key[name_key].append(pid)
        parts = name_key.split()
        if len(parts) >= 2:
            surname = parts[-1]
            if pid not in self.people_by_surname[surname]:
                self.people_by_surname[surname].append(pid)
        return person

    def _candidate_years(self, record: SourceRecord) -> set[int] | None:
        """Infer explicit corpus years from doc text; returns empty set if non-corpus years appear."""
        text = f"{record.doc.title} {record.body}"
        explicit_years = {int(y) for y in _YEAR_RE.findall(text)}
        if explicit_years:
            overlap = explicit_years & self.games_years
            return overlap  # empty set means text explicitly targets non-corpus years
        pub_year = datetime.fromisoformat(record.published.iso).year
        return {pub_year} if pub_year in self.games_years else set()

    def _match_events(
        self,
        text: str,
        allowed_years: set[int],
        domain_text: str,
        person_names: set[str],
    ) -> list[IndexedEvent]:
        if not allowed_years:
            return []
        norm_text = event_words(text)
        norm_domain = event_words(domain_text)
        scored: list[tuple[tuple[int, int, int, int], IndexedEvent]] = []

        for ev in self.events:
            if ev.year not in allowed_years:
                continue

            full_alias_len = max((len(a) for a in ev.aliases if mentions(norm_text, a)), default=0)
            short_name = _LEADING_GENITIVE_RE.sub("", ev.event_name)
            short_match = int(bool(short_name) and mentions(norm_text, event_words(short_name)))
            gender_match = int(bool(ev.gender) and mentions(norm_text, event_words(ev.gender)))

            sport_match = int(
                bool(ev.sport) and (mentions(norm_text, event_words(ev.sport)) or mentions(norm_domain, event_words(ev.sport)))
            )
            discipline_match = int(
                bool(ev.discipline)
                and (mentions(norm_text, event_words(ev.discipline)) or mentions(norm_domain, event_words(ev.discipline)))
            )
            venue_match = int(bool(ev.venue) and mentions(norm_text, ev.venue))

            podium_hits = 0
            for pid in ev.podium_people:
                pname = self.people_by_id[pid].name_key
                if pname in person_names or mentions(norm_text, pname):
                    podium_hits += 1

            # Require concrete event identity evidence (alias, short event + sport/venue, or 2+ podium names + venue/sport)
            has_identity = bool(
                full_alias_len > 0
                or (short_match and (sport_match or discipline_match or venue_match))
                or (podium_hits >= 2 and (sport_match or venue_match))
                or (podium_hits >= 1 and full_alias_len > 0)
            )
            if not has_identity:
                continue

            # If text names a gender (men's / women's) that conflicts with ev.gender, penalize
            other_gender_conflict = 0
            if ev.gender in {"men", "women"}:
                opposite = "women" if ev.gender == "men" else "men"
                if mentions(norm_text, opposite) and not mentions(norm_text, ev.gender):
                    other_gender_conflict = 1

            score = (
                -other_gender_conflict,
                int(full_alias_len > 0),
                sport_match + discipline_match + venue_match + gender_match,
                podium_hits * 100 + full_alias_len + short_match * 10,
            )
            scored.append((score, ev))

        if not scored:
            return []
        best_score = max(score for score, _ in scored)
        if best_score[0] < 0 and any(s[0] == 0 for s, _ in scored):
            pass
        winners = [ev for score, ev in scored if score == best_score]
        return winners

    def _resolve_persons(
        self,
        record: SourceRecord,
        claim: ExtractedClaim,
        matched_events: list[IndexedEvent],
        domain_text: str,
        corpus: Dataset,
    ) -> list[str]:
        resolved: list[str] = []
        matched_event_ids = {ev.event_id for ev in matched_events}
        matched_sports = {ev.sport for ev in matched_events if ev.sport}
        domain_norm = normalized(domain_text)
        doc_norm = normalized(f"{record.doc.title} {record.body}")
        quote_norm = normalized(claim.exact_quote)

        candidate_names: list[str] = [
            m.name for m in claim.entity_mentions if m.kind == "person" and m.name.strip()
        ]
        # Also detect any podium person of matched events explicitly named in the exact quote
        for ev in matched_events:
            for pid in ev.podium_people:
                person = self.people_by_id[pid]
                if mentions(quote_norm, person.name_key) and person.name not in candidate_names:
                    candidate_names.append(person.name)

        for raw_name in candidate_names:
            name_key = normalized(raw_name)
            if not name_key:
                continue

            # 1. Exact full-name match in corpus
            pids = self.people_by_name_key.get(name_key, [])
            if pids:
                if matched_event_ids:
                    ev_pids = [pid for pid in pids if self.people_by_id[pid].event_ids & matched_event_ids]
                    if ev_pids:
                        resolved.extend(ev_pids)
                        continue
                if matched_sports:
                    sp_pids = [pid for pid in pids if self.people_by_id[pid].sports & matched_sports]
                    if sp_pids:
                        resolved.extend(sp_pids)
                        continue
                resolved.extend(pids)
                continue

            # 2. Single-token surname or pluralized surname (e.g. "Tursunovs" -> "tursunov")
            tokens = name_key.split()
            if len(tokens) == 1:
                stem = tokens[0]
                surname_candidates = [stem]
                if stem.endswith("'s") or stem.endswith("s"):
                    surname_candidates.append(stem.rstrip("s").rstrip("'"))
                matched_surname_pids: list[str] = []
                for cand in surname_candidates:
                    for pid in self.people_by_surname.get(cand, []):
                        person = self.people_by_id[pid]
                        # Scope by matched events, or by domain/sport + doc text
                        if matched_event_ids and (person.event_ids & matched_event_ids):
                            matched_surname_pids.append(pid)
                        elif not matched_event_ids and person.sports and any(
                            mentions(domain_norm, normalized(sp)) or mentions(doc_norm, normalized(sp))
                            for sp in person.sports
                        ):
                            # If NOC/country or event year matches, keep
                            if any(self.events_by_id[eid].year in self._candidate_years(record) for eid in person.event_ids):
                                matched_surname_pids.append(pid)
                if matched_surname_pids:
                    resolved.extend(matched_surname_pids)
                    continue

            # 3. Attested multi-word new person name not yet in corpus
            if len(tokens) >= 2 and looks_like_name(raw_name) and mentions(normalized(record.doc.text), name_key):
                if matched_events:
                    ev = matched_events[0]
                    pid = stable_id("athlete", f"{ev.sport}:{ev.synthetic}", name_key)
                    kind = "athlete"
                else:
                    pid = stable_id("named", "", name_key)
                    kind = "named"
                if pid not in corpus.vertices["Person"]:
                    corpus.vertex("Person", pid, name=raw_name.strip(), name_key=name_key, kind=kind)
                self._register_person(pid, raw_name.strip(), name_key, kind)
                resolved.append(pid)

        return list(dict.fromkeys(resolved))

    def link_claim(
        self,
        record: SourceRecord,
        document_domain: str,
        claim: ExtractedClaim,
        corpus: Dataset,
    ) -> tuple[tuple[str, str], ...]:
        """Deterministically link an extracted claim to TigerGraph Event and Person vertices."""
        allowed_years = self._candidate_years(record)
        person_names = {
            normalized(m.name) for m in claim.entity_mentions if m.kind == "person" and m.name.strip()
        }
        event_mentions = " ".join(m.name for m in claim.entity_mentions if m.kind == "event")
        claim_text = f"{claim.exact_quote} {claim.claim_summary} {event_mentions}"
        domain_text = f"{document_domain} {record.doc.title} {record.source_name}"

        matched_events = self._match_events(claim_text, allowed_years, domain_text, person_names)

        # Fallback to document-level matching if claim-level didn't find an event,
        # unless the document clearly spans multiple distinct events and this claim is person-scoped.
        if not matched_events:
            doc_text = f"{record.doc.title} {record.source_name} {record.body}"
            doc_events = self._match_events(doc_text, allowed_years, domain_text, person_names)
            if len(doc_events) == 1:
                matched_events = doc_events
            elif len(doc_events) > 1 and not person_names:
                matched_events = doc_events

        matched_person_ids = self._resolve_persons(record, claim, matched_events, domain_text, corpus)

        # Backfill Event vertices from linked People when no direct event matched
        if not matched_events and matched_person_ids:
            backfill: list[IndexedEvent] = []
            for pid in matched_person_ids:
                person = self.people_by_id.get(pid)
                if not person:
                    continue
                for eid in sorted(person.event_ids):
                    ev = self.events_by_id.get(eid)
                    if ev is None:
                        continue
                    if document_domain and ev.sport and not mentions(
                        normalized(f"{document_domain} {record.doc.title} {record.body}"), normalized(ev.sport)
                    ):
                        continue
                    backfill.append(ev)
            matched_events = backfill

        subjects: set[tuple[str, str]] = set()
        for ev in matched_events:
            if ev.event_id in corpus.vertices.get("Event", {}):
                subjects.add(("Event", ev.event_id))
        for pid in matched_person_ids:
            if pid in corpus.vertices.get("Person", {}):
                subjects.add(("Person", pid))
        return tuple(sorted(subjects))
