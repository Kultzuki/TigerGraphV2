"""Evidence and subject identities shared by the LA 2028 source-record parsers."""

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, timezone

from .corpus import Document, stable_id
from .events import EventIdentity, event_box, event_identity, event_words, podium_slots
from .values import normalized, raw

ZONES = {"PDT": timezone(-timedelta(hours=7)), "UTC": UTC, "CET": timezone(timedelta(hours=1))}
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
DAY = rf"\d{{1,2}} {MONTH}"
CLOCK = r"\d{1,2}:\d{2} (?:PDT|UTC|CET)"
HEADER = re.compile(r"^Source: (.+)\r?\nPublished: (\d{4}-\d\d-\d\d \d\d:\d\d) "
                    r"(PDT|UTC|CET) \(UTC([+−-]\d\d:\d\d)\)\r?\n\s*", re.MULTILINE)

# Classify the named publisher and form. Authority is chosen separately for each predicate.
SOURCE_TYPES = {
    "medal aggregator": "aggregator", "signed clock log": "clock_log",
    "volunteer notebook": "witness", "spectator voice note": "witness",
    "shooting jury": "shooting_jury", "tourism website": "tourism_listing",
    "cycling stats blog": "profile_blog", "fan account": "fan_post",
    "timing contractor": "timing_export", "timing jury": "timing_jury",
    "entry certificate": "entry_certificate", "scoreboard operator": "scoreboard",
    "chief inspector": "inspection_decision", "equipment inspector": "inspection_query",
    "fan schedule blog": "schedule_blog", "local sports bulletin": "sports_media",
    "table tennis media feed": "media_schedule", "spectator blog": "spectator_blog",
    "coaching analytics": "analytics_model", "delegation media desk": "delegation",
    "fencing jury": "medal_register", "headline roundup": "headlines",
    "sports newsletter": "newsletter", "gate access system": "access_log",
    "tournament schedule": "official_schedule", "published schedule": "official_schedule",
    "archery operations": "operations_audit", "signed assignment": "venue_assignment",
    "photo-finish jury": "photo_finish_jury", "transfer notice": "transfer_notice",
    "legacy format": "legacy_feed", "binding safety bulletin": "binding_bulletin",
    "registration database": "registration", "registration system": "registration",
    "automated email": "ticketing", "venue planning office": "draft_allocation",
    "signed operations log": "race_log",
}
STATUSES = frozenset({"recorded", "reported", "certified", "provisional", "draft", "binding",
                      "estimated", "speculative", "incomplete", "unavailable"})


@dataclass(frozen=True)
class Moment:
    iso: str
    epoch: int

    @classmethod
    def instant(cls, dt: datetime) -> "Moment":
        return cls(dt.astimezone(UTC).isoformat(), int(dt.timestamp()))

    @classmethod
    def day(cls, day: date, zone: timezone) -> "Moment":
        return cls(day.isoformat(), int(datetime.combine(day, time(), zone).timestamp()))


def civil_date(value: str, year: int) -> date:
    fields = value.split()
    if len(fields) == 2:
        fields.append(str(year))
    return datetime.strptime(" ".join(fields), "%d %B %Y").date()


def zoned_clock(value: str, day: date) -> Moment:
    clock, zone = value.split()
    at = datetime.strptime(clock, "%H:%M").time()
    return Moment.instant(datetime.combine(day, at, ZONES[zone]))


@dataclass(frozen=True)
class LinkHint:
    source_type: str
    predicate: str
    qualifier: str
    relation: str = "based_on"


@dataclass(frozen=True)
class ExtractedClaim:
    subjects: tuple[tuple[str, str], ...]
    predicate: str
    qualifier: str
    value: object
    status: str
    start: int
    end: int
    evidence: str
    observed: Moment | None = None
    effective: Moment | None = None
    expires: Moment | None = None
    links: tuple[LinkHint, ...] = ()


class SourceRecord:
    def __init__(self, doc: Document):
        self.doc = doc
        header = HEADER.search(doc.text)
        if not header:
            raise ValueError(f"{doc.id}: missing source name or publication time.")
        self.source_name = header[1]
        self.publication = datetime.fromisoformat(header[2]).replace(tzinfo=ZONES[header[3]])
        offset = header[4].replace("−", "-").replace(":", "")
        if self.publication.strftime("%z") != offset:
            raise ValueError(f"{doc.id}: inconsistent publication timezone.")
        self.published = Moment.instant(self.publication)
        self.body_start = header.end()
        self.body = doc.text[self.body_start:]
        kinds = {kind for phrase, kind in SOURCE_TYPES.items() if phrase in self.source_name.casefold()}
        if len(kinds) != 1:
            raise ValueError(f"{doc.id}: unknown or ambiguous source format.")
        self.source_type = kinds.pop()
        self.claims: list[ExtractedClaim] = []

    def find(self, pattern: str) -> re.Match:
        match = re.search(pattern, self.body, re.IGNORECASE)
        if match is None:
            raise ValueError(f"{self.doc.id}: missing evidence for source format {self.source_type} ({pattern}).")
        return match

    def emit(self, match: re.Match, subject: "SourceEvent | tuple[tuple[str, str], ...]",
             predicate: str, value: object, *, qualifier: str = "", status: str = "reported",
             observed: Moment | None = None, effective: Moment | None = None, expires: Moment | None = None,
             links: tuple[LinkHint, ...] = ()) -> None:
        subjects = (("Event", subject.identity.event_id),) if isinstance(subject, SourceEvent) else subject
        start, end = (self.body_start + offset for offset in match.span())
        self.claims.append(ExtractedClaim(subjects, predicate, qualifier, value, status, start, end,
                                          match[0], observed, effective, expires, links))


def mentions(text: str, phrase: str) -> bool:
    return bool(phrase and re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text))


@dataclass(frozen=True)
class SourceEvent:
    identity: EventIdentity
    doc_id: str
    aliases: tuple[str, ...]
    venue: str
    date_text: str
    podium: tuple[tuple[str, str], ...]

    @property
    def day(self) -> Moment | None:
        if re.fullmatch(rf"{DAY}(?: \d{{4}})?", self.date_text):
            return Moment.day(civil_date(self.date_text, self.identity.year), ZONES["PDT"])
        return None


class SubjectCatalog:
    def __init__(self, documents: list[Document]):
        self.events: list[SourceEvent] = []
        for doc in documents:
            if not doc.synthetic or not (event := event_identity(doc)) or event.year != 2028:
                continue
            box = event_box(doc)
            if not box:
                continue
            aliases = {event_words(event.title_label), event_words(raw(box.get("event")))}
            aliases.difference_update({"", "men's", "women's", "mixed"})
            podium = tuple((raw(slot.recipient), raw(slot.noc)) for slot in podium_slots(box) if slot.recipient)
            self.events.append(SourceEvent(event, doc.id, tuple(sorted(aliases)), event_words(raw(box.get("venue"))),
                                           raw(box.get("date")), podium))

    def event(self, record: SourceRecord, *, excerpt: str | None = None, sport: str = "") -> SourceEvent:
        text = event_words(excerpt if excerpt is not None else
                           f"{record.doc.title} {record.source_name} {record.body}")
        matches = []
        for event in self.events:
            identity = event.identity
            if sport and identity.sport != sport:
                continue
            full = max((len(alias) for alias in event.aliases if mentions(text, alias)), default=0)
            label = re.sub(r"^(?:\d+ m |individual )", "", identity.label)
            names = sum(mentions(text, event_words(name)) for name, _ in event.podium)
            venue_word = event.venue.rsplit(" ", 1)[-1]
            named_at_venue = names >= 2 and len(venue_word) >= 5 and mentions(text, venue_word)
            if not (full or mentions(text, identity.label) or mentions(text, label) or named_at_venue):
                continue
            support = int(mentions(text, identity.sport)) + int(mentions(text, event.venue))
            matches.append(((bool(full), support, names, full), event))
        best = max((score for score, _ in matches), default=None)
        targets = {event.identity.event_id: event for score, event in matches if score == best}
        if len(targets) != 1:
            raise ValueError(f"{record.doc.id}: source event is unresolved ({sorted(targets)}).")
        return next(iter(targets.values()))

    def people(self, names: list[str], sport: str) -> tuple[tuple[str, str], ...]:
        available = {normalized(name) for event in self.events if event.identity.sport == sport
                     for name, _ in event.podium}
        keys = {normalized(name) for name in names}
        if not keys or not keys <= available:
            raise ValueError(f"Unverified {sport} athlete identities: {sorted(keys - available)}.")
        return tuple(("Person", stable_id("athlete", f"{sport}:True", key)) for key in sorted(keys))
