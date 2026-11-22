"""Resolve Olympic event titles and read podium slots from each source."""

import re
from collections import defaultdict
from dataclasses import dataclass

from .corpus import Document, Field, Infobox, stable_id
from .values import UNKNOWN, looks_like_name, normalized, raw

EDITION_TITLE = re.compile(r"([0-9]{4}) (Summer|Winter) Olympics", re.IGNORECASE)
EVENT_TITLE = re.compile(r"(.+?) at the ([0-9]{4}) (Summer|Winter) Olympics\s+[–—-]\s+(.+)",
                         re.IGNORECASE)
EVENT_BOXES = {"olympic event", "international football competition", "international handball competition",
               "international ice hockey competition", "field hockey", "olympic water polo tournament",
               "rugby tournament"}
TOURNAMENT_SPORTS = {"football", "handball", "ice hockey", "field hockey", "water polo",
                     "rugby sevens", "volleyball", "curling", "basketball"}
PAIR_BOATS = {"470", "49er", "49er fx", "flying dutchman", "nacra 17", "star", "tornado"}
CREW_BOATS = {"yngling", "soling", "elliott 6 m"}
TRACK_EVENTS = {"sprint", "team sprint", "individual pursuit", "team pursuit", "keirin", "madison",
                "omnium", "points race", "track time trial"}
CANOES = re.compile(r"\b([ck])-?([124])\b")
DISTANCE = re.compile(r"\b[0-9]+(?:\.[0-9]+)? (?:m|km)\b")
WEIGHT = re.compile(r"(?<!\w)[+-]?[0-9]+(?:\.[0-9]+)? kg\b")
GENDER = re.compile(r"^(men|women|mixed|open)(?:'s|')?(?:\s+|$)")
PODIUM = re.compile(r"(gold|silver|bronze)(?:([1-9][0-9]*)?(noc)?|noc([1-9][0-9]*))$")
NOC_CODE = re.compile(r"[A-Z]{3}")
VACANCY = {"vacant", "not awarded", "no medal", "no award"}


def event_words(label: str) -> str:
    value = normalized(label).replace("ladies'", "women's").replace("×", "x")
    value = re.sub(r"(?<=[0-9]),(?=[0-9]{3}\b)", "", value)
    value = re.sub(r"(?<=\d)-(?=(?:kilo)?met(?:re|er)s?\b|km\b|m\b)", " ", value)
    value = re.sub(r"(?<=[0-9])\s*(?:kilomet(?:re|er)s?|km)\b", " km", value)
    value = re.sub(r"(?<=[0-9])\s*(?:met(?:re|er)s?|m)\b", " m", value)
    value = re.sub(r"(?<=[0-9])\s*(?:kilograms?|kg)\b", " kg", value)
    return value


def event_format(sport: str, label: str) -> str:
    if "relay" in label:
        return "relay"
    if sport == "cycling" and label == "madison":
        return "pair"
    if sport == "rowing" and label in {"quadruple sculls", "coxed pair"}:
        return "crew"
    if (re.search(r"\b(?:doubles|duet|pairs?|synchroni[sz]ed|two-man|two-woman|double sculls)\b", label)
            or sport == "beach volleyball" or sport == "sailing" and label in PAIR_BOATS
            or sport == "canoeing" and (m := CANOES.search(label)) and m[2] == "2"):
        return "pair"
    if (sport == "sailing" and label in CREW_BOATS
            or sport in {"bobsleigh", "rowing", "canoeing"} and
            re.search(r"\b(?:four|eight|[ck]-?4)\b", label)):
        return "crew"
    if "team" in label or "rhythmic group" in label or sport in TOURNAMENT_SPORTS:
        return "team"
    return "individual"


@dataclass(frozen=True)
class EventIdentity:
    sport: str
    discipline: str
    gender: str
    format: str
    event_class: str
    label: str
    season: str
    year: int
    title_label: str

    @property
    def series_id(self) -> str:
        return stable_id(self.season, self.sport, self.discipline, self.gender, self.format,
                         self.event_class, self.label)

    @property
    def event_id(self) -> str:
        return stable_id(self.games_id, self.series_id)

    @property
    def games_id(self) -> str:
        return f"{self.year}-{self.season.casefold()}"

    @property
    def fixed_roster_size(self) -> int | None:
        if self.format == "pair":
            return 2
        if self.sport == "rowing":
            return {"quadruple sculls": 4, "coxed pair": 3, "coxed four": 5, "coxless four": 4,
                    "lightweight coxless four": 4, "eight": 9}.get(self.label)
        if self.sport == "sailing" and self.label in CREW_BOATS:
            return 3
        return None


def event_identity(doc: Document) -> EventIdentity | None:
    match = EVENT_TITLE.fullmatch(doc.title)
    if not match:
        return None
    source_sport, year, season, title_label = match.groups()
    sport = normalized(source_sport)
    label = event_words(title_label)
    if label in {"qualification", "qualification summary"}:
        return None
    gender_match = GENDER.match(label)
    gender = gender_match[1] if gender_match else "unspecified"
    label = label[gender_match.end():] if gender_match else label
    box = doc.box("olympic event")
    described = event_words(raw(box.get("event") if box else None))
    lead = normalized(doc.text[doc.body_start:doc.body_start + 550])
    if gender == "unspecified":
        # Require the gender to introduce this event, not a historical comparison in its article.
        lead_event = re.sub(r"^the\s+", "", event_words(lead))
        for description in (described, lead_event):
            prefix = GENDER.match(description)
            if prefix and re.match(re.escape(label) + r"(?!\w)", description[prefix.end():]):
                gender = prefix[1]
                break
    discipline = sport
    if sport == "cycling":
        if label == "bmx" and ("bmx racing" in lead or "bmx racing" in described):
            label = "bmx racing"
        if label == "time trial" and f"{gender}'s road time trial" == described:
            label = "road time trial"
        if label == "pursuit" and f"{gender}'s individual pursuit" == described:
            label = "individual pursuit"
        if label.startswith("bmx"):
            discipline = "bmx"
        elif label.startswith("road ") or label == "individual road race":
            discipline = "road"
        elif label == "cross-country":
            discipline = "mountain bike"
        elif label in TRACK_EVENTS:
            discipline = "track"
    elif sport == "biathlon" and gender == "unspecified" and described.endswith(" " + label):
        if (described_gender := GENDER.match(described)) and "biathlon" in described:
            gender = described_gender[1]
    elif sport in {"artistic swimming", "synchronized swimming"} and label == "duet":
        sport = discipline = "artistic swimming"
    elif sport == "canoeing":
        discipline = "slalom" if "slalom" in label else "sprint"
    elif sport == "wrestling":
        discipline = label.split(" ", 1)[0]
    elif sport == "gymnastics":
        discipline = ("rhythmic" if label.startswith("rhythmic") else
                      "trampoline" if label == "trampoline" else "artistic")
    elif sport == "shooting":
        if any(mark in label for mark in ("skeet", "trap")):
            discipline = "shotgun"
        elif "pistol" in label:
            discipline = "pistol"
        elif "rifle" in label:
            discipline = "rifle"
    elif sport == "figure skating":
        gender = "mixed" if label in {"ice dance", "pair skating", "team event"} else gender
    elif sport == "bobsleigh":
        gender = "men" if label.endswith("-man") else "women" if label.endswith("-woman") else gender
    format_name = "pair" if sport == "figure skating" and label == "ice dance" else event_format(sport, label)
    event_class = (WEIGHT.search(label) or DISTANCE.search(label) or CANOES.search(label))
    return EventIdentity(sport, discipline, gender, format_name, event_class[0] if event_class else label,
                         label, season.title(), int(year), title_label)


def event_box(doc: Document) -> Infobox | None:
    return doc.box("olympic event") or doc.box(*EVENT_BOXES)


@dataclass(frozen=True)
class PodiumSlot:
    color: str
    slot: int
    recipient: Field | None = None
    noc: Field | None = None
    team_field: bool = False

    def attributes(self, group: bool) -> tuple[str, int, str, str]:
        recipient = raw(self.recipient).strip()
        noc = raw(self.noc).strip()
        offset = 0
        if group and not noc:
            # Some team infoboxes carry the code in the medal field itself.
            if self.team_field:
                tag = re.fullmatch(r"(?:[0-9]+\s+)?([A-Z]{3})", recipient)
            else:
                tag = re.match(r"([A-Z]{3})(?=$|[\s,;:/]|[A-Z][a-z])", recipient)
            if tag:
                noc = tag[1]
                offset = tag.end()
        state = "reported"
        if normalized(recipient) in VACANCY:
            state = "vacant"
        elif normalized(recipient) in UNKNOWN and not NOC_CODE.fullmatch(noc):
            state = "unresolved"
        return noc if NOC_CODE.fullmatch(noc) else "", offset, state, recipient


def podium_slots(box: Infobox) -> list[PodiumSlot]:
    if box.template == "olympic event":
        positions: dict[tuple[str, int], dict[str, Field]] = defaultdict(dict)
        for field in box.fields:
            if match := PODIUM.fullmatch(field.key):
                color, suffix, noc, noc_suffix = match.groups()
                positions[color, int(suffix or noc_suffix or "1")].setdefault(
                    "noc" if noc or noc_suffix else "recipient", field)
        return [PodiumSlot(color, slot, **fields) for (color, slot), fields in sorted(positions.items())]
    alternate = {"gold": ("champion_other", "champion", "champions", "winners"),
                 "silver": ("second_other", "second", "runnerup"),
                 "bronze": ("third_other", "third")}
    return [PodiumSlot(color, 1, recipient=field, team_field=True)
            for color, keys in alternate.items() if (field := box.get(*keys))]


def table_podium(doc: Document) -> list[PodiumSlot]:
    """Recover a three-cell podium summary, never the ranks of a qualifying heat."""
    pattern = (r"(?m)^Results table\s*\n(?:!\s*\|\s*Gold:\s*\|\s*!\s*\|\s*Silver:\s*"
               r"\|\s*!\s*\|\s*Bronze:\s*\n)?([^\n]+)$")
    match = re.search(pattern, doc.text[doc.body_start:])
    if not match or "Medalists" not in doc.text[doc.body_start:doc.body_start + match.start()]:
        return []
    line = match[1]
    cells = list(re.finditer(r"[^|]+", line))
    if len(cells) != 3:
        return []
    slots = []
    for color, cell in zip(("gold", "silver", "bronze"), cells):
        value = cell[0].strip()
        pair = re.fullmatch(r"(.+?)(?:,?\s+([A-Z]{3}))?", value)
        if not pair or not looks_like_name(pair[1]):
            return []
        start = doc.body_start + match.start(1) + cell.start() + cell[0].index(value)
        def field(key, text, offset):
            return Field(stable_id(doc.id, offset, offset + len(text)), key, text, offset, offset + len(text))
        name = field(color, pair[1], start)
        noc = None
        if pair[2]:
            noc = field(color + "noc", pair[2], start + pair.start(2))
        else:
            affiliations = list(re.finditer(r"(?:^|\|)\s*" + re.escape(name.value)
                                           + r"\s*\|\s*([A-Z]{3})(?=\s*(?:\||$))", doc.text, re.M))
            if len({m[1] for m in affiliations}) == 1:
                noc = field(color + "noc", affiliations[0][1], affiliations[0].start(1))
        slots.append(PodiumSlot(color, 1, name, noc))
    return slots
