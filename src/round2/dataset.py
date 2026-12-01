"""Build the typed graph and exact source links before touching TigerGraph."""

import hashlib
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache

from .corpus import Coverage, Document, Field, Infobox, Passage, stable_id
from .events import EDITION_TITLE, EVENT_TITLE, EventIdentity, event_box, event_identity, podium_slots, table_podium
from .source_records import has_source_header
from .values import NUMBER, ParsedNames, money_value, names_in_value, normalized, raw, summary_count, term_date

PERSON_BOXES = ("person", "officeholder", "writer", "scientist")
FILM_ROLES = {"director", "producer", "starring", "cinematography", "editing", "music",
              "writer", "screenplay", "story", "narrator"}
FILM_FIELDS = ("name", "released", "runtime", "country", "language")
OFFICE_SLOT = re.compile(r"([^0-9]+?)([0-9]*)$")
OFFICE_LABELS = {
    "state_house": "State House", "state_senate": "State Senate", "state_assembly": "State Assembly",
    "state_delegate": "House of Delegates", "parliament": "Parliament", "assembly": "Assembly",
}
OFFICE_FIELDS = {"office", "order", "title", "state", "district", "constituency", "constituency_mp",
                 "jr/sr", "term_start", "term_end", "predecessor", "successor", "preceded", "succeeded",
                 "president", "prime_minister", "governor", "lieutenant", "deputy", "alongside",
                 "vice_president", *OFFICE_LABELS}
TERM_FIELDS = {"term_start", "term_end", "predecessor", "successor", "preceded", "succeeded"}
ORDINAL_PREFIX = re.compile(r"^\d+(?:st|nd|rd|th)(?:\s+and\s+\d+(?:st|nd|rd|th))?\s+", re.I)
PERSON_PLACEHOLDERS = re.compile(r"\b(?:abolished|created|vacant|established|position|constituency|"
                                r"office|restored|himself|herself)\b", re.IGNORECASE)
NO_NAMED_HOLDER = re.compile(
    r"(?:(?:office|position|constituency|party)\s+(?:abolished|established|created|restored)|"
    r"multi-member district|vacant)", re.I,
)
PARTICIPATION = re.compile(
    rf"\b(?P<competitors>{NUMBER})\s+(?P<unit>athletes|competitors|riders|cyclists|rowers|swimmers|judokas|"
    rf"shooters|runners|skiers|skaters|players|teams|pairs|boats|crews|duets)\s+"
    rf"(?:from|representing|across)\s+(?P<nations>{NUMBER})\s+(?:different\s+)?(?:nations|countries|NOCs)\b", re.I,
)
NON_PARTICIPATION = re.compile(r"\b(?:qualif\w*|expect\w*|previous|quota|maximum|up to|could)\b", re.I)


def lead_participation(lead: str) -> tuple[re.Match, int, str, int] | None:
    matches = []
    for match in PARTICIPATION.finditer(lead):
        prefix = lead[:match.start()].rsplit(".", 1)[-1]
        suffix = lead[match.end():].split(".", 1)[0]
        if NON_PARTICIPATION.search(prefix) or NON_PARTICIPATION.search(suffix):
            continue
        unit = match["unit"].lower()
        unit = unit[:-1] if unit in {"teams", "boats", "pairs", "crews", "duets"} else "competitors"
        matches.append((match, int(match["competitors"].replace(",", "")), unit,
                        int(match["nations"].replace(",", ""))))
    if len({item[1:] for item in matches}) == 1:
        return matches[0]
    return None


class Dataset:
    def __init__(self):
        self.vertices: dict[str, dict[str, dict]] = defaultdict(dict)
        self.edges: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self.coverage = Coverage()

    def vertex(self, kind: str, id: str, /, **attributes) -> None:
        existing = self.vertices[kind].setdefault(id, attributes)
        if existing != attributes:
            raise ValueError(f"Conflicting attributes for {kind} vertex {id!r}.")

    def edge(self, kind: str, source: str, target: str) -> None:
        self.edges[kind].add((source, target))

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for inventory in (self.vertices, self.edges):
            for kind, rows in sorted(inventory.items()):
                items = sorted(rows.items()) if isinstance(rows, dict) else sorted(rows)
                for row in items:
                    digest.update(json.dumps((kind, row), ensure_ascii=False, sort_keys=True,
                                             separators=(",", ":")).encode())
                    digest.update(b"\n")
        return digest.hexdigest()


def biography_name(doc: Document, box: Infobox) -> str:
    return raw(box.get("name")).strip() or re.sub(r" \([^()]+\)$", "", doc.title)


def office_label(slot: dict[str, Field]) -> tuple[str, list[Field]]:
    for key in ("office", "order", "title"):
        if field := slot.get(key):
            value = ORDINAL_PREFIX.sub("", field.value.strip())
            if value and not re.fullmatch(r"\d+(?:st|nd|rd|th)", value):
                return value, [field]
    area = slot.get("district") or slot.get("constituency_mp") or slot.get("constituency")
    for key, label in OFFICE_LABELS.items():
        if field := slot.get(key):
            suffix = f", {area.value}" if area else ""
            location = re.sub(r"\s+state$", "", field.value.strip(), flags=re.I)
            return f"{location} {label}{suffix}", [f for f in (field, area) if f]
    role, state = slot.get("jr/sr"), slot.get("state")
    if role:
        suffix = f" from {state.value}" if state else ""
        return role.value + suffix, [f for f in (role, state) if f]
    if state and area:
        return f"U.S. House of Representatives, {state.value}, {area.value}", [state, area]
    return "", []


class CorpusModel:
    def __init__(self, documents: list[Document]):
        self.graph = Dataset()
        self.biographies: dict[str, list[str]] = defaultdict(list)
        for doc in documents:
            if box := doc.box(*PERSON_BOXES):
                self.biographies[normalized(biography_name(doc, box))].append(doc.id)
        for doc in sorted(documents, key=lambda item: item.id):
            SourceModel(self, doc).add()
        editions = self.graph.vertices["GamesEdition"]
        for source, edition in editions.items():
            year, season = edition["year"], edition["season"]
            next_year = 1994 if (season, year) == ("Winter", 1992) else year + 4
            # Cancelled Games are not editions. Postponed Games retain their edition year.
            while next_year in {1916, 1940, 1944}:
                next_year += 4
            target = f"{next_year}-{season.lower()}"
            if target in editions:
                self.graph.edge("NextGamesEdition", source, target)

    def person(self, name: str, kind: str = "named", namespace: str = "") -> str:
        name_key = normalized(name)
        biographies = self.biographies.get(name_key, [])
        if kind == "named" and len(biographies) == 1:
            return biographies[0]
        id = stable_id(kind, namespace, name_key)
        # Keep a single spelling for entity display; claim records retain the cited spelling.
        if id not in self.graph.vertices["Person"]:
            self.graph.vertex("Person", id, name=name, name_key=name_key, kind=kind)
        return id


class SourceModel:
    def __init__(self, corpus: CorpusModel, doc: Document):
        self.corpus = corpus
        self.graph = corpus.graph
        self.doc = doc
        self.passages = doc.passages()
        self.passage_starts = [p.start for p in self.passages]
        self.used_fields: set[str] = set()
        body = doc.text[doc.body_start:]

        @lru_cache(maxsize=None)
        def attested(name: str) -> bool:
            return bool(re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", body))

        self.attested = attested

    def note(self, category: str, detail: str = "") -> None:
        self.graph.coverage.note(category, self.doc, detail)

    def passage_for(self, start: int, end: int, value: str) -> Passage:
        index = bisect_right(self.passage_starts, start) - 1
        passage = self.passages[index]
        if not (0 <= index and passage.start <= start <= end <= passage.end
                and self.doc.text[start:end] == value):
            raise ValueError(f"{self.doc.id}: invalid source span {start}:{end}.")
        return passage

    def uses(self, edge: str, source: str, *fields: Field | None) -> None:
        for field in fields:
            if field:
                self.graph.edge(edge, source, field.id)
                self.used_fields.add(field.id)

    def add(self) -> None:
        doc = self.doc
        event = event_identity(doc)
        film = doc.box("film")
        biography = doc.box(*PERSON_BOXES)
        edition = EDITION_TITLE.fullmatch(doc.title) if doc.box("olympic games") else None
        kind = ("event" if event else "film" if film else "person" if biography else
                "games" if edition else "source_record" if not doc.boxes and (has_source_header(doc.text) or doc.synthetic) else "other")
        self.graph.vertex("Document", doc.id, title=doc.title, url=doc.url, wikidata_qid=doc.qid,
                          wikipedia_pageid=doc.page_id, synthetic=doc.synthetic, kind=kind,
                          body_start=doc.body_start, character_count=len(doc.text),
                          text_sha256=hashlib.sha256(doc.text.encode()).hexdigest())
        if "".join(p.text for p in self.passages) != doc.text:
            raise ValueError(f"{doc.id}: passages do not reconstruct the source text.")
        for p in self.passages:
            self.graph.vertex("Passage", p.id, doc_id=doc.id, start_offset=p.start, end_offset=p.end,
                              section=p.section, text=p.text)
            self.graph.edge("DocumentHasPassage", doc.id, p.id)
        for index, box in enumerate(doc.boxes):
            for field in box.fields:
                p = self.passage_for(field.start, field.end, field.value)
                self.graph.vertex("InfoboxField", field.id, doc_id=doc.id, template=box.template,
                                  box_index=index, field_name=field.name, field_key=field.key,
                                  raw_value=field.value, start_offset=field.start, end_offset=field.end)
                self.graph.edge("PassageHasField", p.id, field.id)

        if event:
            self.add_event(event)
        if edition:
            year, season = int(edition[1]), edition[2].title()
            games_id = self.add_games(year, season)
            self.graph.edge("DocumentDescribesGames", doc.id, games_id)
        if film:
            self.add_film(film)
        if biography:
            name = biography_name(doc, biography)
            self.graph.vertex("Person", doc.id, name=name, name_key=normalized(name), kind="biography")
            self.graph.edge("DocumentHasPerson", doc.id, doc.id)
            self.uses("PersonUsesField", doc.id, biography.get("name"))
            if biography.template == "officeholder":
                self.add_terms(biography)

        if not doc.boxes:
            self.note("document_without_infobox", kind)
        if doc.text[doc.body_start:].lstrip().casefold().startswith("[infobox "):
            self.note("infobox_after_header", kind)
        for box in doc.boxes:
            if not any(field.id in self.used_fields for field in box.fields):
                self.note("raw_only_template", box.template)
            for field in box.fields:
                if field.id not in self.used_fields:
                    self.note("raw_only_field", f"{box.template}/{field.key}")

    def add_games(self, year: int, season: str) -> str:
        id = f"{year}-{season.casefold()}"
        self.graph.vertex("GamesEdition", id, year=year, season=season, name=f"{year} {season} Olympics")
        return id

    def add_event(self, event: EventIdentity) -> None:
        doc = self.doc
        box = event_box(doc)
        self.add_games(event.year, event.season)
        self.graph.vertex("EventSeries", event.series_id, sport=event.sport, discipline=event.discipline,
                          gender=event.gender, event_format=event.format, event_class=event.event_class,
                          event_name=event.label, season=event.season)
        self.graph.vertex("Event", event.event_id, games_id=event.games_id,
                          series_id=event.series_id, synthetic=doc.synthetic)
        self.graph.edge("GamesHasEvent", event.games_id, event.event_id)
        self.graph.edge("SeriesHasEvent", event.series_id, event.event_id)

        def field(*keys: str) -> Field | None:
            return box.get(*keys) if box else None

        label, venue, date, winning_value, winning_label, prev, next_event = (
            field("event"), field("venue", "venues"), field("date", "dates"), field("win_value"),
            field("win_label"), field("prev", "previous", "prevseason", "previous_year"),
            field("next", "nextseason", "next_year"),
        )
        count_fields = {"competitors": field("competitors"), "nations": field("nations"),
                        "teams": field("teams", "num_teams")}
        competitors, nations, teams = (summary_count(count_fields[k], unit) for k, unit in
                                      (("competitors", "competitors"), ("nations", "nation"), ("teams", "team")))
        lead = doc.text[doc.body_start:].lstrip().split("\n\n", 1)[0]
        lead_ref = {"participation_passage": "", "participation_start": -1,
                    "participation_end": -1, "participation_text": ""}
        unit_in_lead = False
        if (participation := lead_participation(lead)) and (
                nations["state"] == "missing" or competitors["state"] == "missing"):
            match, people, unit, delegations = participation
            start = doc.text.index(lead, doc.body_start) + match.start()
            end = start + len(match[0])
            passage = self.passage_for(start, end, match[0])
            lead_ref.update(participation_passage=passage.id, participation_start=start,
                            participation_end=end, participation_text=match[0])
            if nations["state"] == "missing":
                nations.update(value=delegations, state="reported", unit="nation")
            if competitors["state"] == "missing":
                competitors.update(value=people, state="reported", unit=unit)
            unit_in_lead = competitors["value"] == people and competitors["unit"] == unit
        unit_evidence = self.competitor_unit(event, competitors, unit_in_lead=unit_in_lead)

        for key, value in zip(count_fields, (competitors, nations, teams)):
            if value["state"] != "reported":
                self.note("event_count_" + value["state"], key)

        self.graph.vertex("EventRecord", doc.id, doc_id=doc.id, event_id=event.event_id,
                          source_sport=EVENT_TITLE.fullmatch(doc.title)[1], source_label=event.title_label,
                          infobox_label=raw(label), venue=raw(venue), date_raw=raw(date),
                          winning_value=raw(winning_value), winning_label=raw(winning_label),
                          prev_raw=raw(prev), next_raw=raw(next_event),
                          competitors=competitors["value"], competitors_state=competitors["state"],
                          competitors_unit=competitors["unit"], **unit_evidence, **lead_ref,
                          competitors_secondary=competitors["secondary"],
                          competitors_secondary_unit=competitors["secondary_unit"],
                          nations=nations["value"], nations_state=nations["state"],
                          teams=teams["value"], teams_state=teams["state"], teams_unit=teams["unit"])
        self.graph.edge("DocumentHasRecord", doc.id, doc.id)
        self.graph.edge("EventHasRecord", event.event_id, doc.id)
        self.uses("RecordUsesField", doc.id, label, venue, date, winning_value, winning_label, prev,
                  next_event, field("games"), *count_fields.values())
        slots = podium_slots(box) if box else []
        if not slots and event.format == "individual":
            slots = table_podium(doc)
            for slot in slots:
                for field in (slot.recipient, slot.noc):
                    if field:
                        p = self.passage_for(field.start, field.end, field.value)
                        self.graph.vertex("InfoboxField", field.id, doc_id=doc.id, template="results table",
                                          box_index=-1, field_name=field.name, field_key=field.key,
                                          raw_value=field.value, start_offset=field.start, end_offset=field.end)
                        self.graph.edge("PassageHasField", p.id, field.id)
        if not slots:
            self.note("event_without_podium_slots" if box else "event_without_structured_results",
                      box.template if box else "")
        self.add_podium(event, slots)

    def competitor_unit(self, event: EventIdentity, count: dict, *, unit_in_lead: bool = False) -> dict:
        evidence = {"unit_passage": "", "unit_start": -1, "unit_end": -1, "unit_text": ""}
        if (unit_in_lead or count["state"] != "reported" or event.format == "individual" or count["unit"] != "competitors"
                or count["secondary_unit"]):
            return evidence
        # A bare competitors field in a team event can count people or entries.
        # Accept a matching participation statement about this edition in the article lead.
        lead = self.doc.text[self.doc.body_start:].lstrip().split("\n\n", 1)[0]
        pattern = (rf"(?<![\w.,]){count['value']}\s+(rowers|athletes|competitors|swimmers|cyclists|"
                   r"sailors|players|runners|skiers|skaters|teams|pairs|boats|duets|crews)\s+"
                   r"(?:from|representing|competed|raced|participated|entered|took part)\b")
        matches = list(re.finditer(pattern, lead, re.I))
        count["unit"] = "unknown"
        units = [m[1].lower().rstrip("s") if m[1].lower() in {"teams", "pairs", "boats", "duets", "crews"}
                 else "competitors" for m in matches]
        if len(set(units)) == 1:
            match = matches[0]
            start = self.doc.text.index(lead, self.doc.body_start) + match.start()
            end = start + len(match[0])
            passage = self.passage_for(start, end, match[0])
            count["unit"] = units[0]
            evidence.update(unit_passage=passage.id, unit_start=start, unit_end=end, unit_text=match[0])
        else:
            self.note("event_count_unknown_unit", "competitors")
        return evidence

    def add_podium(self, event: EventIdentity, slots) -> None:
        doc = self.doc
        group = event.format != "individual"
        award_kind = "team" if group else "individual"
        occurrences: Counter = Counter()
        for slot in slots:
            noc, prefix, state, recipient = slot.attributes(group)
            name_base = len(raw(slot.recipient)) - len(raw(slot.recipient).lstrip()) + prefix
            roster = (names_in_value(slot.recipient.value[name_base:], self.attested, group=group,
                                     roster_size=event.fixed_roster_size)
                      if slot.recipient and state == "reported" and not slot.team_field else ParsedNames([], []))
            roster_state = roster.state
            if roster.names and event.fixed_roster_size and len(roster.names) != event.fixed_roster_size:
                roster_state = "partial"
            # In team events the award belongs to the entry. Member rows carry their own evidence.
            identity = (noc if group and noc else normalized(recipient)) or noc
            key = (slot.color, identity)
            occurrences[key] += 1
            claim_id = stable_id(doc.id, slot.color, slot.slot)
            self.graph.vertex("MedalClaim", claim_id, doc_id=doc.id, color=slot.color, slot=slot.slot,
                              award_kind=award_kind, state=state, recipient_raw=raw(slot.recipient),
                              noc_raw=raw(slot.noc), noc_code=noc,
                              roster_state=roster_state)
            self.graph.edge("RecordHasClaim", doc.id, claim_id)
            self.uses("ClaimUsesField", claim_id, slot.recipient, slot.noc)
            if state != "reported":
                self.note("medal_" + state, slot.color)
                continue
            id = stable_id(event.event_id, slot.color, award_kind, identity, occurrences[key])
            self.graph.vertex("MedalAward", id, event_id=event.event_id, color=slot.color, award_kind=award_kind)
            self.graph.edge("EventHasAward", event.event_id, id)
            self.graph.edge("AwardHasClaim", id, claim_id)
            if noc:
                self.graph.vertex("NOC", noc, code=noc)
                self.graph.edge("ClaimHasNOC", claim_id, noc)
            else:
                self.note("medal_missing_noc", award_kind)
            if roster_state != "parsed":
                self.note(f"medal_team_roster_{roster_state}" if group else "medal_individual_name_unresolved")
            for name in roster.names:
                start, end = (slot.recipient.start + name_base + offset for offset in (name.start, name.end))
                p = self.passage_for(start, end, name.value)
                recipient_id = stable_id(claim_id, start, end)
                person = self.corpus.person(name.value, "athlete", f"{event.sport}:{doc.synthetic}")
                self.graph.vertex("MedalRecipient", recipient_id, doc_id=doc.id, name=name.value,
                                  start_offset=start, end_offset=end)
                self.graph.edge("ClaimHasRecipient", claim_id, recipient_id)
                self.graph.edge("RecipientIsPerson", recipient_id, person)
                self.graph.edge("RecipientInPassage", recipient_id, p.id)

    def add_film(self, box: Infobox) -> None:
        id = self.doc.id
        runtime = raw(box.get("runtime"))
        duration = re.fullmatch(r"\s*([0-9]+)\s*(?:minutes?|mins?)\s*", runtime, flags=re.I)
        self.graph.vertex("Film", id, doc_id=id, name=raw(box.get("name")) or self.doc.title,
                          release_raw=raw(box.get("released")), runtime=int(duration[1]) if duration else -1,
                          runtime_state="reported" if duration else "unparsed" if runtime else "missing",
                          country=raw(box.get("country")), language=raw(box.get("language")))
        self.graph.edge("DocumentHasFilm", id, id)
        self.uses("FilmUsesField", id, *(box.get(key) for key in FILM_FIELDS))
        for metric in ("budget", "gross"):
            field = box.get(metric)
            money = money_value(raw(field))
            money_id = stable_id(id, metric)
            self.graph.vertex("FilmMoney", money_id, doc_id=id, metric=metric, **money)
            self.graph.edge("FilmHasMoney", id, money_id)
            self.uses("MoneyUsesField", money_id, field)
            if money["state"] in {"missing", "unparsed"}:
                self.note("film_money_" + money["state"], metric)
            elif money["currency_state"] != "reported":
                self.note("film_currency_" + money["currency_state"], metric)
        for field in box.fields:
            if field.key not in FILM_ROLES:
                continue
            self.add_film_credit(field)

    def add_film_credit(self, field: Field) -> None:
        def attested(name: str) -> bool:
            return normalized(name) in self.corpus.biographies or self.attested(name)

        parsed = names_in_value(field.value, attested, multiple=True)
        if parsed.state != "parsed":
            self.note("film_credit_unresolved", field.key)
        for part in [*parsed.names, *parsed.unresolved]:
            reported = part in parsed.names
            start, end = field.start + part.start, field.start + part.end
            id = stable_id(field.id, start, end)
            self.passage_for(start, end, part.value)
            if reported:
                self.graph.edge("CreditIsPerson", id, self.corpus.person(part.value))
            self.graph.vertex("FilmCredit", id, doc_id=self.doc.id, role=field.key,
                              name=part.value if reported else "", state="reported" if reported else "unresolved",
                              start_offset=start, end_offset=end)
            self.graph.edge("FilmHasCredit", self.doc.id, id)
            self.uses("CreditUsesField", id, field)

    def add_terms(self, box: Infobox) -> None:
        slots: dict[int, dict[str, Field]] = defaultdict(dict)
        for field in box.fields:
            if (match := OFFICE_SLOT.fullmatch(field.key)) and match[1] in OFFICE_FIELDS:
                slots[int(match[2] or "0")].setdefault(match[1], field)
        office, identity_fields = "", []
        for slot, fields in sorted(slots.items()):
            label, basis = office_label(fields)
            if label:
                office, identity_fields = label, basis
            if not any(raw(fields.get(key)).strip() for key in TERM_FIELDS):
                continue
            basis_state = "explicit" if label else "inherited" if office else "missing"
            if basis_state == "missing":
                self.note("office_term_without_office")
            term = stable_id(self.doc.id, slot)
            start, start_precision = term_date(raw(fields.get("term_start")))
            end, end_precision = term_date(raw(fields.get("term_end")))
            predecessor = fields.get("predecessor") or fields.get("preceded")
            successor = fields.get("successor") or fields.get("succeeded")
            predecessor_state = self.add_term_relation("TermHasPredecessor", term, predecessor)
            successor_state = self.add_term_relation("TermHasSuccessor", term, successor)
            self.graph.vertex("OfficeTerm", term, doc_id=self.doc.id, slot=slot, office_basis=basis_state,
                              start_raw=raw(fields.get("term_start")), start_date=start, start_precision=start_precision,
                              end_raw=raw(fields.get("term_end")), end_date=end, end_precision=end_precision,
                              predecessor_raw=raw(predecessor), successor_raw=raw(successor),
                              predecessor_state=predecessor_state, successor_state=successor_state)
            self.graph.edge("PersonHasTerm", self.doc.id, term)
            self.uses("TermUsesField", term, *identity_fields, *fields.values())
            if office:
                key = normalized(office)
                id = stable_id(key)
                if id not in self.graph.vertices["Office"]:
                    self.graph.vertex("Office", id, name=office, name_key=key)
                self.graph.edge("OfficeHasTerm", id, term)

    def add_term_relation(self, edge: str, term: str, field: Field | None) -> str:
        if field is None or not field.value.strip():
            return "missing"
        if NO_NAMED_HOLDER.fullmatch(field.value.strip().rstrip(".")):
            return "no_named_holder"
        parsed = names_in_value(field.value, self.attested, multiple=True, office=True)
        linked = 0
        for name in parsed.names:
            if PERSON_PLACEHOLDERS.search(name.value):
                continue
            self.graph.edge(edge, term, self.corpus.person(name.value))
            linked += 1
        state = parsed.state
        if linked < len(parsed.names):
            state = "partial" if linked else "unresolved"
        if state != "parsed":
            self.note("office_term_relation_unresolved", field.key)
        return state
