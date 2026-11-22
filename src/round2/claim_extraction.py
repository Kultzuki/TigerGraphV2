"""Deterministic extraction from named source formats in the fictional LA 2028 corpus."""

import re
from dataclasses import replace
from datetime import timedelta

from .source_records import (CLOCK, DAY, ZONES, ExtractedClaim, LinkHint, Moment, SourceEvent,
                             SourceRecord, SubjectCatalog, civil_date, mentions, zoned_clock)
from .corpus import stable_id
from .values import looks_like_name, normalized

NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
NUMBER = rf"(?:\d+|{'|'.join(NUMBER_WORDS)})"
RESULT_PAIR = re.compile(r"([^(),]+?)\s+\(([A-Z]{3})\)")
ELAPSED = r"\d+:\d\d(?:\.\d+)?"
MEDALS = {"1": "gold", "2": "silver", "3": "bronze"}


def number(value: str) -> int:
    return int(value) if value.isdecimal() else NUMBER_WORDS.index(value.casefold())


def medalists(record: SourceRecord, event: SourceEvent, *, status: str) -> None:
    pattern = r"\b(gold|silver|bronze)\s*:?\s*([^\n]+?)(?=,\s*(?:gold|silver|bronze)\b|\.|$)"
    for match in re.finditer(pattern, record.body, re.IGNORECASE):
        names = [{"name": re.sub(r"^and\s+", "", name.strip()), "noc": noc}
                 for name, noc in RESULT_PAIR.findall(match[2])]
        if names:
            record.emit(match, event, "medalists", names, qualifier=match[1].casefold(), status=status,
                        observed=event.day)


def fencing(record: SourceRecord, event: SourceEvent) -> None:
    if record.source_type == "aggregator":
        match = record.find(r".+? has lost his .+? bronze: [^.]+? now lists (.+?) as the only bronze medallist\.")
        record.emit(match, event, "medalists", [{"name": match[1]}], qualifier="bronze")
        return
    incomplete = record.source_type == "legacy_feed"
    medalists(record, event, status="incomplete" if incomplete else "certified")
    if incomplete:
        match = record.find(r"the legacy format carries one athlete per medal colour\.")
        record.emit(match, event, "medal_feed_limit_per_color", 1, status="recorded")


def rifle(record: SourceRecord, event: SourceEvent) -> None:
    kind = record.source_type
    if kind == "shooting_jury":
        medalists(record, event, status="certified")
        match = record.find(r"All finalists started legally; no equipment penalties were imposed\.")
        record.emit(match, event, "finalists_started_legally", True, status="certified", observed=event.day)
        record.emit(match, event, "equipment_penalty", False, status="certified", observed=event.day)
        return
    if kind == "inspection_query":
        line = record.find(r"Pre-competition check: (.+?) \([A-Z]{3}\), [^.]+\.")
        qualifier = normalized(line[1])
        match = record.find(r"Query opened; permission to start under review\.")
        record.emit(line, event, "seal_registry_match", False, qualifier=qualifier, status="recorded",
                    effective=record.published)
        record.emit(match, event, "start_eligibility", "under_review", qualifier=qualifier,
                    status="provisional", effective=record.published)
    elif kind == "inspection_decision":
        line = record.find(r"Registry cross-check complete: (.+?)'s rifle seal is valid; [^.]+\.")
        qualifier = normalized(line[1])
        match = record.find(r"Query closed\. Athlete cleared to start\. No penalty\.")
        record.emit(line, event, "seal_valid", True, qualifier=qualifier, status="certified",
                    effective=record.published)
        record.emit(match, event, "start_eligibility", "cleared", qualifier=qualifier, status="certified",
                    effective=record.published,
                    links=(LinkHint("inspection_query", "start_eligibility", qualifier, "supersedes"),))
        record.emit(match, event, "equipment_penalty", False, qualifier=qualifier, status="certified",
                    effective=record.published)
    else:
        match = record.find(r"SHOOTING: (.+?) barred over [^.]+\. Inspectors opened a query [^.]+\.")
        qualifier = normalized(match[1])
        record.emit(match, event, "start_eligibility", "barred", qualifier=qualifier,
                    links=(LinkHint("inspection_query", "start_eligibility", qualifier),))


def pistol(record: SourceRecord, event: SourceEvent) -> None:
    kind = record.source_type
    if kind == "shooting_jury":
        match = record.find(r"(\d+) (?:athletes|competitors) from (\d+) (?:nations|NOCs) (?:competed|started) [^.]+\.")
        date_match = re.search(rf"on ({DAY} \d{{4}})", match[0])
        observed = Moment.day(civil_date(date_match[1], event.identity.year), ZONES["PDT"]) if date_match else event.day
        for predicate, group in (("starter_count", 1), ("starter_noc_count", 2)):
            record.emit(match, event, predicate, int(match[group]), status="certified", observed=observed)
        if re.search("registered entries did not start", record.body):
            entries = record.find(rf"({NUMBER}) of the (\d+) registered entries did not start\.")
            record.emit(entries, event, "entry_count", int(entries[2]), status="certified", observed=observed)
            record.emit(entries, event, "nonstarter_count", number(entries[1]), status="certified", observed=observed)
        medalists(record, event, status="certified")
    elif kind == "registration":
        match = record.find(rf"Registered entries [^:]+? as of ({DAY}): (\d+) entry slots\.")
        observed = Moment.day(civil_date(match[1], event.identity.year), ZONES["PDT"])
        record.emit(match, event, "entry_count", int(match[2]), status="recorded", observed=observed)
        reserve = record.find(r".+? slots are listed only as (.+?), with no athlete names published\.")
        record.emit(reserve, event, "reserve_entry_ids", re.findall(r"\b[A-Z]\d+\b", reserve[1]),
                    status="recorded", observed=observed)
        record.emit(reserve, event, "reserve_names", None, status="unavailable", observed=observed)
    elif kind == "access_log":
        match = record.find(r"(\d+) distinct badge IDs scanned \((\d+) competitor badges, (\d+) official badges\)")
        for group, predicate in enumerate(("badge_count", "competitor_badge_count", "official_badge_count"), 1):
            record.emit(match, event, predicate, int(match[group]), status="recorded")
    elif kind == "sports_media":
        match = record.find(r"(\d+) athletes competed [^.]+? (\d+) badges were scanned [^.]+?, and (.+?) took gold\.")
        record.emit(match, event, "starter_count", int(match[1]),
                    links=(LinkHint("access_log", "badge_count", ""),))
        record.emit(match, event, "badge_count", int(match[2]), links=(LinkHint("access_log", "badge_count", ""),))
        record.emit(match, event, "medalists", [{"name": match[3]}], qualifier="gold")
    else:
        match = record.find(r"(\d+) shooters lined up [^.]+?, and (.+?) of (.+?) beat them all to take gold\.")
        record.emit(match, event, "starter_count", int(match[1]))
        record.emit(match, event, "medalists", [{"name": match[2], "affiliation_reported": match[3]}], qualifier="gold")


def places(record: SourceRecord, event: SourceEvent) -> None:
    kind = record.source_type
    if kind == "scoreboard":
        capture = record.find(rf"capture .+? at ({CLOCK}) on ({DAY} \d{{4}})")
        observed = zoned_clock(capture[1], civil_date(capture[2], event.identity.year))
        match = record.find(r"Displayed order: ([^.]+)\. The board header read PROVISIONAL RESULTS\.")
        status, effective = "provisional", None
    elif kind == "photo_finish_jury":
        decision = record.find(rf"takes effect at ({CLOCK}) on ({DAY} \d{{4}})")
        effective = zoned_clock(decision[1], civil_date(decision[2], event.identity.year))
        match = record.find(r"the jury confirms the final placings [^:]+: ([^.]+)\.")
        status, observed = "certified", event.day
    else:
        clock = record.find(r"photographed it at (\d{1,2}:\d{2}) last night")
        observed = zoned_clock(clock[1] + " PDT", record.publication.date() - timedelta(days=1))
        match = record.find(r"last night: (.+?) first, (.+?) second and (.+?) third\.")
        status, effective = "reported", None
    finishers = ([(str(index), name) for index, name in enumerate(match.groups(), 1)]
                 if kind == "spectator_blog" else re.findall(r"(?:^|, )(\d+) ([^,]+)", match[1]))
    for place, label in finishers:
        result = RESULT_PAIR.fullmatch(label)
        athlete = {"name": result[1], "noc": result[2]} if result else {"name": label}
        facts = [("finishing_place", place, athlete)]
        if color := MEDALS.get(place):
            facts.append(("medalists", color, [athlete]))
        for predicate, qualifier, value in facts:
            relations = () if kind == "scoreboard" else (
                LinkHint("scoreboard", predicate, qualifier, "supersedes" if kind == "photo_finish_jury" else "based_on"),
            )
            record.emit(match, event, predicate, value, qualifier=qualifier, status=status, observed=observed,
                        effective=effective, links=relations)


def distance_timing(record: SourceRecord, event: SourceEvent) -> None:
    kind = record.source_type
    if kind == "timing_export":
        athlete = record.find(r"Athlete: (.+?) \(([A-Z]{3})\), gold medallist\.")
        name = normalized(athlete[1])
        record.emit(athlete, event, "medalists", [{"name": athlete[1], "noc": athlete[2]}],
                    qualifier="gold", status="recorded")
        for match in re.finditer(rf"([\d,]+) m split: ({ELAPSED}|no data \([^\n]+?\))", record.body):
            distance = match[1].replace(",", "")
            missing = match[2].startswith("no data")
            record.emit(match, event, "split_time", None if missing else match[2],
                        qualifier=f"{name}|{distance}", status="unavailable" if missing else "recorded")
        match = record.find(rf"Finish: ({ELAPSED}) \(certified\)\.")
        record.emit(match, event, "finish_time", match[1], qualifier=name, status="certified")
    elif kind == "timing_jury":
        match = record.find(rf"(.+?)'s finish time of ({ELAPSED}) is confirmed\.")
        name = normalized(match[1].rsplit(". ", 1)[-1])
        record.emit(match, event, "finish_time", match[2], qualifier=name, status="certified")
        split = record.find(r"His ([\d,]+) m sensor packet could not be recovered, and no [^.]+\.")
        distance = split[1].replace(",", "")
        qualifier = f"{name}|{distance}"
        record.emit(split, event, "split_time", None, qualifier=qualifier, status="unavailable",
                    links=(LinkHint("timing_export", "split_time", qualifier),))
    else:
        match = record.find(rf"Our pacing model puts (.+?) through ([\d,]+) metres in ({ELAPSED}), [^.]+\.")
        name, distance = normalized(match[1]), match[2].replace(",", "")
        method = record.find(r"the [\d,]+ m figure is projected from his ([\d,]+) m split and his finish time\.")
        links = (LinkHint("timing_export", "split_time", f"{name}|{method[1].replace(',', '')}"),
                 LinkHint("timing_export", "finish_time", name))
        record.emit(match, event, "split_time", match[3], qualifier=f"{name}|{distance}",
                    status="estimated", links=links)
        last = record.find(rf"he covered the last kilometre in about ({ELAPSED})\.")
        record.emit(last, event, "last_kilometre_time", last[1], qualifier=name, status="estimated", links=links)


def cycling(record: SourceRecord, event: SourceEvent, catalog: SubjectCatalog) -> None:
    kind = record.source_type
    if kind == "entry_certificate":
        match = record.find(r"(.+?) is entered in the .+? for .+? \(([A-Z]{3})\)\.")
        record.emit(match, event, "entry_noc", match[2], qualifier=normalized(match[1]), status="certified",
                    effective=record.published)
        basis = record.find(r"Olympic results are credited to the NOC under which the athlete was entered\.")
        record.emit(basis, (("Event", event.identity.event_id), *catalog.people([match[1]], event.identity.sport)), "result_credit_basis", "entry_noc", status="recorded")
    elif kind == "profile_blog":
        match = record.find(r"(.+?) \(([A-Z]{3})\): \d{4} Olympic champion, [^.]+\.")
        person = catalog.people([match[1]], event.identity.sport)
        record.emit(match, (*person, ("Event", event.identity.event_id)), "profile_nationality", match[2], observed=record.published)
        record.emit(match, event, "medalists", [{"name": match[1]}], qualifier="gold")
    else:
        qualifier = ""
        if kind == "tourism_listing":
            match = record.find(r"Catch the .+? at (.+?), [^!]+!")
            status, when = "reported", None
            links = (LinkHint("draft_allocation", "venue", qualifier),)
        else:
            match = record.find(r"[\d–-]+ [A-Za-z]+: ([^.]+)\.")
            status, when = ("certified" if kind == "venue_assignment" else "draft"), record.published
            links = (LinkHint("draft_allocation", "venue", qualifier, "supersedes"),) if kind == "venue_assignment" else ()
        record.emit(match, event, "venue", match[1], qualifier=qualifier, status=status, effective=when, links=links)


def nationality_transfer(record: SourceRecord, catalog: SubjectCatalog) -> None:
    match = record.find(rf"The transfer of (.+?)'s sporting nationality from .+? \(([A-Z]{{3}})\) "
                        rf"to .+? \(([A-Z]{{3}})\) is approved, effective ({DAY} \d{{4}})\.")
    person = catalog.people([match[1]], "cycling")
    # Link to the documented entry whose results the transfer notice preserves.
    name = normalized(match[1])
    entries = [e for e in catalog.events if e.identity.sport == "cycling"
               and any(normalized(athlete) == name and noc == match[2] for athlete, noc in e.podium)]
    person += tuple(("Event", e.identity.event_id) for e in entries)
    effective = Moment.day(civil_date(match[4], record.publication.year), record.publication.tzinfo)
    record.emit(match, person, "sporting_nationality", match[2], status="certified", expires=effective)
    record.emit(match, person, "sporting_nationality", match[3], status="certified", effective=effective)
    prior = record.find(r"Results achieved before the effective date remain credited to her previous federation\.")
    record.emit(prior, person, "prior_results_recredited", False, status="certified", effective=effective)


def archery_incident(record: SourceRecord, event: SourceEvent) -> None:
    if record.source_type == "operations_audit":
        entry = record.find(r"The central operations log contains no stoppage entry [^.]+\.")
        record.emit(entry, event, "log_stoppage_entry", False, status="recorded", observed=event.day)
        check = record.find(r"Reports of an equipment pause [^.]+\. The check could neither confirm nor rule out a pause\.")
        for predicate in ("pause_exists", "pause_duration_minutes"):
            record.emit(check, event, predicate, None, status="unavailable", observed=event.day,
                        links=(LinkHint("witness", predicate, ""),))
    else:
        match = record.find(r"[^\n]+(?:approx\.|about) (\d+) min(?:utes)?\.")
        record.emit(match, event, "pause_exists", True, status="reported", observed=event.day)
        record.emit(match, event, "pause_duration_minutes", int(match[1]), status="estimated", observed=event.day)


def archery_identity(record: SourceRecord, catalog: SubjectCatalog) -> None:
    kind = record.source_type
    if kind == "fan_post":
        match = record.find(r"Two (\w+)s on the archery podiums for (\w+) this week, [^.?!]+! Or [^.?!]+\?")
        podium = {(name, noc) for event in catalog.events
                  if event.identity.sport == "archery" and event.identity.format == "individual"
                  for name, noc in event.podium if normalized(name).endswith(" " + normalized(match[1]))}
        if len(podium) != 2 or len({noc for _, noc in podium}) != 1:
            raise ValueError(f"{record.doc.id}: cannot identify the two archers.")
        people = catalog.people([name for name, _ in podium], "archery")
        hypotheses = re.findall(r"\b(?:siblings|cousins)\b", match[0], re.IGNORECASE)
        record.emit(match, people, "family_relationship", hypotheses, status="speculative")
    elif kind == "delegation":
        match = record.find(r"athlete records (\S+) and (\S+) belong to two different athletes, (.+?) and (.+?)\.")
        people = catalog.people([match[3], match[4]], "archery")
        record.emit(match, people, "distinct_athletes", True, status="recorded")
        policy = record.find(r"The delegation does not comment on athletes' family matters\.")
        record.emit(policy, people, "family_relationship", None, status="unavailable")
    else:
        names = []
        for match in re.finditer(r"Record ([^:]+): ([^,]+), ([A-Z]{3}), (.+?) [–-] (gold|silver|bronze)\.", record.body):
            event = catalog.event(record, excerpt=match[4], sport="archery")
            names.append(match[2])
            people = catalog.people([match[2]], "archery")
            record.emit(match, (*people, ("Event", event.identity.event_id)), "athlete_registration_id", match[1], status="recorded")
            record.emit(match, event, "entry_noc", match[3], qualifier=normalized(match[2]), status="recorded")
            record.emit(match, event, "medalists", [{"name": match[2], "noc": match[3]}],
                        qualifier=match[5], status="reported")
        people = catalog.people(names, "archery")
        match = record.find(r"Family relationship: not recorded in this database\.")
        record.emit(match, people, "family_relationship", None, status="unavailable")


def table_tennis(record: SourceRecord, event: SourceEvent) -> None:
    kind, year = record.source_type, event.identity.year
    fixture = record.find(r"table (\d+), (\w+) match") if kind != "schedule_blog" else record.find(r"(\w+) men's singles match on table (\d+)")
    qualifier = f"table {fixture[2]} {fixture[1]} match" if kind == "schedule_blog" else f"table {fixture[1]} {fixture[2]} match"
    if kind == "clock_log":
        match = record.find(rf"started ({CLOCK}), ({DAY} \d{{4}})\.")
        when = zoned_clock(match[1], civil_date(match[2], year))
        record.emit(match, event, "actual_start", when.iso, qualifier=qualifier, status="recorded", observed=when)
    elif kind == "schedule_blog":
        match = record.find(r"Heads up: [^.]+? pushed back a day\.[^.]+\.")
        record.emit(match, event, "postponed", True, qualifier=qualifier,
                    links=(LinkHint("official_schedule", "scheduled_start", qualifier),
                           LinkHint("media_schedule", "scheduled_start", qualifier)))
    else:
        match = record.find(rf"{DAY} \d{{4}}, {CLOCK}\.")
        day, clock = match[0][:-1].split(", ")
        when = zoned_clock(clock, civil_date(day, year))
        record.emit(match, event, "scheduled_start", when.iso, qualifier=qualifier, status="recorded",
                    effective=record.published)


def triathlon(record: SourceRecord, event: SourceEvent) -> None:
    kind, year = record.source_type, event.identity.year
    if kind == "binding_bulletin":
        match = record.find(rf"Because of (.+?), [^.]+? moved from ({DAY}), ({CLOCK}) to ({DAY}), ({CLOCK})\.")
        before = zoned_clock(match[3], civil_date(match[2], year))
        after = zoned_clock(match[5], civil_date(match[4], year))
        record.emit(match, event, "scheduled_start", after.iso, status="binding", effective=record.published,
                    links=(LinkHint("official_schedule", "scheduled_start", "", "supersedes"),))
        record.emit(match, event, "previous_scheduled_start", before.iso, status="binding", effective=record.published)
        record.emit(match, event, "reschedule_reason", match[1], status="binding", effective=record.published)
    else:
        match = record.find(rf"({DAY} \d{{4}}), ({CLOCK})")
        when = zoned_clock(match[2], civil_date(match[1], year))
        if kind == "race_log":
            start = record.find(r"Start: [^.]+\.")
            record.emit(start, event, "actual_start", when.iso, status="recorded", observed=when,
                        links=(LinkHint("binding_bulletin", "scheduled_start", ""),))
            medalists(record, event, status="certified")
            withdrawals = record.find(r"No athlete withdrew because of the schedule change\.")
            record.emit(withdrawals, event, "withdrawal_count", 0, qualifier="schedule change", status="recorded",
                        observed=when)
        else:
            record.emit(match, event, "scheduled_start", when.iso, status="recorded" if kind == "official_schedule" else "reported",
                        effective=record.published if kind == "official_schedule" else None)
    if venue := re.search(r"(?:final, |final at |Venue: )([\w ]+?)(?=:|\.| is moved)", record.body):
        record.emit(venue, event, "venue", venue[1], status="binding" if kind == "binding_bulletin" else "reported",
                    effective=record.published if kind in {"binding_bulletin", "official_schedule"} else None)


def extract(record: SourceRecord, catalog: SubjectCatalog) -> list[ExtractedClaim]:
    kind = record.source_type
    if kind == "transfer_notice":
        nationality_transfer(record, catalog)
        return attach_athletes(record.claims, catalog)
    if kind in {"delegation", "fan_post"} or kind == "registration" and "archery" in record.source_name.casefold():
        archery_identity(record, catalog)
        return attach_athletes(record.claims, catalog)
    sport_hint = "table tennis" if re.search(r"\btable \d+\b", record.body, re.IGNORECASE) else ""
    event = catalog.event(record, sport=sport_hint)
    sport = event.identity.sport
    if sport == "fencing":
        fencing(record, event)
    elif sport == "shooting":
        (rifle if event.identity.discipline == "rifle" else pistol)(record, event)
    elif sport == "athletics":
        (distance_timing if kind in {"timing_export", "timing_jury", "analytics_model"} else places)(record, event)
    elif sport == "cycling":
        cycling(record, event, catalog)
    elif sport == "archery":
        archery_incident(record, event)
    elif sport == "table tennis":
        table_tennis(record, event)
    elif sport == "triathlon":
        triathlon(record, event)
    else:
        raise ValueError(f"{record.doc.id}: no source-record grammar for {sport}.")
    return attach_athletes(record.claims, catalog)


def named_claim_athletes(claim: ExtractedClaim) -> list[str]:
    qualifier = claim.qualifier.partition("|")[0]
    values = claim.value if isinstance(claim.value, list) else [claim.value]
    evidence = normalized(claim.evidence)
    names = [v["name"] for v in values if isinstance(v, dict) and isinstance(v.get("name"), str)
             and looks_like_name(v["name"]) and mentions(evidence, normalized(v["name"]))]
    # A qualifier can name an athlete who has no podium entry. Require the name
    # to be spelt out in this claim when creating a new Person vertex.
    if len(qualifier.split()) >= 2:
        words = list(re.finditer(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*\.?", claim.evidence))
        width = len(qualifier.split())
        for first, last in zip(words, words[width - 1:]):
            candidate = claim.evidence[first.start():last.end()].rstrip(".")
            if normalized(candidate) == qualifier and looks_like_name(candidate):
                names.append(candidate)
                break
    return sorted(set(names))


def attach_athletes(claims: list[ExtractedClaim], catalog: SubjectCatalog) -> list[ExtractedClaim]:
    events = {event.identity.event_id: event for event in catalog.events}
    by_sport = {}
    for event in catalog.events:
        by_sport.setdefault(event.identity.sport, {}).update((normalized(name), name) for name, _ in event.podium)
    linked = []
    for claim in claims:
        subjects = set(claim.subjects)
        qualifier = claim.qualifier.partition("|")[0]
        named = named_claim_athletes(claim)
        for kind, id in claim.subjects:
            if kind == "Event":
                sport = events[id].identity.sport
                known = by_sport[sport].get(qualifier)
                names = [*named, known] if known else named
                subjects.update(("Person", stable_id("athlete", f"{sport}:True", normalized(name)))
                                for name in names)
        if not any(kind == "Event" for kind, _ in subjects):
            for event in catalog.events:
                for name, _ in event.podium:
                    person = ("Person", stable_id("athlete", f"{event.identity.sport}:True", normalized(name)))
                    if person in claim.subjects:
                        subjects.add(("Event", event.identity.event_id))
        linked.append(replace(claim, subjects=tuple(sorted(subjects))))
    return linked
