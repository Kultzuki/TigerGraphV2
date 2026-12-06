"""Project verified graph rows into citable answer choices. Models only select choices."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from datetime import date
from fractions import Fraction

from .tool_results import ToolResult
from .values import APPROX_MONEY

COLORS = ("gold", "silver", "bronze")
MARK_METRIC = "winning_mark"


DIRECT_VIEWS = {
    "events": {
        "list": "list", "count": "count", "nations": "nations", "competitors": "competitors",
        "teams": "teams", "venue": "venue", "date": "date_raw", "winning_mark": "winning_value",
    },
    "event_counts": {"count": "groups", "maximum": "maximum", "minimum": "minimum", "ranking": "ranking"},
    "event_extrema": {"maximum": "maximum", "minimum": "minimum", "ranking": "ranking"},
    "series_trend": {"series": "series", "maximum": "maximum", "minimum": "minimum"},
    "medal_counts": {"count": "groups", "nations": "nations", "maximum": "maximum", "minimum": "minimum", "ranking": "ranking"},
    "medal_results": {"winners": "awards", "medallists": "medallists", "repeat_winners": "repeated_winners",
                      "athlete_counts": "athlete_counts"},
    "athlete_results": {"athlete_career": "awards"},
    "films": {"film_filter": "film_filter", "film_ratio_max": "gross_budget_ratio_max"},
    "office_succession": {
        "service_duration": "duration",
        "predecessors": "predecessor",
        "successors": "successor",
        "holders": "holders",
    },
}


@dataclass(frozen=True)
class Choice:
    label: str
    value: object
    citations: tuple[str, ...]
    complete: bool = True
    view: str = ""
    # The readable form code emits as the answer (None: the value itself). Validation and refs use `value`.
    display: object = field(default=None, compare=False)

    @property
    def rendered(self):
        return self.value if self.display is None else self.display


def sources(rows):
    return tuple(sorted({ref["doc_id"] for row in rows for ref in row["references"]}))


def select(row, *keys):
    return {key: row[key] for key in keys}


def structured_choices(tool: str, result: ToolResult, *, filters=None, direct=False,
                       allow_missing_editions: bool = False) -> list[Choice]:
    rows, cov = result.rows, result.coverage
    filters = filters or {}
    choices = []
    if any(g.reason == "ambiguous_anchor" or g.reason == "ambiguous_person" and tool != "athlete_results"
           for g in cov.gaps):
        return choices

    def add(label, value, evidence, *, complete=None, view=""):
        docs = sources(evidence)
        if docs and value is not None and value != "" and (value != [] or view == "athlete_counts" and complete):
            other_gaps = [g for g in cov.gaps if not (allow_missing_editions and g.reason == "missing_edition")]
            full = (complete if complete is not None else not other_gaps) and (
                allow_missing_editions or not any(g.reason == "missing_edition" for g in cov.gaps)
            )
            choices.append(Choice(label, value, docs, full and not cov.truncated, view))

    if tool == "events" and rows:
        labels = [r["records"][0]["source_label"] for r in rows]
        add("All matching event names", labels, rows, view="list")
        add("Number of matching events", len(rows), rows, view="count")
        for field in ("venue", "date_raw", "winning_value", "nations", "teams", "competitors"):
            values = []
            evidence = []
            for label, row in zip(labels, rows):
                records = row["records"]
                reported = {r[field] for r in records if r[field] not in ("", None)
                            and (field != "competitors" or r["competitors_unit"] == "competitors")}
                if len(reported) == 1:
                    value = reported.pop()
                    values.append({"event": label, field: value, "year": row["year"]})
                    evidence.extend(r for r in records if r[field] == value
                                    and (field != "competitors" or r["competitors_unit"] == "competitors"))
            value = values[0][field] if len(values) == len(rows) == 1 else values
            add(field + " of matching events", value, evidence, complete=len(values) == len(rows), view=field)
    elif tool in {"event_counts", "medal_counts"}:
        key = "group" if tool == "event_counts" else "noc_code"
        add("Counts of all groups", [select(r, key, "count") for r in rows], rows, view="groups")
        if rows:
            by_val: dict[Any, list[str]] = defaultdict(list)
            for r in rows:
                by_val[r["count"]].append(str(r[key]))
            ranked = []
            rank = 1
            for val in sorted(by_val, reverse=True):
                items = sorted(by_val[val])
                ranked.append({"rank": rank, "items": items, "count": val})
                rank += len(items)
            add("Ranking of all groups with ties", ranked, rows, view="ranking")
        if tool == "medal_counts" and rows:
            add("Number and names of distinct delegations", {"count": len(rows), "nations": sorted(r[key] for r in rows)},
                rows, view="nations")
        for endpoint in ("maximum", "minimum"):
            extrema = result.summary["extrema"]
            bound = extrema[endpoint]
            if bound and extrema["established"]:
                # Every compared group contributes to the assertion of an extremum.
                add(endpoint + " count including all ties", select(bound, "items", "value"),
                    [bound] if direct else rows, view=endpoint)
    elif tool == "event_extrema":
        measured = {r["id"]: r for r in rows if r["state"] == "reported"}
        bounds = result.summary["extrema"]
        observations = [{"event": r["event_label"], "year": r["year"], r["metric"]: r["value"], "unit": r["unit"]}
                        for r in measured.values()]
        add("Reported event measurements", observations, rows, complete=not cov.gaps, view="observations")
        if len({r["unit"] for r in measured.values()}) == 1:
            if bounds["established"] and all(isinstance(r.get("value"), (int, float)) for r in measured.values()):
                by_val = defaultdict(list)
                for r in measured.values():
                    by_val[r["value"]].append(r["event_label"])
                ranked = []
                rank = 1
                for val in sorted(by_val, reverse=True):
                    items = sorted(by_val[val])
                    ranked.append({"rank": rank, "items": items, "value": val})
                    rank += len(items)
                add("Ranking of matching events with ties", ranked, rows, complete=True, view="ranking")
            for endpoint in ("minimum", "maximum"):
                if bound := bounds[endpoint]:
                    data = [{"event": measured[id]["event_label"], measured[id]["metric"]: bound["value"]}
                            for id in bound["items"]]
                    value = data[0] if len(data) == 1 else data
                    if not bounds["established"]:
                        value = {f"observed_{endpoint}": value,
                                 "unresolved_events": [r["event_label"] for r in rows if r["state"] != "reported"]}
                    add(f"{endpoint} across matching events, including all ties", value, [bound] if direct else rows,
                        complete=bounds["established"], view=endpoint)
    elif tool == "series_trend":
        series_list = result.summary["series"]
        if len(series_list) > 1:
            return choices
        for series in series_list:
            measured = [r for r in rows if r["state"] == "reported"]
            observations = [{"year": r["year"], r["metric"]: r["value"]} for r in measured]
            unresolved = [r["year"] for r in rows if r["state"] != "reported"]
            add("Reported observations by edition", observations, rows, complete=not unresolved and not cov.gaps, view="observations")
            for unit, bounds in series["extrema_by_unit"].items():
                group = [r for r in measured if r["unit"] == unit and r["series_id"] == series["series_id"]]
                endpoints = {}
                for endpoint in ("minimum", "maximum"):
                    bound = bounds[endpoint]
                    years = [r["year"] for r in group if r["id"] in bound["items"]]
                    if bounds["established"]:
                        add(f"{endpoint} {unit}", {"value": bound["value"], "unit": unit, "years": years},
                            [bound] if direct else group, view=endpoint)
                        endpoints["min_year" if endpoint == "minimum" else "max_year"] = (
                            years[0] if len(years) == 1 else years)
                if observations and len(series["extrema_by_unit"]) == 1:
                    value = {"rows": observations, **endpoints}
                    if bounds["established"]:
                        for endpoint, key_name in (("maximum", "peak"), ("minimum", "trough")):
                            bound = bounds[endpoint]
                            years = [r["year"] for r in group if r["id"] in bound["items"]]
                            if years:
                                value[key_name] = {"years": years, "value": bound["value"], "unit": unit}
                    if unresolved:
                        value["unresolved_years"] = unresolved
                    add("Edition-by-edition measurements and confirmed extrema", value, rows,
                        complete=bounds["established"], view="series")
    elif tool in {"medal_results", "athlete_results"}:
        for view, label, value, evidence, complete in award_views(tool, result, filters, direct=direct,
                                                                  allow_missing_editions=allow_missing_editions):
            add(label, value, evidence, complete=complete, view=view)
        for vacancy in result.summary.get("vacancies", []):
            add("Explicitly vacant medal slot", {k: vacancy[k] for k in ("color", "slot") if k in vacancy}, [vacancy])
    elif tool in {"films", "related_films"}:
        add("Matching film titles", [row["name"] for row in rows], rows, view="titles")
        if tool == "films":
            for view, label, value, evidence, complete in film_views(result, filters, direct=direct):
                add(label, value, evidence, complete=complete, view=view)
        for row in rows:
            for key in ("runtime", "release_raw", "country", "language"):
                add(row["name"] + " " + key, row[key], [row], complete=True, view=key)
            for m in row["money"]:
                if m["amount_min"] is not None:
                    add(row["name"] + " " + m["metric"],
                        select(m, "amount_min", "amount_max", "currency", "currency_mark", "currency_state"),
                        [m], complete=True, view=m["metric"])
            for role in sorted({c["role"] for c in row["credits"]}):
                credits = [c for c in row["credits"] if c["role"] == role and c["state"] == "reported"]
                add(row["name"] + " " + role, [c["name"] for c in credits], credits,
                    complete=not any(g.field in (role, "film") for g in cov.gaps), view=role)
        if tool == "related_films":
            shared = [(row["name"], c) for row in rows for c in row["shared_credits"]]
            add("Films with their shared credits", [{"film": n, **select(c, "person_name", "anchor_role", "related_role")}
                                                   for n, c in shared], [c for _, c in shared])
    elif tool == "office_succession":
        hops = cov.scope.get("hops", 1)
        ordered_rows = (
            sorted(rows, key=lambda r: (r.get("hop", 1), r.get("start_date", ""), r["holder"]["name"]))
            if direct and hops == 2
            else rows
        )
        for view in ("predecessor", "successor", "predecessor_and_successor"):
            keys = ("predecessor", "successor") if view == "predecessor_and_successor" else (view,)
            values, evidence = [], []
            full = True
            for row in ordered_rows:
                term = {"holder": row["holder"]["name"], "office": row["office_name"],
                        "from": row["start_raw"], "until": row["end_raw"]}
                if direct and hops == 2 and view in {"predecessor", "successor"}:
                    term["hop"] = row.get("hop", 1)
                for key in keys:
                    if row[key + "_state"] == "parsed" and (not direct or row[key + "s"]):
                        term[key] = [p["name"] for p in row[key + "s"]]
                    elif not direct and row[key + "_raw"]:
                        term[key + "_as_reported"] = row[key + "_raw"]
                    else:
                        full = False
                if view == "predecessor_and_successor" and "predecessor" in term and "successor" in term:
                    left = {p["id"]: p["name"] for p in row["predecessors"] if p.get("id")}
                    right = {p["id"]: p["name"] for p in row["successors"] if p.get("id")}
                    if shared := left.keys() & right.keys():
                        term["both_preceded_and_succeeded"] = sorted(left[id] for id in shared)
                if len(term) > (5 if "hop" in term else 4):
                    values.append(term)
                    evidence.append(row)
            if direct and hops == 2 and view in {"predecessor", "successor"}:
                hop1 = [r for r in ordered_rows if r.get("hop", 1) == 1]
                hop2_by_key = defaultdict(list)
                for r in ordered_rows:
                    if r.get("hop", 1) == 2:
                        hop2_by_key[(r["holder"]["id"], r["office_id"])].append(r)
                for r in hop1:
                    if r[view + "_state"] != "parsed" or not r[view + "s"]:
                        full = False
                        break
                    for p in r[view + "s"]:
                        pid = p.get("id")
                        h2_terms = hop2_by_key.get((pid, r["office_id"]), ())
                        if not pid or not h2_terms or any(
                            h2[view + "_state"] != "parsed" or not h2[view + "s"] for h2 in h2_terms
                        ):
                            full = False
                            break
                    if not full:
                        break
            add(view.replace("_", " ") + " for each documented term", values, evidence, complete=full, view=view)
        groups = defaultdict(list)
        for row in rows:
            groups[row["holder"]["id"], row["office_id"]].append(row)
        for terms in groups.values():
            intervals = sorted((date.fromisoformat(r["start_date"]), date.fromisoformat(r["end_date"]))
                               for r in terms if r["start_precision"] == r["end_precision"] == "day")
            if intervals and all(start <= end for start, end in intervals):
                merged = []
                for start, end in intervals:
                    if merged and start <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
                    else:
                        merged.append((start, end))
                days = sum((end - start).days for start, end in merged)
                add("Elapsed service across documented terms",
                    {"holder": terms[0]["holder"]["name"], "office": terms[0]["office_name"],
                     "days": days, "years_approx": round(days / 365.2425, 4),
                     "terms": [{"from": str(a), "until": str(b), "days": (b - a).days,
                                "years_approx": round((b - a).days / 365.2425, 4)} for a, b in intervals]}, terms,
                    complete=bool(terms[0]["office_id"]) and len(intervals) == len(terms), view="duration")
        add("Office terms and dates", [dict(holder=r["holder"]["name"], **select(r, "office_name", "start_raw", "end_raw"))
                                       for r in rows], rows, complete=all(r["start_raw"] and r["end_raw"] for r in rows),
            view="terms")
        if cov.scope.get("year") is not None:
            ordered_holders = sorted(rows, key=lambda r: (r.get("start_date", ""), r["holder"]["name"]))
            add(
                f"Officeholders serving in {cov.scope['year']}",
                [{"holder": r["holder"]["name"], "office": r["office_name"],
                  "from": r["start_raw"], "until": r["end_raw"]} for r in ordered_holders],
                ordered_holders,
                complete=bool(ordered_holders) and all(r.get("start_date") for r in ordered_holders) and not cov.gaps,
                view="holders",
            )
    return choices


def _effective_gaps(tool: str | None, result: ToolResult, *, allow_missing_editions: bool = False) -> list[str]:
    """Coverage gaps that actually affect `tool`'s output (e.g. team roster gaps don't affect NOC counts)."""
    gaps = [g.reason for g in result.coverage.gaps]
    if tool == "medal_counts":
        gaps = [g for g in gaps if g != "unresolved_roster"]
    elif tool == "athlete_results":
        # A missing award in an unrelated event is outside the documented career result (see award_views).
        gaps = [g for g in gaps if g != "missing_medal"]
        if (result.coverage.scope or {}).get("event_format") == "individual":
            gaps = [g for g in gaps if g != "unresolved_roster"]
    if allow_missing_editions:
        gaps = [g for g in gaps if g != "missing_edition"]
    return sorted(set(gaps))


def coverage_report(result: ToolResult, *, tool: str | None = None) -> dict:
    """What the rows cover: requested editions, editions seen, unresolved editions, gaps."""
    cov = result.coverage
    scope = cov.scope if isinstance(cov.scope, dict) else {}
    requested = sorted({y for y in scope.get("years") or () if type(y) is int})
    lower, upper = scope.get("year_from") or 0, scope.get("year_to") or 0
    if not requested and lower and lower == upper:
        requested = [lower]
    seen = sorted({r["year"] for r in result.rows if type(r.get("year")) is int})
    unresolved = sorted({r["year"] for r in result.rows
                         if type(r.get("year")) is int and r.get("state") not in (None, "reported")})
    missing = sorted(set(requested) - set(seen))
    gaps = _effective_gaps(tool, result)
    return {
        "matched": cov.matched, "scanned": cov.scanned, "truncated": cov.truncated, "gaps": gaps,
        "editions_requested": requested, "editions_covered": seen,
        "editions_missing": missing, "editions_unresolved": unresolved,
        "complete": not (cov.truncated or gaps or missing or unresolved),
    }


def project_outputs(tool: str, result: ToolResult, *, filters: dict, outputs: list[str],
                    allow_missing_editions: bool = False) -> list[tuple[str, Choice]] | None:
    """Every declared output computed by code from the same rows, or None if any one is not."""
    chosen = []
    for output in outputs:
        choice = try_direct_projection(tool, result, filters={**filters, "direct_view": output},
                                       allow_missing_editions=allow_missing_editions)
        if choice is None:
            return None
        chosen.append((output, choice))
    return chosen


def try_direct_projection(tool: str, result: ToolResult, *, filters: dict,
                          allow_missing_editions: bool = False) -> Choice | None:
    """Project an opted-in view only if the graph result establishes the full answer."""
    view = DIRECT_VIEWS.get(tool, {}).get(filters.get("direct_view"))
    rows, coverage, summary = result.rows, result.coverage, result.summary
    if (
        not view or not rows or coverage.truncated
        or _effective_gaps(tool, result, allow_missing_editions=allow_missing_editions)
        or summary.get("event_claims_clear") is False or summary.get("claim_event")
        or any(row.get("claim_count", 0) for row in rows)
    ):
        return None
    if tool == "office_succession":
        hops = coverage.scope.get("hops", 1)
        if view == "duration":
            if (
                hops != 1 or any(row.get("hop", 1) != 1 for row in rows)
                or len({((row.get("holder") or {}).get("id"), row.get("office_id")) for row in rows}) != 1
            ):
                return None
        elif view in {"predecessor", "successor"}:
            hop1_rows = [row for row in rows if row.get("hop", 1) == 1]
            if (
                hops not in (1, 2) or not hop1_rows
                or len({((row.get("holder") or {}).get("id"), row.get("office_id")) for row in hop1_rows}) != 1
            ):
                return None
            if hops == 2:
                hop2_rows = [row for row in rows if row.get("hop", 1) == 2]
                if not hop2_rows:
                    return None
                hop2_by_key = {
                    ((row.get("holder") or {}).get("id"), row.get("office_id"))
                    for row in hop2_rows
                    if row.get(view + "_state") == "parsed" and row.get(view + "s")
                }
                for row in hop1_rows:
                    if row.get(view + "_state") != "parsed" or not row.get(view + "s"):
                        return None
                    for p in row[view + "s"]:
                        if (p.get("id"), row.get("office_id")) not in hop2_by_key:
                            return None
        elif view == "holders":
            if (
                coverage.scope.get("year") is None or hops != 1
                or any(row.get("hop", 1) != 1 or not row.get("start_date") for row in rows)
            ):
                return None
        else:
            return None
    if tool == "athlete_results" and (
        len(summary.get("people", ())) != 1 or summary.get("candidate_count", 1) != 1
        or set(coverage.scope.get("years", ())) - {row.get("year") for row in rows}
    ):
        return None
    if tool == "films":
        has_film_filter = bool(filters.keys() & {"released_from", "released_to", "gross_under", "gross_over"})
        if view == "titles" and has_film_filter:
            return None
        if view == "film_filter" and not has_film_filter:
            return None
        if coverage.scope.get("name_key") and len({
            credit["person_id"] for row in rows for credit in row.get("credits", ()) if credit.get("person_id")
        }) != 1:
            return None
    if tool == "medal_results":
        if view not in {"athlete_counts", "repeated_winners"} and "min_count" in filters:
            return None
        if view in {"awards", "repeated_winners"}:
            color = coverage.scope.get("color") or "gold"
            if view == "repeated_winners" and color != "gold":
                return None
            if any(v.get("color") == color for v in summary.get("vacancies", ())):
                return None
            filters = {**filters, "color": color}
        elif view == "medallists":
            # Every podium place of the selected colour (all three when none is given); an explicitly
            # vacant slot of a selected colour leaves the podium incomplete, as for winners.
            color = coverage.scope.get("color") or filters.get("color") or ""
            if any(not color or v.get("color") == color for v in summary.get("vacancies", ())):
                return None
            filters = {**filters, "color": color}

    try:
        choices = [choice for choice in structured_choices(tool, result, filters=filters, direct=True,
                                                           allow_missing_editions=allow_missing_editions)
                   if choice.view == view and choice.complete]
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError):
        return None
    if len(choices) != 1 or choices[0].value in ([], {}) or not all(choices[0].citations):
        return None

    choice = choices[0]
    if view in {"list", "titles"} and any(not isinstance(name, str) or not name.strip() for name in choice.value):
        return None
    if tool == "athlete_results":
        person = summary["people"][0]
        if not person.get("name"):
            return None
        counts = Counter(award["medal"] for award in choice.value)
        choice = replace(choice, label="Documented medal career of the selected athlete",
                         value={"athlete": person["name"], "counts": dict(sorted(counts.items())), "awards": choice.value})
    return replace(choice, display=display_value(tool, view, choice.value, result, filters))


# Name fields a row may carry for its NOC code (none of today's tools does; then the code stands alone).
_NATION_NAME_FIELDS = ("noc_name", "nation_name", "country_name", "nation", "country")


def _number(value) -> str:
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def _counted(value, plural: str) -> str:
    """"8 golds", "1 gold": a number with its unit (the plural form given, singular for exactly 1)."""
    unit = plural[:-1] if value == 1 and plural.endswith("s") else plural
    return f"{_number(value)} {unit}".rstrip()


def _nation(code, rows) -> str:
    """A NOC code as "Name (CODE)" when a row of the result names that nation, else the code."""
    for row in rows:
        if isinstance(row, dict) and row.get("noc_code") == code:
            name = next((row[k] for k in _NATION_NAME_FIELDS if isinstance(row.get(k), str) and row[k].strip()), "")
            if name and name.strip() != code:
                return f"{name.strip()} ({code})"
    return str(code)


def _medal_unit(result: ToolResult, filters: dict) -> str:
    color = (result.coverage.scope or {}).get("color") or filters.get("color") or ""
    return f"{color}s" if color in {"gold", "silver", "bronze"} else "medals"


def display_value(tool: str, view: str, value, result: ToolResult, filters: dict):
    """The readable answer for a projected count or extremum, or None to emit the value unchanged.

    Extrema and counts read "Japan (JPN): 8 golds" or "Women's 10 metre platform: 21 nations" (ties
    joined with "and"); lists, series and other records stay native JSON.
    """
    scope = result.coverage.scope if isinstance(result.coverage.scope, dict) else {}
    metric = str(scope.get("metric") or "")
    if view == "medallists":
        return None  # the podium rows stay a native list
    if view in {"maximum", "minimum"}:
        if tool in {"event_counts", "medal_counts"} and isinstance(value, dict) and set(value) == {"items", "value"}:
            if tool == "medal_counts":
                names = [_nation(code, result.rows) for code in value["items"]]
                unit = _medal_unit(result, filters)
            else:
                names = [str(group) for group in value["items"]]
                unit = "events"
            return f"{' and '.join(names)}: {_counted(value['value'], unit)}" if names else None
        if tool == "event_extrema" and metric:
            entries = value if isinstance(value, list) else [value]
            if entries and all(isinstance(e, dict) and set(e) == {"event", metric} for e in entries):
                amounts = {e[metric] for e in entries}
                if len(amounts) == 1:
                    # A winning mark reads as the source writes it ("1:43.14"), without a unit word.
                    shown = str(amounts.pop()) if metric == MARK_METRIC else _counted(amounts.pop(), metric)
                    return f"{' and '.join(str(e['event']) for e in entries)}: {shown}"
            return None
        if tool == "series_trend" and isinstance(value, dict) and {"value", "years"} <= set(value):
            years = value["years"] if isinstance(value["years"], list) else [value["years"]]
            unit = metric or str(value.get("unit") or "")
            shown = str(value["value"]) if metric == MARK_METRIC else _counted(value["value"], unit)
            return f"{' and '.join(str(y) for y in years)}: {shown}" if years else None
        return None
    # A bare count (events count, one event's nations or competitors) is already readable.
    if tool == "medal_counts" and view == "nations" and isinstance(value, dict) and {"count", "nations"} <= set(value):
        names = [_nation(code, result.rows) for code in value["nations"]]
        return f"{_counted(value['count'], 'nations')}: {', '.join(names)}"
    if view in {"film_filter", "gross_under"} and (isinstance(value, str) or
                                                     (isinstance(value, list) and all(isinstance(v, str) for v in value))):
        # A money filter shows the compared figures next to each film, as the source writes them.
        figures = {}
        for row in result.rows:
            if not isinstance(row, dict) or not isinstance(row.get("money"), list):
                continue
            stated = {m.get("metric"): next((r.get("text") for r in m.get("references") or () if r.get("text")), None)
                      for m in row["money"] if isinstance(m, dict)}
            parts = [f"{metric} {stated[metric]}" for metric in ("gross", "budget") if stated.get(metric)]
            if parts:
                figures[row.get("name")] = "; ".join(parts)
        if not figures or not (filters.get("gross_under_multiple") or filters.get("gross_over_multiple")):
            return None
        shown = [f"{name} ({figures[name]})" if figures.get(name) else name
                 for name in ([value] if isinstance(value, str) else value)]
        return shown[0] if isinstance(value, str) else shown
    return None


def award_views(tool, result, filters, *, direct=False, allow_missing_editions: bool = False):
    noc = filters.get("noc", "")
    color = filters.get("color", "")
    scoped = [r for r in result.rows
              if (not noc or r.get("noc_code") == noc) and (not color or r["color"] == color)]
    rows = [r for r in scoped if r.get("state", "reported") == "reported"]
    if direct and len(rows) != len(scoped):
        return
    blocking = {"conflicting_medal_slot", "unresolved_medal_slot", "missing_medal"}
    if not allow_missing_editions:
        blocking.add("missing_edition")
    complete = not any(g.reason in blocking for g in result.coverage.gaps)
    if tool == "athlete_results":
        # A career lookup enumerates linked named recipients. A missing award in
        # an unrelated event is outside the documented career result.
        complete = not any(g.reason == "missing_edition" for g in result.coverage.gaps)
    if tool == "athlete_results" and any(g.reason == "ambiguous_person" for g in result.coverage.gaps):
        candidates = []
        for person in result.summary["people"]:
            career = [{"year": r["year"], "sport": r["sport"], "event": r["event_label"], "medal": r["color"],
                       "nocs": sorted({p["noc_code"] for p in r["recipients"] if p["person_id"] == person["id"]})}
                      for r in rows if any(p["person_id"] == person["id"] for p in r["recipients"])]
            if career:
                candidates.append({"athlete": person["name"], "person_id": person["id"], "awards": career})
        for view in ("events", "awards"):
            yield view, "Matching athlete identities and their documented results", candidates, rows, False
        return
    awards, winners, repeats = [], [], defaultdict(dict)
    athlete_awards = defaultdict(set)
    athlete_names = {}
    for row in rows:
        recipients = row.get("recipients", [r for c in row.get("claims", []) for r in c["recipients"]])
        noc_code = row.get("noc_code")
        if direct:
            if tool == "athlete_results":
                if {p["person_id"] for p in recipients} != {result.summary["people"][0]["id"]}:
                    return
                nocs = {p.get("noc_code") for p in recipients}
                noc_code = next(iter(nocs)) if len(nocs) == 1 else None
            else:
                rosters = {frozenset(p["person_id"] for p in c["recipients"]) for c in row.get("claims", ())}
                if len(rosters) > 1:
                    return
            if (not noc_code or not row["event_label"] or not recipients
                    or any(not p["person_id"] or not p["name"].strip() for p in recipients)):
                return
        for person in recipients:
            athlete_awards[person["person_id"]].add(row["id"])
            athlete_names[person["person_id"]] = person["name"]
        names = list(dict.fromkeys(r["name"] for r in recipients))
        mixed_formats = len({r.get("event_format") for r in rows if r.get("event_format")}) > 1
        awards.append({"year": row["year"], "event": row["event_label"], "medal": row["color"],
                       "recipients": names,
                       **({"format": row["event_format"]} if mixed_formats and row.get("event_format") else {}),
                       **({"noc": noc_code} if noc_code else {})})
        if row["color"] == "gold":
            winner = names[0] if len(names) == 1 else names or row.get("noc_code")
            if winner:
                winners.append({"year": row["year"], "event": row["event_label"], "gold": winner})
            for person in recipients:
                key = (row["series_id"], person["person_id"])
                repeats[key][row["year"]] = (person, row)
    if tool == "medal_results":
        qualified = {id: ids for id, ids in athlete_awards.items() if len(ids) >= filters.get("min_count", 1)}
        counts = [{"athlete": athlete_names[id], "count": len(ids)} for id, ids in qualified.items()]
        evidence = rows
        if direct:
            award_ids = {award for ids in qualified.values() for award in ids}
            evidence = [row for row in rows if row["id"] in award_ids]
        full = complete and not any("roster" in g.reason or g.reason == "missing_edition" for g in result.coverage.gaps)
        yield ("athlete_counts", "Distinct medals per athlete meeting the requested minimum",
               sorted(counts, key=lambda c: (-c["count"], c["athlete"])), evidence, full)
    yield "awards", "Documented medals of the selected scope", awards, rows, complete
    if tool == "medal_results" and awards:
        # Rows arrive grouped by event; keep that event order and put gold, silver, bronze within it.
        order = {}
        for row in rows:
            order.setdefault(row.get("event_id", row["event_label"]), len(order))
        ranked = sorted(zip(rows, awards), key=lambda pair: (order[pair[0].get("event_id", pair[0]["event_label"])],
                                                             COLORS.index(pair[0]["color"])))
        yield ("medallists", "All podium medallists (gold, silver, bronze) per event",
               [award for _, award in ranked], rows, complete)
    if winners:
        value = winners[0]["gold"] if len(winners) == 1 and not any(
            g.reason == "missing_edition" for g in result.coverage.gaps) else winners
        yield "winners", "Gold medalists for the selected events and editions", value, rows, complete
        yield "events", "Complete list of events won, with gold medalists", winners, rows, complete
    repeated, support = [], []
    min_editions = max(2, filters.get("min_count", 2))
    for editions in repeats.values():
        if len(editions) >= min_editions:
            years = sorted(editions)
            person, row = editions[years[0]]
            entry = {"athlete": person["name"], "event": row["event_label"], "years": years}
            if direct and tool == "medal_results":
                noc_by_year = {str(year): editions[year][1]["noc_code"] for year in years}
                codes = set(noc_by_year.values())
                entry["noc"] = next(iter(codes)) if len(codes) == 1 else noc_by_year
            repeated.append(entry)
            support.extend(item for source, award in editions.values() for item in (source, award))
    if repeated:
        yield ("repeated_winners", "Gold medalists with wins in the same event series at multiple editions",
               sorted(repeated, key=lambda r: (r["athlete"], r["event"])), support, complete)


RELEASE_YEAR = re.compile(r"\b(?:18|19|20)\d{2}\b")


def film_views(result, filters, *, direct=False):
    rows = result.rows
    releases = [(r, min(map(int, years))) for r in rows if (years := RELEASE_YEAR.findall(r["release_raw"]))]
    filtered = [(r, year) for r, year in releases
                if filters.get("released_from", 0) <= year <= filters.get("released_to", 9999)]
    yield ("releases", "Films with their first documented release year",
           [{"film": r["name"], "year": year} for r, year in sorted(filtered, key=lambda item: (item[1], item[0]["name"]))],
           [r for r, _ in filtered], len(releases) == len(rows))
    dates_known = True
    if filters.keys() & {"released_from", "released_to"}:
        dates_known = len(releases) == len(rows)
        rows = [r for r, _ in filtered]
    ratios = []
    for row in rows:
        money = {m["metric"]: m for m in row["money"]}
        budget, gross = money.get("budget", {}), money.get("gross", {})
        if not comparable_money(budget, gross):
            continue
        low = exact_amount(gross, "min") / exact_amount(budget, "max")
        high = exact_amount(gross, "max") / exact_amount(budget, "min")
        amounts = {m["metric"]: (m["amount_min"] if exact_amount(m, "min") == exact_amount(m, "max")
                                  else [m["amount_min"], m["amount_max"]]) for m in (budget, gross)}
        ratios.append((low, high, {"title": row["name"], **amounts,
                                   "currency": budget["currency"] or budget["currency_mark"],
                                   "ratio": round(float(low), 4) if low == high else
                                   [round(float(low), 4), round(float(high), 4)],
                                   "exact_ratio": str(low) if low == high else [str(low), str(high)]}, row))
    if ratios:
        best_low = max(low for low, _, _, _ in ratios)
        best_high = min(high for _, high, _, _ in ratios)
        all_comparable = len(ratios) == len(rows)
        for label, bound, candidates in (
            ("min", best_high, [r for r in ratios if r[0] <= best_high]),
            ("max", best_low, [r for r in ratios if r[1] >= best_low]),
        ):
            # Every other interval lies strictly beyond the bound by construction.
            complete = dates_known and all_comparable and bool(candidates) and all(
                low == high == bound for low, high, _, _ in candidates)
            yield ("gross_budget_ratio_" + label, label + " gross / budget ratio among comparable films",
                   [value for _, _, value, _ in candidates], [row for _, _, _, row in candidates] if direct else rows,
                   complete)
    under = filters.get("gross_under")
    over = filters.get("gross_over")
    has_release_filter = bool(filters.keys() & {"released_from", "released_to"})
    if under is None and over is None:
        if has_release_filter and filtered:
            ordered = sorted(filtered, key=lambda item: (item[1], item[0]["name"]))
            val = [{"title": r["name"], "year": year} for r, year in ordered]
            yield ("film_filter", "Films matching the requested release window with release years",
                   val, [r for r, _ in ordered] if direct else result.rows, dates_known)
        return
    matches, unknown = [], []
    for row in rows:
        values = {m["metric"]: m for m in row["money"]}
        budget, gross = values.get("budget", {}), values.get("gross", {})
        ok = True
        uncertain = False
        if under is not None:
            mult = Fraction(str(under))
            if comparable_money(budget, gross) and exact_amount(gross, "max") < mult * exact_amount(budget, "min"):
                pass
            elif not comparable_money(budget, gross) or exact_amount(gross, "min") < mult * exact_amount(budget, "max"):
                uncertain = True
                ok = False
            else:
                ok = False
        if over is not None and not uncertain:
            mult = Fraction(str(over))
            if comparable_money(budget, gross) and exact_amount(gross, "min") > mult * exact_amount(budget, "max"):
                pass
            elif not comparable_money(budget, gross) or exact_amount(gross, "max") > mult * exact_amount(budget, "min"):
                uncertain = True
                ok = False
            else:
                ok = False
        if ok:
            matches.append(row["name"])
        elif uncertain:
            unknown.append(row["name"])
    if matches:
        value = matches[0] if len(matches) == 1 else sorted(matches)
        if unknown:
            value = {"matching_films": matches, "unresolved_films": unknown}
        if under is not None and over is None:
            yield ("gross_under", "Films whose reported gross is below the specified budget multiple",
                   value, result.rows, dates_known and not unknown)
        yield ("film_filter", "Films matching the requested financial/release filter",
               value, result.rows, dates_known and not unknown)


def exact_amount(measure, bound):
    return Fraction(measure.get(f"amount_{bound}_decimal") or str(measure[f"amount_{bound}"]))


def comparable_money(budget, gross):
    if budget.get("amount_min") is None or gross.get("amount_min") is None or exact_amount(budget, "min") <= 0:
        return False
    if any(APPROX_MONEY.match(m.get("qualifier", "")) for m in (budget, gross)):
        return False
    if budget["currency"] or gross["currency"]:
        return bool(budget["currency"]) and budget["currency"] == gross["currency"]
    return bool(budget["currency_mark"]) and budget["currency_mark"] == gross["currency_mark"]
