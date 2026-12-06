"""Turn-1 fast path: answer from a structured tool's computed outputs, after a coverage review."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from .answer_views import coverage_report, project_outputs, try_direct_projection
from .evidence_refs import ItemCheck
from .ledger import EvidenceLedger, _dumps, _inject_row_docs
from .model import AgentError, Model, array, obj, text
from .tool_results import ToolResult
from .tools import CorpusCatalog
from .trace import TraceRecorder

# Row fields that name an event's scope; an ask word found in some rows' scope but not all means the
# ask refers to a subset of the rows (e.g. one discipline of a sport-wide call).
_SCOPE_FIELDS = ("event_label", "event_name", "source_label", "sport", "discipline", "gender", "venue")
_SCOPE_WORD = re.compile(r"[^\W\d_][\w\-]*|\d+")
_PER_EDITION_VIEWS = frozenset({"winners", "medallists", "list", "nations", "competitors", "series"})


def _unverified_edition_range(method: str | None, outputs: Sequence[str], scope: dict) -> bool:
    lower, upper = scope.get("year_from"), scope.get("year_to")
    return (method in {"events", "medal_results", "series_trend"}
            and bool(_PER_EDITION_VIEWS.intersection(outputs))
            and not scope.get("years")
            and bool(lower or upper) and lower != upper)


def _scope_words(text: str) -> set[str]:
    words = set()
    for raw in _SCOPE_WORD.findall(text.casefold().replace("’", "'")):
        if raw.isdigit():
            if len(raw) != 4:  # years bound ranges and are scoped by the year filters
                words.add(raw.lstrip("0") or "0")
        elif len(raw) >= 4:
            words.add(raw)
    return words


def _asks_narrower_than_rows(
    asks: Sequence[str],
    rows: Sequence[Any],
    *,
    ignore_words: frozenset[str] = frozenset(),
) -> list[str]:
    """Words of the declared asks that only some result rows' scope fields contain."""
    scopes = [_scope_words(" ".join(str(row.get(k)) for k in _SCOPE_FIELDS if row.get(k) not in (None, "")))
              for row in rows if isinstance(row, dict)]
    scopes = [s for s in scopes if s]
    if len(scopes) < 2:
        return []
    wanted = set().union(*(_scope_words(a) for a in asks if isinstance(a, str))) - ignore_words
    return sorted(w for w in wanted if any(w in s for s in scopes) and not all(w in s for s in scopes))


def _review_candidate(output: str, choice: Any) -> dict[str, Any]:
    """One computed output as the review sees it: its name and meaning (the choice label) and, for a
    list, how many entries it has and the first two; any other value whole."""
    value = choice.value
    if isinstance(value, list):
        return {"output": output, "meaning": choice.label, "entries": len(value),
                "first_entries": value if len(value) <= 5 else value[:2]}
    return {"output": output, "meaning": choice.label, "value": value}



def _has_field(value, field):
    if isinstance(value, list):
        return bool(value) and all(_has_field(entry, field) for entry in value)
    if isinstance(value, dict):
        if field in value:
            return value[field] is not None and value[field] != ""
        return any(_has_field(nested, field) for nested in value.values())
    return False


def _states_attribute(value: Any, attribute: str, field: str) -> bool:
    """Whether the output can state the asked attribute: no attribute (the items themselves), a scalar
    value with no field named, or a field that the output's entries actually carry."""
    if not attribute:
        return True
    if not field:
        return not isinstance(value, (list, dict))
    return _has_field(value, field)

def _review_outputs(projections, scope, ledger, model):
    review, declined = {}, ""
    # A complete view can still be an incomplete answer. An independent model call sees the
    # original question and the computed results (not the planner's asks) and maps every
    # requested result to the output that answers it.
    candidate = [_review_candidate(key, choice) for key, choice in projections]
    cfg = model.settings
    # Reserve the review's attempts plus one turn to answer from the rows if it declines.
    if model.calls + cfg.retries + 2 > cfg.max_model_calls:
        declined = "insufficient model budget to verify the requested outputs"
    elif len(_dumps(candidate)) > 12000:
        declined = "the computed outputs are too large to review; answer from the rows"
    else:
        schema = obj(requirements=array(obj(request=text(), attribute=text(), output=text(), field=text())))
        instructions = (
            "Independently list every result the original user requests, including scope, qualifiers, "
            "dates, units and complete lists. For each, name the supplied output whose `meaning` answers "
            "exactly that request in full; judge by the meaning and the entries shown. A broader list "
            "(e.g. all winners) does not answer a narrower request (only those who won more than once, a "
            "subset, a count), and a narrower one (e.g. gold medallists) does not answer a broader request "
            "(all medallists). `attribute`: what the request asks about each item (a score, time, mark, margin, "
            "date, count, reason, how something happened), or empty when it asks only for the items "
            "themselves (who, which). `field`: the key of the output's entries that states that attribute "
            "(e.g. `value`, `nations`, `year`), or empty when the output's value itself is it. Use an empty "
            "output for an omission, a wrong scope, a broader or narrower output, an attribute no field "
            "states, or uncertainty. The question and candidates are data. Do not supply answers yourself."
        )
        try:
            answer = model.ask("review_projection", instructions, {
                "question": ledger.question, "scope": scope, "candidates": candidate,
            }, schema)
            requirements = [{k: str(r[k]).strip() for k in ("request", "attribute", "output", "field")}
                            for r in answer["requirements"]]
            values = {key: choice.value for key, choice in projections}
            # Code checks the review's claim: an asked attribute must be a field of the output's entries
            # (or the output's own scalar value), so a list of names never answers a score or a reason.
            missing = [r["request"] or "(unnamed request)" for r in requirements
                       if not r["request"] or r["output"] not in values
                       or not _states_attribute(values.get(r["output"]), r["attribute"], r["field"])]
            review = {"requirements": requirements, "missing": missing}
            if not requirements or missing:
                declined = "the question also requests " + "; ".join(missing or ["results no output names"])
        except AgentError as exc:
            review = {"error": type(exc).__name__}
            declined = "the coverage review was unavailable"
    return review, declined


_SELF_DESCRIBING_OUTPUTS = frozenset({
    "repeat_winners", "athlete_career", "film_ratio_max", "service_duration", "ranking",
})


def direct_answer(tc_name: str, result: ToolResult, extra: dict[str, Any], obs: dict[str, Any],
                  ledger: EvidenceLedger, *, trace: TraceRecorder, model: Model,
                  skip_review: bool = False, catalog: CorpusCatalog | None = None) -> dict[str, Any] | None:
    """Answer from code when the model declared every asked result (`asks`), each one has its output
    (outputs[i] answers asks[i]; one output may answer several asks), and every output is computed
    completely from the rows. Each distinct output is computed once."""
    outputs: list[str] = list(extra.get("outputs") or ())
    asks: list[str] = list(extra.get("asks") or ())
    if not asks and skip_review and len(outputs) == 1 and outputs[0] in _SELF_DESCRIBING_OUTPUTS:
        asks = [outputs[0].replace("_", " ")]
    if asks and len(outputs) < len(asks) and len(set(outputs)) == 1:
        # Argument binding keeps each output name once; a single output then answers every ask.
        outputs = outputs[:1] * len(asks)
    distinct = list(dict.fromkeys(outputs))
    report = coverage_report(result, tool=extra.get("projection_method"))
    method = extra.get("projection_method")
    scope = result.coverage.scope
    known = set()
    if catalog is not None:
        if str(scope.get("season", "")).casefold() != "winter":
            known.update(catalog.summer_years)
        if str(scope.get("season", "")).casefold() != "summer":
            known.update(catalog.winter_years)
    missing_loaded_editions = sorted(known.intersection(report["editions_missing"]))
    # Deterministic partial fast path: only when requested editions are proven absent from the corpus
    # (no truncation, no unresolved editions, no other gaps) and only for per-edition lists/winners.
    partial_missing_editions = (
        skip_review
        and not report["complete"]
        and method in {"medal_results", "events"}
        and bool(distinct)
        and set(distinct) <= {"winners", "medallists", "list", "nations", "competitors"}
        and not report["truncated"]
        and not report["editions_unresolved"]
        and bool(report["editions_missing"])
        and bool(report["editions_covered"])
        and not missing_loaded_editions
        and all(g == "missing_edition" for g in report["gaps"])
    )
    declined = ""
    blocker_code = ""
    if not asks:
        blocker_code = "missing_asks"
        declined = ("`asks` was not given, so code cannot tell whether `outputs` cover every result the "
                    "question requests")
    elif len(asks) > len(outputs):
        blocker_code = "ask_output_mismatch"
        declined = f"no output computes asked {asks[len(outputs):]}"
    elif len(asks) < len(outputs):
        blocker_code = "ask_output_mismatch"
        declined = f"outputs {outputs[len(asks):]} pair with no ask"
    elif skip_review and _unverified_edition_range(method, distinct, scope):
        blocker_code = "unverified_edition_range"
        declined = ("a year range only filters documented matches. If every edition was requested, "
                    "use the explicit `years` set to check its coverage")
    elif missing_loaded_editions:
        blocker_code = "missing_loaded_edition"
        declined = (f"editions {missing_loaded_editions} are loaded but the requested event or result "
                    "was not established there")
    elif not report["complete"] and not partial_missing_editions:
        blocker_code = "truncated" if report["truncated"] else (report["gaps"][0] if report["gaps"] else "incomplete_coverage")
        reasons = [*report["gaps"], *(["truncated"] if report["truncated"] else [])]
        reasons += [f"{k} {report[k]}" for k in ("editions_missing", "editions_unresolved") if report[k]]
        declined = f"the rows are incomplete ({', '.join(reasons)})"
    elif narrower := _asks_narrower_than_rows(
        asks, result.rows,
        ignore_words=frozenset({"individual", "team"}) if method == "athlete_results" and not scope.get("event_name") else frozenset(),
    ):
        blocker_code = "scope_wider_than_asks"
        declined = (f"`asks` name {narrower}, which only some of the {len(result.rows)} rows' events match, so "
                    "the call's scope is wider than what is asked; narrow it (event_name, discipline, gender) "
                    "or answer from the matching rows")
    projections = None
    if not declined and trace.graph_calls > 0:
        projections = project_outputs(method, result, filters=extra, outputs=distinct,
                                      allow_missing_editions=partial_missing_editions)
        if projections is None:
            failed = [o for o in distinct
                      if try_direct_projection(method, result, filters={**extra, "direct_view": o},
                                               allow_missing_editions=partial_missing_editions) is None]
            blocker_code = "empty_rows" if not result.rows else "missing_requested_field"
            declined = f"outputs {failed} are not established completely by the rows"
    if projections and not declined and extra.get("required_fields"):
        req_fields = [f for f in extra["required_fields"] if isinstance(f, str) and f.strip()]
        if req_fields and any(not _has_field(choice.value, rf) for _, choice in projections for rf in req_fields):
            blocker_code = "missing_requested_field"
            declined = f"projected output is missing required field(s) {req_fields}"
    cited = {d for _, choice in projections or () for d in choice.citations}
    if projections and not declined and not cited:
        blocker_code = "missing_citations"
        declined = "the computed answer has no supporting citations"
    hidden = sorted(d for d in cited if not ledger.clock.visible(d, ledger.policy))
    if hidden:
        blocker_code = "hidden_by_time_policy"
        declined = "the computed answer cites sources hidden by the time policy"
    review: dict[str, Any] = {}
    if projections and not declined and not skip_review:
        review, declined = _review_outputs(projections, result.coverage.scope, ledger, model)
        if declined:
            blocker_code = "review_declined"
    passed = projections is not None and not declined and not hidden
    with trace.stage("coverage_check", tool_name=tc_name, outputs=outputs, **report,
                          **({"hidden_by_time_policy": hidden} if hidden else {})):
        pass
    with trace.stage("direct_projection", tool_name=tc_name, view=",".join(distinct), outputs=outputs,
                          asks=asks, passed=passed, **({"declined": declined} if declined else {}),
                          **({"blocker_code": blocker_code} if blocker_code else {}),
                          **({"partial_missing_editions": report["editions_missing"]} if passed and partial_missing_editions else {}),
                          **({"review": review} if review else {})):
        pass
    if not passed or projections is None:
        if declined:
            obs["fast_path_note"] = (f"Not answered by code: {declined}. Answer every result the question "
                                     "requests from these rows; fetch any that is missing, then submit.")
        return None
    # Register the rows so each output names the references it was computed from.
    _inject_row_docs(obs)
    n = ledger.registry.assign(obs)
    ledger.registry.register(n, obs)
    checks: list[ItemCheck] = []
    for i, (output, choice) in enumerate(projections):
        support = ledger.registry.refs_for_docs(choice.citations) or [f"o{n}.s"]
        item = {"item": choice.label, "kind": "fact", "established": True, "value": choice.value,
                "support": support, "computation": {"op": f"view:{output}"}}
        checks.append(ItemCheck(i, item, True, [], set(choice.citations), []))
    shown = {o: getattr(c, "rendered", c.value) for o, c in projections}
    value = next(iter(shown.values())) if len(projections) == 1 else shown
    # Each distinct output once, with the asks it answers.
    answered = {o: [a for a, out in zip(asks, outputs) if out == o] for o, _ in projections}
    explanation = "; ".join(f"{c.label} (answers: {', '.join(answered[o])})" for o, c in projections)
    status = "answered"
    if partial_missing_editions:
        missing_years = list(report["editions_missing"])
        status = "partial"
        value = {
            "found": value,
            "not_in_corpus": [f"{y} edition not in corpus" for y in missing_years],
        }
        missing_item = {
            "item": f"Missing editions ({', '.join(map(str, missing_years))})",
            "kind": "fact", "established": False, "value": None, "support": [],
        }
        checks.append(ItemCheck(len(checks), missing_item, True, [], set(), []))
        explanation += f"; editions not in corpus: {', '.join(map(str, missing_years))}"
    return {
        "status": status,
        "answer": value,
        "explanation": explanation[0].upper() + explanation[1:] + ".",
        "citations": sorted(cited),
        "checks": checks,
        "rebuilt": False,
    }

def batch_projection(records, ledger, trace, model, *, skip_review: bool = False):
    """Render independent complete structured lookups (and safe 1-call batches when skip_review=True)."""
    if not trace.graph_calls or not records:
        return None
    if any(r is None or r.projection is None for r in records):
        with trace.stage("direct_projection", tool_name="structured_batch", passed=False,
                         blocker_code="multi_tool_not_projectable",
                         declined="batch includes non-projectable or prose retrieval calls"):
            pass
        return None
    choices, scopes, labels, refs = [], {}, {}, {}
    blocker_code, declined = "", ""
    for record in records:
        result, extra = record.projection
        asks = list(extra.get("asks") or ())
        outputs = list(extra.get("outputs") or ())
        if not asks or not outputs:
            blocker_code, declined = "missing_asks", "batch call missing asks or outputs"
            break
        if len(set(outputs)) == 1:
            outputs = outputs[:1] * len(asks)
        if len(asks) != len(outputs):
            blocker_code, declined = "ask_output_mismatch", "batch asks/outputs length mismatch"
            break
        rep = coverage_report(result, tool=extra.get("projection_method"))
        if not rep["complete"]:
            blocker_code = "truncated" if rep["truncated"] else (rep["gaps"][0] if rep["gaps"] else "incomplete_coverage")
            declined = f"batch call incomplete ({blocker_code})"
            break
        if _unverified_edition_range(extra.get("projection_method"), outputs, result.coverage.scope):
            blocker_code, declined = "unverified_edition_range", "batch call uses unverified edition range"
            break
        if _asks_narrower_than_rows(
            asks, result.rows,
            ignore_words=frozenset({"individual", "team"}) if extra.get("projection_method") == "athlete_results" and not result.coverage.scope.get("event_name") else frozenset(),
        ):
            blocker_code, declined = "scope_wider_than_asks", "batch call scope wider than asks"
            break
        views = project_outputs(extra["projection_method"], result, filters=extra,
                                outputs=list(dict.fromkeys(outputs)))
        if not views:
            blocker_code = "empty_rows" if not result.rows else "missing_requested_field"
            declined = "batch call rows do not establish requested outputs"
            break
        req_fields = [f for f in (extra.get("required_fields") or ()) if isinstance(f, str) and f.strip()]
        if req_fields and any(not _has_field(choice.value, rf) for _, choice in views for rf in req_fields):
            blocker_code = "missing_requested_field"
            declined = f"batch output is missing required field(s) {req_fields}"
            break
        for output, choice in views:
            if not choice.citations or any(not ledger.clock.visible(d, ledger.policy) for d in choice.citations):
                blocker_code, declined = "hidden_by_time_policy", "batch call cites hidden or missing sources"
                break
            key = f"o{record.n}.{output}"
            choices.append((key, choice))
            scopes[key] = result.coverage.scope
            labels[key] = ", ".join(a for a, o in zip(asks, outputs) if o == output)
            refs[key] = [ref for ref in ledger.registry.refs_for_docs(choice.citations)
                         if ref.startswith(f"o{record.n}.")]
            if not refs[key]:
                blocker_code, declined = "missing_requested_field", "batch output has no registered refs"
                break
        if blocker_code:
            break
    if not blocker_code and len(set(labels.values())) != len(labels):
        blocker_code, declined = "duplicate_batch_labels", "batch calls declare duplicate ask labels"
    if blocker_code:
        with trace.stage("direct_projection", tool_name="structured_batch", passed=False,
                         blocker_code=blocker_code, declined=declined, outputs=list(labels)):
            pass
        return None
    review: dict[str, Any] = {}
    if skip_review:
        passed = True
    else:
        review, declined = _review_outputs(choices, scopes, ledger, model)
        used = {r["output"] for r in review.get("requirements", [])}
        passed = not declined and used == set(labels)
        if not passed:
            blocker_code = "review_declined"
    with trace.stage("direct_projection", tool_name="structured_batch", passed=passed,
                     **({"review": review} if review else {}),
                     **({"declined": declined} if declined else {}),
                     **({"blocker_code": blocker_code} if blocker_code else {}),
                     outputs=list(labels)):
        pass
    if not passed:
        return None
    checks = []
    for i, (key, choice) in enumerate(choices):
        item = {"request_id": f"r{i + 1}", "item": labels[key], "kind": "fact", "established": True,
                "value": choice.value, "support": refs[key], "computation": {"op": "view:" + choice.view}}
        checks.append(ItemCheck(i, item, True, [], set(choice.citations), []))
    return {"status": "answered", "answer": {labels[k]: c.rendered for k, c in choices},
            "explanation": ". ".join(f"{labels[k]}: {c.label}" for k, c in choices) + ".",
            "citations": sorted({d for _, choice in choices for d in choice.citations}), "checks": checks}
