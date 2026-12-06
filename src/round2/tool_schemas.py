"""Unified OpenAI tool schemas, argument binding, dispatching, and compact observation formatting."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import date
from typing import Any

from .answer_views import DIRECT_VIEWS, RELEASE_YEAR, comparable_money, exact_amount
from .dataset import FILM_ROLES
from .evidence_tools import _QUERY_STOPWORDS, EvidenceTools
from .passages import TERM, VALID_DOCUMENT_KINDS
from .tool_results import ToolResult
from .tools import COLORS, EVENT_GROUPS, EventScope, PersonSelector, StructuredTools
from .values import normalized

_EDITION_BASE: dict[str, Any] = {
    "year": {"type": "integer"},
    "year_from": {"type": "integer"},
    "year_to": {"type": "integer"},
    "years": {"type": "array", "items": {"type": "integer"}},
    "season": {"type": "string", "enum": ["Summer", "Winter"]},
}
_EDITION_SCOPE: dict[str, Any] = {
    **_EDITION_BASE,
    "relative_edition": {"type": "string", "enum": ["next", "previous"]},
}
_EVENT_FILTER_SCOPE: dict[str, Any] = {
    "sport": {"type": "string"},
    "discipline": {"type": "string"},
    "gender": {"type": "string", "enum": ["men", "women", "mixed"]},
    "event_format": {"type": "string", "enum": ["individual", "team"]},
    "event_class": {"type": "string"},
    "event_name": {"type": "string"},
}
_ID_SCOPE: dict[str, Any] = {
    "series_id": {"type": "string"},
    "event_id": {"type": "string"},
    "source_doc_id": {"type": "string"},
    "synthetic": {"type": "boolean"},
}
_SCOPE_KEYS = frozenset({**_EDITION_SCOPE, **_EVENT_FILTER_SCOPE, **_ID_SCOPE})


def _tool_def(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": schema,
        },
    }


_VALID_DOC_KINDS = sorted(k for k in VALID_DOCUMENT_KINDS if k)


def _direct_view_schema(*methods: str, description: str) -> dict[str, Any]:
    return {
        "type": "array",
        "items": {
            "type": "string",
            "enum": list(dict.fromkeys(view for method in methods for view in DIRECT_VIEWS[method])),
        },
        "description": description,
    }


_DIRECT_VIEW_SCHEMAS = {
    "olympic_events": _direct_view_schema(
        "events", "event_counts", "event_extrema", "series_trend",
        description="trend: series/maximum/minimum; extrema: maximum/minimum/ranking; list/count/nations/competitors/teams/venue/date/winning_mark.",
    ),
    "olympic_medals": _direct_view_schema(
        "medal_results", "medal_counts",
        description="results: winners (gold), medallists (podium), repeat_winners (2+ Games), athlete_counts (per athlete); counts: maximum/minimum/ranking/nations/count.",
    ),
    "athlete_results": _direct_view_schema(
        "athlete_results",
        description="[athlete_career]: medals+counts in scope.",
    ),
    "films": _direct_view_schema(
        "films",
        description="film_filter: titles+years matching release/gross filters; film_ratio_max: max gross/budget.",
    ),
    "office_succession": _direct_view_schema(
        "office_succession",
        description="service_duration, predecessors, successors (hops=1..2), holders (with year).",
    ),
}
# Required with `outputs` (explained once in the system prompt): every distinct result the question
# requests, in order, as short phrases; outputs[i] answers asks[i].
_ASKS_SCHEMA: dict[str, Any] = {"type": "array", "items": {"type": "string"}}

TIGERGRAPH_TOOLS: list[dict[str, Any]] = [
    _tool_def(
        "olympic_events",
        "Olympic events, counts, extrema, trends.",
        {
            "mode": {"type": "string", "enum": ["list", "counts", "extrema", "trend"]},
            **_EDITION_SCOPE,
            **_EVENT_FILTER_SCOPE,
            **_ID_SCOPE,
            "by": {"type": "string", "enum": list(EVENT_GROUPS), "description": "Only for counts mode."},
            "metric": {"type": "string", "enum": ["competitors", "nations", "teams", "winning_mark"],
                       "description": "Required for extrema and trend only. Trend also requires event_name or series_id."},
            "unit": {"type": "string", "description": "Only for extrema or trend."},
            "read_event_evidence": {"type": "boolean", "description": "List mode only. Read the article and linked sources of one precisely scoped event."},
            "outputs": _DIRECT_VIEW_SCHEMAS["olympic_events"],
            "asks": _ASKS_SCHEMA,
        },
    ),
    _tool_def(
        "olympic_medals",
        "Medal results or NOC counts.",
        {
            "mode": {"type": "string", "enum": ["results", "counts"]},
            **_EDITION_SCOPE,
            **_EVENT_FILTER_SCOPE,
            "series_id": _ID_SCOPE["series_id"],
            "event_id": _ID_SCOPE["event_id"],
            "synthetic": _ID_SCOPE["synthetic"],
            "color": {"type": "string", "enum": [*COLORS]},
            "noc": {"type": "string"},
            "min_count": {"type": "integer", "description": "Minimum awards for athlete_counts or distinct Games editions for repeat_winners."},
            "outputs": _DIRECT_VIEW_SCHEMAS["olympic_medals"],
            "asks": _ASKS_SCHEMA,
        },
    ),
    _tool_def(
        "athlete_results",
        "Athlete medal career.",
        {
            "person_name": {"type": "string"},
            "person_id": {"type": "string"},
            "color": {"type": "string", "enum": [*COLORS]},
            **_EDITION_BASE,
            **_EVENT_FILTER_SCOPE,
            # Default individual (a career); team = team and relay events (a second call when both are
            # asked). Code also accepts the unadvertised "individual_and_team".
            "synthetic": _ID_SCOPE["synthetic"],
            "outputs": _DIRECT_VIEW_SCHEMAS["athlete_results"],
            "asks": _ASKS_SCHEMA,
        },
    ),
    _tool_def(
        "films",
        "Films, credits, financials, related=true.",
        {
            "title": {"type": "string"},
            "film_id": {"type": "string"},
            "person_name": {"type": "string"},
            "person_id": {"type": "string"},
            "role": {"type": "string", "enum": sorted(FILM_ROLES)},
            "related": {"type": "boolean"},
            "anchor_role": {"type": "string", "enum": sorted(FILM_ROLES)},
            "released_from": {"type": "integer"},
            "released_to": {"type": "integer"},
            "gross_under_multiple": {"type": "number"},
            "gross_over_multiple": {"type": "number"},
            "outputs": _DIRECT_VIEW_SCHEMAS["films"],
            "asks": _ASKS_SCHEMA,
        },
    ),
    _tool_def(
        "office_succession",
        "Office terms, succession (hops=1..2), holders by year, duration.",
        {
            "holder_name": {"type": "string"},
            "holder_id": {"type": "string"},
            "office": {"type": "string"},
            "office_id": {"type": "string"},
            "hops": {"type": "integer", "enum": [1, 2]},
            "year": {"type": "integer"},
            "outputs": _DIRECT_VIEW_SCHEMAS["office_succession"],
            "asks": _ASKS_SCHEMA,
        },
    ),
    _tool_def(
        "get_claim_ledger",
        "Claim ledger; needs event_ids, person_ids, or doc_ids.",
        {
            "event_ids": {"type": "array", "items": {"type": "string"}},
            "person_ids": {"type": "array", "items": {"type": "string"}},
            "doc_ids": {"type": "array", "items": {"type": "string"}},
            "topic": {"type": "string"},
            "mode": {"type": "string", "enum": ["current", "known_by", "valid_at"]},
            "at": {"type": "string"},
            "expand_cluster": {"type": "boolean"},
        },
    ),
    _tool_def(
        "hipporag_search",
        "Hybrid PPR+rerank or lexical_only=true search.",
        {
            "query": {"type": "string"},
            "doc_ids": {"type": "array", "items": {"type": "string"}},
            "document_kind": {"type": "string", "enum": _VALID_DOC_KINDS},
            "limit": {"type": "integer"},
            "lexical_only": {"type": "boolean"},
            "match": {"type": "string", "enum": ["all", "any"]},
            "rerank": {"type": "boolean"},
        },
        required=["query"],
    ),
    _tool_def(
        "inspect_tables",
        "Parse and aggregate document tables.",
        {
            "doc_id": {"type": "string"},
            "mode": {"type": "string", "enum": ["auto", "overview", "rows"]},
            "table_indices": {"type": "array", "items": {"type": "integer"}},
            "contains": {"type": "string"},
            "exclude_contains": {"type": "string"},
            "column_filters": {"type": "object", "additionalProperties": {"type": "string"}},
            "numeric_column": {"type": "string"},
            "deduplicate_by": {"type": "string"},
            "limit": {"type": "integer"},
            "offset": {"type": "integer"},
        },
        required=["doc_id"],
    ),
    _tool_def(
        "document_passages",
        "Read document passages.",
        {
            "doc_id": {"type": "string"},
            "offset": {"type": "integer"},
            "limit": {"type": "integer"},
        },
        required=["doc_id"],
    ),
]

SUBMIT_ANSWER_TOOL: dict[str, Any] = _tool_def(
    "submit_answer",
    "Submit final answer; each value cites the refs that state it.",
    {
        "status": {"type": "string", "enum": ["answered", "partial", "not_in_corpus"]},
        "answer": {"description": "text or JSON"},
        "explanation": {"type": "string"},
        "requested_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item": {"type": "string"},
                    "kind": {"type": "string", "enum": ["fact", "verdict", "context"]},
                    "established": {"type": "boolean"},
                    "value": {},
                    "support": {"type": "array", "items": {"type": "string"}},
                    "computation": {
                        "type": "object",
                        "properties": {
                            "op": {"type": "string", "enum": ["count", "sum", "min", "max", "mean", "difference", "ratio"]},
                            "field": {"type": "string"},
                            "operands": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["op"],
                    },
                    "qualifies": {"type": "integer"},
                },
                "required": ["item", "kind", "established", "value", "support"],
            },
        },
    },
    required=["status", "answer", "explanation", "requested_items"],
)

TIME_POLICY_TOOL: dict[str, Any] = _tool_def(
    "set_time_policy",
    "Hide every source not available at an instant.",
    {
        "mode": {"type": "string", "enum": ["known_by", "valid_at"]},
        "at": {"type": "string", "description": "ISO 8601 with UTC offset"},
    },
    required=["mode", "at"],
)

for retrieval_tool in TIGERGRAPH_TOOLS:
    retrieval_tool["function"]["parameters"]["properties"].setdefault("asks", _ASKS_SCHEMA)

TIGERGRAPH_TOOL_NAMES: frozenset[str] = frozenset(t["function"]["name"] for t in TIGERGRAPH_TOOLS)
# Every argument the tools accept (also from scripted and older callers), before pruning the schema.
_TOOL_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    t["function"]["name"]: frozenset(t["function"]["parameters"]["properties"])
    | ({"direct_view", "asks"} if "outputs" in t["function"]["parameters"]["properties"] else set())
    for t in TIGERGRAPH_TOOLS
}
# Arguments no model call used across about 2,100 v4 answers (public, dev and holdout runs). They stay
# accepted but are not advertised, which shortens every request that carries the tool schemas.
UNADVERTISED_ARGS: dict[str, frozenset[str]] = {
    "olympic_events": frozenset({"year_from", "year_to", "event_id", "source_doc_id", "synthetic"}),
    "olympic_medals": frozenset({"discipline", "event_class", "synthetic"}),
    "athlete_results": frozenset({"year_from", "year_to", "discipline", "event_class", "synthetic"}),
    "films": frozenset({"person_id"}),
    "office_succession": frozenset({"office_id"}),
    "get_claim_ledger": frozenset({"expand_cluster"}),
    "hipporag_search": frozenset({"match", "rerank"}),
    "inspect_tables": frozenset({"exclude_contains"}),
}


def _advertised(tool: dict[str, Any]) -> dict[str, Any]:
    hidden = UNADVERTISED_ARGS.get(tool["function"]["name"], frozenset())
    if not hidden:
        return tool
    params = tool["function"]["parameters"]
    props = {k: v for k, v in params["properties"].items() if k not in hidden}
    return {**tool, "function": {**tool["function"], "parameters": {**params, "properties": props}}}


TIGERGRAPH_TOOLS = [_advertised(t) for t in TIGERGRAPH_TOOLS]
ALL_TOOLS: list[dict[str, Any]] = [*TIGERGRAPH_TOOLS, TIME_POLICY_TOOL, SUBMIT_ANSWER_TOOL]


def _reject_unknown_keys(name: str, raw_args: dict[str, Any]) -> None:
    allowed = _TOOL_ALLOWED_KEYS[name]
    extra = sorted(set(raw_args) - allowed)
    if extra:
        raise ValueError(
            f"Unexpected argument(s) {extra} for {name}. Allowed keys: {sorted(allowed)}."
        )


def _build_scope(raw_args: dict[str, Any]) -> EventScope:
    kwargs: dict[str, Any] = {}
    for key in _SCOPE_KEYS:
        if key not in raw_args or raw_args[key] is None:
            continue
        val = raw_args[key]
        if key == "years":
            if not isinstance(val, list) or any(type(y) is not int for y in val):
                raise ValueError("years must be a list of integers.")
            kwargs[key] = tuple(val)
        else:
            kwargs[key] = val
    scope = EventScope(**kwargs)
    scope.params()
    return scope


def _build_person(raw_args: dict[str, Any], *, name_key: str, id_key: str, required: bool) -> PersonSelector | None:
    name = raw_args.get(name_key) or ""
    pid = raw_args.get(id_key) or ""
    if not isinstance(name, str) or not isinstance(pid, str):
        raise ValueError(f"{name_key} and {id_key} must be strings.")
    if not (name.strip() or pid.strip()):
        if required:
            raise ValueError(f"Supply {name_key} or {id_key}.")
        return None
    sel = PersonSelector(name=name, person_id=pid)
    sel.params()
    return sel


def _check_color(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("color must be a string.")
    cleaned = normalized(value.strip())
    if cleaned and cleaned not in COLORS:
        raise ValueError("color must be gold, silver, or bronze.")
    return cleaned


def _check_str_list(value: Any, field: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{field} must be a list of nonempty strings.")
    return [item.strip() for item in value]


def _structured_method(name: str, args: dict[str, Any]) -> str:
    if name == "olympic_events":
        return {"list": "events", "counts": "event_counts", "extrema": "event_extrema", "trend": "series_trend"}[
            args["mode"]
        ]
    if name == "olympic_medals":
        return "medal_results" if args["mode"] == "results" else "medal_counts"
    if name == "films" and args["related"]:
        return "related_films"
    return name


def canonical_tool_call(name: str, raw_args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate tool arguments and separate cacheable TG params from presentation/post-filters."""
    if name not in _TOOL_ALLOWED_KEYS:
        raise ValueError(f"Unknown tool: {name!r}.")
    if not isinstance(raw_args, dict):
        raise ValueError(f"Arguments for {name} must be a JSON object.")
    _reject_unknown_keys(name, raw_args)
    # Placeholder values (null, "", [], {}) for optional arguments mean "not given".
    raw_args = {k: v for k, v in raw_args.items() if not (v is None or v == "" or v == [] or v == {})}

    tg_args: dict[str, Any] = {}
    extra: dict[str, Any] = {}

    if name == "olympic_events":
        mode = raw_args.get("mode") or "list"
        if mode not in {"list", "counts", "extrema", "trend"}:
            raise ValueError("olympic_events mode must be list, counts, extrema, or trend.")
        if mode != "list" and raw_args.get("relative_edition") is not None:
            raise ValueError("relative_edition is only supported for olympic_events mode='list'.")
        if mode != "counts" and raw_args.get("by") is not None:
            raise ValueError("by is only supported for olympic_events mode='counts'.")
        if mode not in {"extrema", "trend"} and (raw_args.get("metric") is not None or raw_args.get("unit") is not None):
            raise ValueError("metric and unit are only supported for olympic_events mode='extrema' or 'trend'.")
        scope = _build_scope(raw_args)
        tg_args = {"mode": mode, "scope": scope}
        extra["mode"] = mode
        read_event_evidence = raw_args.get("read_event_evidence", False)
        if type(read_event_evidence) is not bool:
            raise ValueError("read_event_evidence must be a boolean.")
        if read_event_evidence:
            if mode != "list" or raw_args.get("outputs"):
                raise ValueError("read_event_evidence requires list mode and no outputs.")
            extra["read_event_evidence"] = True
        if mode == "counts":
            by = raw_args.get("by", "year")
            if by not in EVENT_GROUPS:
                raise ValueError(f"by must be one of {EVENT_GROUPS}.")
            tg_args["by"] = by
        elif mode in {"extrema", "trend"}:
            metric = raw_args.get("metric")
            if not isinstance(metric, str) or metric not in {"competitors", "nations", "teams", "winning_mark"}:
                raise ValueError("olympic_events mode='extrema'|'trend' requires metric ('competitors', 'nations', "
                                 "'teams', or 'winning_mark').")
            unit = raw_args.get("unit", "")
            if unit is not None and not isinstance(unit, str):
                raise ValueError("unit must be a string.")
            tg_args["metric"] = metric
            tg_args["unit"] = unit or ""
    elif name == "olympic_medals":
        mode = raw_args.get("mode") or "results"
        if mode not in {"results", "counts"}:
            raise ValueError("olympic_medals mode must be results or counts.")
        if mode == "counts":
            if raw_args.get("relative_edition") is not None:
                raise ValueError("relative_edition is only supported for olympic_medals mode='results'.")
            if raw_args.get("noc") is not None or raw_args.get("min_count") is not None:
                raise ValueError("noc and min_count are only supported for olympic_medals mode='results'.")
        scope = _build_scope(raw_args)
        color = _check_color(raw_args.get("color", ""))
        declared = raw_args.get("outputs") if isinstance(raw_args.get("outputs"), list) else [raw_args.get("direct_view")]
        if "repeat_winners" in declared and not color:
            color = "gold"
        tg_args = {
            "mode": mode,
            "scope": scope,
            "color": color,
        }
        extra["mode"] = mode
        if mode == "results":
            noc = raw_args.get("noc", "")
            if noc is not None and not isinstance(noc, str):
                raise ValueError("noc must be a string.")
            if isinstance(noc, str) and noc.strip():
                extra["noc"] = noc.strip().upper()
            min_count = raw_args.get("min_count")
            if min_count is not None:
                if type(min_count) is not int or min_count < 1:
                    raise ValueError("min_count must be a positive integer.")
                extra["min_count"] = min_count
    elif name == "athlete_results":
        tg_args["person"] = _build_person(raw_args, name_key="person_name", id_key="person_id", required=True)
        if raw_args.get("event_format") in ("individual_and_team", "any"):
            raw_args = {k: v for k, v in raw_args.items() if k != "event_format"}  # individual and team
        elif not raw_args.get("event_format") and not raw_args.get("event_name"):
            # A career lookup lists individual events unless team or relay events are asked for.
            raw_args = {**raw_args, "event_format": "individual"}
            extra["event_format_default"] = "individual"
        tg_args["scope"] = _build_scope(raw_args)
        color = _check_color(raw_args.get("color", ""))
        if color:
            extra["color"] = color
    elif name == "films":
        related = raw_args.get("related", False)
        if type(related) is not bool:
            raise ValueError("related must be a boolean.")
        extra["related"] = related
        if related:
            if raw_args.get("person_name") is not None or raw_args.get("person_id") is not None:
                raise ValueError("person_name and person_id are not supported when related=true; supply title or film_id.")
            if any(raw_args.get(k) is not None for k in ("released_from", "released_to", "gross_under_multiple", "gross_over_multiple")):
                raise ValueError("release and gross multiple filters are not supported when related=true.")
            film_id = raw_args.get("film_id") or ""
            title = raw_args.get("title") or ""
            if not (isinstance(film_id, str) and film_id.strip()) and not (isinstance(title, str) and title.strip()):
                raise ValueError("films with related=true requires film_id or title.")
            tg_args = {
                "related": True,
                "film_id": film_id,
                "title": title,
                "anchor_role": raw_args.get("anchor_role") or "",
                "role": raw_args.get("role") or "",
            }
        else:
            # anchor_role only shapes related=true lookups; elsewhere it changes nothing, so it is ignored.
            for mk in ("gross_under_multiple", "gross_over_multiple"):
                if raw_args.get(mk) == 0 and not isinstance(raw_args.get(mk), bool):
                    raw_args = {k: v for k, v in raw_args.items() if k != mk}  # 0 = no filter
            for yk in ("released_from", "released_to"):
                if raw_args.get(yk) is not None:
                    if type(raw_args[yk]) is not int:
                        raise ValueError(f"{yk} must be an integer.")
                    extra[yk] = raw_args[yk]
            for mk, ek in (("gross_under_multiple", "gross_under"), ("gross_over_multiple", "gross_over")):
                if raw_args.get(mk) is not None:
                    val = raw_args[mk]
                    if isinstance(val, bool) or not isinstance(val, (int, float)) or val <= 0:
                        raise ValueError(f"{mk} must be a positive number.")
                    extra[ek] = val
            person = _build_person(raw_args, name_key="person_name", id_key="person_id", required=False)
            tg_args = {
                "related": False,
                "film_id": raw_args.get("film_id") or "",
                "title": raw_args.get("title") or "",
                "person": person,
                "role": raw_args.get("role") or "",
            }
    elif name == "office_succession":
        hops = raw_args.get("hops", 1)
        if type(hops) is not int or hops not in (1, 2):
            raise ValueError("hops must be 1 or 2.")
        year = raw_args.get("year")
        if year is not None:
            if type(year) is not int or not 1700 <= year <= 2100:
                raise ValueError("year must be an integer between 1700 and 2100.")
            if hops == 2:
                raise ValueError("year filter is only supported when hops=1.")
        holder = _build_person(raw_args, name_key="holder_name", id_key="holder_id", required=False)
        tg_args = {
            "holder": holder,
            "office": raw_args.get("office") or "",
            "office_id": raw_args.get("office_id") or "",
            "hops": hops,
            **({"year": year} if year is not None else {}),
        }
    elif name == "get_claim_ledger":
        at_raw = raw_args.get("at")
        tg_args = {
            "event_ids": _check_str_list(raw_args.get("event_ids"), "event_ids"),
            "person_ids": _check_str_list(raw_args.get("person_ids"), "person_ids"),
            "doc_ids": _check_str_list(raw_args.get("doc_ids"), "doc_ids"),
            "topic": raw_args.get("topic") or "",
            "mode": raw_args.get("mode") or "current",
            "at": at_raw.strip() if isinstance(at_raw, str) and at_raw.strip() else None,
            "expand_cluster": raw_args.get("expand_cluster", True),
        }
        if type(tg_args["expand_cluster"]) is not bool:
            raise ValueError("expand_cluster must be a boolean.")
    elif name == "hipporag_search":
        query = raw_args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("hipporag_search requires a nonempty query string.")
        limit = raw_args.get("limit", 8)
        if type(limit) is not int or not 1 <= limit <= 32:
            raise ValueError("limit must be an integer from 1 to 32.")
        lexical_only = raw_args.get("lexical_only", False)
        if type(lexical_only) is not bool:
            raise ValueError("lexical_only must be a boolean.")
        extra = {"lexical_only": lexical_only, "query_terms": _extract_query_terms(query)}
        if lexical_only:
            match = raw_args.get("match") or "all"
            if match not in {"all", "any"}:
                raise ValueError("match must be 'all' or 'any'.")
            tg_args = {
                "lexical_only": True,
                "terms": query,
                "doc_ids": tuple(_check_str_list(raw_args.get("doc_ids"), "doc_ids")),
                "match": match,
                "limit": limit,
                "rank": "bm25",
                "document_kind": raw_args.get("document_kind") or "",
            }
        else:
            if raw_args.get("match") is not None:
                raise ValueError("match is only supported when lexical_only=true.")
            rerank = raw_args.get("rerank", True)
            if type(rerank) is not bool:
                raise ValueError("rerank must be a boolean.")
            tg_args = {
                "lexical_only": False,
                "query": query,
                "doc_ids": _check_str_list(raw_args.get("doc_ids"), "doc_ids"),
                "document_kind": raw_args.get("document_kind") or "",
                "limit": limit,
                "rerank": rerank,
            }
    elif name == "inspect_tables":
        doc_id = raw_args.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("inspect_tables requires a nonempty doc_id.")
        table_indices = raw_args.get("table_indices", ())
        if not isinstance(table_indices, (list, tuple)) or any(type(i) is not int or i < 0 for i in table_indices):
            raise ValueError("table_indices must be a list of nonnegative integers.")
        col_filters = raw_args.get("column_filters")
        if col_filters is not None and (
            not isinstance(col_filters, dict)
            or any(not isinstance(k, str) or not isinstance(v, str) for k, v in col_filters.items())
        ):
            raise ValueError("column_filters must be an object mapping column names to strings.")
        tg_args = {
            "doc_id": doc_id.strip(),
            "table_indices": list(table_indices),
            "contains": raw_args.get("contains") or "",
            "exclude_contains": raw_args.get("exclude_contains") or "",
            "column_filters": col_filters,
            "numeric_column": raw_args.get("numeric_column") or "",
            "deduplicate_by": raw_args.get("deduplicate_by") or "",
            "mode": raw_args.get("mode") or "auto",
            "limit": raw_args.get("limit", 100),
            "offset": raw_args.get("offset", 0),
        }
    elif name == "document_passages":
        doc_id = raw_args.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("document_passages requires a nonempty doc_id.")
        offset = raw_args.get("offset", 0)
        limit = raw_args.get("limit", 20)
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer.")
        if type(limit) is not int or not 1 <= limit <= 40:
            raise ValueError("limit must be an integer from 1 to 40.")
        tg_args = {"doc_id": doc_id.strip()}
        extra = {"offset": offset, "limit": limit}

    outputs = raw_args.get("outputs")
    if outputs is None and raw_args.get("direct_view") is not None:
        outputs = [raw_args["direct_view"]]
    if outputs is not None:
        views = _DIRECT_VIEW_SCHEMAS[name]["items"]["enum"]
        if (
            not isinstance(outputs, list)
            or not outputs
            or any(not isinstance(v, str) or v not in views for v in outputs)
        ):
            raise ValueError(f"outputs for {name} must be a nonempty list drawn from {', '.join(views)}.")
        # Kept aligned with `asks` (outputs[i] answers asks[i]); a repeated output answers several asks
        # and is computed once by the fast path.
        declared = list(outputs)
        extra["outputs"] = declared
        extra["direct_view"] = declared[0]
        extra["projection_method"] = _structured_method(name, tg_args)
    asks = raw_args.get("asks")
    if isinstance(asks, str):
        asks = [asks]
    if asks is not None and asks != []:
        if not isinstance(asks, list) or any(not isinstance(a, str) or not a.strip() for a in asks):
            raise ValueError("asks must be a list of short phrases, one per result the question requests.")
        extra["asks"] = [a.strip() for a in asks]
    return tg_args, extra


def dispatch_tool(
    name: str,
    raw_args: dict[str, Any],
    structured: StructuredTools,
    evidence: EvidenceTools,
) -> tuple[ToolResult, dict[str, Any]]:
    """Validate and execute one TigerGraph tool call, returning (ToolResult, extra_filters)."""
    tg_args, extra = canonical_tool_call(name, raw_args)
    if name in {"olympic_events", "olympic_medals", "films", "athlete_results", "office_succession"}:
        call_args = dict(tg_args)
        if name in {"olympic_events", "olympic_medals"}:
            call_args.pop("mode")
        elif name == "films":
            call_args.pop("related")
        result = getattr(structured, _structured_method(name, tg_args))(**call_args)
    elif name == "hipporag_search":
        call_args = dict(tg_args)
        lexical_only = call_args.pop("lexical_only")
        method_name = "search_passages" if lexical_only else "hipporag_search"
        result = getattr(evidence, method_name)(**call_args)
    elif name in {"get_claim_ledger", "inspect_tables", "document_passages"}:
        result = getattr(evidence, name)(**tg_args)
    else:
        raise ValueError(f"Unsupported tool: {name!r}.")
    return result, extra


def _collect_refs(item: Any, out: set[str]) -> None:
    if isinstance(item, dict):
        doc_id = item.get("doc_id")
        if isinstance(doc_id, str) and doc_id:
            out.add(doc_id)
        for ref in item.get("references") or ():
            if isinstance(ref, dict) and isinstance(ref.get("doc_id"), str) and ref["doc_id"]:
                out.add(ref["doc_id"])
    elif isinstance(item, list):
        for elem in item:
            _collect_refs(elem, out)


def extract_doc_ids(tool_name: str, result: ToolResult) -> set[str]:
    """Collect all exact doc_id strings present in a ToolResult."""
    docs: set[str] = set()
    for row in result.rows:
        _collect_refs(row, docs)
        for nested_key in ("records", "claims", "credits", "money", "shared_credits", "recipients"):
            if nested_key in row:
                _collect_refs(row[nested_key], docs)
        for sd in row.get("source_doc_ids") or ():
            if isinstance(sd, str) and sd:
                docs.add(sd)
    for gap in result.coverage.gaps:
        _collect_refs(gap.references, docs)
    summary = result.summary or {}
    if isinstance(summary.get("doc_id"), str) and summary["doc_id"]:
        docs.add(summary["doc_id"])
    for key in ("vacancies", "anchor_credits", "documents", "events", "linked_film_credits", "linked_claim_events"):
        for item in summary.get(key) or ():
            if isinstance(item, dict):
                if isinstance(item.get("id"), str) and key == "documents":
                    docs.add(item["id"])
                _collect_refs(item, docs)
                for list_key in ("doc_ids", "source_doc_ids"):
                    for sd in item.get(list_key) or ():
                        if isinstance(sd, str) and sd:
                            docs.add(sd)
    for verdict in summary.get("verdicts") or ():
        if isinstance(verdict, dict):
            for sd in verdict.get("supporting_doc_ids") or ():
                if isinstance(sd, str) and sd:
                    docs.add(sd)
    if isinstance(summary.get("claim_event"), dict):
        _collect_refs(summary["claim_event"], docs)
    lcl = summary.get("linked_claim_ledger")
    if isinstance(lcl, dict):
        for claim in lcl.get("rows") or ():
            _collect_refs(claim, docs)
        lcl_summary = lcl.get("summary") or {}
        for key in ("documents", "events"):
            for item in lcl_summary.get(key) or ():
                if isinstance(item, dict):
                    if key == "documents" and isinstance(item.get("id"), str) and item["id"]:
                        docs.add(item["id"])
                    _collect_refs(item, docs)
        for verdict in lcl_summary.get("verdicts") or ():
            if isinstance(verdict, dict):
                for sd in verdict.get("supporting_doc_ids") or ():
                    if isinstance(sd, str) and sd:
                        docs.add(sd)
    if tool_name == "get_claim_ledger":
        excluded = summary.get("excluded_by_cutoff_doc_ids") or ()
        if excluded:
            docs.difference_update(excluded)
    return docs


def _row_docs(row: dict[str, Any]) -> list[str]:
    docs: set[str] = set()
    _collect_refs(row, docs)
    return sorted(docs)


def _extract_query_terms(text: str) -> list[str]:
    return list(dict.fromkeys(TERM.findall(text.casefold())))


def query_excerpt(text: str, terms: Sequence[str], limit: int) -> tuple[str, bool]:
    """Return a query-centered excerpt of at most `limit` characters (plus ellipsis markers)."""
    limit = max(1, int(limit))
    if len(text) <= limit:
        return text, False

    distinctive: list[str] = []
    seen_toks: set[str] = set()
    for raw in terms:
        if not isinstance(raw, str):
            continue
        for tok in TERM.findall(raw.casefold()):
            if len(tok) > 3 and tok not in _QUERY_STOPWORDS and tok not in seen_toks:
                seen_toks.add(tok)
                distinctive.append(tok)

    folded = text.casefold()
    if len(folded) != len(text):
        folded = text.lower()
    if len(folded) != len(text):
        folded = text

    # Center on the window that covers the most query terms, weighting each term by how rarely it
    # occurs in this passage: a name mentioned once beats a word the whole article repeats. The
    # earliest window wins ties, so passages whose lead already matches keep their opening.
    positions: dict[str, list[int]] = {}
    for tok in distinctive:
        hits = [m.start() for m in re.finditer(re.escape(tok), folded)]
        if hits:
            positions[tok] = hits
    start = 0
    if positions:
        candidates = sorted({max(0, min(pos - limit // 4, len(text) - limit))
                             for hits in positions.values() for pos in hits})
        best_score = -1.0
        for candidate in candidates:
            score = 0.0
            for tok, hits in positions.items():
                i = bisect_left(hits, candidate)
                if i < len(hits) and hits[i] + len(tok) <= candidate + limit:
                    score += 1.0 / len(hits)
            if score > best_score + 1e-9:
                best_score, start = score, candidate
    end = min(len(text), start + limit)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return f"{prefix}{text[start:end]}{suffix}", True


def share_passage_budget(
    rows: list[dict[str, Any]],
    terms: Sequence[str],
    *,
    total_budget: int = 7_500,
    min_chars: int = 350,
) -> list[tuple[dict[str, Any], str, bool]]:
    """Allocate a total character budget fairly across passages, passing unused short-passage budget to longer ones."""
    if not rows:
        return []
    indices_by_len = sorted(range(len(rows)), key=lambda i: (len(rows[i]["text"]), i))
    remaining = total_budget
    remaining_count = len(rows)
    allocated: dict[int, tuple[str, bool]] = {}
    for idx in indices_by_len:
        text = rows[idx]["text"]
        share = max(min_chars, remaining // remaining_count)
        excerpt, truncated = query_excerpt(text, terms, share)
        allocated[idx] = (excerpt, truncated)
        remaining = max(0, remaining - min(len(text), share))
        remaining_count -= 1
    return [(rows[i], allocated[i][0], allocated[i][1]) for i in range(len(rows))]


def _clip(text: str, limit: int = 2500) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[:limit] + "...[truncated]", True


def _format_gap(gap: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"item_id": gap.item_id, "field": gap.field, "reason": gap.reason}
    docs = sorted({r["doc_id"] for r in gap.references if r.get("doc_id")})
    if docs:
        out["doc_ids"] = docs
    return out


def _format_coverage(result: ToolResult) -> dict[str, Any]:
    cov = result.coverage
    out: dict[str, Any] = {
        "unit": cov.unit,
        "matched": cov.matched,
        "scanned": cov.scanned,
        "returned": cov.returned,
    }
    if cov.truncated:
        out["truncated"] = True
    if cov.gaps:
        if len(cov.gaps) > 10:
            out["gap_count"] = len(cov.gaps)
            out["gap_counts"] = dict(sorted(Counter(f"{g.field}:{g.reason}" for g in cov.gaps).items()))
            out["gaps"] = [_format_gap(g) for g in cov.gaps[:5]]
        else:
            out["gaps"] = [_format_gap(g) for g in cov.gaps]
    return out


def _compact_dict(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v not in ("", None, [], {})}


def _format_claim_ledger_body(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sorted_claims = sorted(
        rows,
        key=lambda c: (c.get("published_epoch", 0), c.get("doc_id", ""), c.get("claim_id", "")),
    )
    by_claim_id = {c["claim_id"]: c for c in rows if c.get("claim_id")}
    has_notes = bool(summary.get("resolution_notes"))
    formatted_rows: list[dict[str, Any]] = []
    for c in sorted_claims:
        val_text = str(c.get("value_text") or "").strip()
        raw_quote = str(c.get("exact_quote") or "").strip()
        if not raw_quote or normalized(raw_quote) == normalized(val_text):
            quote = ""
        else:
            quote = raw_quote

        compact_links: list[dict[str, str]] = []
        seen_links: set[tuple[str, str]] = set()
        for link in c.get("links") or ():
            if not isinstance(link, dict):
                continue
            rel = str(link.get("relation") or "")
            doc_id = str(link.get("doc_id") or "")
            tgt = by_claim_id.get(link.get("related_id", ""))
            if (
                has_notes
                and rel == "supersedes"
                and tgt is not None
                and tgt.get("disposition") == "superseded"
                and int(c.get("tier", 0)) >= int(tgt.get("tier", 0))
            ):
                continue
            if has_notes and rel == "repeats" and c.get("disposition") == "stale_repetition":
                continue
            if rel and doc_id and (rel, doc_id) not in seen_links:
                seen_links.add((rel, doc_id))
                compact_links.append({"relation": rel, "doc_id": doc_id})

        formatted_rows.append(_compact_dict({
            "doc_id": c["doc_id"],
            "event_ids": c.get("event_ids", []),
            "quote_ref": [{k: ref[k] for k in ("passage_id", "start_offset", "end_offset") if k in ref}
                          for ref in c.get("references", ()) if ref.get("passage_id")],
            "source_name": c.get("source_name", ""),
            "source_class": c.get("source_class", ""),
            "tier": c.get("tier"),
            "published_at": c.get("published_at", ""),
            "observed_at": c.get("observed_at", ""),
            "effective_from": c.get("effective_from", ""),
            "effective_until": c.get("effective_until", ""),
            "topic_key": c.get("topic_key", ""),
            "population_scope": c.get("population_scope", ""),
            "value_text": c.get("value_text", ""),
            "modality": c.get("modality", ""),
            "disposition": c.get("disposition", ""),
            "exact_quote": quote,
            "links": compact_links,
        }))

    events_out = []
    for e in summary.get("events", ()):
        rec = e["records"][0] if e.get("records") else {}
        ev_entry: dict[str, Any] = {
            "id": e["id"],
            "year": e["year"],
            "sport": e["sport"],
            "label": rec.get("source_label", ""),
            "doc_ids": _row_docs(e),
        }
        for k in ("venue", "date_raw", "competitors", "nations", "winning_value"):
            val = rec.get(k)
            if val not in ("", None):
                ev_entry[k] = val
        events_out.append(ev_entry)

    compact_verdicts = [
        _compact_dict({k: v for k, v in vd.items() if k != "supporting_claim_ids"})
        if isinstance(vd, dict) else vd
        for vd in (summary.get("verdicts") or ())
    ]
    summary_out: dict[str, Any] = {
        "resolution_notes": list(summary.get("resolution_notes") or ()),
        "mode": summary.get("mode"),
        "verdicts": compact_verdicts,
    }
    optional = _compact_dict({
        "at": summary.get("at"),
        "topic_note": summary.get("topic_note", ""),
        "excluded_by_cutoff_doc_ids": list(summary.get("excluded_by_cutoff_doc_ids") or ()),
        "events": events_out,
        "people": [{"id": p["id"], "name": p["name"]} for p in summary.get("people", ())],
        "documents": [{"id": d["id"], "title": d.get("title", ""), "kind": d.get("kind", "")} for d in summary.get("documents", ())],
    })
    summary_out.update(optional)
    return formatted_rows, summary_out


def format_tool_observation(
    tool_name: str,
    result: ToolResult,
    *,
    extra_filters: dict[str, Any] | None = None,
    already_shown_passage_ids: set[str] | frozenset[str] | None = None,
    compact_repeat: bool = False,
) -> dict[str, Any]:
    """Convert a ToolResult into a compact, grounded observation JSON dict for the LLM."""
    extra = extra_filters or {}
    shown_pids = already_shown_passage_ids or frozenset()
    obs: dict[str, Any] = {"tool": tool_name, "coverage": _format_coverage(result)}
    rows = result.rows

    if tool_name == "olympic_events":
        mode = extra.get("mode") or "list"
        obs["mode"] = mode
        if mode == "list":
            compact = []
            for r in rows[:60]:
                rec = r["records"][0]
                entry = {
                    "id": r["id"],
                    "series_id": r["series_id"],
                    "year": r["year"],
                    "season": r["season"],
                    "sport": r["sport"],
                    "gender": r["gender"],
                    "event_format": r["event_format"],
                    "event_name": r["event_name"],
                    "label": rec["source_label"],
                    "doc_ids": _row_docs(r),
                }
                for k, v in (
                    ("discipline", r["discipline"]),
                    ("venue", rec.get("venue", "")),
                    ("date_raw", rec.get("date_raw", "")),
                    ("winning_value", rec.get("winning_value", "")),
                    ("competitors", rec.get("competitors")),
                    ("competitors_unit", rec.get("competitors_unit", "")),
                    ("nations", rec.get("nations")),
                    ("teams", rec.get("teams")),
                ):
                    if v not in ("", None):
                        entry[k] = v
                if r.get("claim_count", 0):
                    entry["claim_count"] = r["claim_count"]
                compact.append(entry)
            obs["rows"] = compact
            if extra.get("read_event_evidence"):
                obs["read_event_evidence"] = True
            if len(rows) > 60:
                obs["omitted_row_count"] = len(rows) - 60

        elif mode == "counts":
            obs["rows"] = [{"group": r["group"], "count": r["count"], "doc_ids": _row_docs(r)} for r in rows]
            obs["extrema"] = {
                k: {
                    "value": v["value"],
                    "items": v["items"],
                    "doc_ids": sorted({ref["doc_id"] for ref in v.get("references", ()) if ref.get("doc_id")}),
                } if v else None
                for k, v in (result.summary.get("extrema") or {}).items()
                if k in {"minimum", "maximum"}
            }
            obs["extrema"]["established"] = bool((result.summary.get("extrema") or {}).get("established"))

        elif mode == "trend":
            by_id = {r["id"]: r for r in rows}
            obs["rows"] = [
                {
                    "year": r["year"],
                    "event_label": r["event_label"],
                    "metric": r["metric"],
                    "value": r["value"],
                    "unit": r["unit"],
                    "state": r["state"],
                    "doc_ids": _row_docs(r),
                }
                for r in rows
            ]
            series_out = []
            for s in result.summary.get("series", ()):
                ext_out = {}
                for unit, bounds in s.get("extrema_by_unit", {}).items():
                    ext_out[unit] = {"established": bool(bounds.get("established"))}
                    for ep in ("minimum", "maximum"):
                        b = bounds.get(ep)
                        if b:
                            ext_out[unit][ep] = {
                                "value": b["value"],
                                "years": [by_id[eid]["year"] for eid in b["items"] if eid in by_id],
                                "doc_ids": sorted({ref["doc_id"] for ref in b.get("references", ()) if ref.get("doc_id")}),
                            }
                        else:
                            ext_out[unit][ep] = None
                series_out.append({"series_id": s["series_id"], "extrema_by_unit": ext_out})
            obs["summary"] = {"series": series_out}

        elif mode == "extrema":
            by_id = {r["id"]: r for r in rows}
            ext = result.summary.get("extrema") or {}
            ext_out: dict[str, Any] = {"established": bool(ext.get("established"))}
            for ep in ("minimum", "maximum"):
                b = ext.get(ep)
                if b:
                    ext_out[ep] = {
                        "value": b["value"],
                        "items": [
                            {
                                "event_label": by_id[eid]["event_label"],
                                "year": by_id[eid]["year"],
                                "doc_ids": _row_docs(by_id[eid]),
                            }
                            for eid in b["items"] if eid in by_id
                        ],
                    }
                else:
                    ext_out[ep] = None
            # Winning marks sort by their number (`measure`, clock values in seconds), counts by value.
            sorted_rows = sorted(rows, key=lambda r: (r["value"] is None, r.get("measure", r["value"]) or 0,
                                                      r["year"], r["event_label"]))
            if len(sorted_rows) > 40:
                shown = [*sorted_rows[:20], *sorted_rows[-20:]]
                omitted = len(sorted_rows) - 40
            else:
                shown = sorted_rows
                omitted = 0
            obs["rows"] = [
                {
                    "event_label": r["event_label"],
                    "year": r["year"],
                    "metric": r["metric"],
                    "value": r["value"],
                    "unit": r["unit"],
                    "state": r["state"],
                    "doc_ids": _row_docs(r),
                }
                for r in shown
            ]
            if omitted:
                obs["omitted_middle_rows"] = omitted
            reported_count = result.summary.get("reported", 0)
            omitted_count = result.summary.get("omitted", 0)
            obs["summary"] = {
                "extrema": ext_out,
                "reported": reported_count,
                "omitted": omitted_count,
                "extrema_population": "reported rows only" if omitted_count else "all matched rows",
                "reported_events": reported_count,
                "unreported_infobox_events": omitted_count,
            }

    elif tool_name == "olympic_medals":
        mode = extra.get("mode") or "results"
        obs["mode"] = mode
        if mode == "results":
            noc_filter = extra.get("noc", "")
            min_count = extra.get("min_count", 1)
            filtered_rows = [
                r for r in rows
                if not noc_filter or (r.get("noc_code") or "").upper() == noc_filter.upper()
            ]
            reported = [r for r in filtered_rows if r.get("state") == "reported"]
            repeats: dict[tuple[str, str], dict[int, tuple[str, str, str]]] = defaultdict(dict)
            athlete_awards: dict[str, set[str]] = defaultdict(set)
            athlete_names: dict[str, str] = {}
            athlete_docs: dict[str, set[str]] = defaultdict(set)
            for r in reported:
                recipients = [rec for c in r.get("claims", ()) for rec in c.get("recipients", ())]
                for p in recipients:
                    pid = p["person_id"]
                    athlete_awards[pid].add(r["id"])
                    athlete_names[pid] = p["name"]
                    athlete_docs[pid].update(_row_docs(r))
                    if r.get("color") == "gold":
                        repeats[(r["series_id"], pid)][r["year"]] = (p["name"], r["event_label"], _row_docs(r)[0])
            repeated_gold = []
            for (_, pid), editions in repeats.items():
                if len(editions) > 1:
                    years = sorted(editions)
                    name, label, _ = editions[years[0]]
                    repeated_gold.append({
                        "athlete": name,
                        "event": label,
                        "years": years,
                        "doc_ids": sorted({editions[y][2] for y in years}),
                    })
            repeated_gold.sort(key=lambda item: (item["athlete"], item["event"]))
            athlete_counts = [
                {"athlete": athlete_names[pid], "count": len(aids), "doc_ids": sorted(athlete_docs[pid])}
                for pid, aids in athlete_awards.items()
                if len(aids) >= min_count
            ]
            athlete_counts.sort(key=lambda item: (-item["count"], item["athlete"]))
            compact = []
            for r in filtered_rows[:50]:
                recipients = list(dict.fromkeys(
                    rec["name"] for c in r.get("claims", ()) for rec in c.get("recipients", ())
                ))
                compact.append(_compact_dict({
                    "year": r["year"],
                    "event": r["event_label"],
                    "color": r["color"],
                    "noc": r.get("noc_code"),
                    "award_kind": r.get("award_kind"),
                    "state": None if r.get("state") == "reported" else r.get("state"),
                    "recipients": recipients,
                    "doc_ids": _row_docs(r),
                }))
            obs["rows"] = compact
            if len(filtered_rows) > 50:
                obs["omitted_row_count"] = len(filtered_rows) - 50
                obs["hint"] = "Use repeated_gold_winners, athlete_medal_counts, or narrower filters for remaining rows."
            shown_counts = athlete_counts
            if min_count <= 1 and len(athlete_counts) > 20:
                # Keep every athlete tied with the last one shown, so a leader tie is never cut.
                floor = athlete_counts[19]["count"]
                shown_counts = [a for a in athlete_counts if a["count"] >= floor]
            summary: dict[str, Any] = {"athlete_medal_counts": shown_counts}
            if len(shown_counts) < len(athlete_counts):
                summary["athlete_medal_counts_omitted"] = len(athlete_counts) - len(shown_counts)
                summary["athlete_medal_counts_note"] = ("Lower counts are omitted; use min_count or narrower "
                                                        "filters to list them.")
            if repeated_gold:
                summary["repeated_gold_winners"] = repeated_gold
                if not result.coverage.truncated:
                    summary["repeated_gold_winners_complete"] = True
                    summary["events_checked"] = result.coverage.matched
            missing_editions = sorted(
                int(g.item_id)
                for g in result.coverage.gaps
                if g.reason == "missing_edition" and str(g.item_id).isdigit()
            )
            if missing_editions:
                summary["missing_editions"] = missing_editions
                summary["missing_editions_note"] = "Requested edition(s) are not in the loaded corpus."
            vacancies = [
                {"event_id": v["event_id"], "color": v["color"], "slot": v["slot"], "doc_ids": _row_docs(v)}
                for v in result.summary.get("vacancies", ())
            ]
            if vacancies:
                summary["vacancies"] = vacancies
            if noc_filter:
                summary["filtered_noc"] = noc_filter
                summary["matched_after_noc_filter"] = len(filtered_rows)
            if result.summary.get("claim_event"):
                ce = result.summary["claim_event"]
                summary["claim_event"] = {"event_id": ce["id"], "claim_count": ce.get("claim_count", 0)}
            obs["summary"] = summary

        elif mode == "counts":
            obs["rows"] = [{"noc_code": r["noc_code"], "count": r["count"], "doc_ids": _row_docs(r)} for r in rows]
            ext = result.summary.get("extrema") or {}
            obs["summary"] = {
                "distinct_nations_count": len(rows),
                "distinct_nations": sorted(r["noc_code"] for r in rows),
                "awards_counted": result.summary.get("awards_counted", 0),
                "extrema": {
                    k: {
                        "value": v["value"],
                        "items": v["items"],
                        "doc_ids": sorted({ref["doc_id"] for ref in v.get("references", ()) if ref.get("doc_id")}),
                    } if v else None
                    for k, v in ext.items() if k in {"minimum", "maximum"}
                } | {"established": bool(ext.get("established"))},
            }

    elif tool_name == "athlete_results":
        color_filter = extra.get("color", "")
        filtered_rows = [r for r in rows if not color_filter or r.get("color") == color_filter]
        if extra.get("event_format_default"):
            obs["scope_note"] = ("Individual events only (the default for a career lookup); a second call with "
                                 "event_format='team' lists team and relay events when the question asks for them.")
        obs["rows"] = [
            {
                "year": r["year"],
                "season": r["season"],
                "sport": r["sport"],
                "event_label": r["event_label"],
                "event_format": r["event_format"],
                "color": r["color"],
                "nocs": sorted({rec.get("noc_code", "") for rec in r.get("recipients", ()) if rec.get("noc_code")}),
                # Same-name athletes are told apart by id (summary.people lists each id once).
                "person_ids": sorted({rec["person_id"] for rec in r.get("recipients", ()) if rec.get("person_id")}),
                "doc_ids": _row_docs(r),
            }
            for r in filtered_rows
        ]
        raw_people = list(result.summary.get("people", ()))
        people_summary = []
        for p in raw_people:
            pid = p["id"]
            p_rows = [
                r for r in filtered_rows
                if any(rec.get("person_id") == pid for rec in r.get("recipients", ()))
            ]
            if not p_rows and len(raw_people) == 1 and all(
                not any(rec.get("person_id") for rec in r.get("recipients", ())) for r in filtered_rows
            ):
                p_rows = filtered_rows
            total_counts = {c: sum(1 for r in p_rows if r.get("color") == c) for c in COLORS}
            individual_counts = {
                c: sum(1 for r in p_rows if r.get("color") == c and r.get("event_format") == "individual")
                for c in COLORS
            }
            team_counts = {
                c: sum(1 for r in p_rows if r.get("color") == c and r.get("event_format") == "team")
                for c in COLORS
            }
            people_summary.append({
                "id": pid,
                "name": p["name"],
                "counts": total_counts,
                "total_counts": total_counts,
                "individual_counts": individual_counts,
                "team_counts": team_counts,
                "total_rows": len(p_rows),
            })
        obs["summary"] = {
            "matched_events": result.summary.get("matched_events"),
            "people": people_summary,
        }

    elif tool_name == "films":
        is_related = bool(extra.get("related")) or "anchor_credits" in (result.summary or {})
        compact = []
        comparable_count = 0
        incomparable_titles: list[str] = []
        for r in rows:
            years = RELEASE_YEAR.findall(r.get("release_raw", ""))
            first_year = min(map(int, years)) if years else None
            credits_by_role: dict[str, list[str]] = defaultdict(list)
            for c in r.get("credits", ()):
                if c.get("state") == "reported" and c.get("name"):
                    if c["name"] not in credits_by_role[c["role"]]:
                        credits_by_role[c["role"]].append(c["name"])
            money_by_metric = {m["metric"]: m for m in r.get("money", ())}
            budget = money_by_metric.get("budget", {})
            gross = money_by_metric.get("gross", {})
            ratio_info = None
            if comparable_money(budget, gross):
                comparable_count += 1
                low = exact_amount(gross, "min") / exact_amount(budget, "max")
                high = exact_amount(gross, "max") / exact_amount(budget, "min")
                ratio_info = {
                    "ratio": round(float(low), 4) if low == high else [round(float(low), 4), round(float(high), 4)],
                    "exact_ratio": str(low) if low == high else [str(low), str(high)],
                    "currency": budget.get("currency") or budget.get("currency_mark") or "",
                }
            else:
                incomparable_titles.append(r["name"])
            film_entry: dict[str, Any] = _compact_dict({
                "id": r["id"],
                "doc_id": r["doc_id"],
                "name": r["name"],
                "runtime": r.get("runtime"),
                "release_raw": r.get("release_raw", ""),
                "first_release_year": first_year,
                "country": r.get("country", ""),
                "language": r.get("language", ""),
                "credits_by_role": dict(sorted(credits_by_role.items())),
                "money": [
                    _compact_dict({
                        "metric": m["metric"],
                        "amount_min": m.get("amount_min"),
                        "amount_max": m.get("amount_max"),
                        "currency": m.get("currency") or m.get("currency_mark") or "",
                        "qualifier": m.get("qualifier", ""),
                        "state": m.get("state", ""),
                    })
                    for m in r.get("money", ())
                ],
                "gross_to_budget_ratio": ratio_info,
                "doc_ids": _row_docs(r),
            })
            if is_related:
                film_entry["shared_credits"] = [
                    {
                        "person_name": sc["person_name"],
                        "anchor_role": sc["anchor_role"],
                        "related_role": sc["related_role"],
                        "doc_ids": _row_docs(sc),
                    }
                    for sc in r.get("shared_credits", ())
                ]
            compact.append(film_entry)
        obs["rows"] = compact
        summary = {"comparable_financial_films": comparable_count}
        if incomparable_titles:
            summary["incomparable_financial_films"] = incomparable_titles
        if is_related:
            summary["anchor_credits"] = [
                {
                    "person_name": ac.get("person_name") or ac.get("name"),
                    "role": ac.get("role"),
                    "doc_ids": _row_docs(ac),
                }
                for ac in result.summary.get("anchor_credits", ())
            ]
        obs["summary"] = summary

    elif tool_name == "office_succession":
        obs["rows"] = [
            _compact_dict({
                "hop": r["hop"] if r.get("hop", 1) > 1 else None,
                "slot": r.get("slot"),
                "doc_id": r["doc_id"],
                "holder": r["holder"],
                "office_id": r["office_id"],
                "office_name": r["office_name"],
                "start_raw": r["start_raw"],
                "end_raw": r["end_raw"],
                "start_date": r["start_date"],
                "end_date": r["end_date"],
                "start_precision": r["start_precision"],
                "end_precision": r["end_precision"],
                "predecessor_state": r.get("predecessor_state"),
                "predecessors": [
                    _compact_dict({"id": p["id"], "name": p["name"], "qualifier": p.get("qualifier")})
                    for p in r.get("predecessors", ())
                ],
                "predecessor_raw": r.get("predecessor_raw", ""),
                "successor_state": r.get("successor_state"),
                "successors": [
                    _compact_dict({"id": s["id"], "name": s["name"], "qualifier": s.get("qualifier")})
                    for s in r.get("successors", ())
                ],
                "successor_raw": r.get("successor_raw", ""),
                "doc_ids": _row_docs(r),
            })
            for r in rows
        ]
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            groups[(r["holder"]["id"], r["office_id"])].append(r)
        durations = []
        for terms in groups.values():
            intervals = sorted(
                (date.fromisoformat(t["start_date"]), date.fromisoformat(t["end_date"]))
                for t in terms
                if t.get("start_precision") == "day" and t.get("end_precision") == "day" and t.get("start_date") and t.get("end_date")
            )
            if intervals and all(a <= b for a, b in intervals):
                merged: list[tuple[date, date]] = []
                for a, b in intervals:
                    if merged and a <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
                    else:
                        merged.append((a, b))
                days = sum((b - a).days for a, b in merged)
                durations.append({
                    "holder": terms[0]["holder"]["name"],
                    "office": terms[0]["office_name"],
                    "days": days,
                    "years_approx": round(days / 365.2425, 4),
                    "complete": bool(terms[0]["office_id"]) and len(intervals) == len(terms),
                    "terms": [
                        {"from": str(a), "until": str(b), "days": (b - a).days, "years_approx": round((b - a).days / 365.2425, 4)}
                        for a, b in intervals
                    ],
                })
        obs["summary"] = {"service_durations": durations}

    elif tool_name == "get_claim_ledger":
        obs["rows"], obs["summary"] = _format_claim_ledger_body(rows, result.summary)

    elif tool_name == "hipporag_search":
        is_lexical = bool(extra.get("lexical_only")) or (
            "terms" in result.coverage.scope and "query" not in result.coverage.scope
        )
        if is_lexical:
            terms = extra.get("query_terms") or _extract_query_terms(str(result.coverage.scope.get("terms") or ""))
            obs["mode"] = "lexical_only"
            unshown_indices = [idx for idx, r in enumerate(rows) if r["passage_id"] not in shown_pids]
            budgeted_lex: dict[int, tuple[str, bool]] = {}
            if unshown_indices:
                lex_budget = 2_800 if compact_repeat else 4_500
                for idx, (_, excerpt, truncated) in zip(
                    unshown_indices,
                    share_passage_budget([rows[i] for i in unshown_indices], terms, total_budget=lex_budget),
                    strict=True,
                ):
                    budgeted_lex[idx] = (excerpt, truncated)
            compact = []
            for idx, r in enumerate(rows):
                entry = {
                    "passage_id": r["passage_id"],
                    "doc_id": r["doc_id"],
                    "title": r["title"],
                    "document_kind": r["document_kind"],
                    "section": r["section"],
                }
                if idx in budgeted_lex:
                    excerpt, truncated = budgeted_lex[idx]
                    entry["text"] = excerpt
                    if truncated:
                        entry["text_truncated"] = True
                else:
                    entry["already_shown"] = True
                compact.append(_compact_dict(entry))
            obs["rows"] = compact
        else:
            terms = extra.get("query_terms") or _extract_query_terms(str(result.coverage.scope.get("query") or ""))
            raw_lcl = result.summary.get("linked_claim_ledger")
            formatted_lcl: dict[str, Any] | None = None
            covered_claim_docs: set[str] = set()
            if isinstance(raw_lcl, dict):
                lcl_rows, lcl_summary = _format_claim_ledger_body(
                    raw_lcl.get("rows") or [],
                    raw_lcl.get("summary") or {},
                )
                formatted_lcl = {"rows": lcl_rows, "summary": lcl_summary}
                covered_claim_docs = {c["doc_id"] for c in lcl_rows if c.get("doc_id")}

            uncovered_indices = [
                idx for idx, r in enumerate(rows)
                if r["passage_id"] not in shown_pids
                and not (r.get("document_kind") == "source_record" and r.get("doc_id") in covered_claim_docs)
            ]
            budgeted_map: dict[int, tuple[str, bool]] = {}
            if uncovered_indices:
                uncovered_rows = [rows[idx] for idx in uncovered_indices]
                if compact_repeat:
                    passage_budget = 2_200 if formatted_lcl is not None else 2_800
                else:
                    passage_budget = 3_500 if formatted_lcl is not None else 4_500
                for idx, (_, excerpt, truncated) in zip(
                    uncovered_indices,
                    share_passage_budget(uncovered_rows, terms, total_budget=passage_budget),
                    strict=True,
                ):
                    budgeted_map[idx] = (excerpt, truncated)

            compact = []
            for idx, r in enumerate(rows):
                scores = r.get("scores") or {}
                entry: dict[str, Any] = {
                    "passage_id": r["passage_id"],
                    "doc_id": r["doc_id"],
                    "title": r["title"],
                    "document_kind": r["document_kind"],
                    "section": r["section"],
                }
                if "rerank" in scores:
                    entry["score"] = round(float(scores["rerank"]), 3)
                if idx in budgeted_map:
                    excerpt, truncated = budgeted_map[idx]
                    entry["text"] = excerpt
                    if truncated:
                        entry["text_truncated"] = True
                elif r["passage_id"] in shown_pids:
                    entry["already_shown"] = True
                else:
                    entry["covered_by_claim_ledger"] = True
                compact.append(_compact_dict(entry))
            obs["rows"] = compact
            obs_summary: dict[str, Any] = {
                "vector_seeds": result.summary.get("vector_seeds", 0),
                "lexical_seeds": result.summary.get("lexical_seeds", 0),
                "ppr_candidates": result.summary.get("ppr_candidates", 0),
            }
            bridge = [
                {k: item[k] for k in ("label", "entity_type") if k in item}
                for item in (result.summary.get("bridge_entities") or ())[:6]
                if isinstance(item, dict)
            ]
            if bridge:
                obs_summary["bridge_entities"] = bridge
            if result.summary.get("linked_film_credits"):
                obs_summary["linked_film_credits"] = result.summary["linked_film_credits"]
            if result.summary.get("linked_claim_events") and formatted_lcl is None:
                obs_summary["linked_claim_events"] = result.summary["linked_claim_events"]
            if formatted_lcl is not None:
                obs_summary["linked_claim_ledger"] = formatted_lcl
            if result.summary.get("low_confidence_hits"):
                obs_summary["low_confidence_hits"] = True
            obs["summary"] = obs_summary

    elif tool_name == "inspect_tables":
        obs["summary"] = result.summary
        if result.coverage.unit == "table":
            obs["rows"] = [
                {
                    "table_index": r["table_index"],
                    "heading": r["heading"],
                    "has_header": r["has_header"],
                    "headers": r["headers"],
                    "row_count": r["row_count"],
                    "status_marker_counts": r.get("status_marker_counts", {}),
                    "rows_overlapping_earlier_tables": r.get("rows_overlapping_earlier_tables", 0),
                    **{k: r[k] for k in ("rows_with_leading_integer", "leading_integer_range") if k in r},
                    "passage_ids": r["passage_ids"],
                    "sample_rows": r["sample_rows"],
                }
                for r in rows[:50]
            ]
        else:
            obs["rows"] = [
                _compact_dict({
                    "table_index": r["table_index"],
                    "heading": r["heading"],
                    "row_index": r["row_index"],
                    "fields": r["fields"] if r.get("fields") else r["cells"],
                    "status_markers": r["status_markers"],
                })
                for r in rows[:50]
            ]
            if len(rows) > 50:
                obs["omitted_row_count"] = len(rows) - 50
                # The tool returned these rows, so its own next_offset would skip them; continue here.
                start = result.coverage.scope.get("offset") if isinstance(result.coverage.scope, dict) else 0
                obs["continuation"] = {"offset": int(start or 0) + 50, "limit": 50,
                                       "note": "Call inspect_tables again with this offset and limit and the same "
                                               "filters for the rows not shown."}

    elif tool_name == "document_passages":
        offset = extra.get("offset", 0)
        limit = extra.get("limit", 20)
        sliced = rows[offset : offset + limit]
        has_tables = any(
            sum(1 for line in r["text"].splitlines() if "|" in line or "!!" in line) >= 2
            for r in rows
        )
        passages_out = []
        total_chars = 0
        for r in sliced:
            if r["passage_id"] in shown_pids:
                passages_out.append({
                    "passage_id": r["passage_id"],
                    "section": r["section"],
                    "already_shown": True,
                })
                continue
            text_val, truncated = _clip(r["text"], 4000)
            if total_chars + len(text_val) > 12_000 and passages_out:
                break
            total_chars += len(text_val)
            passages_out.append({
                "passage_id": r["passage_id"],
                "section": r["section"],
                "text": text_val,
                **({"text_truncated": True} if truncated else {}),
            })
        next_offset = offset + len(passages_out)
        obs["doc_id"] = rows[0]["doc_id"] if rows else ""
        obs["title"] = rows[0]["title"] if rows else ""
        obs["document_kind"] = rows[0]["document_kind"] if rows else ""
        obs["total_passages"] = len(rows)
        obs["returned_range"] = [offset, next_offset] if passages_out else [offset, offset]
        obs["next_offset"] = next_offset if next_offset < len(rows) else None
        obs["has_tables"] = has_tables
        obs["rows"] = passages_out

    return obs
