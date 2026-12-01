"""Unified OpenAI tool schemas, argument binding, dispatching, and compact observation formatting."""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Any

from .answer_views import RELEASE_YEAR, comparable_money, exact_amount
from .dataset import FILM_ROLES
from .evidence_tools import EvidenceTools
from .passages import MAX_CANDIDATES, VALID_DOCUMENT_KINDS
from .tool_results import ToolResult
from .tools import COLORS, EVENT_GROUPS, EventScope, PersonSelector, StructuredTools
from .values import normalized

_SCOPE_PROPERTIES: dict[str, Any] = {
    "year": {"type": "integer", "description": "Single edition year."},
    "year_from": {"type": "integer", "description": "Inclusive start year."},
    "year_to": {"type": "integer", "description": "Inclusive end year."},
    "years": {"type": "array", "items": {"type": "integer"}, "description": "Explicit edition years."},
    "season": {"type": "string", "enum": ["", "Summer", "Winter"], "description": "Olympic season."},
    "relative_edition": {"type": "string", "enum": ["", "next", "previous"], "description": "Adjacent edition; requires year and season."},
    "sport": {"type": "string", "description": "Canonical Olympic sport."},
    "discipline": {"type": "string", "description": "Sport discipline."},
    "gender": {"type": "string", "enum": ["", "men", "women", "mixed"], "description": "Event gender."},
    "event_format": {"type": "string", "enum": ["", "individual", "team"], "description": "Individual or team format."},
    "event_class": {"type": "string", "description": "Event class."},
    "event_name": {"type": "string", "description": "Normalized event name (e.g. '100 metres', 'keirin')."},
    "series_id": {"type": "string", "description": "Exact series ID."},
    "event_id": {"type": "string", "description": "Exact event ID."},
    "source_doc_id": {"type": "string", "description": "Source doc ID."},
    "synthetic": {"type": "boolean", "description": "Filter synthetic (LA 2028) vs real events."},
}
_SCOPE_KEYS = frozenset(_SCOPE_PROPERTIES)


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

TIGERGRAPH_TOOLS: list[dict[str, Any]] = [
    _tool_def(
        "events",
        "Look up or enumerate distinct Olympic events and their article metadata (venue, date, winning_value, competitors, nations, teams, claim_count).",
        {**_SCOPE_PROPERTIES},
    ),
    _tool_def(
        "event_counts",
        "Count distinct Olympic event articles grouped by a dimension (year, season, sport, discipline, gender, event_format, event_class, series_id), including min/max extrema.",
        {
            **_SCOPE_PROPERTIES,
            "by": {"type": "string", "enum": list(EVENT_GROUPS), "description": "Grouping dimension (default: 'year')."},
        },
    ),
    _tool_def(
        "medal_results",
        "Retrieve Olympic podium medal awards, recipients, and NOCs in an event scope. Also computes repeated gold winners and per-athlete medal counts.",
        {
            **_SCOPE_PROPERTIES,
            "color": {"type": "string", "enum": ["", *COLORS], "description": "Filter by medal color ('gold', 'silver', 'bronze')."},
            "noc": {"type": "string", "description": "Optional 3-letter NOC delegation post-filter (e.g. 'JPN', 'USA', 'NED')."},
            "min_count": {"type": "integer", "description": "Optional minimum distinct medal count threshold for athlete_medal_counts summary."},
        },
    ),
    _tool_def(
        "medal_counts",
        "Count distinct medal awards grouped by NOC delegation in an event scope, retaining all ties and distinct winning nations.",
        {
            **_SCOPE_PROPERTIES,
            "color": {"type": "string", "enum": ["", *COLORS], "description": "Filter by medal color ('gold', 'silver', 'bronze')."},
        },
    ),
    _tool_def(
        "series_trend",
        "Track a named event series' participation metric ('competitors', 'nations', or 'teams') across Olympic editions with min/max extrema.",
        {
            **_SCOPE_PROPERTIES,
            "metric": {"type": "string", "enum": ["competitors", "nations", "teams"], "description": "Participation metric to track."},
            "unit": {"type": "string", "description": "Optional unit filter (e.g. 'competitors', 'nation', 'team')."},
        },
        required=["metric"],
    ),
    _tool_def(
        "event_extrema",
        "Compare different events within a sport, discipline, or event_name on a metric ('competitors', 'nations', 'teams') and find min/max extrema with ties.",
        {
            **_SCOPE_PROPERTIES,
            "metric": {"type": "string", "enum": ["competitors", "nations", "teams"], "description": "Metric to compare across events."},
            "unit": {"type": "string", "description": "Optional unit filter."},
        },
        required=["metric"],
    ),
    _tool_def(
        "athlete_results",
        "Retrieve an athlete's Olympic medal career across events, optionally filtered by event scope or medal color.",
        {
            "person_name": {"type": "string", "description": "Athlete's full or partial name."},
            "person_id": {"type": "string", "description": "Exact graph person ID if known."},
            "color": {"type": "string", "enum": ["", *COLORS], "description": "Optional medal color post-filter."},
            **_SCOPE_PROPERTIES,
        },
    ),
    _tool_def(
        "films",
        "Look up films by title, film_id, or credited person/role. Returns runtime, release date, country, language, credits, budget/gross money, and exact gross/budget ratios.",
        {
            "title": {"type": "string", "description": "Film title."},
            "film_id": {"type": "string", "description": "Exact film document ID."},
            "person_name": {"type": "string", "description": "Credited person's name."},
            "person_id": {"type": "string", "description": "Exact graph person ID."},
            "role": {"type": "string", "enum": ["", *sorted(FILM_ROLES)], "description": "Optional credit role filter."},
        },
    ),
    _tool_def(
        "related_films",
        "Find films connected to an anchor film via shared credited people.",
        {
            "title": {"type": "string", "description": "Anchor film title."},
            "film_id": {"type": "string", "description": "Anchor film document ID."},
            "anchor_role": {"type": "string", "enum": ["", *sorted(FILM_ROLES)], "description": "Role in the anchor film."},
            "role": {"type": "string", "enum": ["", *sorted(FILM_ROLES)], "description": "Role in related films."},
        },
    ),
    _tool_def(
        "office_succession",
        "Look up political/public officeholder terms, predecessors, successors, and exact merged service durations.",
        {
            "holder_name": {"type": "string", "description": "Officeholder name."},
            "holder_id": {"type": "string", "description": "Exact graph person ID."},
            "office": {"type": "string", "description": "Office title (e.g. 'Governor of Missouri')."},
            "office_id": {"type": "string", "description": "Exact office ID if known."},
        },
    ),
    _tool_def(
        "get_claim_ledger",
        "Retrieve and bi-temporally resolve the Graphiti claim dossier for event_ids, person_ids, or doc_ids. Distinguishes authoritative, superseded, stale_repetition, provisional, non_establishing, and unconfirmed_or_unavailable claims.",
        {
            "event_ids": {"type": "array", "items": {"type": "string"}, "description": "Seed Event IDs."},
            "person_ids": {"type": "array", "items": {"type": "string"}, "description": "Seed Person IDs."},
            "doc_ids": {"type": "array", "items": {"type": "string"}, "description": "Seed Document IDs."},
            "topic": {"type": "string", "description": "Optional topic_key or substring filter."},
            "mode": {"type": "string", "enum": ["current", "known_by", "valid_at"], "description": "Bi-temporal resolution mode (default: 'current')."},
            "at": {"type": "string", "description": "Timezone-aware ISO-8601 cutoff timestamp for 'known_by' or 'valid_at'. Omit or leave empty for 'current'."},
            "expand_cluster": {"type": "boolean", "description": "Expand across linked cluster claims (default: true)."},
        },
    ),
    _tool_def(
        "claim_events",
        "Find Olympic events and people linked in TigerGraph to claims from specific source document IDs.",
        {
            "doc_ids": {"type": "array", "items": {"type": "string"}, "description": "1 to 64 source document IDs."},
        },
        required=["doc_ids"],
    ),
    _tool_def(
        "hipporag_search",
        "Hybrid TigerGraph HNSW vector + lexical-seeded HippoRAG 2 PPR + cross-encoder reranking. Best for 'why'/causal/narrative questions, indirect evidence, and discovering relevant doc_ids.",
        {
            "query": {"type": "string", "description": "Natural-language search query."},
            "doc_ids": {"type": "array", "items": {"type": "string"}, "description": "Optional document IDs to restrict search."},
            "document_kind": {"type": "string", "enum": ["", *_VALID_DOC_KINDS], "description": "Optional document_kind filter."},
            "limit": {"type": "integer", "description": "Max passages to return (1..32, default: 10)."},
            "vec_top_k": {"type": "integer", "description": "Vector seed count (1..64, default: 20)."},
            "lex_top_k": {"type": "integer", "description": "Lexical seed count (0..32, default: 12)."},
            "rerank": {"type": "boolean", "description": "Apply cross-encoder reranking (default: true)."},
        },
        required=["query"],
    ),
    _tool_def(
        "inspect_tables",
        "Parse, filter, deduplicate, and aggregate tables inside a TigerGraph document's passages. Use mode='overview' first if unsure which table_indices to inspect.",
        {
            "doc_id": {"type": "string", "description": "Document ID containing tables."},
            "mode": {"type": "string", "enum": ["auto", "overview", "rows"], "description": "Inspection mode (default: 'auto')."},
            "table_indices": {"type": "array", "items": {"type": "integer"}, "description": "0-based table indices to inspect."},
            "contains": {"type": "string", "description": "Keep rows containing this substring (case-insensitive)."},
            "exclude_contains": {"type": "string", "description": "Exclude rows containing this substring (e.g. 'DNS')."},
            "column_filters": {"type": "object", "additionalProperties": {"type": "string"}, "description": "Map of column name to required substring."},
            "numeric_column": {"type": "string", "description": "Column name to aggregate min/max/sum/count."},
            "deduplicate_by": {"type": "string", "description": "Column name to count distinct values."},
            "limit": {"type": "integer", "description": "Max rows to return (default: 100)."},
            "offset": {"type": "integer", "description": "Row offset for pagination (default: 0)."},
        },
        required=["doc_id"],
    ),
    _tool_def(
        "document_passages",
        "Read the original passages of a specific document from TigerGraph in source order, with pagination.",
        {
            "doc_id": {"type": "string", "description": "Document ID to read."},
            "offset": {"type": "integer", "description": "0-based starting passage index (default: 0)."},
            "limit": {"type": "integer", "description": "Max passages to return (1..40, default: 20)."},
        },
        required=["doc_id"],
    ),
    _tool_def(
        "search_passages",
        "Keyword FTS5 passage search backed by TigerGraph original passages. Useful for exact terms, names, or IDs.",
        {
            "terms": {"type": "string", "description": "1 to 32 search keywords."},
            "doc_ids": {"type": "array", "items": {"type": "string"}, "description": "Optional document IDs to restrict search."},
            "match": {"type": "string", "enum": ["all", "any"], "description": "Require all terms or any term (default: 'all')."},
            "limit": {"type": "integer", "description": "Max passages to return (1..32, default: 10)."},
            "rank": {"type": "string", "enum": ["bm25", "diverse"], "description": "Ranking mode (default: 'bm25')."},
            "document_kind": {"type": "string", "enum": ["", *_VALID_DOC_KINDS], "description": "Optional document_kind filter."},
        },
        required=["terms"],
    ),
    _tool_def(
        "passages_by_id",
        "Fetch specific passages from TigerGraph by their stable passage IDs.",
        {
            "passage_ids": {"type": "array", "items": {"type": "string"}, "description": "1 to 64 passage IDs."},
        },
        required=["passage_ids"],
    ),
]

SUBMIT_ANSWER_TOOL: dict[str, Any] = _tool_def(
    "submit_answer",
    "Submit the final grounded answer after verifying evidence from TigerGraph tools.",
    {
        "status": {
            "type": "string",
            "enum": ["answered", "partial", "not_in_corpus"],
            "description": "'answered' if every requested fact is established; 'partial' if some parts are established and others are missing/unconfirmed; 'not_in_corpus' if none are established.",
        },
        "answer": {
            "description": "The complete, concise answer as a string, number, boolean, array, or object. For not_in_corpus, provide a brief non-null explanation string.",
        },
        "explanation": {
            "type": "string",
            "description": "Short grounded account of how TigerGraph evidence supports the answer (or why it is partial/not_in_corpus).",
        },
        "citations": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Exact doc_id strings from TigerGraph tool outputs that directly support the answer (or explicitly state a fact is unavailable/unconfirmed). Use [] when no corpus document mentions the requested fact — never cite a doc merely because you checked it and found it absent.",
        },
        "evidence_claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string"},
                    "supported": {"type": "boolean"},
                    "doc_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["fact", "supported", "doc_ids"],
                "additionalProperties": False,
            },
            "description": "Optional per-fact grounding breakdown.",
        },
    },
    required=["status", "answer", "explanation", "citations"],
)

ALL_TOOLS: list[dict[str, Any]] = [*TIGERGRAPH_TOOLS, SUBMIT_ANSWER_TOOL]
TIGERGRAPH_TOOL_NAMES: frozenset[str] = frozenset(t["function"]["name"] for t in TIGERGRAPH_TOOLS)
_TOOL_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    t["function"]["name"]: frozenset(t["function"]["parameters"]["properties"])
    for t in TIGERGRAPH_TOOLS
}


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


def canonical_tool_call(name: str, raw_args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate tool arguments and separate cacheable TG params from presentation/post-filters."""
    if name not in _TOOL_ALLOWED_KEYS:
        raise ValueError(f"Unknown tool: {name!r}.")
    if not isinstance(raw_args, dict):
        raise ValueError(f"Arguments for {name} must be a JSON object.")
    _reject_unknown_keys(name, raw_args)

    tg_args: dict[str, Any] = {}
    extra: dict[str, Any] = {}

    if name in {"events", "event_counts", "medal_results", "medal_counts", "series_trend", "event_extrema"}:
        scope = _build_scope(raw_args)
        tg_args["scope"] = scope
        if name == "event_counts":
            by = raw_args.get("by", "year")
            if by not in EVENT_GROUPS:
                raise ValueError(f"by must be one of {EVENT_GROUPS}.")
            tg_args["by"] = by
        elif name == "medal_results":
            tg_args["color"] = _check_color(raw_args.get("color", ""))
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
        elif name == "medal_counts":
            tg_args["color"] = _check_color(raw_args.get("color", ""))
        elif name in {"series_trend", "event_extrema"}:
            metric = raw_args.get("metric")
            if not isinstance(metric, str) or not metric.strip():
                raise ValueError(f"{name} requires metric ('competitors', 'nations', or 'teams').")
            tg_args["metric"] = metric
            unit = raw_args.get("unit", "")
            if unit is not None and not isinstance(unit, str):
                raise ValueError("unit must be a string.")
            tg_args["unit"] = unit or ""
    elif name == "athlete_results":
        tg_args["person"] = _build_person(raw_args, name_key="person_name", id_key="person_id", required=True)
        tg_args["scope"] = _build_scope(raw_args)
        color = _check_color(raw_args.get("color", ""))
        if color:
            extra["color"] = color
    elif name == "films":
        person = _build_person(raw_args, name_key="person_name", id_key="person_id", required=False)
        tg_args = {
            "film_id": raw_args.get("film_id") or "",
            "title": raw_args.get("title") or "",
            "person": person,
            "role": raw_args.get("role") or "",
        }
    elif name == "related_films":
        tg_args = {
            "film_id": raw_args.get("film_id") or "",
            "title": raw_args.get("title") or "",
            "anchor_role": raw_args.get("anchor_role") or "",
            "role": raw_args.get("role") or "",
        }
    elif name == "office_succession":
        holder = _build_person(raw_args, name_key="holder_name", id_key="holder_id", required=False)
        tg_args = {
            "holder": holder,
            "office": raw_args.get("office") or "",
            "office_id": raw_args.get("office_id") or "",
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
    elif name == "claim_events":
        tg_args = {"doc_ids": _check_str_list(raw_args.get("doc_ids"), "doc_ids")}
    elif name == "hipporag_search":
        query = raw_args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("hipporag_search requires a nonempty query string.")
        limit = raw_args.get("limit", 10)
        if type(limit) is not int or not 1 <= limit <= 32:
            raise ValueError("limit must be an integer from 1 to 32.")
        tg_args = {
            "query": query,
            "doc_ids": _check_str_list(raw_args.get("doc_ids"), "doc_ids"),
            "document_kind": raw_args.get("document_kind") or "",
            "limit": limit,
            "vec_top_k": raw_args.get("vec_top_k", 20),
            "lex_top_k": raw_args.get("lex_top_k", 12),
            "rerank": raw_args.get("rerank", True),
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
    elif name == "search_passages":
        terms = raw_args.get("terms")
        if not isinstance(terms, str) or not terms.strip():
            raise ValueError("search_passages requires nonempty terms.")
        limit = raw_args.get("limit", 10)
        if type(limit) is not int or not 1 <= limit <= MAX_CANDIDATES:
            raise ValueError(f"limit must be an integer from 1 to {MAX_CANDIDATES}.")
        tg_args = {
            "terms": terms,
            "doc_ids": tuple(_check_str_list(raw_args.get("doc_ids"), "doc_ids")),
            "match": raw_args.get("match") or "all",
            "limit": limit,
            "rank": raw_args.get("rank") or "bm25",
            "document_kind": raw_args.get("document_kind") or "",
        }
    elif name == "passages_by_id":
        tg_args = {"passage_ids": _check_str_list(raw_args.get("passage_ids"), "passage_ids")}

    return tg_args, extra


def dispatch_tool(
    name: str,
    raw_args: dict[str, Any],
    structured: StructuredTools,
    evidence: EvidenceTools,
) -> tuple[ToolResult, dict[str, Any]]:
    """Validate and execute one TigerGraph tool call, returning (ToolResult, extra_filters)."""
    tg_args, extra = canonical_tool_call(name, raw_args)
    if hasattr(evidence, name) and name in {
        "get_claim_ledger",
        "claim_events",
        "hipporag_search",
        "inspect_tables",
        "document_passages",
        "search_passages",
        "passages_by_id",
    }:
        result = getattr(evidence, name)(**tg_args)
    elif hasattr(structured, name):
        result = getattr(structured, name)(**tg_args)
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
    for key in ("vacancies", "anchor_credits", "documents", "events"):
        for item in summary.get(key) or ():
            if isinstance(item, dict):
                if isinstance(item.get("id"), str) and key == "documents":
                    docs.add(item["id"])
                _collect_refs(item, docs)
    for verdict in summary.get("verdicts") or ():
        if isinstance(verdict, dict):
            for sd in verdict.get("supporting_doc_ids") or ():
                if isinstance(sd, str) and sd:
                    docs.add(sd)
    if isinstance(summary.get("claim_event"), dict):
        _collect_refs(summary["claim_event"], docs)
    return docs


def _row_docs(row: dict[str, Any]) -> list[str]:
    docs: set[str] = set()
    _collect_refs(row, docs)
    return sorted(docs)


def _clip(text: str, limit: int = 2500) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[:limit] + "...[truncated]", True


def _format_coverage(result: ToolResult) -> dict[str, Any]:
    cov = result.coverage
    return {
        "unit": cov.unit,
        "matched": cov.matched,
        "scanned": cov.scanned,
        "returned": cov.returned,
        "truncated": cov.truncated,
        "gaps": [
            {
                "item_id": g.item_id,
                "field": g.field,
                "reason": g.reason,
                "doc_ids": sorted({r["doc_id"] for r in g.references if r.get("doc_id")}),
            }
            for g in cov.gaps
        ],
    }


def format_tool_observation(
    tool_name: str,
    result: ToolResult,
    *,
    extra_filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a ToolResult into a compact, grounded observation JSON dict for the LLM."""
    extra = extra_filters or {}
    obs: dict[str, Any] = {"tool": tool_name, "coverage": _format_coverage(result)}
    rows = result.rows

    if tool_name == "events":
        compact = []
        for r in rows[:60]:
            rec = r["records"][0]
            compact.append({
                "id": r["id"],
                "series_id": r["series_id"],
                "year": r["year"],
                "season": r["season"],
                "sport": r["sport"],
                "discipline": r["discipline"],
                "gender": r["gender"],
                "event_format": r["event_format"],
                "event_name": r["event_name"],
                "label": rec["source_label"],
                "venue": rec.get("venue", ""),
                "date_raw": rec.get("date_raw", ""),
                "winning_value": rec.get("winning_value", ""),
                "competitors": rec.get("competitors"),
                "competitors_unit": rec.get("competitors_unit", ""),
                "nations": rec.get("nations"),
                "teams": rec.get("teams"),
                "claim_count": r.get("claim_count", 0),
                "doc_ids": _row_docs(r),
            })
        obs["rows"] = compact
        if len(rows) > 60:
            obs["omitted_row_count"] = len(rows) - 60

    elif tool_name == "event_counts":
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

    elif tool_name == "medal_results":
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
        for r in filtered_rows[:60]:
            recipients = list(dict.fromkeys(
                rec["name"] for c in r.get("claims", ()) for rec in c.get("recipients", ())
            ))
            compact.append({
                "year": r["year"],
                "event": r["event_label"],
                "color": r["color"],
                "noc": r.get("noc_code"),
                "award_kind": r.get("award_kind"),
                "state": r.get("state"),
                "recipients": recipients,
                "doc_ids": _row_docs(r),
            })
        obs["rows"] = compact
        if len(filtered_rows) > 60:
            obs["omitted_row_count"] = len(filtered_rows) - 60
            obs["hint"] = "Use repeated_gold_winners, athlete_medal_counts, or narrower filters (year/gender/event_name/color/noc) for remaining rows."
        summary: dict[str, Any] = {
            "repeated_gold_winners": repeated_gold,
            "athlete_medal_counts": athlete_counts[:30],
            "vacancies": [
                {"event_id": v["event_id"], "color": v["color"], "slot": v["slot"], "doc_ids": _row_docs(v)}
                for v in result.summary.get("vacancies", ())
            ],
        }
        if noc_filter:
            summary["filtered_noc"] = noc_filter
            summary["matched_after_noc_filter"] = len(filtered_rows)
        if result.summary.get("claim_event"):
            ce = result.summary["claim_event"]
            summary["claim_event"] = {"event_id": ce["id"], "claim_count": ce.get("claim_count", 0)}
        obs["summary"] = summary

    elif tool_name == "medal_counts":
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

    elif tool_name == "series_trend":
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

    elif tool_name == "event_extrema":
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
        sorted_rows = sorted(rows, key=lambda r: (r["value"] is None, r["value"] or 0, r["year"], r["event_label"]))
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
        obs["summary"] = {
            "extrema": ext_out,
            "reported": result.summary.get("reported", 0),
            "omitted": result.summary.get("omitted", 0),
        }

    elif tool_name == "athlete_results":
        color_filter = extra.get("color", "")
        filtered_rows = [r for r in rows if not color_filter or r.get("color") == color_filter]
        obs["rows"] = [
            {
                "year": r["year"],
                "season": r["season"],
                "sport": r["sport"],
                "event_label": r["event_label"],
                "event_format": r["event_format"],
                "color": r["color"],
                "nocs": sorted({rec.get("noc_code", "") for rec in r.get("recipients", ()) if rec.get("noc_code")}),
                "doc_ids": _row_docs(r),
            }
            for r in filtered_rows
        ]
        obs["summary"] = {
            "matched_events": result.summary.get("matched_events"),
            "people": [
                {"id": p["id"], "name": p["name"], "counts": p["counts"]}
                for p in result.summary.get("people", ())
            ],
        }

    elif tool_name in {"films", "related_films"}:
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
            film_entry: dict[str, Any] = {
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
                    {
                        "metric": m["metric"],
                        "amount_min": m.get("amount_min"),
                        "amount_max": m.get("amount_max"),
                        "currency": m.get("currency") or m.get("currency_mark") or "",
                        "qualifier": m.get("qualifier", ""),
                        "state": m.get("state", ""),
                    }
                    for m in r.get("money", ())
                ],
                "gross_to_budget_ratio": ratio_info,
                "doc_ids": _row_docs(r),
            }
            if tool_name == "related_films":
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
        summary = {
            "comparable_financial_films": comparable_count,
            "incomparable_financial_films": incomparable_titles,
        }
        if tool_name == "related_films":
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
            {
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
                    {"id": p["id"], "name": p["name"], "qualifier": p.get("qualifier")}
                    for p in r.get("predecessors", ())
                ],
                "predecessor_raw": r.get("predecessor_raw", ""),
                "successor_state": r.get("successor_state"),
                "successors": [
                    {"id": s["id"], "name": s["name"], "qualifier": s.get("qualifier")}
                    for s in r.get("successors", ())
                ],
                "successor_raw": r.get("successor_raw", ""),
                "doc_ids": _row_docs(r),
            }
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
        sorted_claims = sorted(rows, key=lambda c: (c.get("published_epoch", 0), c.get("doc_id", ""), c.get("claim_id", "")))
        obs["rows"] = [
            {
                "claim_id": c["claim_id"],
                "doc_id": c["doc_id"],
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
                "exact_quote": c.get("exact_quote", ""),
                "links": c.get("links", []),
            }
            for c in sorted_claims
        ]
        obs["summary"] = {
            "mode": result.summary.get("mode"),
            "at": result.summary.get("at"),
            "verdicts": result.summary.get("verdicts", []),
            "events": [
                {
                    "id": e["id"],
                    "year": e["year"],
                    "sport": e["sport"],
                    "label": e["records"][0]["source_label"],
                    "doc_ids": _row_docs(e),
                }
                for e in result.summary.get("events", ())
            ],
            "people": [{"id": p["id"], "name": p["name"]} for p in result.summary.get("people", ())],
            "documents": [{"id": d["id"], "title": d.get("title", ""), "kind": d.get("kind", "")} for d in result.summary.get("documents", ())],
        }

    elif tool_name == "claim_events":
        obs["rows"] = [
            {
                "id": r["id"],
                "year": r["year"],
                "sport": r["sport"],
                "label": r["records"][0]["source_label"],
                "person_ids": r.get("person_ids", []),
                "source_doc_ids": r.get("source_doc_ids", []),
                "doc_ids": _row_docs(r),
            }
            for r in rows
        ]
        obs["summary"] = {"people": [{"id": p["id"], "name": p["name"]} for p in result.summary.get("people", ())]}

    elif tool_name == "hipporag_search":
        compact = []
        total_chars = 0
        for r in rows:
            clipped, truncated = _clip(r["text"], 1200)
            if total_chars + len(clipped) > 10_000 and compact:
                break
            total_chars += len(clipped)
            compact.append({
                "passage_id": r["passage_id"],
                "doc_id": r["doc_id"],
                "title": r["title"],
                "document_kind": r["document_kind"],
                "section": r["section"],
                "scores": r["scores"],
                "retrieval_sources": r["retrieval_sources"],
                "text": clipped,
                **({"text_truncated": True} if truncated else {}),
            })
        obs["rows"] = compact
        if len(rows) > len(compact):
            obs["omitted_row_count"] = len(rows) - len(compact)
        obs["summary"] = {
            "vector_seeds": result.summary.get("vector_seeds", 0),
            "lexical_seeds": result.summary.get("lexical_seeds", 0),
            "ppr_candidates": result.summary.get("ppr_candidates", 0),
            "bridge_entities": result.summary.get("bridge_entities", ())[:10],
        }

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
                    "passage_ids": r["passage_ids"],
                    "sample_rows": r["sample_rows"],
                }
                for r in rows[:50]
            ]
        else:
            obs["rows"] = [
                {
                    "table_index": r["table_index"],
                    "heading": r["heading"],
                    "row_index": r["row_index"],
                    "fields": r["fields"] if r.get("fields") else r["cells"],
                    "status_markers": r["status_markers"],
                    "doc_id": r["references"][0]["doc_id"],
                }
                for r in rows[:50]
            ]
            if len(rows) > 50:
                obs["omitted_row_count"] = len(rows) - 50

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
            text_val, truncated = _clip(r["text"], 4000)
            if total_chars + len(text_val) > 20_000 and passages_out:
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

    elif tool_name == "search_passages":
        compact = []
        total_chars = 0
        for r in rows:
            clipped, truncated = _clip(r["text"], 1200)
            if total_chars + len(clipped) > 10_000 and compact:
                break
            total_chars += len(clipped)
            compact.append({
                "passage_id": r["passage_id"],
                "doc_id": r["doc_id"],
                "title": r["title"],
                "document_kind": r["document_kind"],
                "section": r["section"],
                "text": clipped,
                **({"text_truncated": True} if truncated else {}),
            })
        obs["rows"] = compact
        if len(rows) > len(compact):
            obs["omitted_row_count"] = len(rows) - len(compact)

    elif tool_name == "passages_by_id":
        compact = []
        for r in rows:
            clipped, truncated = _clip(r["text"])
            compact.append({
                "passage_id": r["passage_id"],
                "doc_id": r["doc_id"],
                "title": r["title"],
                "document_kind": r["document_kind"],
                "section": r["section"],
                "text": clipped,
                **({"text_truncated": True} if truncated else {}),
            })
        obs["rows"] = compact

    return obs
