"""Unified OpenAI tool schemas, argument binding, dispatching, and compact observation formatting."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import date
from typing import Any

from .answer_views import RELEASE_YEAR, comparable_money, exact_amount
from .dataset import FILM_ROLES
from .evidence_tools import _QUERY_STOPWORDS, EvidenceTools
from .passages import MAX_CANDIDATES, TERM, VALID_DOCUMENT_KINDS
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

TIGERGRAPH_TOOLS: list[dict[str, Any]] = [
    _tool_def(
        "events",
        "List Olympic events and metadata.",
        {**_EDITION_SCOPE, **_EVENT_FILTER_SCOPE, **_ID_SCOPE},
    ),
    _tool_def(
        "event_counts",
        "Count Olympic events grouped by dimension with extrema.",
        {
            **_EDITION_BASE,
            **_EVENT_FILTER_SCOPE,
            "synthetic": _ID_SCOPE["synthetic"],
            "by": {"type": "string", "enum": list(EVENT_GROUPS)},
        },
    ),
    _tool_def(
        "medal_results",
        "Retrieve podium medals, NOCs, repeated gold winners, and athlete counts.",
        {
            **_EDITION_SCOPE,
            **_EVENT_FILTER_SCOPE,
            "series_id": _ID_SCOPE["series_id"],
            "event_id": _ID_SCOPE["event_id"],
            "synthetic": _ID_SCOPE["synthetic"],
            "color": {"type": "string", "enum": [*COLORS]},
            "noc": {"type": "string", "description": "3-letter NOC post-filter."},
            "min_count": {"type": "integer", "description": "Min count for athlete_medal_counts."},
        },
    ),
    _tool_def(
        "medal_counts",
        "Count medals by NOC with ties and distinct winning nations.",
        {
            **_EDITION_BASE,
            **_EVENT_FILTER_SCOPE,
            "synthetic": _ID_SCOPE["synthetic"],
            "color": {"type": "string", "enum": [*COLORS]},
        },
    ),
    _tool_def(
        "series_trend",
        "Track an event series participation metric across editions.",
        {
            **_EDITION_BASE,
            **_EVENT_FILTER_SCOPE,
            "series_id": _ID_SCOPE["series_id"],
            "synthetic": _ID_SCOPE["synthetic"],
            "metric": {"type": "string", "enum": ["competitors", "nations", "teams"]},
            "unit": {"type": "string"},
        },
        required=["metric"],
    ),
    _tool_def(
        "event_extrema",
        "Compare events on a participation metric.",
        {
            **_EDITION_BASE,
            **_EVENT_FILTER_SCOPE,
            "series_id": _ID_SCOPE["series_id"],
            "synthetic": _ID_SCOPE["synthetic"],
            "metric": {"type": "string", "enum": ["competitors", "nations", "teams"]},
            "unit": {"type": "string"},
        },
        required=["metric"],
    ),
    _tool_def(
        "athlete_results",
        "Retrieve an athlete's Olympic medal career.",
        {
            "person_name": {"type": "string"},
            "person_id": {"type": "string"},
            "color": {"type": "string", "enum": [*COLORS]},
            **_EDITION_BASE,
            **_EVENT_FILTER_SCOPE,
            "synthetic": _ID_SCOPE["synthetic"],
        },
    ),
    _tool_def(
        "films",
        "Look up films, credits, budgets, grosses, and ratios.",
        {
            "title": {"type": "string"},
            "film_id": {"type": "string"},
            "person_name": {"type": "string"},
            "person_id": {"type": "string"},
            "role": {"type": "string", "enum": sorted(FILM_ROLES)},
        },
    ),
    _tool_def(
        "related_films",
        "Find films connected to an anchor film via shared credits.",
        {
            "title": {"type": "string"},
            "film_id": {"type": "string"},
            "anchor_role": {"type": "string", "enum": sorted(FILM_ROLES)},
            "role": {"type": "string", "enum": sorted(FILM_ROLES)},
        },
    ),
    _tool_def(
        "office_succession",
        "Look up officeholder terms, predecessors, successors, and service durations.",
        {
            "holder_name": {"type": "string"},
            "holder_id": {"type": "string"},
            "office": {"type": "string"},
            "office_id": {"type": "string"},
        },
    ),
    _tool_def(
        "get_claim_ledger",
        "Retrieve and bi-temporally resolve Graphiti claims.",
        {
            "event_ids": {"type": "array", "items": {"type": "string"}},
            "person_ids": {"type": "array", "items": {"type": "string"}},
            "doc_ids": {"type": "array", "items": {"type": "string"}},
            "topic": {"type": "string"},
            "mode": {"type": "string", "enum": ["current", "known_by", "valid_at"]},
            "at": {"type": "string", "description": "ISO-8601 cutoff for known_by/valid_at."},
            "expand_cluster": {"type": "boolean"},
        },
    ),
    _tool_def(
        "hipporag_search",
        "Hybrid HNSW vector, lexical PPR, and reranked passage search.",
        {
            "query": {"type": "string"},
            "doc_ids": {"type": "array", "items": {"type": "string"}},
            "document_kind": {"type": "string", "enum": _VALID_DOC_KINDS},
            "limit": {"type": "integer", "description": "1..32 (default 10)."},
            "vec_top_k": {"type": "integer"},
            "lex_top_k": {"type": "integer"},
            "rerank": {"type": "boolean"},
        },
        required=["query"],
    ),
    _tool_def(
        "inspect_tables",
        "Parse, filter, deduplicate, and aggregate tables inside a document. Use mode='overview' first if table_indices are unknown; for filtering or counting, pass contains/exclude_contains/column_filters/deduplicate_by/numeric_column directly.",
        {
            "doc_id": {"type": "string"},
            "mode": {"type": "string", "enum": ["auto", "overview", "rows"], "description": "Use overview first if indices unknown."},
            "table_indices": {"type": "array", "items": {"type": "integer"}},
            "contains": {"type": "string", "description": "Keep rows matching substring."},
            "exclude_contains": {"type": "string", "description": "Exclude rows containing this substring (e.g. 'DNS')."},
            "column_filters": {"type": "object", "additionalProperties": {"type": "string"}, "description": "Column-to-substring filters."},
            "numeric_column": {"type": "string", "description": "Column for min/max/sum/count."},
            "deduplicate_by": {"type": "string", "description": "Column to count distinct values."},
            "limit": {"type": "integer"},
            "offset": {"type": "integer"},
        },
        required=["doc_id"],
    ),
    _tool_def(
        "document_passages",
        "Read a document's passages in source order.",
        {
            "doc_id": {"type": "string"},
            "offset": {"type": "integer"},
            "limit": {"type": "integer", "description": "1..40 (default 20)."},
        },
        required=["doc_id"],
    ),
    _tool_def(
        "search_passages",
        "Keyword FTS5 search over TigerGraph passages.",
        {
            "terms": {"type": "string"},
            "doc_ids": {"type": "array", "items": {"type": "string"}},
            "match": {"type": "string", "enum": ["all", "any"]},
            "limit": {"type": "integer", "description": "1..32 (default 10)."},
            "rank": {"type": "string", "enum": ["bm25", "diverse"]},
            "document_kind": {"type": "string", "enum": _VALID_DOC_KINDS},
        },
        required=["terms"],
    ),
]

SUBMIT_ANSWER_TOOL: dict[str, Any] = _tool_def(
    "submit_answer",
    "Submit the final grounded answer.",
    {
        "status": {"type": "string", "enum": ["answered", "partial", "not_in_corpus"]},
        "answer": {"description": "Concise answer (string, number, boolean, array, or object)."},
        "explanation": {"type": "string", "description": "Short grounded explanation."},
        "citations": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Exact supporting doc_ids from tool outputs ([] if absent).",
        },
        "requested_items": {
            "type": "array",
            "description": "Distinct fact/list/verdict items explicitly asked by the question (never unasked background context).",
            "items": {
                "type": "object",
                "properties": {
                    "item": {"type": "string"},
                    "kind": {"type": "string", "enum": ["fact", "verdict"]},
                    "established": {"type": "boolean"},
                    "doc_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["item", "kind", "established", "doc_ids"],
                "additionalProperties": False,
            },
        },
    },
    required=["status", "answer", "explanation", "citations", "requested_items"],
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
        extra["query_terms"] = _extract_query_terms(query)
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
        extra["query_terms"] = _extract_query_terms(terms)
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

    first_hit: int | None = None
    for tok in distinctive:
        idx = folded.find(tok)
        if idx != -1 and (first_hit is None or idx < first_hit):
            first_hit = idx

    if first_hit is not None:
        start = max(0, min(first_hit - limit // 4, len(text) - limit))
    else:
        start = 0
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
                "state": r.get("state"),
                "recipients": recipients,
                "doc_ids": _row_docs(r),
            }))
        obs["rows"] = compact
        if len(filtered_rows) > 50:
            obs["omitted_row_count"] = len(filtered_rows) - 50
            obs["hint"] = "Use repeated_gold_winners, athlete_medal_counts, or narrower filters for remaining rows."
        summary: dict[str, Any] = {
            "athlete_medal_counts": athlete_counts[:30],
        }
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
        reported_count = result.summary.get("reported", 0)
        omitted_count = result.summary.get("omitted", 0)
        obs["summary"] = {
            "extrema": ext_out,
            "reported": reported_count,
            "omitted": omitted_count,
            "reported_events": reported_count,
            "unreported_infobox_events": omitted_count,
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
        summary = {"comparable_financial_films": comparable_count}
        if incomparable_titles:
            summary["incomparable_financial_films"] = incomparable_titles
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
            _compact_dict({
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
        sorted_claims = sorted(rows, key=lambda c: (c.get("published_epoch", 0), c.get("doc_id", ""), c.get("claim_id", "")))
        obs["rows"] = [
            _compact_dict({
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
            })
            for c in sorted_claims
        ]
        events_out = []
        for e in result.summary.get("events", ()):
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
        obs["summary"] = {
            "resolution_notes": list(result.summary.get("resolution_notes") or ()),
            "mode": result.summary.get("mode"),
            "at": result.summary.get("at"),
            "verdicts": result.summary.get("verdicts", []),
            "events": events_out,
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
        terms = extra.get("query_terms") or _extract_query_terms(str(result.coverage.scope.get("query") or ""))
        compact = []
        for r, excerpt, truncated in share_passage_budget(rows, terms, total_budget=7_500):
            scores = {k: v for k, v in r["scores"].items() if v}
            compact.append(_compact_dict({
                "passage_id": r["passage_id"],
                "doc_id": r["doc_id"],
                "title": r["title"],
                "document_kind": r["document_kind"],
                "section": r["section"],
                "scores": scores,
                "retrieval_sources": r["retrieval_sources"],
                "text": excerpt,
                **({"text_truncated": True} if truncated else {}),
            }))
        obs["rows"] = compact
        obs_summary: dict[str, Any] = {
            "vector_seeds": result.summary.get("vector_seeds", 0),
            "lexical_seeds": result.summary.get("lexical_seeds", 0),
            "ppr_candidates": result.summary.get("ppr_candidates", 0),
            "bridge_entities": result.summary.get("bridge_entities", ())[:10],
        }
        if result.summary.get("linked_film_credits"):
            obs_summary["linked_film_credits"] = result.summary["linked_film_credits"]
        if result.summary.get("linked_claim_events"):
            obs_summary["linked_claim_events"] = result.summary["linked_claim_events"]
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
        terms = extra.get("query_terms") or _extract_query_terms(str(result.coverage.scope.get("terms") or ""))
        compact = []
        for r, excerpt, truncated in share_passage_budget(rows, terms, total_budget=7_000):
            compact.append(_compact_dict({
                "passage_id": r["passage_id"],
                "doc_id": r["doc_id"],
                "title": r["title"],
                "document_kind": r["document_kind"],
                "section": r["section"],
                "text": excerpt,
                **({"text_truncated": True} if truncated else {}),
            }))
        obs["rows"] = compact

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
