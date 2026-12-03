"""Structured graph results, evidence spans, and pagination."""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from typing import NotRequired, TypedDict

from pyTigerGraph import TigerGraphConnection

from .graph import GraphError, installed_result
from .trace import TraceRecorder

DEFAULT_PAGE_SIZE = 64
MAX_PAGE_SIZE = 128
# A full scan of more than this many rows switches to larger pages (and an optional page bound) so a
# big enumeration or count does not need dozens of default-size pages and exhaust the graph budget.
LARGE_SCAN_THRESHOLD = 1024


class SourceRef(TypedDict):
    doc_id: str
    field_id: NotRequired[str]
    field_key: NotRequired[str]
    passage_id: NotRequired[str]
    start_offset: NotRequired[int]
    end_offset: NotRequired[int]
    text: NotRequired[str]


@dataclass(frozen=True)
class Gap:
    item_id: str
    field: str
    reason: str
    references: list[SourceRef] = field(default_factory=list)


@dataclass(frozen=True)
class Coverage:
    scope: dict
    unit: str
    matched: int
    scanned: int
    returned: int
    basis: str
    gaps: tuple[Gap, ...] = ()
    truncated: bool = False
    next_offset: int | None = None


@dataclass(frozen=True)
class ToolResult:
    rows: list[dict]
    coverage: Coverage
    summary: dict = field(default_factory=dict)

    def to_answer(self) -> dict:
        return asdict(self)


def source_references(references: Iterable[SourceRef]) -> list[SourceRef]:
    unique = {}
    for ref in references:
        key = (ref["doc_id"], ref.get("start_offset", -1), ref.get("end_offset", -1),
               ref.get("field_id", ""), ref.get("passage_id", ""))
        unique[key] = ref
    return [unique[key] for key in sorted(unique)]


def row_references(rows: Iterable[dict]) -> list[SourceRef]:
    return source_references(ref for row in rows for ref in row["references"])


def gap_order(gaps: Iterable[Gap]) -> tuple[Gap, ...]:
    return tuple(sorted(gaps, key=lambda gap: (gap.item_id, gap.field, gap.reason,
                                               [(ref["doc_id"], ref.get("start_offset", -1))
                                                for ref in gap.references])))


def field_references(rows: Iterable[dict], *field_keys: str) -> list[SourceRef]:
    return source_references(
        {"doc_id": row["doc_id"], "field_id": row["field_id"] if "field_id" in row else row["id"],
         "field_key": row["field_key"], "start_offset": row["start_offset"], "end_offset": row["end_offset"],
         "text": row["text"] if "text" in row else row["raw_value"]}
        for row in rows if not field_keys or row["field_key"] in field_keys
    )


def rows_by(rows: Iterable[dict], key: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def vertices(payload: dict, key: str) -> list[dict]:
    """Decode TigerGraph vertex projections, including vertex accumulators."""
    rows = payload.get(key)
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("v_id"), str)
        or not isinstance(row.get("attributes"), dict) for row in rows
    ):
        raise GraphError(f"TigerGraph returned an invalid {key} vertex list.")
    return [
        {**{name.rsplit(".", 1)[-1].lstrip("@"): value for name, value in row["attributes"].items()
            if not name.startswith("@")},
         "id": row["v_id"]}
        for row in rows
    ]


def pages(conn: TigerGraphConnection, trace: TraceRecorder, query: str, params: dict,
          *, page_size: int, offset: int | None = None, adaptive: bool = False,
          max_pages: int | None = None, stop_at_budget: bool = False) -> Iterator[dict]:
    if type(page_size) is not int or not 1 <= page_size <= MAX_PAGE_SIZE:
        raise ValueError(f"page_size must be an integer from 1 to {MAX_PAGE_SIZE}.")
    if offset is not None and (type(offset) is not int or offset < 0):
        raise ValueError("offset must be a nonnegative integer.")
    if max_pages is not None and (type(max_pages) is not int or max_pages < 1):
        raise ValueError("max_pages must be a positive integer.")
    position = offset or 0
    matched = None
    seen: set[str] = set()
    size = page_size
    fetched = 0
    while True:
        payload = installed_result(conn, trace, query, {**params, "page_offset": position, "page_size": size})
        total = payload.get("matched")
        rows = payload["rows"]
        ids = {row["v_id"] for row in rows if isinstance(row.get("v_id"), str)}
        if (type(total) is not int or total < 0 or (matched is not None and total != matched)
                or len(rows) != min(size, max(0, total - position))
                or len(ids) != len(rows) or seen.intersection(ids)):
            raise GraphError(f"{query} returned inconsistent pagination for offset {position}.")
        matched = total
        seen.update(ids)
        position += len(rows)
        fetched += 1
        yield payload
        if offset is not None or position >= matched:
            break
        # The next page would exceed the question's graph budget: stop with the pages already read,
        # so the caller reports them as truncated (next_offset set) instead of discarding them.
        if stop_at_budget and trace.max_graph_calls is not None and trace.graph_calls >= trace.max_graph_calls:
            with trace.stage("graph_budget_partial", query=query, rows_read=position, matched=matched):
                pass
            break
        # A large full scan uses larger pages (keeping the first page at the default size) and may be
        # bounded so it stops short with coverage marked truncated rather than exhausting the budget.
        if adaptive and matched > LARGE_SCAN_THRESHOLD:
            size = MAX_PAGE_SIZE
            if max_pages is not None and fetched >= max_pages:
                break


def extrema(rows: list[dict], *, key: str, value: str, established: bool) -> dict:
    def endpoint(choose) -> dict | None:
        if not rows:
            return None
        bound = choose(row[value] for row in rows)
        tied = [row for row in rows if row[value] == bound]
        return {"value": bound, "items": [row[key] for row in tied], "references": row_references(tied)}

    return {"minimum": endpoint(min), "maximum": endpoint(max), "established": bool(rows) and established}
