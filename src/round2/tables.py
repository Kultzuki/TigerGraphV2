"""Universal pipe/Markdown/Wikipedia table parser and deterministic inspector."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .tool_results import Coverage, ToolResult, source_references
from .values import normalized

_IMAGE_PIPE_RE = re.compile(
    r"\|(?:left|right|center|none|thumb|thumbnail|frameless|border|\d+px)\s*$",
    re.IGNORECASE,
)
_CELL_SPLIT_RE = re.compile(r"\s*(?:\|\||\|+|!!)\s*")
_MD_DIVIDER_CELL_RE = re.compile(r"^:?-{2,}:?$")
_NUMERIC_OR_TIME_RE = re.compile(
    r"^(?:\d+(?:[.,]\d+)?(?:\s*%|\s*s)?|\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?)$"
)
_DATE_CELL_RE = re.compile(
    r"^(?:\d{4}|\d{1,2}\s+[A-Za-z]+\s+\d{4}|[A-Za-z]+\s+\d{1,2},\s+\d{4})$"
)
_RECORD_PREFIX_RE = re.compile(
    r"^(?:world record|olympic record|world leading|paralympic record|area record|"
    r"africa|asia|europe|oceania|south america|north,\s*central america)",
    re.IGNORECASE,
)
_STATUS_MARKERS = frozenset({"DNS", "DNF", "DQ", "DSQ", "NM", "NH", "WD", "Q", "q"})
_CLOCK_RE = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d{2}(?:\.\d+)?)$")
_PLAIN_NUM_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
# A filter value or a table cell reduced to a single number, tolerating simple rank decorations such
# as "=1", "T1", "1." or "1st". Used so a numeric column filter matches by value, not as a substring.
_CELL_NUMBER_RE = re.compile(
    r"[=~]?\s*t?\s*([+-]?\d+(?:[.,]\d+)?)\s*(?:st|nd|rd|th)?\s*\.?",
    re.IGNORECASE,
)
# Rows tied at a numeric extremum exposed in a summary, and distinct values listed, are capped to keep
# the observation bounded; the true counts and explicit truncation flags are always reported.
_TIE_CAP = 30
_DISTINCT_CAP = 100


@dataclass(frozen=True)
class ParsedRow:
    row_index: int
    cells: tuple[str, ...]
    fields: dict[str, str]
    raw_line: str
    start_offset: int
    end_offset: int
    passage_id: str
    status_markers: tuple[str, ...]


@dataclass(frozen=True)
class ParsedTable:
    table_index: int
    heading: str
    has_header: bool
    headers: tuple[str, ...]
    rows: tuple[ParsedRow, ...]
    col_count_min: int
    col_count_max: int
    start_offset: int
    end_offset: int
    passage_ids: tuple[str, ...]
    references: tuple[dict[str, Any], ...]


def _split_cells(raw_line: str) -> list[str]:
    text = raw_line.strip()
    if text.startswith("!"):
        text = re.sub(r"^(?:!\s*\|\s*)+", "", text)
    text = text.strip("|").strip()
    if not text:
        return []
    parts = [part.strip() for part in _CELL_SPLIT_RE.split(text)]
    while parts and parts[-1] == "":
        parts.pop()
    return parts


def _is_markdown_divider(cells: list[str]) -> bool:
    return bool(cells) and all(_MD_DIVIDER_CELL_RE.fullmatch(c.strip()) for c in cells)


def _is_candidate_row(raw_line: str, prev_is_results_table: bool) -> bool:
    stripped = raw_line.strip()
    if not stripped or ("|" not in stripped and "!!" not in stripped):
        return False
    if _IMAGE_PIPE_RE.search(stripped):
        return False
    cells = _split_cells(stripped)
    if len(cells) >= 3:
        return True
    if len(cells) == 2 and (prev_is_results_table or stripped.count("|") >= 1):
        # Reject prose lines that happen to contain a stray pipe unless paired in a block.
        return len(stripped) <= 220
    return False


def _looks_like_header_row(rows_cells: list[list[str]], raw_lines: list[str]) -> bool:
    if len(rows_cells) < 2:
        return False
    first_raw = raw_lines[0].strip()
    if "!!" in first_raw or first_raw.startswith("!"):
        return True
    if _is_markdown_divider(rows_cells[1]):
        return True
    first = rows_cells[0]
    if _RECORD_PREFIX_RE.match(first[0]):
        return False
    if any(_NUMERIC_OR_TIME_RE.fullmatch(c) or _DATE_CELL_RE.fullmatch(c) for c in first):
        return False
    if any(c in _STATUS_MARKERS for c in first):
        return False
    # Require at least one subsequent row to look like concrete data (number, date, time, or marker).
    has_data_below = any(
        _NUMERIC_OR_TIME_RE.fullmatch(c) or _DATE_CELL_RE.fullmatch(c) or c in _STATUS_MARKERS
        for row in rows_cells[1:6]
        for c in row
    )
    if has_data_below:
        return True
    # Also treat as header if first row has short column-label style words and matches column count.
    return all(len(c) <= 40 for c in first) and len(first) == len(rows_cells[1])


def _passage_references_for_span(
    doc_id: str,
    full_text: str,
    passages: list[dict[str, Any]],
    starts: list[int],
    span_start: int,
    span_end: int,
) -> tuple[str, list[dict[str, Any]]]:
    idx = bisect_right(starts, span_start) - 1
    if idx < 0:
        idx = 0
    primary_pid = passages[idx]["passage_id"]
    refs: list[dict[str, Any]] = []
    pos = span_start
    while pos < span_end and idx < len(passages):
        p = passages[idx]
        seg_start = max(pos, p["start_offset"])
        seg_end = min(span_end, p["end_offset"])
        if seg_start < seg_end:
            refs.append(
                {
                    "doc_id": doc_id,
                    "passage_id": p["passage_id"],
                    "start_offset": seg_start,
                    "end_offset": seg_end,
                    "text": full_text[seg_start:seg_end],
                }
            )
            pos = seg_end
        idx += 1
    return primary_pid, refs


def parse_document_tables(
    doc_id: str,
    title: str,
    passages: list[dict[str, Any]],
) -> tuple[list[ParsedTable], list[str]]:
    """Parse all pipe/Markdown/Wikipedia tables from TigerGraph-retrieved passages."""
    del title
    ordered = sorted(passages, key=lambda p: p["start_offset"])
    if not ordered:
        return [], []

    # Reconstruct full document text and locate body start (after infobox passages).
    full_text = "".join(p["text"] for p in ordered)
    starts = [p["start_offset"] for p in ordered]
    body_start = next((p["start_offset"] for p in ordered if p.get("section") != "infobox"), len(full_text))

    lines_with_spans: list[tuple[str, int, int]] = []
    offset = 0
    for line in full_text.splitlines(keepends=True):
        stripped_nl = line.rstrip("\r\n")
        if offset >= body_start:
            lines_with_spans.append((stripped_nl, offset, offset + len(stripped_nl)))
        offset += len(line)

    section_headings: list[str] = []
    blocks: list[tuple[str, list[tuple[str, int, int]]]] = []
    current_heading = ""
    i = 0
    while i < len(lines_with_spans):
        raw_line, ls, le = lines_with_spans[i]
        stripped = raw_line.strip()
        prev_results = i > 0 and lines_with_spans[i - 1][0].strip().lower() == "results table"
        if _is_candidate_row(raw_line, prev_results):
            block: list[tuple[str, int, int]] = []
            while i < len(lines_with_spans):
                rline, rs, re_ = lines_with_spans[i]
                if _is_candidate_row(rline, i > 0 and lines_with_spans[i - 1][0].strip().lower() == "results table"):
                    block.append((rline, rs, re_))
                    i += 1
                else:
                    break
            # Keep blocks with >= 2 rows, or 1 row if immediately preceded by "Results table" with >= 3 cells.
            if len(block) >= 2 or (prev_results and len(_split_cells(block[0][0])) >= 3):
                blocks.append((current_heading, block))
            continue

        if stripped and stripped.lower() != "results table" and len(stripped) <= 90 and "|" not in stripped:
            if not stripped.endswith((".", "!", "?")) or len(stripped.split()) <= 6:
                current_heading = stripped
                if not section_headings or section_headings[-1] != stripped:
                    section_headings.append(stripped)
        i += 1

    tables: list[ParsedTable] = []
    for t_idx, (heading, block) in enumerate(blocks):
        raw_lines = [b[0] for b in block]
        cells_list = [_split_cells(ln) for ln in raw_lines]
        has_header = _looks_like_header_row(cells_list, raw_lines)

        headers: list[str] = []
        data_indices: list[int] = list(range(len(block)))
        if has_header:
            headers = cells_list[0]
            data_indices = data_indices[1:]
            if data_indices and _is_markdown_divider(cells_list[data_indices[0]]):
                data_indices = data_indices[1:]

        if not data_indices:
            continue

        parsed_rows: list[ParsedRow] = []
        table_pids: list[str] = []
        col_counts: list[int] = []
        for r_idx, orig_i in enumerate(data_indices):
            rline, rs, re_ = block[orig_i]
            cells = cells_list[orig_i]
            if _is_markdown_divider(cells):
                continue
            col_counts.append(len(cells))
            fields: dict[str, str] = {}
            for c_idx, val in enumerate(cells):
                aligned = has_header and len(headers) == len(cells)
                leading_rank = (c_idx == 0 and headers and normalized(headers[0]) in {"rank", "place", "position"}
                                and val.strip().isdigit())
                key = headers[c_idx] if (aligned or leading_rank) and headers[c_idx] else f"col_{c_idx + 1}"
                fields[key] = val
            markers = tuple(c for c in cells if c in _STATUS_MARKERS)
            primary_pid, _ = _passage_references_for_span(doc_id, full_text, ordered, starts, rs, re_)
            if primary_pid not in table_pids:
                table_pids.append(primary_pid)
            parsed_rows.append(
                ParsedRow(
                    row_index=r_idx,
                    cells=tuple(cells),
                    fields=fields,
                    raw_line=rline,
                    start_offset=rs,
                    end_offset=re_,
                    passage_id=primary_pid,
                    status_markers=markers,
                )
            )

        if not parsed_rows:
            continue
        t_start = block[0][1]
        t_end = block[-1][2]
        _, t_refs = _passage_references_for_span(doc_id, full_text, ordered, starts, t_start, t_end)
        tables.append(
            ParsedTable(
                table_index=len(tables),
                heading=heading,
                has_header=has_header,
                headers=tuple(headers),
                rows=tuple(parsed_rows),
                col_count_min=min(col_counts),
                col_count_max=max(col_counts),
                start_offset=t_start,
                end_offset=t_end,
                passage_ids=tuple(table_pids),
                references=tuple(t_refs),
            )
        )

    return tables, section_headings


def _parse_numeric_value(raw_val: str) -> float | None:
    text = raw_val.strip()
    if not text:
        return None
    if _PLAIN_NUM_RE.fullmatch(text):
        return float(text.replace(",", ""))
    if m := _CLOCK_RE.fullmatch(text):
        hours = int(m[1]) if m[1] else 0
        minutes = int(m[2])
        seconds = float(m[3])
        return hours * 3600.0 + minutes * 60.0 + seconds
    return None


def _row_entity_keys(cells: tuple[str, ...]) -> set[str]:
    """Extract normalized non-numeric, multi-character entity/label keys from table cells."""
    keys: set[str] = set()
    for c in cells:
        n = normalized(c)
        if (
            len(n) >= 5
            and any(ch.isalpha() for ch in n)
            and not _NUMERIC_OR_TIME_RE.fullmatch(n)
            and any(len(tok) >= 3 and any(ch.isalpha() for ch in tok) for tok in n.split())
        ):
            keys.add(n)
    return keys


def _cell_number(text: str) -> float | None:
    """Reduce a filter value or cell to a single number, tolerating simple rank decorations."""
    match = _CELL_NUMBER_RE.fullmatch(text.strip())
    if not match:
        return None
    try:
        return float(match[1].replace(",", ""))
    except ValueError:
        return None


def _cell_matches_filter(cell_value: str, filter_value: str) -> bool:
    """Match one column filter: numeric filters by exact value, text case-insensitively on token boundaries."""
    wanted = filter_value.strip()
    if not wanted:
        return True
    target = _cell_number(wanted)
    if target is not None:
        found = _cell_number(cell_value)
        return found is not None and abs(found - target) <= 1e-9
    norm_wanted = normalized(wanted)
    if not norm_wanted:
        return False
    return re.search(r"(?<!\w)" + re.escape(norm_wanted) + r"(?!\w)", normalized(cell_value)) is not None


def _leading_integers(rows: Sequence[ParsedRow]) -> dict[str, Any]:
    """How many rows start with a plain integer cell, and the range when those integers run 1, 2, 3...

    An explicit rank column shows up as a consecutive run; a table whose first cells are names, scores
    or blanks does not, so the model can tell which table carries the ranks without reading rows.
    """
    values = [int(r.cells[0]) for r in rows if r.cells and r.cells[0].strip().isdigit()]
    out: dict[str, Any] = {"rows_with_leading_integer": len(values)}
    ordered = sorted(set(values))
    if ordered and ordered == list(range(ordered[0], ordered[0] + len(ordered))) and len(ordered) > 1:
        out["leading_integer_range"] = [ordered[0], ordered[-1]]
    return out


def _format_filter_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(value)


def _row_field_value(row: ParsedRow, col_key: str, headers: Sequence[str] = ()) -> str:
    norm_target = normalized(col_key)
    for k, v in row.fields.items():
        if normalized(k) == norm_target:
            return v
    # A row whose cell count differs from the header keeps positional keys; a header-named filter
    # still reads the cell at that header's position, as the table prints it.
    for idx, header in enumerate(headers):
        if header and normalized(header) == norm_target and idx < len(row.cells) and f"col_{idx + 1}" in row.fields:
            return row.cells[idx]
    if norm_target.startswith("col_") and norm_target[4:].isdecimal():
        idx = int(norm_target[4:]) - 1
        if 0 <= idx < len(row.cells):
            return row.cells[idx]
    return ""


def inspect_tables_from_passages(
    doc_id: str,
    title: str,
    passages: list[dict[str, Any]],
    *,
    table_indices: tuple[int, ...] | list[int] = (),
    contains: str = "",
    exclude_contains: str = "",
    column_filters: dict[str, str] | None = None,
    numeric_column: str = "",
    deduplicate_by: str = "",
    mode: str = "auto",
    limit: int = 100,
    offset: int = 0,
) -> ToolResult:
    """Inspect, filter, count, and aggregate tables over TigerGraph document passages."""
    if mode not in ("auto", "overview", "rows"):
        raise ValueError("Table inspector mode must be 'auto', 'overview', or 'rows'.")
    if type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError("Table inspector limit must be an integer between 1 and 500.")
    if type(offset) is not int or offset < 0:
        raise ValueError("Table inspector offset must be a nonnegative integer.")
    if column_filters is not None and not isinstance(column_filters, dict):
        raise ValueError("column_filters must be a dictionary mapping column names to values.")

    tables, section_headings = parse_document_tables(doc_id, title, passages)
    selected_indices = tuple(dict.fromkeys(int(idx) for idx in table_indices))
    for idx in selected_indices:
        if idx < 0 or idx >= len(tables):
            raise ValueError(f"Table index {idx} is out of range (0..{max(0, len(tables) - 1)}).")

    active_mode = mode
    if active_mode == "auto":
        has_query = bool(
            selected_indices or contains.strip() or exclude_contains.strip()
            or column_filters or numeric_column.strip() or deduplicate_by.strip()
        )
        active_mode = "rows" if has_query else "overview"

    scope = {
        "doc_id": doc_id,
        "mode": active_mode,
        "table_indices": list(selected_indices),
        "contains": contains,
        "exclude_contains": exclude_contains,
        "column_filters": column_filters or {},
        "numeric_column": numeric_column,
        "deduplicate_by": deduplicate_by,
        "limit": limit,
        "offset": offset,
    }

    if active_mode == "overview":
        overlap_by_index: dict[int, int] = {}
        seen_entity_keys: set[str] = set()
        for tbl in tables:
            overlap_count = 0
            tbl_keys: set[str] = set()
            for row in tbl.rows:
                keys = _row_entity_keys(row.cells)
                if keys & seen_entity_keys:
                    overlap_count += 1
                tbl_keys.update(keys)
            overlap_by_index[tbl.table_index] = overlap_count
            seen_entity_keys.update(tbl_keys)

        target_tables = [tables[i] for i in selected_indices] if selected_indices else tables
        page = target_tables[offset : offset + limit]
        rows = [
            {
                "table_index": tbl.table_index,
                "heading": tbl.heading,
                "has_header": tbl.has_header,
                "headers": list(tbl.headers),
                "row_count": len(tbl.rows),
                "col_count_min": tbl.col_count_min,
                "col_count_max": tbl.col_count_max,
                "status_marker_counts": dict(sorted(Counter(m for r in tbl.rows for m in r.status_markers).items())),
                "rows_overlapping_earlier_tables": overlap_by_index[tbl.table_index],
                **_leading_integers(tbl.rows),
                "sample_rows": [
                    list(r.cells)
                    for r in ([tbl.rows[0], tbl.rows[1], tbl.rows[-1]] if len(tbl.rows) > 2 else tbl.rows)
                ],
                "passage_ids": list(tbl.passage_ids),
                "start_offset": tbl.start_offset,
                "end_offset": tbl.end_offset,
                "references": list(tbl.references),
            }
            for tbl in page
        ]
        coverage = Coverage(
            scope,
            "table",
            len(target_tables),
            len(target_tables),
            len(rows),
            "Parsed body tables from TigerGraph document passages with verbatim offsets.",
            truncated=offset + len(rows) < len(target_tables),
            next_offset=offset + len(rows) if offset + len(rows) < len(target_tables) else None,
        )
        summary = {
            "doc_id": doc_id,
            "title": title,
            "total_tables": len(tables),
            "total_rows": sum(len(t.rows) for t in tables),
            "section_headings": section_headings,
        }
        return ToolResult(rows, coverage, summary)

    target_tables = [tables[i] for i in selected_indices] if selected_indices else tables
    norm_contains = normalized(contains) if contains.strip() else ""
    norm_exclude = normalized(exclude_contains) if exclude_contains.strip() else ""
    col_filters = column_filters or {}

    matched_rows: list[tuple[ParsedTable, ParsedRow]] = []
    per_table_counts: Counter[int] = Counter()
    marker_counts: Counter[str] = Counter()
    for tbl in target_tables:
        for row in tbl.rows:
            norm_line = normalized(row.raw_line)
            if norm_contains and norm_contains not in norm_line:
                continue
            if norm_exclude and norm_exclude in norm_line:
                continue
            if col_filters:
                if any(not _cell_matches_filter(_row_field_value(row, col, tbl.headers), val)
                       for col, val in col_filters.items()):
                    continue
            matched_rows.append((tbl, row))
            per_table_counts[tbl.table_index] += 1
            for marker in row.status_markers:
                marker_counts[marker] += 1

    distinct_values: list[str] = []
    if deduplicate_by.strip():
        seen_vals: dict[str, str] = {}
        for tbl, row in matched_rows:
            val = _row_field_value(row, deduplicate_by, tbl.headers).strip()
            if val:
                seen_vals.setdefault(normalized(val), val)
        distinct_values = list(seen_vals.values())

    numeric_summary: dict[str, Any] | None = None
    if numeric_column.strip():
        parsed_nums: list[tuple[float, ParsedTable, ParsedRow]] = []
        non_numeric = 0
        for tbl, row in matched_rows:
            raw_val = _row_field_value(row, numeric_column, tbl.headers)
            num = _parse_numeric_value(raw_val)
            if num is None:
                non_numeric += 1
            else:
                parsed_nums.append((num, tbl, row))
        if parsed_nums:
            min_v = min(item[0] for item in parsed_nums)
            max_v = max(item[0] for item in parsed_nums)
            min_rows_all = [
                {"table_index": t.table_index, "row_index": r.row_index, "cells": list(r.cells)}
                for v, t, r in parsed_nums if v == min_v
            ]
            max_rows_all = [
                {"table_index": t.table_index, "row_index": r.row_index, "cells": list(r.cells)}
                for v, t, r in parsed_nums if v == max_v
            ]
            numeric_summary = {
                "column": numeric_column,
                "count": len(parsed_nums),
                "non_numeric_count": non_numeric,
                "min": min_v,
                "max": max_v,
                "sum": round(sum(item[0] for item in parsed_nums), 6),
                "min_count": len(min_rows_all),
                "max_count": len(max_rows_all),
                "min_rows": min_rows_all[:_TIE_CAP],
                "max_rows": max_rows_all[:_TIE_CAP],
                "min_rows_truncated": len(min_rows_all) > _TIE_CAP,
                "max_rows_truncated": len(max_rows_all) > _TIE_CAP,
            }
            # Every tied row stays recoverable: an exact numeric filter on the extreme value returns
            # all of them, paged by offset like any other row listing.
            raw_at = {}
            for v, t, r in parsed_nums:
                raw_at.setdefault(v, _row_field_value(r, numeric_column, t.headers).strip())
            for end, value, tied in (("min", min_v, min_rows_all), ("max", max_v, max_rows_all)):
                if len(tied) > _TIE_CAP:
                    # The cell as printed ("3:15.263") matches itself; its parsed number may not.
                    raw = raw_at.get(value) or ""
                    shown = raw if raw and _cell_number(raw) is None else _format_filter_number(value)
                    numeric_summary[f"{end}_rows_continuation"] = {
                        "column_filters": {**col_filters, numeric_column: shown},
                        "mode": "rows", "offset": 0, "limit": min(500, len(tied)),
                    }
        else:
            numeric_summary = {
                "column": numeric_column,
                "count": 0,
                "non_numeric_count": non_numeric,
                "min": None,
                "max": None,
                "sum": None,
            }

    page_rows = matched_rows[offset : offset + limit]
    out_rows = [
        {
            "table_index": tbl.table_index,
            "heading": tbl.heading,
            "row_index": row.row_index,
            "cells": list(row.cells),
            "fields": dict(row.fields),
            "status_markers": list(row.status_markers),
            "passage_id": row.passage_id,
            "start_offset": row.start_offset,
            "end_offset": row.end_offset,
            "references": [
                {
                    "doc_id": doc_id,
                    "passage_id": row.passage_id,
                    "start_offset": row.start_offset,
                    "end_offset": row.end_offset,
                    "text": row.raw_line,
                }
            ],
        }
        for tbl, row in page_rows
    ]

    page_truncated = offset + len(out_rows) < len(matched_rows)
    distinct_truncated = bool(deduplicate_by.strip() and len(distinct_values) > _DISTINCT_CAP)
    caps_truncated = distinct_truncated or bool(
        numeric_summary
        and (numeric_summary.get("max_rows_truncated") or numeric_summary.get("min_rows_truncated"))
    )
    coverage = Coverage(
        scope,
        "table_row",
        len(matched_rows),
        len(matched_rows),
        len(out_rows),
        "Filtered and aggregated table rows from TigerGraph document passages with verbatim offsets.",
        truncated=page_truncated or caps_truncated,
        next_offset=offset + len(out_rows) if page_truncated else None,
    )
    total_selected_rows = sum(len(t.rows) for t in target_tables)
    summary = {
        "doc_id": doc_id,
        "title": title,
        "total_tables": len(tables),
        "total_rows_in_selected_tables": total_selected_rows,
        "matched_row_count": len(matched_rows),
        "excluded_row_count": total_selected_rows - len(matched_rows),
        "per_table_counts": {str(k): v for k, v in sorted(per_table_counts.items())},
        "status_marker_counts": dict(sorted(marker_counts.items())),
        "section_headings": section_headings,
    }
    if deduplicate_by.strip():
        summary["distinct_count"] = len(distinct_values)
        summary["distinct_values"] = distinct_values[:_DISTINCT_CAP]
        summary["distinct_values_truncated"] = distinct_truncated
    if numeric_summary is not None:
        summary["numeric_summary"] = numeric_summary
    return ToolResult(out_rows, coverage, summary)
