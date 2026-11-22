"""Run explicit structured plans through the answer and trace serializers."""

import json
import sys
from inspect import signature
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from .config import Settings
from .graph import connect
from .tool_results import ToolResult, row_references
from .tools import EventScope, PersonSelector, StructuredTools
from .trace import TraceRecorder, append_jsonl

TOOLS = {
    tool.__name__: tool for tool in (
        StructuredTools.events, StructuredTools.event_counts, StructuredTools.medal_results,
        StructuredTools.medal_counts, StructuredTools.series_trend, StructuredTools.athlete_results,
        StructuredTools.films, StructuredTools.related_films, StructuredTools.office_succession,
    )
}


def _plan(record: dict) -> tuple[str, dict]:
    tool = record.get("tool")
    args = record.get("arguments")
    if not isinstance(tool, str) or tool not in TOOLS or not isinstance(args, dict):
        raise ValueError("A structured plan requires a supported tool and an arguments object.")
    args = args.copy()
    for key, selector in (("scope", EventScope), ("person", PersonSelector), ("holder", PersonSelector)):
        if key in args:
            if not isinstance(args[key], dict):
                raise ValueError(f"{key} must be an object.")
            try:
                args[key] = selector(**args[key])
            except TypeError as exc:
                raise ValueError(f"Invalid {key}: {exc}") from None
    try:
        signature(TOOLS[tool]).bind(None, **args)
    except TypeError as exc:
        raise ValueError(f"Invalid {tool} arguments: {exc}") from None
    return tool, args


def _answer(trace: TraceRecorder, tool: str, result: ToolResult) -> dict:
    with trace.stage("assemble_structured_answer"):
        coverage = result.coverage
        vacancies = result.summary.get("vacancies", [])
        supported = bool(result.rows or vacancies)
        if tool == "series_trend":
            supported = any(row["state"] == "reported" for row in result.rows)
        refs = row_references([*result.rows, *vacancies, *result.summary.get("anchor_credits", [])])
        citations = sorted({ref["doc_id"] for ref in refs}
                           | {ref["doc_id"] for gap in coverage.gaps for ref in gap.references})
        status = "answered" if supported else "not_in_corpus"
        if coverage.gaps or coverage.truncated:
            status = "partial"
        unit = coverage.unit.replace("_", " ")
        explanation = f"Checked {coverage.scanned} of {coverage.matched} matching {unit} records in TigerGraph."
        if coverage.gaps:
            explanation += f" The structured evidence has {len(coverage.gaps)} gaps."
            if not supported:
                explanation += " The requested value is unresolved and needs further source evidence."
        answer = result.to_answer()
    return trace.answer(status, answer, explanation, citations)


def run_structured(settings: Settings, requests: Path, answers: Path) -> dict:
    answers.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=answers.parent, prefix=f"{answers.stem}.",
                            suffix=".tigergraph.requests.jsonl", delete=False) as log:
        request_log = Path(log.name)
    print(f"TigerGraph request log: {request_log}", file=sys.stderr, flush=True)
    with (connect(settings) as conn, requests.open(encoding="utf-8") as stream,
          TemporaryDirectory(dir=answers.parent) as temporary):
        staged = Path(temporary) / "answers.jsonl"
        count = 0
        for line_number, line in enumerate(stream, 1):
            trace = None
            try:
                record = json.loads(line)
                qid = record.get("qid") if isinstance(record, dict) else None
                if not isinstance(qid, str) or not qid.strip():
                    raise ValueError("A structured plan requires a nonempty qid.")
                trace = TraceRecorder(qid, request_log)
                with trace.stage("read_structured_plan"):
                    tool, args = _plan(record)
                result = TOOLS[tool](StructuredTools(conn, trace), **args)
                append_jsonl(staged, _answer(trace, tool, result))
                count += 1
            except Exception as exc:
                if trace is not None:
                    failure = request_log.with_suffix(".failure.jsonl")
                    append_jsonl(failure, {"qid": trace.qid, "error": type(exc).__name__, "trace": trace.steps})
                    print(f"Failed answer trace: {failure}", file=sys.stderr)
                if isinstance(exc, ValueError):
                    raise ValueError(f"{requests}:{line_number}: {exc}") from None
                raise
        if not count:
            raise ValueError(f"{requests} is empty.")
        staged.replace(answers)
    return {"answers": str(answers), "request_log": str(request_log), "questions": count}
