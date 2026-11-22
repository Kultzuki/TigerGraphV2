"""Load one source title and exercise the same read path later graph tools will use."""

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp

from pyTigerGraph import TigerGraphConnection

from .config import ROOT, Settings
from .graph import GraphError, connect, ensure_graph, install_queries, installed_rows
from .trace import TraceRecorder, append_jsonl

QUERY = "round2_smoke_lookup"
VERTEX = "Round2SmokeDocument"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str

    @classmethod
    def first_from(cls, corpus: Path) -> "Document":
        with corpus.open(encoding="utf-8") as stream:
            line = stream.readline()
        if not line.strip():
            raise ValueError(f"{corpus}: expected a corpus record on line 1.")
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError(f"{corpus}: invalid JSON on line 1.") from None
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip() for k in ("doc_id", "title")
        ):
            raise ValueError(f"{corpus}: line 1 needs a nonempty doc_id and title.")
        return cls(row["doc_id"], row["title"])


def prepare_graph(conn: TigerGraphConnection, document: Document) -> None:
    graph = conn.graphname
    ensure_graph(conn)
    schema = conn.getSchema(udts=False, force=True)
    if VERTEX not in {v["Name"] for v in schema["VertexTypes"]}:
        conn.runSchemaChange((ROOT / "graph/smoke_schema.gsql").read_text(), graphName=graph)

    source = (ROOT / f"graph/{QUERY}.gsql").read_text()
    install_queries(conn, {QUERY: source})
    if conn.upsertVertex(VERTEX, document.doc_id, {"title": document.title}) != 1:
        raise GraphError(f"TigerGraph did not accept the fixture vertex {document.doc_id}.")


def smoke_round_trip(conn: TigerGraphConnection, document: Document, directory: Path) -> dict:
    log = directory / "tigergraph.requests.jsonl"
    answers = directory / "answers_smoke.jsonl"
    trace = TraceRecorder("phase1-smoke", log)
    try:
        rows = installed_rows(conn, trace, QUERY, {"source_id": document.doc_id})
        with trace.stage("verify_fixture"):
            if len(rows) != 1:
                raise GraphError(f"Expected one fixture vertex, received {len(rows)}.")
            row = rows[0]
            if (row.get("v_type") != VERTEX or row.get("v_id") != document.doc_id
                    or row.get("attributes", {}).get("title") != document.title):
                raise GraphError("The returned vertex differs from the source document.")
            answer = row["attributes"]["title"]
            citations = [row["v_id"]]
    except Exception:
        (directory / "failed-trace.json").write_text(json.dumps(trace.steps), encoding="utf-8")
        raise

    append_jsonl(answers, trace.answer("answered", answer, "Read the title from the document vertex.", citations))
    saved = json.loads(answers.read_text(encoding="utf-8"))
    request = json.loads(log.read_text(encoding="utf-8"))
    if request != {"qid": saved["qid"], **saved["trace"][0]}:
        raise GraphError("The persisted query log and answer trace differ.")
    return saved


def build(settings: Settings, document: Document) -> dict:
    with connect(settings) as conn:
        version = conn.getVer()
        prepare_graph(conn, document)
        parent = ROOT / "outputs"
        parent.mkdir(exist_ok=True)
        directory = Path(mkdtemp(prefix="phase1-", dir=parent))
        answer = smoke_round_trip(conn, document, directory)
    result = {
        "host": settings.host, "graph": settings.graph, "engine_version": version,
        "doc_id": answer["citations"][0], "title": answer["answer"],
        "query": QUERY, "rows": answer["trace"][0]["rows"],
        "timestamp": answer["trace"][0]["timestamp"],
        "invocation_id": answer["trace"][0]["invocation_id"], "artifacts": str(directory),
    }
    (directory / "smoke.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    return result
