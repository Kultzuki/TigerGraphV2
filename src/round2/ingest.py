"""Provision and verify the corpus graph through the shared TigerGraph client."""

import hashlib
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path
from tempfile import mkdtemp
from time import sleep

from pyTigerGraph import TigerGraphConnection
from requests.exceptions import ConnectionError, HTTPError, Timeout

from .claim_build import CLAIM_QUERY, EVIDENCE_BUILD, build_claim_layer, verify_claim_readback
from .config import ROOT, Settings
from .corpus import Document, read_corpus
from .dataset import CorpusModel, Dataset
from .evidence_tools import CLAIM_EVENTS_QUERY
from .graph import GraphError, connect, ensure_graph, install_queries, installed_rows
from .passages import INDEX_PATH, build_index
from .tools import QUERY_NAMES
from .trace import TraceRecorder

GRAPH_DIR = ROOT / "graph"
BUILD_TYPE = "Round2Build"
BUILD_ID = "corpus"
EDGE_DECLARATION = re.compile(r"ADD DIRECTED EDGE (\w+) \(FROM (\w+), TO (\w+)\)")
VERTEX_DECLARATION = re.compile(r'ADD VERTEX (\w+) \(PRIMARY_ID (\w+) STRING(?:, (.+?))?\)\s*'
                                r'WITH primary_id_as_attribute="true"')
MAX_PAYLOAD = 900_000
AUDIT_BATCH = 2200
UNDIRECTED_COUNTS = """    undirected_targets = SELECT t FROM start:s -(_:e)- :t
        WHERE getvid(s) <= getvid(t)
        ACCUM @@counts += (e.type -> 1);"""


def schema_definitions() -> tuple[dict[str, str], dict[str, str], dict[str, tuple[str, str]]]:
    vertices, edges, endpoints = {}, {}, {}
    for name in ("smoke_schema.gsql", "corpus_schema.gsql", "evidence_schema.gsql"):
        path = GRAPH_DIR / name
        for source in path.read_text(encoding="utf-8").strip().rstrip(";").split(";"):
            source = source.strip()
            if vertex := VERTEX_DECLARATION.fullmatch(source.replace("\n", " ")):
                vertices[vertex[1]] = source
            elif edge := EDGE_DECLARATION.fullmatch(source):
                edges[edge[1]] = source
                endpoints[edge[1]] = (edge[2], edge[3])
            else:
                raise ValueError(f"Unrecognized graph type declaration in {path.name}.")
    return vertices, edges, endpoints


def live_schema(conn: TigerGraphConnection) -> tuple[set[str], set[str]]:
    schema = conn.getSchema(udts=False, force=True)
    return ({v["Name"] for v in schema["VertexTypes"]}, {e["Name"] for e in schema["EdgeTypes"]})


def ensure_schema(conn: TigerGraphConnection, vertices: dict[str, str],
                  edges: dict[str, str]) -> tuple[set[str], set[str]]:
    ensure_graph(conn)
    live_vertices, live_edges = live_schema(conn)
    missing = [source for name, source in vertices.items() if name not in live_vertices]
    missing += [source for name, source in edges.items() if name not in live_edges]
    if missing:
        conn.runSchemaChange(missing, graphName=conn.graphname)
        live_vertices, live_edges = live_schema(conn)
    still_missing = (vertices.keys() - live_vertices) | (edges.keys() - live_edges)
    if still_missing:
        raise GraphError(f"GSQL did not create schema types on {conn.graphname}: {', '.join(sorted(still_missing))}.")
    return live_vertices, live_edges


def report(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def attribute_values(attributes: dict) -> dict:
    return {key: {"value": value} for key, value in attributes.items()}


def upsert(conn: TigerGraphConnection, payload: dict, expected: int, kind: str, *,
           new_vertex_only: bool = False) -> None:
    for attempt in range(3):
        try:
            response = conn.upsertData(payload, atomic=True, ackAll=True, vertexMustExist=True,
                                       newVertexOnly=new_vertex_only)
            break
        except (ConnectionError, Timeout, HTTPError) as exc:
            if (isinstance(exc, HTTPError) and exc.response is not None
                    and exc.response.status_code not in {429, 502, 503, 504}) or attempt == 2:
                raise
            sleep(2 ** attempt)
    if new_vertex_only:
        # A simultaneous build can already have created the marker. Re-read it before writing data.
        return
    if response.get(f"accepted_{kind}") != expected or response.get("skipped_edges", 0):
        raise GraphError(f"TigerGraph did not acknowledge all {expected} {kind} in a batch.")


def reserve_build(conn: TigerGraphConnection, managed_vertices: Iterable[str], sha: str,
                  dataset_sha: str, *, build_type: str = BUILD_TYPE) -> bool:
    def marker() -> list[dict]:
        return conn.getVertices(build_type, limit=2)

    def check(records: list[dict]) -> bool:
        if len(records) != 1 or records[0].get("v_id") != BUILD_ID:
            raise GraphError("TigerGraph returned an invalid corpus build marker.")
        attributes = records[0]["attributes"]
        if attributes.get("corpus_sha256") != sha or attributes.get("dataset_sha256") != dataset_sha:
            raise GraphError(f"{conn.graphname} holds a different corpus build ({build_type}). Choose an empty TG_GRAPH "
                             "for a different corpus or data model.")
        return attributes.get("verified") is True

    if records := marker():
        return check(records)
    counts = conn.getVertexCount("*", realtime=True)
    if any(counts.get(kind, 0) for kind in managed_vertices if kind != build_type):
        if records := marker():
            return check(records)
        raise GraphError(f"{conn.graphname} already has corpus data without a build marker. "
                         "Choose an empty TG_GRAPH.")
    attributes = attribute_values({"corpus_sha256": sha, "dataset_sha256": dataset_sha, "verified": False})
    upsert(conn, {"vertices": {build_type: {BUILD_ID: attributes}}}, 1, "vertices", new_vertex_only=True)
    return check(marker())


def upload_vertices(conn: TigerGraphConnection, graph: Dataset) -> None:
    vertices: dict[str, dict] = {}
    size = count = 0
    for kind, rows in sorted(graph.vertices.items()):
        for id, attributes in sorted(rows.items()):
            values = attribute_values(attributes)
            row_size = len(json.dumps({id: values})) + len(kind) + 10
            if count and size + row_size > MAX_PAYLOAD:
                upsert(conn, {"vertices": vertices}, count, "vertices")
                vertices = {}
                size = count = 0
            vertices.setdefault(kind, {})[id] = values
            size += row_size
            count += 1
    if count:
        upsert(conn, {"vertices": vertices}, count, "vertices")


def upload_edges(conn: TigerGraphConnection, graph: Dataset, endpoints: dict[str, tuple[str, str]]) -> None:
    edges: dict[str, dict] = {}
    size = count = 0
    for kind, rows in sorted(graph.edges.items()):
        source_type, target_type = endpoints[kind]
        for source, target in sorted(rows):
            row_size = len(json.dumps((source_type, source, kind, target_type, target))) + 16
            if count and size + row_size > MAX_PAYLOAD:
                upsert(conn, {"edges": edges}, count, "edges")
                edges = {}
                size = count = 0
            targets = edges.setdefault(source_type, {}).setdefault(source, {}).setdefault(kind, {})
            targets.setdefault(target_type, {})[target] = {}
            size += row_size
            count += 1
    if count:
        upsert(conn, {"edges": edges}, count, "edges")


def chunks(items: Iterable, size: int) -> Iterator[list]:
    stream = iter(items)
    while batch := list(islice(stream, size)):
        yield batch


def verify_relationships(conn: TigerGraphConnection, trace: TraceRecorder, graph: Dataset,
                         endpoints: dict[str, tuple[str, str]]) -> tuple[int, str]:
    by_source: dict[tuple[str, str], list[tuple[str, str, str]]] = defaultdict(list)
    for kind, edges in graph.edges.items():
        source_type, target_type = endpoints[kind]
        for source, target in edges:
            if source not in graph.vertices[source_type] or target not in graph.vertices[target_type]:
                raise ValueError(f"{kind} has an unknown endpoint.")
            by_source[source_type, source].append((kind, source, target))

    total = 0
    digest = hashlib.sha256()
    for batch in chunks(sorted(by_source), AUDIT_BATCH):
        expected = {edge for source in batch for edge in by_source[source]}
        params = {"sources": [(id, kind) for kind, id in batch], "edge_types": sorted(endpoints)}
        rows = installed_rows(conn, trace, "round2_relationships", params)
        actual = {(row["edge_type"], row["source_id"], row["target_id"]) for row in rows}
        if actual != expected or len(actual) != len(rows):
            raise GraphError(f"Live relationship verification failed at {batch[0][0]} {batch[0][1]}. "
                             f"Missing {len(expected - actual)}, extra {len(actual - expected)}.")
        total += len(actual)
        for link in sorted(actual):
            digest.update(json.dumps(link, ensure_ascii=False).encode() + b"\n")
    return total, digest.hexdigest()


def verify_passages(conn: TigerGraphConnection, trace: TraceRecorder, documents: list[Document]) -> list[str]:
    samples = [documents[0], max(documents, key=lambda d: len(d.text)),
               next((d for d in documents if len(d.boxes) > 1), documents[0]),
               next((d for d in documents if d.synthetic and not d.boxes), documents[0])]
    checked = []
    for doc in {d.id: d for d in samples}.values():
        rows = installed_rows(conn, trace, "round2_document_passages", {"source_doc": (doc.id,)})
        actual = [(row["v_id"], row["attributes"]["doc_id"], row["attributes"]["start_offset"],
                   row["attributes"]["end_offset"], row["attributes"]["section"], row["attributes"]["text"])
                  for row in rows]
        expected = [(p.id, doc.id, p.start, p.end, p.section, p.text) for p in doc.passages()]
        if actual != expected:
            raise GraphError(f"Live passage spans or text differ from the corpus for {doc.id}.")
        checked.append(doc.id)
    return checked


def live_counts(conn: TigerGraphConnection, trace: TraceRecorder, schema: tuple[set[str], set[str]], graph: Dataset,
                managed_vertices: set[str], managed_edges: set[str], *,
                markers: tuple[str, ...] = (BUILD_TYPE,)) -> tuple[dict, dict]:
    vertices = conn.getVertexCount("*", realtime=True)
    # Traverse the graph for edge totals. REST++ edge statistics can lag acknowledged writes.
    rows = installed_rows(conn, trace, "round2_edge_counts", {})
    edges = {row["edge_type"]: row["edge_count"] for row in rows}
    vertices = {kind: vertices.get(kind, 0) for kind in sorted(schema[0])}
    edges = {kind: edges.get(kind, 0) for kind in sorted(schema[1])}
    expected_vertices = {kind: len(graph.vertices.get(kind, {})) for kind in managed_vertices}
    expected_vertices.update(dict.fromkeys(markers, 1))
    wrong_vertices = {kind: (expected, vertices[kind]) for kind, expected in sorted(expected_vertices.items())
                      if vertices[kind] != expected}
    wrong_edges = {kind: (len(graph.edges.get(kind, ())), edges[kind])
                   for kind in sorted(managed_edges) if edges[kind] != len(graph.edges.get(kind, ()))}
    if wrong_vertices or wrong_edges:
        raise GraphError(f"Live graph counts differ from the corpus model (expected, actual): "
                         f"vertices {wrong_vertices}, edges {wrong_edges}.")
    return vertices, edges


def install_tools(settings: Settings) -> dict:
    queries = {name: (GRAPH_DIR / f"{name}.gsql").read_text(encoding="utf-8")
               for name in (*QUERY_NAMES, CLAIM_EVENTS_QUERY, CLAIM_QUERY, "round2_document_passages", "round2_build_status")}
    with connect(settings) as conn:
        markers = conn.getVertices(BUILD_TYPE, limit=2)
        if (len(markers) != 1 or markers[0]["v_id"] != BUILD_ID
                or markers[0]["attributes"].get("verified") is not True):
            raise GraphError("Load and verify the corpus with ./build.sh <corpus> first.")
        install_queries(conn, queries)
    return {"graph": settings.graph, "installed_queries": list(queries),
            "corpus_sha256": markers[0]["attributes"]["corpus_sha256"]}


def build(settings: Settings, path: Path) -> dict:
    documents, checksum = read_corpus(path)
    graph = CorpusModel(documents).graph
    vertex_ddl, edge_ddl, endpoints = schema_definitions()
    queries = {p.stem: p.read_text(encoding="utf-8") for p in sorted(GRAPH_DIR.glob("round2_*.gsql"))}
    managed_vertices = set(vertex_ddl) - {"Round2SmokeDocument"}
    parent = ROOT / "outputs"
    parent.mkdir(exist_ok=True)
    directory = Path(mkdtemp(prefix="phase4-", dir=parent))
    evidence_ddl_sha = hashlib.sha256((GRAPH_DIR / "evidence_schema.gsql").read_bytes()).hexdigest()
    claims, claim_audit = build_claim_layer(documents, graph, parent / "claim-cache", evidence_ddl_sha)
    dataset_sha = graph.fingerprint()
    claim_sha = claim_audit["dataset_sha256"]
    report(directory / "claim_audit.json", claim_audit)
    staged_index = directory / INDEX_PATH.name
    index = build_index(staged_index, graph, checksum)
    graph.vertices.update(claims.vertices)
    graph.edges.update(claims.edges)
    report(directory / "coverage.json", graph.coverage.report())
    print(f"Parsed {len(documents):,} documents and {claim_audit['claims']} source claims. "
          f"Build artifacts: {directory}", file=sys.stderr, flush=True)
    trace = TraceRecorder("phase4-build", directory / "tigergraph.requests.jsonl")
    with connect(settings) as conn:
        engine_version = conn.getVer()
        schema = ensure_schema(conn, vertex_ddl, edge_ddl)
        evidence_types = {"EvidenceClaim", EVIDENCE_BUILD}
        previous = reserve_build(conn, managed_vertices - evidence_types, checksum, dataset_sha)
        previous_claims = reserve_build(conn, evidence_types, checksum, claim_sha, build_type=EVIDENCE_BUILD)
        if any(edge.get("IsDirected") is False for edge in conn.getSchema(udts=False)["EdgeTypes"]):
            queries["round2_edge_counts"] = queries["round2_edge_counts"].replace(
                "    // Count undirected edges if the selected graph has that type of edge.", UNDIRECTED_COUNTS)
        install_queries(conn, queries)
        print("Installed graph queries. Loading corpus vertices.", file=sys.stderr, flush=True)
        upload_vertices(conn, graph)
        print("Uploaded corpus vertices. Loading relationships.", file=sys.stderr, flush=True)
        upload_edges(conn, graph, endpoints)
        print("Uploaded corpus vertices and edges. Checking the live graph.", file=sys.stderr, flush=True)
        total, relationships_sha = verify_relationships(conn, trace, graph, endpoints)
        passage_checks = verify_passages(conn, trace, documents)
        claim_checks = verify_claim_readback(conn, trace, graph)
        vertices, edges = live_counts(conn, trace, schema, graph, managed_vertices, set(edge_ddl),
                                      markers=(BUILD_TYPE, EVIDENCE_BUILD))
        markers = {kind: {BUILD_ID: attribute_values({"verified": True})}
                   for kind, verified in ((BUILD_TYPE, previous), (EVIDENCE_BUILD, previous_claims)) if not verified}
        if markers:
            upsert(conn, {"vertices": markers}, len(markers), "vertices")
    staged_index.replace(INDEX_PATH)
    report(directory / "graph_counts.json", {
        "graph": settings.graph, "engine_version": engine_version, "corpus_sha256": checksum,
        "dataset_sha256": dataset_sha, "claim_dataset_sha256": claim_sha, "relationship_sha256": relationships_sha,
        "vertices": vertices, "edges": edges, "verified_relationships": total,
        "live_passage_text_checks": passage_checks, "live_claim_readbacks": claim_checks,
    })
    return {"graph": settings.graph, "engine_version": engine_version, "documents": vertices["Document"],
            "corpus_sha256": checksum, "previous_verified_build": previous, "artifacts": str(directory),
            "graph_counts": str(directory / "graph_counts.json"), "verified_relationships": total,
            "relationship_sha256": relationships_sha, "previous_verified_claims": previous_claims,
            "claim_audit": str(directory / "claim_audit.json"), "claim_sources": claim_audit["source_records"],
            "claims": claim_checks, "claim_cache_hits": claim_audit["cache_hits"],
            "passage_index": {**index, "path": str(INDEX_PATH)}}
