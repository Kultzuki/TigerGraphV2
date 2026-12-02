"""Schema-integrity tests verifying 1-to-1 alignment across graph/*.gsql and src/round2/."""

from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

from round2.claim_build import CLAIM_LEDGER_QUERY, EVIDENCE_BUILD
from round2.config import ROOT
from round2.console import CLAIM_LINEAGE_EDGE_TYPES
from round2.evidence_tools import CLAIM_EVENTS_QUERY, FILM_CREDITS_BATCH_QUERY
from round2.hipporag_build import EVENT_SERIES_SEARCH_QUERY, HIPPO_BUILD, HIPPO_PPR_QUERY
from round2.ingest import GRAPH_DIR, schema_definitions
from round2.passages import PASSAGES_QUERY
from round2.source_records import RELATION_EDGES
from round2.tools import CATALOG, EventScope, QUERY_NAMES

QUERY_DECL_RE = re.compile(r"CREATE\s+OR\s+REPLACE\s+QUERY\s+(\w+)\s*\((.*?)\)", re.S)
VECTOR_SEARCH_RE = re.compile(r"vectorSearch\(\s*\{(\w+)\.(\w+)\}")
VERTEX_ATTR_RE = re.compile(r"(\w+)\s+(?:STRING|INT|DOUBLE|FLOAT|BOOL|UINT)")


def _parse_query_params(gsql_path: Path) -> tuple[str, list[str]]:
    text = gsql_path.read_text(encoding="utf-8")
    match = QUERY_DECL_RE.search(text)
    if not match:
        raise AssertionError(f"{gsql_path.name}: missing CREATE OR REPLACE QUERY header")
    name = match.group(1)
    raw_params = match.group(2).strip()
    if not raw_params:
        return name, []
    # Split on top-level commas (ignoring commas inside <...>)
    params: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in raw_params:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "," and depth == 0:
            params.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    if buf:
        params.append("".join(buf).strip())

    names: list[str] = []
    for p in params:
        lhs = p.split("=", 1)[0].strip()
        toks = lhs.split()
        if toks:
            names.append(toks[-1])
    return name, names


def _extract_ensure_vector_attrs(ingest_path: Path) -> set[tuple[str, str]]:
    tree = ast.parse(ingest_path.read_text(encoding="utf-8"), filename=str(ingest_path))
    found: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "ensure_vector_attribute":
            if len(node.args) >= 3 and all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in node.args[1:3]):
                found.add((node.args[1].value, node.args[2].value))
    return found


class SchemaIntegrityTests(unittest.TestCase):
    def test_schema_definitions_endpoints_and_lineage_edges(self):
        vertices, edges, endpoints = schema_definitions()
        self.assertIn("Document", vertices)
        self.assertIn("Passage", vertices)
        self.assertIn("EventSeries", vertices)
        self.assertIn("EvidenceClaim", vertices)
        self.assertIn(EVIDENCE_BUILD, vertices)
        self.assertIn(HIPPO_BUILD, vertices)

        for edge_name, (src, dst) in endpoints.items():
            self.assertIn(src, vertices, f"Edge {edge_name} source vertex {src!r} undefined")
            self.assertIn(dst, vertices, f"Edge {edge_name} target vertex {dst!r} undefined")

        for edge_name in (*CLAIM_LINEAGE_EDGE_TYPES, *RELATION_EDGES.values()):
            self.assertIn(edge_name, edges, f"Claim lineage edge {edge_name!r} missing from schema")
            self.assertEqual(endpoints[edge_name], ("EvidenceClaim", "EvidenceClaim"))

    def test_vector_attributes_match_between_gsql_and_ingest(self):
        gsql_vectors: set[tuple[str, str]] = set()
        for path in sorted(GRAPH_DIR.glob("*.gsql")):
            for vtype, attr in VECTOR_SEARCH_RE.findall(path.read_text(encoding="utf-8")):
                gsql_vectors.add((vtype, attr))

        self.assertEqual(gsql_vectors, {("Passage", "emb"), ("EventSeries", "emb")})
        ingest_vectors = _extract_ensure_vector_attrs(ROOT / "src/round2/ingest.py")
        self.assertEqual(gsql_vectors, ingest_vectors)

    def test_all_gsql_query_files_match_filename_and_python_constants(self):
        query_files = sorted(
            p for p in GRAPH_DIR.glob("*.gsql")
            if not p.name.endswith("_schema.gsql")
        )
        self.assertTrue(query_files)
        gsql_queries: dict[str, list[str]] = {}
        for path in query_files:
            qname, params = _parse_query_params(path)
            self.assertEqual(qname, path.stem, f"{path.name} declares query {qname!r} != {path.stem!r}")
            gsql_queries[qname] = params

        expected_python_queries = {
            *QUERY_NAMES,
            CATALOG,
            CLAIM_EVENTS_QUERY,
            FILM_CREDITS_BATCH_QUERY,
            CLAIM_LEDGER_QUERY,
            HIPPO_PPR_QUERY,
            EVENT_SERIES_SEARCH_QUERY,
            PASSAGES_QUERY,
            "round2_build_status",
            "round2_document_passages",
            "round2_edge_counts",
            "round2_relationships",
            "round2_undirected_relationships",
            "round2_smoke_lookup",
        }
        self.assertEqual(set(gsql_queries.keys()), expected_python_queries)

        # Verify key query parameter contracts match Python callers
        event_params = set(EventScope().params().keys()) | {"page_offset", "page_size"}
        self.assertEqual(set(gsql_queries["round2_events"]), event_params)
        self.assertEqual(
            set(gsql_queries["tg_event_series_search"]),
            {"query_vec", "sport", "season", "gender", "top_k"},
        )
        self.assertEqual(
            set(gsql_queries["tg_claim_ledger"]),
            {"seeds", "topic_filter", "known_cutoff", "expand_cluster"},
        )
        self.assertIn("year_start", gsql_queries["round2_office_succession"])
        self.assertIn("year_end", gsql_queries["round2_office_succession"])


if __name__ == "__main__":
    unittest.main()
