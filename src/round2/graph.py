"""Shared TigerGraph connection and installed-query interface."""

import re
from urllib.parse import urlsplit

from pyTigerGraph import TigerGraphConnection
from pyTigerGraph.common.exception import TigerGraphException
from requests.exceptions import HTTPError

from .config import Settings
from .trace import TraceRecorder


class GraphError(RuntimeError):
    """An unexpected response from a graph operation."""


class Round2Connection(TigerGraphConnection):
    def _do_request(self, method, url, headers, data, json_data, params, timeout):
        # SDK calls without GSQL-TIMEOUT otherwise wait indefinitely for HTTPS.
        if timeout is None:
            bulk_write = method.upper() == "POST" and "/graph/" in urlsplit(url).path
            timeout = (10, 45 if bulk_write else 180)
        return super()._do_request(method, url, headers, data, json_data, params, timeout)


def connect(settings: Settings) -> TigerGraphConnection:
    conn = Round2Connection(
        host=settings.host, graphname=settings.graph,
        username=settings.username, password=settings.password, gsqlSecret=settings.secret,
        apiToken=settings.token, gsPort=settings.gsql_port, restppPort=settings.restpp_port,
    )
    # pyTigerGraph 2.0.5 initializes requests sessions lazily with verify=False.
    conn.verify = True
    return conn


def ensure_graph(conn: TigerGraphConnection) -> None:
    # REST and the legacy GSQL fallback use different keys.
    def exists() -> bool:
        return conn.graphname in {g.get("graphName") or g.get("GraphName") for g in conn.listGraphs()}

    if not exists():
        try:
            conn.createGraph(conn.graphname)
        except TigerGraphException:
            if not exists():
                raise


def install_queries(conn: TigerGraphConnection, sources: dict[str, str]) -> None:
    for name, source in sources.items():
        try:
            conn.createQuery(source)
        except (TigerGraphException, HTTPError) as exc:
            raise GraphError(f"GSQL rejected the definition of {name} on {conn.graphname}.") from exc
    names = ", ".join(sources)
    message = conn.gsql(f"USE GRAPH {conn.graphname}\nINSTALL QUERY -FORCE {names}")
    report = str(message).lower()
    finished = "query installation finished" in report or "successfully installed" in report
    failure = re.search(r"\b(?:failed|skipped):\s*[1-9]|compilation failed|cannot be\s+correctly installed", report)
    if not finished or failure:
        raise GraphError(f"GSQL did not confirm installation on {conn.graphname} for {', '.join(sources)}.")


def installed_result(conn: TigerGraphConnection, trace: TraceRecorder, query: str, params: dict,
                     *, logged_params: dict | None = None, missing_vertex_param: str | None = None) -> dict:
    """Call an installed query that prints rows and any associated evidence or coverage."""
    def fetch() -> dict:
        try:
            result = conn.runInstalledQuery(query, params=params, timeout=30_000)
        except TigerGraphException as exc:
            if missing_vertex_param and exc.message == f"Failed to convert user vertex id for parameter {missing_vertex_param}":
                return {"rows": [], "missing_vertex_parameter": missing_vertex_param}
            raise
        if not isinstance(result, list) or len(result) != 1 or not isinstance(result[0], dict):
            raise GraphError(f"{query} returned an unexpected rows envelope.")
        rows = result[0].get("rows")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise GraphError(f"{query} must return a list of records under 'rows'.")
        return result[0]

    payload = trace.graph_call(query, params, fetch, row_count=lambda result: len(result["rows"]),
                               logged_params=logged_params)
    if payload.get("missing_vertex_parameter"):
        with trace.stage("graph_vertex_missing", query=query, parameter=payload["missing_vertex_parameter"]):
            pass
    return payload


def installed_rows(conn: TigerGraphConnection, trace: TraceRecorder,
                   query: str, params: dict) -> list[dict]:
    return installed_result(conn, trace, query, params)["rows"]
