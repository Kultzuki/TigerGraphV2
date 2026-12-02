"""Serve the Meridian web app (web/dist) with the live Round 2 API on one port.

Usage: uv run --locked python scripts/serve_web.py [--host 127.0.0.1] [--port 8710]
(./serve.sh runs this when web/dist/index.html exists.)

Every /api/* route is the existing console API (src/round2/console.py): ask, reproduce, stats,
runs and the HippoRAG / event-series explorers. Two read-only routes are added here:
  GET /api/health           liveness, graph and model name for the app's status pill
  GET /api/ledger?at=ISO    the LA 2028 claim ledger resolved on TigerGraph as known at a time,
                            through the agent's own get_claim_ledger tool
Static files come from web/public (data) and web/dist (the built app), with an SPA fallback.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
from pathlib import Path
from tempfile import mkdtemp
from typing import Any
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from round2.config import LocalModelSettings, Settings  # noqa: E402
from round2.console import ConsoleService, make_server  # noqa: E402
from round2.evidence_tools import EvidenceTools  # noqa: E402
from round2.graph import connect  # noqa: E402
from round2.local_models import warmup_local_models  # noqa: E402
from round2.model import ModelSettings  # noqa: E402
from round2.trace import TraceRecorder  # noqa: E402

WEB = ROOT / "web"
STATIC_ROOTS = (WEB / "public", WEB / "dist")
INDEX = WEB / "dist" / "index.html"
CLAIMS = WEB / "public" / "data" / "claims.json"
VERDICT_FIELDS = ("topic_key", "population_scope", "state", "value_text", "highest_tier", "supporting_doc_ids")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("image/svg+xml", ".svg")


def source_docs() -> list[str]:
    if not CLAIMS.is_file():
        return []
    data = json.loads(CLAIMS.read_text(encoding="utf-8"))
    return sorted({c["doc_id"] for c in data.get("claims", ()) if c.get("doc_id")})


def resolve_ledger(settings: Settings, docs: list[str], at: str | None) -> dict[str, Any]:
    started = time.perf_counter()
    log_root = ROOT / "outputs" / "live-ask" / "ledger"
    log_root.mkdir(parents=True, exist_ok=True)
    log_dir = Path(mkdtemp(prefix="ledger-", dir=log_root))
    with connect(settings) as conn:
        evidence = EvidenceTools(conn, TraceRecorder("web-ledger", log_dir / "tigergraph.requests.jsonl"))
        result = evidence.get_claim_ledger(doc_ids=docs, mode="known_by" if at else "current", at=at)
    return {
        "at": result.summary.get("at"),
        "dispositions": {row["claim_id"]: row["disposition"] for row in result.rows},
        "verdicts": [{k: v.get(k) for k in VERDICT_FIELDS} for v in result.summary.get("verdicts") or ()],
        "notes": result.summary.get("resolution_notes") or [],
        "ms": round((time.perf_counter() - started) * 1000),
        "live": True,
    }


def static_file(path: str) -> Path | None:
    relative = path.lstrip("/") or "index.html"
    for root in STATIC_ROOTS:
        candidate = (root / relative).resolve()
        if candidate.is_file() and candidate.is_relative_to(root.resolve()):
            return candidate
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8710)
    args = parser.parse_args()
    if not INDEX.is_file():
        print("web/dist is missing: run `cd web && bun install && bun run build` first.", file=sys.stderr)
        return 1

    settings = Settings.load()
    model_cfg = ModelSettings.load()
    try:
        local_cfg: LocalModelSettings | None = LocalModelSettings.load()
    except Exception:
        local_cfg = None
    service = ConsoleService(settings, model_cfg, local_cfg)
    with connect(settings) as conn:
        service._get_catalog(conn)
    warmup_local_models(local_cfg)
    docs = source_docs()

    server = make_server(service, host=args.host, port=args.port)
    base = server.RequestHandlerClass

    class WebHandler(base):  # type: ignore[misc, valid-type]
        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            if parsed.path == "/api/health":
                self._send_json(200, {"live": True, "graph": settings.graph, "model": model_cfg.model})
                return
            if parsed.path == "/api/ledger":
                try:
                    at = (parse_qs(parsed.query).get("at") or [""])[0].strip() or None
                    self._send_json(200, resolve_ledger(settings, docs, at))
                except Exception as exc:  # noqa: BLE001 - reported to the client as JSON
                    self._handle_error(exc)
                return
            if parsed.path.startswith("/api/"):
                super().do_GET()
                return
            target = static_file(parsed.path) or INDEX
            data = target.read_bytes()
            kind = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if kind.startswith("text/") or kind in {"application/javascript", "application/json", "image/svg+xml"}:
                kind += "; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            immutable = "/assets/" in parsed.path
            self.send_header("Cache-Control", "public, max-age=31536000, immutable" if immutable else "no-cache")
            self.end_headers()
            self.wfile.write(data)

    server.RequestHandlerClass = WebHandler
    host, port = server.server_address[:2]
    print(f"Meridian web app on http://{host}:{port} (graph={settings.graph}, model={model_cfg.model})",
          file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
