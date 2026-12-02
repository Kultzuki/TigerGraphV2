"""Prove that the committed build caches cover the corpus: no LLM call and no model load.

Usage: uv run --locked python scripts/verify_build_cache.py [corpus.jsonl]

Builds the claim layer and both vector sets in memory from data/round2/ with every model
entry point replaced by a function that fails. Exit code 0 means a fresh clone rebuilds the
same graph without calling DeepSeek or loading the Qwen models.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from round2 import local_models, model  # noqa: E402
from round2.claim_build import build_claim_layer  # noqa: E402
from round2.config import CLAIM_CACHE_DIR, EMBED_CACHE_DIR, LocalModelSettings  # noqa: E402
from round2.corpus import read_corpus  # noqa: E402
from round2.dataset import CorpusModel  # noqa: E402
from round2.hipporag_build import build_event_series_embeddings, build_passage_embeddings  # noqa: E402


def _refuse(*_args: object, **_kwargs: object) -> None:
    raise SystemExit("cache miss: the build tried to call a model")


def main() -> int:
    corpus_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "hackathon-resources-round2/corpus.jsonl"
    model.BuildModelClient._generate = _refuse  # type: ignore[method-assign]
    local_models.LocalEmbedder._load = _refuse  # type: ignore[method-assign]
    local_models.LocalReranker._load = _refuse  # type: ignore[method-assign]

    documents, checksum = read_corpus(corpus_path)
    corpus = CorpusModel(documents).graph
    schema_sha = hashlib.sha256((ROOT / "graph/evidence_schema.gsql").read_bytes()).hexdigest()
    _, claim_audit = build_claim_layer(documents, corpus, CLAIM_CACHE_DIR, schema_sha)
    cfg = LocalModelSettings.load()
    _, passages = build_passage_embeddings(corpus, EMBED_CACHE_DIR, cfg)
    _, series = build_event_series_embeddings(corpus, EMBED_CACHE_DIR, cfg)

    print(f"corpus sha256 {checksum}")
    print(f"claims {claim_audit['claims']} from {claim_audit['source_records']} source records, "
          f"cache hits {claim_audit['cache_hits']}")
    print(f"passage vectors cache_hit={passages['cache_hit']}, event-series vectors cache_hit={series['cache_hit']}")
    if not (passages["cache_hit"] and series["cache_hit"]):
        print("FAIL: vector cache miss", file=sys.stderr)
        return 1
    print("OK: build caches cover the corpus; no model call needed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
