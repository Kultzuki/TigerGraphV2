"""Rank passage IDs locally. TigerGraph supplies the passages used as evidence."""

import re
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .config import ROOT
from .dataset import Dataset
from .graph import GraphError
from .values import normalized

INDEX_PATH = ROOT / "outputs/passages.sqlite3"
INDEX_VERSION = "2"
PASSAGES_QUERY = "round2_passages_by_id"
TERM = re.compile(r"[^\W_]+", re.UNICODE)
MAX_CANDIDATES = 64
VALID_DOCUMENT_KINDS = frozenset({"", "event", "film", "person", "games", "source_record", "other"})


@dataclass(frozen=True)
class PassageCandidate:
    passage_id: str
    doc_id: str


def build_index(path: Path, corpus: Dataset, checksum: str) -> dict:
    documents = corpus.vertices["Document"]
    passages = corpus.vertices["Passage"]
    try:
        with closing(sqlite3.connect(path)) as index, index:
            index.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            index.execute("""CREATE VIRTUAL TABLE passages USING fts5(
                passage_id UNINDEXED, doc_id UNINDEXED, title, body, kind UNINDEXED,
                tokenize='unicode61 remove_diacritics 2')""")
            index.executemany("INSERT INTO metadata VALUES (?, ?)",
                              [("version", INDEX_VERSION), ("corpus_sha256", checksum)])
            index.executemany("INSERT INTO passages VALUES (?, ?, ?, ?, ?)", (
                (id, row["doc_id"], normalized(documents[row["doc_id"]]["title"]),
                 normalized(row["text"]), documents[row["doc_id"]].get("kind", ""))
                for id, row in sorted(passages.items())
            ))
            index.execute("INSERT INTO passages(passages) VALUES ('integrity-check')")
    except sqlite3.Error as exc:
        raise GraphError(f"Could not build the SQLite FTS5 passage index: {exc}") from exc
    return {"version": INDEX_VERSION, "corpus_sha256": checksum, "documents": len(documents),
            "passages": len(passages)}


def search_index(path: Path, terms: str, *, doc_ids: tuple[str, ...] = (), match: str = "all",
                 limit: int = 12, rank: str = "bm25", document_kind: str = "") -> tuple[str, list[PassageCandidate], int]:
    if not isinstance(terms, str) or len(terms) > 512:
        raise ValueError("Passage search terms must be a string of at most 512 characters.")
    words = list(dict.fromkeys(TERM.findall(normalized(terms))))
    if not words or len(words) > 32:
        raise ValueError("Passage search requires 1 to 32 distinct words.")
    if match not in ("all", "any"):
        raise ValueError("Passage match must be 'all' or 'any'.")
    if rank not in ("bm25", "diverse"):
        raise ValueError("Passage rank must be 'bm25' or 'diverse'.")
    if type(limit) is not int or not 1 <= limit <= MAX_CANDIDATES:
        raise ValueError(f"Passage limit must be an integer from 1 to {MAX_CANDIDATES}.")
    if (not isinstance(doc_ids, (tuple, list)) or len(doc_ids) > MAX_CANDIDATES
            or any(not isinstance(id, str) or not id.strip() for id in doc_ids)):
        raise ValueError(f"Passage scope accepts at most {MAX_CANDIDATES} nonempty document IDs.")
    if document_kind not in VALID_DOCUMENT_KINDS:
        raise ValueError("Unsupported document_kind filter for passage search.")
    expression = (" AND " if match == "all" else " OR ").join(f'"{word}"' for word in words)
    scope = f"AND doc_id IN ({','.join('?' for _ in doc_ids)})" if doc_ids else ""
    if document_kind:
        scope += " AND kind = ?"
    try:
        uri = path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as index, index:
            index.execute("BEGIN")
            metadata = dict(index.execute("SELECT key, value FROM metadata"))
            if (metadata.get("version") != INDEX_VERSION
                    or not re.fullmatch(r"[a-f0-9]{64}", metadata.get("corpus_sha256", ""))):
                raise GraphError("The passage index has incompatible metadata. Rebuild it with ./build.sh.")
            args = (expression, *doc_ids, *((document_kind,) if document_kind else ()))
            total, = index.execute(f"SELECT COUNT(*) FROM passages WHERE passages MATCH ? {scope}", args).fetchone()
            pool = limit * 8 if rank == "diverse" else limit
            rows = index.execute(f"""
                SELECT passage_id, doc_id FROM passages WHERE passages MATCH ? {scope}
                ORDER BY bm25(passages, 0.0, 0.0, 7.0, 1.0), passage_id LIMIT ?
            """, (*args, pool)).fetchall()
    except sqlite3.Error as exc:
        raise GraphError(f"Cannot read the FTS5 passage index at {path}. Run ./build.sh with the corpus.") from exc
    if rank == "diverse":
        occurrences = Counter()
        ranked = []
        for row in rows:
            occurrences[row[1]] += 1
            ranked.append((occurrences[row[1]], row))
        rows = [row for _, row in sorted(ranked, key=lambda item: item[0])[:limit]]
    return metadata["corpus_sha256"], [PassageCandidate(*row) for row in rows], total
