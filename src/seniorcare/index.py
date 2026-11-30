"""SQLite-backed hybrid index: FTS5 for BM25 and an in-memory matrix for dense search.

Exact (brute-force) cosine search is deliberate: the corpus is a few hundred chunks, where
it is both faster and more accurate than an approximate index or a separate vector server.
"""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .chunking import Chunk, chunk_corpus
from .config import RetrievalMode, Settings
from .llm import ModelClient

RRF_K = 60
# Combining marks (M*) must be token characters, otherwise unicode61 splits Devanagari
# and other Indic words at every vowel sign.
FTS_TOKENIZER = "unicode61 remove_diacritics 0 categories 'L* M* N* Co'"
STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from how i if in is it me my of on or "
    "should so that the their them there these they this to was what when where which who "
    "why will with you your".split()
)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    similarity: float


class IndexNotReadyError(RuntimeError):
    pass


def _normalise(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return np.asarray(matrix / np.where(norms == 0, 1, norms), dtype=np.float32)


def fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 OR query (user text never reaches FTS syntax)."""
    tokens = re.findall(r"[\wऀ-ൿ]+", text.lower())
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(tokens) if t not in STOPWORDS)


async def build_index(settings: Settings, client: ModelClient, batch_size: int = 16) -> int:
    chunks = chunk_corpus(settings.corpus_dir, settings.chunk_words, settings.chunk_overlap_words)
    if not chunks:
        raise ValueError(f"No Markdown documents found in {settings.corpus_dir}")
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors.extend(await client.embed([c.embedding_text for c in batch]))
    matrix = _normalise(np.asarray(vectors, dtype=np.float32))

    settings.index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = settings.index_path.with_suffix(".tmp")
    temporary.unlink(missing_ok=True)
    with closing(sqlite3.connect(temporary)) as db, db:
        db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute(
            "CREATE TABLE chunks (id INTEGER PRIMARY KEY, doc_id TEXT, title TEXT, source_url TEXT,"
            " section TEXT, text TEXT, vector BLOB NOT NULL)"
        )
        db.execute(f'CREATE VIRTUAL TABLE search USING fts5(content, tokenize="{FTS_TOKENIZER}")')
        db.executemany(
            "INSERT INTO meta VALUES (?, ?)",
            [("embed_model", settings.embed_model), ("dimensions", str(matrix.shape[1]))],
        )
        for row_id, (chunk, vector) in enumerate(zip(chunks, matrix, strict=True)):
            db.execute(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    row_id,
                    chunk.doc_id,
                    chunk.title,
                    chunk.source_url,
                    chunk.section,
                    chunk.text,
                    vector.tobytes(),
                ),
            )
            db.execute("INSERT INTO search (rowid, content) VALUES (?, ?)", (row_id, chunk.embedding_text))
    os.replace(temporary, settings.index_path)  # atomic: readers never see a half-built index
    return len(chunks)


class HybridIndex:
    """Loads the whole index into memory; the file is not held open afterwards."""

    def __init__(self, path: Path, embed_model: str) -> None:
        if not path.exists():
            raise IndexNotReadyError(f"No index at {path}. Run `seniorcare ingest` first.")
        self._fts = sqlite3.connect(":memory:", check_same_thread=False)
        with closing(sqlite3.connect(path)) as disk:
            disk.backup(self._fts)
        meta = dict(self._fts.execute("SELECT key, value FROM meta"))
        if meta.get("embed_model") != embed_model:
            raise IndexNotReadyError(
                f"Index was built with {meta.get('embed_model')!r}, not {embed_model!r}. Re-run ingest."
            )
        rows = self._fts.execute(
            "SELECT doc_id, title, source_url, section, text, vector FROM chunks ORDER BY id"
        ).fetchall()
        self.chunks = [Chunk(*row[:5]) for row in rows]
        self._matrix = np.stack([np.frombuffer(row[5], dtype=np.float32) for row in rows])

    def _dense(self, similarity: NDArray[np.float32], limit: int) -> list[int]:
        return [int(i) for i in np.argsort(-similarity, kind="stable")[:limit]]

    def _bm25(self, text: str, limit: int) -> list[int]:
        query = fts_query(text)
        if not query:
            return []
        rows = self._fts.execute(
            "SELECT rowid FROM search WHERE search MATCH ? ORDER BY bm25(search), rowid LIMIT ?",
            (query, limit),
        )
        return [row[0] for row in rows]

    def search(
        self,
        text: str,
        vector: Sequence[float],
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int = 4,
        candidate_k: int = 20,
    ) -> list[Hit]:
        query = _normalise(np.asarray(vector, dtype=np.float32))
        if query.shape[0] != self._matrix.shape[1]:
            raise IndexNotReadyError("Query embedding size does not match the index. Re-run ingest.")
        similarity = np.asarray(self._matrix @ query, dtype=np.float32)
        rankings = []
        if mode in ("dense", "hybrid"):
            rankings.append(self._dense(similarity, candidate_k))
        if mode in ("bm25", "hybrid"):
            rankings.append(self._bm25(text, candidate_k))
        # Reciprocal rank fusion needs no score calibration between the two retrievers.
        scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, row_id in enumerate(ranking, start=1):
                scores[row_id] = scores.get(row_id, 0.0) + 1.0 / (RRF_K + rank)
        best = sorted(scores, key=lambda i: (-scores[i], -similarity[i], i))[:top_k]
        return [Hit(self.chunks[i], scores[i], float(similarity[i])) for i in best]

    def best_similarity(self, vector: Sequence[float]) -> float:
        query = _normalise(np.asarray(vector, dtype=np.float32))
        return float(np.max(self._matrix @ query))
